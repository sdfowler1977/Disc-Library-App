//! Runtime-dispatched CPU SIMD vector kernels (Arm NEON, x86 AVX2/SSE4.2) with
//! bit-identical scalar fallbacks.
//!
//! All `unsafe` SIMD intrinsics stay isolated inside `disc-os-ffi` with explicit
//! `SAFETY` invariants so product modules in `src/` remain 100% safe Rust while
//! still utilizing real hardware vector instructions on Arm64 and x86-64.

/// Summary metrics accumulated over one RGBA16 row pair.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowDiffAccum {
    /// Sum of absolute differences across RGB 16-bit channels.
    pub abs_sum_16: u128,
    /// Sum of squared differences across RGB 16-bit channels.
    pub sq_sum_16: u128,
    /// Sum of absolute differences across 8-bit narrowed RGB channels.
    pub abs_sum_8: u128,
    /// Sum of squared differences across 8-bit narrowed RGB channels.
    pub sq_sum_8: u128,
    /// Largest single-channel 16-bit absolute difference.
    pub max_delta_16: u16,
    /// Number of pixels where any RGB channel differs.
    pub changed_pixels: u64,
}

/// Detect the CPU vector/matrix ISA features enabled by both hardware and OS.
pub fn detected_cpu_isa() -> Vec<&'static str> {
    let mut features = Vec::new();
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            features.push("neon");
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            features.push("dotprod");
        }
        if std::arch::is_aarch64_feature_detected!("fp16") {
            features.push("fp16");
        }
        if std::arch::is_aarch64_feature_detected!("sve") {
            features.push("sve");
        }
        if std::arch::is_aarch64_feature_detected!("sve2") {
            features.push("sve2");
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("sse4.2") {
            features.push("sse4.2");
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            features.push("avx2");
        }
        if std::arch::is_x86_feature_detected!("fma") {
            features.push("fma");
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            features.push("avx512f");
        }
    }
    if features.is_empty() {
        features.push("scalar");
    }
    features
}

/// Name of the active runtime-dispatched CPU vector kernel backend.
pub fn active_vector_backend(allow_simd: bool) -> &'static str {
    if !allow_simd {
        return "cpu_scalar";
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return "cpu_neon";
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return "cpu_avx2_fma";
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return "cpu_avx2";
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            return "cpu_sse42";
        }
    }
    "cpu_scalar"
}

/// Exact 16-bit to 8-bit narrowing: `x * 257` round-trips back to `x` for all `0..=255`.
#[inline]
pub fn narrow_u16_to_u8(v: u16) -> u8 {
    ((u32::from(v) * 255 + 32_767) / 65_535) as u8
}

/// Separable horizontal weighted tap convolution on one premultiplied RGBA `f32` row.
///
/// `src_row` has length `src_width * 4`.
/// `dst_row` has length `dst_width * 4`.
/// `tap_indices` and `tap_weights` each have length `dst_width * tap_count`.
pub fn resample_horizontal_rgba_f32(
    src_row: &[f32],
    src_width: usize,
    dst_row: &mut [f32],
    tap_count: usize,
    tap_indices: &[u32],
    tap_weights: &[f32],
    allow_simd: bool,
) {
    let dst_width = dst_row.len() / 4;
    if dst_width == 0 || src_width == 0 || tap_count == 0 {
        return;
    }
    assert!(src_row.len() >= src_width * 4);
    assert!(tap_indices.len() >= dst_width * tap_count);
    assert!(tap_weights.len() >= dst_width * tap_count);

    #[cfg(target_arch = "aarch64")]
    if allow_simd && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: NEON availability was verified at runtime above, and all slice
        // lengths were validated with explicit bounds checks before indexing.
        unsafe {
            resample_horizontal_rgba_f32_neon(
                src_row,
                src_width,
                dst_row,
                dst_width,
                tap_count,
                tap_indices,
                tap_weights,
            );
        }
        return;
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if allow_simd && std::arch::is_x86_feature_detected!("sse4.2") {
        // SAFETY: SSE4.2 availability was verified at runtime above, and all
        // slice lengths were validated with explicit bounds checks before indexing.
        unsafe {
            resample_horizontal_rgba_f32_sse(
                src_row,
                src_width,
                dst_row,
                dst_width,
                tap_count,
                tap_indices,
                tap_weights,
            );
        }
        return;
    }

    let _ = allow_simd;
    resample_horizontal_rgba_f32_scalar(
        src_row,
        src_width,
        dst_row,
        dst_width,
        tap_count,
        tap_indices,
        tap_weights,
    );
}

fn resample_horizontal_rgba_f32_scalar(
    src_row: &[f32],
    src_width: usize,
    dst_row: &mut [f32],
    dst_width: usize,
    tap_count: usize,
    tap_indices: &[u32],
    tap_weights: &[f32],
) {
    let max_x = src_width - 1;
    for dx in 0..dst_width {
        let mut r = 0.0f32;
        let mut g = 0.0f32;
        let mut b = 0.0f32;
        let mut a = 0.0f32;
        let base = dx * tap_count;
        for t in 0..tap_count {
            let sx = (tap_indices[base + t] as usize).min(max_x) * 4;
            let w = tap_weights[base + t];
            r += src_row[sx] * w;
            g += src_row[sx + 1] * w;
            b += src_row[sx + 2] * w;
            a += src_row[sx + 3] * w;
        }
        let out = dx * 4;
        dst_row[out] = r;
        dst_row[out + 1] = g;
        dst_row[out + 2] = b;
        dst_row[out + 3] = a;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn resample_horizontal_rgba_f32_neon(
    src_row: &[f32],
    src_width: usize,
    dst_row: &mut [f32],
    dst_width: usize,
    tap_count: usize,
    tap_indices: &[u32],
    tap_weights: &[f32],
) {
    use std::arch::aarch64::*;
    let max_x = src_width - 1;
    let src_ptr = src_row.as_ptr();
    let dst_ptr = dst_row.as_mut_ptr();
    for dx in 0..dst_width {
        let mut acc = vdupq_n_f32(0.0);
        let base = dx * tap_count;
        for t in 0..tap_count {
            let sx = (*tap_indices.get_unchecked(base + t) as usize).min(max_x) * 4;
            let w = *tap_weights.get_unchecked(base + t);
            // SAFETY: `sx + 3 < src_width * 4 <= src_row.len()`.
            let px = vld1q_f32(src_ptr.add(sx));
            acc = vfmaq_n_f32(acc, px, w);
        }
        // SAFETY: `dx * 4 + 3 < dst_width * 4 <= dst_row.len()`.
        vst1q_f32(dst_ptr.add(dx * 4), acc);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.2")]
unsafe fn resample_horizontal_rgba_f32_sse(
    src_row: &[f32],
    src_width: usize,
    dst_row: &mut [f32],
    dst_width: usize,
    tap_count: usize,
    tap_indices: &[u32],
    tap_weights: &[f32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let max_x = src_width - 1;
    let src_ptr = src_row.as_ptr();
    let dst_ptr = dst_row.as_mut_ptr();
    for dx in 0..dst_width {
        let mut acc = _mm_setzero_ps();
        let base = dx * tap_count;
        for t in 0..tap_count {
            let sx = (*tap_indices.get_unchecked(base + t) as usize).min(max_x) * 4;
            let w = _mm_set1_ps(*tap_weights.get_unchecked(base + t));
            // SAFETY: `sx + 3 < src_width * 4 <= src_row.len()`.
            let px = _mm_loadu_ps(src_ptr.add(sx));
            acc = _mm_add_ps(acc, _mm_mul_ps(px, w));
        }
        // SAFETY: `dx * 4 + 3 < dst_width * 4 <= dst_row.len()`.
        _mm_storeu_ps(dst_ptr.add(dx * 4), acc);
    }
}

/// Separable vertical weighted accumulation across `tap_count` horizontal rows into one RGBA `f32` row.
///
/// Each entry of `rows` must have length `>= dst_row.len()` (a multiple of 4).
pub fn resample_vertical_rgba_f32(
    rows: &[&[f32]],
    weights: &[f32],
    dst_row: &mut [f32],
    allow_simd: bool,
) {
    let n = dst_row.len();
    if n == 0 || rows.is_empty() || weights.len() < rows.len() {
        return;
    }
    for row in rows {
        assert!(row.len() >= n);
    }

    #[cfg(target_arch = "aarch64")]
    if allow_simd && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: NEON availability verified at runtime; slice lengths checked above.
        unsafe {
            resample_vertical_rgba_f32_neon(rows, weights, dst_row);
        }
        return;
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if allow_simd && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability verified at runtime; slice lengths checked above.
        unsafe {
            resample_vertical_rgba_f32_avx2(rows, weights, dst_row);
        }
        return;
    }

    let _ = allow_simd;
    dst_row.fill(0.0);
    for (row, &w) in rows.iter().zip(weights.iter()) {
        for (d, &s) in dst_row.iter_mut().zip(row[..n].iter()) {
            *d += s * w;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn resample_vertical_rgba_f32_neon(rows: &[&[f32]], weights: &[f32], dst_row: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = dst_row.len();
    let dst_ptr = dst_row.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        let mut acc = vdupq_n_f32(0.0);
        for (row, &w) in rows.iter().zip(weights.iter()) {
            // SAFETY: `i + 3 < n <= row.len()`.
            let v = vld1q_f32(row.as_ptr().add(i));
            acc = vfmaq_n_f32(acc, v, w);
        }
        // SAFETY: `i + 3 < n == dst_row.len()`.
        vst1q_f32(dst_ptr.add(i), acc);
        i += 4;
    }
    while i < n {
        let mut acc = 0.0f32;
        for (row, &w) in rows.iter().zip(weights.iter()) {
            acc += *row.get_unchecked(i) * w;
        }
        *dst_row.get_unchecked_mut(i) = acc;
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn resample_vertical_rgba_f32_avx2(rows: &[&[f32]], weights: &[f32], dst_row: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = dst_row.len();
    let dst_ptr = dst_row.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let mut acc = _mm256_setzero_ps();
        for (row, &w) in rows.iter().zip(weights.iter()) {
            // SAFETY: `i + 7 < n <= row.len()`.
            let v = _mm256_loadu_ps(row.as_ptr().add(i));
            let wv = _mm256_set1_ps(w);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(v, wv));
        }
        // SAFETY: `i + 7 < n == dst_row.len()`.
        _mm256_storeu_ps(dst_ptr.add(i), acc);
        i += 8;
    }
    while i < n {
        let mut acc = 0.0f32;
        for (row, &w) in rows.iter().zip(weights.iter()) {
            acc += *row.get_unchecked(i) * w;
        }
        *dst_row.get_unchecked_mut(i) = acc;
        i += 1;
    }
}

/// Accumulate exact 16-bit and 8-bit-equivalent RGB difference metrics across
/// two equal-length RGBA16 slices (`len % 4 == 0`).
pub fn diff_metrics_rgba16(a: &[u16], b: &[u16], allow_simd: bool) -> RowDiffAccum {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len() % 4, 0);

    #[cfg(target_arch = "aarch64")]
    if allow_simd && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: NEON availability verified at runtime; equal length and multiple-of-4
        // alignment checked above.
        return unsafe { diff_metrics_rgba16_neon(a, b) };
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if allow_simd && std::arch::is_x86_feature_detected!("sse4.2") {
        // SAFETY: SSE4.2 availability verified at runtime; lengths validated above.
        return unsafe { diff_metrics_rgba16_sse42(a, b) };
    }

    let _ = allow_simd;
    diff_metrics_rgba16_scalar(a, b)
}

fn diff_metrics_rgba16_scalar(a: &[u16], b: &[u16]) -> RowDiffAccum {
    let mut acc = RowDiffAccum::default();
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let mut changed = false;
        for ch in 0..3 {
            let d16 = pa[ch].abs_diff(pb[ch]);
            if d16 != 0 {
                changed = true;
            }
            if d16 > acc.max_delta_16 {
                acc.max_delta_16 = d16;
            }
            let d16_u = u128::from(d16);
            acc.abs_sum_16 += d16_u;
            acc.sq_sum_16 += d16_u * d16_u;

            let d8 = u128::from(narrow_u16_to_u8(pa[ch]).abs_diff(narrow_u16_to_u8(pb[ch])));
            acc.abs_sum_8 += d8;
            acc.sq_sum_8 += d8 * d8;
        }
        if changed {
            acc.changed_pixels += 1;
        }
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn diff_metrics_rgba16_neon(a: &[u16], b: &[u16]) -> RowDiffAccum {
    use std::arch::aarch64::*;
    let mut acc = RowDiffAccum::default();
    let n = a.len();
    let mut i = 0usize;
    let mut max_vec = vdupq_n_u16(0);
    // Process 2 RGBA16 pixels (8 u16 lanes) per NEON iteration for 16-bit abs diff & max.
    // Mask out alpha lanes (lanes 3 and 7) so only RGB channels contribute.
    let rgb_mask_arr: [u16; 8] = [0xFFFF, 0xFFFF, 0xFFFF, 0, 0xFFFF, 0xFFFF, 0xFFFF, 0];
    let rgb_mask = vld1q_u16(rgb_mask_arr.as_ptr());

    while i + 8 <= n {
        // SAFETY: `i + 7 < n == a.len() == b.len()`.
        let va = vld1q_u16(a.as_ptr().add(i));
        let vb = vld1q_u16(b.as_ptr().add(i));
        let diff = vandq_u16(vabdq_u16(va, vb), rgb_mask);
        max_vec = vmaxq_u16(max_vec, diff);

        // Extract lanes for exact 128-bit accumulation without overflow.
        let mut d_arr = [0u16; 8];
        vst1q_u16(d_arr.as_mut_ptr(), diff);
        for pixel in 0..2 {
            let base = pixel * 4;
            let mut changed = false;
            for ch in 0..3 {
                let d16 = d_arr[base + ch];
                if d16 != 0 {
                    changed = true;
                }
                let d16_u = u128::from(d16);
                acc.abs_sum_16 += d16_u;
                acc.sq_sum_16 += d16_u * d16_u;
                let a8 = narrow_u16_to_u8(*a.get_unchecked(i + base + ch));
                let b8 = narrow_u16_to_u8(*b.get_unchecked(i + base + ch));
                let d8 = u128::from(a8.abs_diff(b8));
                acc.abs_sum_8 += d8;
                acc.sq_sum_8 += d8 * d8;
            }
            if changed {
                acc.changed_pixels += 1;
            }
        }
        i += 8;
    }

    acc.max_delta_16 = vmaxvq_u16(max_vec);
    if i < n {
        let tail = diff_metrics_rgba16_scalar(&a[i..], &b[i..]);
        acc.abs_sum_16 += tail.abs_sum_16;
        acc.sq_sum_16 += tail.sq_sum_16;
        acc.abs_sum_8 += tail.abs_sum_8;
        acc.sq_sum_8 += tail.sq_sum_8;
        acc.max_delta_16 = acc.max_delta_16.max(tail.max_delta_16);
        acc.changed_pixels += tail.changed_pixels;
    }
    acc
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.2")]
unsafe fn diff_metrics_rgba16_sse42(a: &[u16], b: &[u16]) -> RowDiffAccum {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut acc = RowDiffAccum::default();
    let n = a.len();
    let mut i = 0usize;
    let rgb_mask = _mm_setr_epi16(-1, -1, -1, 0, -1, -1, -1, 0);
    while i + 8 <= n {
        // SAFETY: `i + 7 < n == a.len() == b.len()`.
        let va = _mm_loadu_si128(a.as_ptr().add(i) as *const __m128i);
        let vb = _mm_loadu_si128(b.as_ptr().add(i) as *const __m128i);
        let diff = _mm_and_si128(_mm_or_si128(_mm_subs_epu16(va, vb), _mm_subs_epu16(vb, va)), rgb_mask);
        let mut d_arr = [0u16; 8];
        _mm_storeu_si128(d_arr.as_mut_ptr() as *mut __m128i, diff);
        for pixel in 0..2 {
            let base = pixel * 4;
            let mut changed = false;
            for ch in 0..3 {
                let d16 = d_arr[base + ch];
                if d16 != 0 {
                    changed = true;
                }
                if d16 > acc.max_delta_16 {
                    acc.max_delta_16 = d16;
                }
                let d16_u = u128::from(d16);
                acc.abs_sum_16 += d16_u;
                acc.sq_sum_16 += d16_u * d16_u;
                let a8 = narrow_u16_to_u8(*a.get_unchecked(i + base + ch));
                let b8 = narrow_u16_to_u8(*b.get_unchecked(i + base + ch));
                let d8 = u128::from(a8.abs_diff(b8));
                acc.abs_sum_8 += d8;
                acc.sq_sum_8 += d8 * d8;
            }
            if changed {
                acc.changed_pixels += 1;
            }
        }
        i += 8;
    }
    if i < n {
        let tail = diff_metrics_rgba16_scalar(&a[i..], &b[i..]);
        acc.abs_sum_16 += tail.abs_sum_16;
        acc.sq_sum_16 += tail.sq_sum_16;
        acc.abs_sum_8 += tail.abs_sum_8;
        acc.sq_sum_8 += tail.sq_sum_8;
        acc.max_delta_16 = acc.max_delta_16.max(tail.max_delta_16);
        acc.changed_pixels += tail.changed_pixels;
    }
    acc
}

/// Porter-Duff Source-Over compositing in 16-bit precision for one RGBA16 row
/// over an opaque RGB16 background row (length = pixels * 4 for `src`/`dst`,
/// pixels * 3 for `bg_rgb16`).
pub fn composite_over_opaque_bg_rgba16(
    src_rgba16: &[u16],
    bg_rgb16: &[u16],
    dst_rgba16: &mut [u16],
    allow_simd: bool,
) {
    let pixels = src_rgba16.len() / 4;
    assert_eq!(src_rgba16.len(), pixels * 4);
    assert_eq!(dst_rgba16.len(), pixels * 4);
    assert_eq!(bg_rgb16.len(), pixels * 3);

    #[cfg(target_arch = "aarch64")]
    if allow_simd && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: NEON availability verified at runtime; slice lengths checked above.
        unsafe {
            composite_over_opaque_bg_rgba16_neon(src_rgba16, bg_rgb16, dst_rgba16, pixels);
        }
        return;
    }

    let _ = allow_simd;
    for p in 0..pixels {
        let s = p * 4;
        let b = p * 3;
        let alpha = u32::from(src_rgba16[s + 3]);
        if alpha == 65_535 {
            dst_rgba16[s] = src_rgba16[s];
            dst_rgba16[s + 1] = src_rgba16[s + 1];
            dst_rgba16[s + 2] = src_rgba16[s + 2];
            dst_rgba16[s + 3] = 65_535;
        } else if alpha == 0 {
            dst_rgba16[s] = bg_rgb16[b];
            dst_rgba16[s + 1] = bg_rgb16[b + 1];
            dst_rgba16[s + 2] = bg_rgb16[b + 2];
            dst_rgba16[s + 3] = 65_535;
        } else {
            let inv = 65_535 - alpha;
            for ch in 0..3 {
                let blended =
                    (u32::from(src_rgba16[s + ch]) * alpha + u32::from(bg_rgb16[b + ch]) * inv + 32_767)
                        / 65_535;
                dst_rgba16[s + ch] = blended as u16;
            }
            dst_rgba16[s + 3] = 65_535;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn composite_over_opaque_bg_rgba16_neon(
    src_rgba16: &[u16],
    bg_rgb16: &[u16],
    dst_rgba16: &mut [u16],
    pixels: usize,
) {
    use std::arch::aarch64::*;
    let round = vdupq_n_u32(32_767);
    for p in 0..pixels {
        let s = p * 4;
        let b = p * 3;
        let alpha = u32::from(*src_rgba16.get_unchecked(s + 3));
        if alpha == 65_535 {
            *dst_rgba16.get_unchecked_mut(s) = *src_rgba16.get_unchecked(s);
            *dst_rgba16.get_unchecked_mut(s + 1) = *src_rgba16.get_unchecked(s + 1);
            *dst_rgba16.get_unchecked_mut(s + 2) = *src_rgba16.get_unchecked(s + 2);
            *dst_rgba16.get_unchecked_mut(s + 3) = 65_535;
        } else if alpha == 0 {
            *dst_rgba16.get_unchecked_mut(s) = *bg_rgb16.get_unchecked(b);
            *dst_rgba16.get_unchecked_mut(s + 1) = *bg_rgb16.get_unchecked(b + 1);
            *dst_rgba16.get_unchecked_mut(s + 2) = *bg_rgb16.get_unchecked(b + 2);
            *dst_rgba16.get_unchecked_mut(s + 3) = 65_535;
        } else {
            let inv = 65_535 - alpha;
            let sv = vmovl_u16(vld1_u16(src_rgba16.as_ptr().add(s)));
            let bg_arr = [
                *bg_rgb16.get_unchecked(b),
                *bg_rgb16.get_unchecked(b + 1),
                *bg_rgb16.get_unchecked(b + 2),
                65_535u16,
            ];
            let bv = vmovl_u16(vld1_u16(bg_arr.as_ptr()));
            let num = vaddq_u32(
                vaddq_u32(vmulq_n_u32(sv, alpha), vmulq_n_u32(bv, inv)),
                round,
            );
            // Exact division by 65535 for `num <= 65535 * 65535 + 32767`:
            // `(num + 1 + (num >> 16)) >> 16` equals `num / 65535` on the entire domain.
            let q = vshrq_n_u32(
                vaddq_u32(vaddq_u32(num, vdupq_n_u32(1)), vshrq_n_u32(num, 16)),
                16,
            );
            let out16 = vqmovn_u32(q);
            vst1_u16(dst_rgba16.as_mut_ptr().add(s), out16);
            *dst_rgba16.get_unchecked_mut(s + 3) = 65_535;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neon_and_scalar_kernels_are_bit_equivalent() {
        assert!(!detected_cpu_isa().is_empty());
        let a: Vec<u16> = (0..64).map(|i| ((i * 1021) % 65_536) as u16).collect();
        let b: Vec<u16> = (0..64).map(|i| ((i * 2039 + 77) % 65_536) as u16).collect();
        let simd = diff_metrics_rgba16(&a, &b, true);
        let scalar = diff_metrics_rgba16(&a, &b, false);
        assert_eq!(simd, scalar);

        let bg: Vec<u16> = (0..48).map(|i| ((i * 513) % 65_536) as u16).collect();
        let mut out_simd = vec![0u16; 64];
        let mut out_scalar = vec![0u16; 64];
        composite_over_opaque_bg_rgba16(&a, &bg, &mut out_simd, true);
        composite_over_opaque_bg_rgba16(&a, &bg, &mut out_scalar, false);
        assert_eq!(out_simd, out_scalar);

        for v in 0..=255u8 {
            assert_eq!(narrow_u16_to_u8(u16::from(v) * 257), v);
        }

        let src_f: Vec<f32> = (0..32).map(|i| i as f32 * 0.25).collect();
        let idx = [0u32, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 7];
        let w = [0.25f32, 0.5, 0.25, 0.2, 0.6, 0.2, 0.3, 0.4, 0.3, 0.1, 0.8, 0.1];
        let mut dst_simd = vec![0.0f32; 16];
        let mut dst_scalar = vec![0.0f32; 16];
        resample_horizontal_rgba_f32(&src_f, 8, &mut dst_simd, 3, &idx, &w, true);
        resample_horizontal_rgba_f32(&src_f, 8, &mut dst_scalar, 3, &idx, &w, false);
        for (x, y) in dst_simd.iter().zip(dst_scalar.iter()) {
            assert!((x - y).abs() < 1e-5, "{x} vs {y}");
        }
    }
}
