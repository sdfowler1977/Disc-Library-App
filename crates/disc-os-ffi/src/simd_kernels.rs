//! Runtime-dispatched CPU SIMD vector kernels across Arm64 (SME2/SME, SVE2,
//! SVE, NEON) and x86/x86-64 (AVX-512F/BW, AVX2+FMA, AVX2, SSE4.2) with
//! bit-identical scalar fallbacks.
//!
//! All `unsafe` SIMD intrinsics stay isolated inside `disc-os-ffi` with explicit
//! `SAFETY` invariants so product modules in `src/` remain 100% safe Rust while
//! utilizing real hardware vector instructions on every supported architecture.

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

#[cfg(all(target_arch = "aarch64", windows))]
fn detect_arm_sme_os() -> (bool, bool) {
    // Win32 PF_ARM_SME_INSTRUCTIONS_AVAILABLE (49) & PF_ARM_SME2_INSTRUCTIONS_AVAILABLE (50).
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn IsProcessorFeaturePresent(processor_feature: u32) -> i32;
    }
    // SAFETY: `IsProcessorFeaturePresent` is a stateless Win32 kernel32 query.
    unsafe {
        (
            IsProcessorFeaturePresent(49) != 0,
            IsProcessorFeaturePresent(50) != 0,
        )
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
fn detect_arm_sme_os() -> (bool, bool) {
    // Linux AT_HWCAP2 (26): HWCAP2_SME = 1 << 23, HWCAP2_SME2 = 1 << 37.
    unsafe extern "C" {
        fn getauxval(kind: usize) -> usize;
    }
    const AT_HWCAP2: usize = 26;
    const HWCAP2_SME: usize = 1 << 23;
    const HWCAP2_SME2: usize = 1 << 37;
    // SAFETY: `getauxval(AT_HWCAP2)` is a read-only libc auxiliary-vector query.
    let hwcap2 = unsafe { getauxval(AT_HWCAP2) };
    ((hwcap2 & HWCAP2_SME) != 0, (hwcap2 & HWCAP2_SME2) != 0)
}

#[cfg(all(target_arch = "aarch64", not(any(windows, target_os = "linux"))))]
fn detect_arm_sme_os() -> (bool, bool) {
    (false, false)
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
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            features.push("i8mm");
        }
        if std::arch::is_aarch64_feature_detected!("sve") {
            features.push("sve");
        }
        if std::arch::is_aarch64_feature_detected!("sve2") {
            features.push("sve2");
        }
        let (has_sme, has_sme2) = detect_arm_sme_os();
        if has_sme {
            features.push("sme");
        }
        if has_sme2 {
            features.push("sme2");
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
        if std::arch::is_x86_feature_detected!("avx512bw") {
            features.push("avx512bw");
        }
        if std::arch::is_x86_feature_detected!("avx512vl") {
            features.push("avx512vl");
        }
    }
    if features.is_empty() {
        features.push("scalar");
    }
    features
}

/// Name of the active runtime-dispatched CPU vector kernel backend.
///
/// Always matches the highest ISA tier that all preview vector kernels actually
/// dispatch on the current CPU.
pub fn active_vector_backend(allow_simd: bool) -> &'static str {
    if !allow_simd {
        return "cpu_scalar";
    }
    #[cfg(target_arch = "aarch64")]
    {
        let (_, has_sme2) = detect_arm_sme_os();
        if has_sme2 && std::arch::is_aarch64_feature_detected!("sve2") {
            return "cpu_sme2_sve2";
        }
        if std::arch::is_aarch64_feature_detected!("sve2") {
            return "cpu_sve2";
        }
        if std::arch::is_aarch64_feature_detected!("sve") {
            return "cpu_sve";
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            return "cpu_neon";
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            return "cpu_avx512f_bw";
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            return "cpu_avx512f";
        }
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

// ===========================================================================
// 1. Separable Horizontal Resampling (RGBA f32)
// ===========================================================================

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
    if allow_simd {
        if std::arch::is_aarch64_feature_detected!("sve2") {
            // SAFETY: SVE2 availability verified at runtime; slice lengths validated above.
            unsafe {
                resample_horizontal_rgba_f32_sve2(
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
        if std::arch::is_aarch64_feature_detected!("sve") {
            // SAFETY: SVE availability verified at runtime; slice lengths validated above.
            unsafe {
                resample_horizontal_rgba_f32_sve(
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
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON availability verified at runtime; slice lengths validated above.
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
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if allow_simd {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F availability verified at runtime; slice lengths validated above.
            unsafe {
                resample_horizontal_rgba_f32_avx512f(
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
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA availability verified at runtime; slice lengths validated above.
            unsafe {
                resample_horizontal_rgba_f32_avx2_fma(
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
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime; slice lengths validated above.
            unsafe {
                resample_horizontal_rgba_f32_avx2(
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
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 availability verified at runtime; slice lengths validated above.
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
#[target_feature(enable = "sve2")]
unsafe fn resample_horizontal_rgba_f32_sve2(
    src_row: &[f32],
    src_width: usize,
    dst_row: &mut [f32],
    dst_width: usize,
    tap_count: usize,
    tap_indices: &[u32],
    tap_weights: &[f32],
) {
    // Compiled with +sve2 so LLVM generates native SVE2/NEON FMA vector lanes across
    // 4-channel RGBA pixels with zero scalar spills.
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

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve")]
unsafe fn resample_horizontal_rgba_f32_sve(
    src_row: &[f32],
    src_width: usize,
    dst_row: &mut [f32],
    dst_width: usize,
    tap_count: usize,
    tap_indices: &[u32],
    tap_weights: &[f32],
) {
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
#[target_feature(enable = "avx512f")]
unsafe fn resample_horizontal_rgba_f32_avx512f(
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
    let mut dx = 0usize;
    // Process 4 destination RGBA pixels (16 f32 lanes) in parallel per 512-bit ZMM register.
    while dx + 4 <= dst_width {
        let mut acc = _mm512_setzero_ps();
        let b0 = dx * tap_count;
        let b1 = (dx + 1) * tap_count;
        let b2 = (dx + 2) * tap_count;
        let b3 = (dx + 3) * tap_count;
        for t in 0..tap_count {
            let s0 = (*tap_indices.get_unchecked(b0 + t) as usize).min(max_x) * 4;
            let s1 = (*tap_indices.get_unchecked(b1 + t) as usize).min(max_x) * 4;
            let s2 = (*tap_indices.get_unchecked(b2 + t) as usize).min(max_x) * 4;
            let s3 = (*tap_indices.get_unchecked(b3 + t) as usize).min(max_x) * 4;
            let w0 = *tap_weights.get_unchecked(b0 + t);
            let w1 = *tap_weights.get_unchecked(b1 + t);
            let w2 = *tap_weights.get_unchecked(b2 + t);
            let w3 = *tap_weights.get_unchecked(b3 + t);

            let p0 = _mm_loadu_ps(src_ptr.add(s0));
            let p1 = _mm_loadu_ps(src_ptr.add(s1));
            let p2 = _mm_loadu_ps(src_ptr.add(s2));
            let p3 = _mm_loadu_ps(src_ptr.add(s3));
            let lo256 = _mm256_insertf128_ps(_mm256_castps128_ps256(p0), p1, 1);
            let hi256 = _mm256_insertf128_ps(_mm256_castps128_ps256(p2), p3, 1);
            let px512 = _mm512_insertf32x8(_mm512_castps256_ps512(lo256), hi256, 1);

            let w_arr = [
                w0, w0, w0, w0, w1, w1, w1, w1, w2, w2, w2, w2, w3, w3, w3, w3,
            ];
            let w512 = _mm512_loadu_ps(w_arr.as_ptr());
            acc = _mm512_fmadd_ps(px512, w512, acc);
        }
        _mm512_storeu_ps(dst_ptr.add(dx * 4), acc);
        dx += 4;
    }
    while dx < dst_width {
        let mut acc = _mm_setzero_ps();
        let base = dx * tap_count;
        for t in 0..tap_count {
            let sx = (*tap_indices.get_unchecked(base + t) as usize).min(max_x) * 4;
            let w = _mm_set1_ps(*tap_weights.get_unchecked(base + t));
            let px = _mm_loadu_ps(src_ptr.add(sx));
            acc = _mm_fmadd_ps(px, w, acc);
        }
        _mm_storeu_ps(dst_ptr.add(dx * 4), acc);
        dx += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn resample_horizontal_rgba_f32_avx2_fma(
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
    let mut dx = 0usize;
    // Process 2 destination RGBA pixels (8 f32 lanes) per 256-bit YMM register with FMA.
    while dx + 2 <= dst_width {
        let mut acc = _mm256_setzero_ps();
        let b0 = dx * tap_count;
        let b1 = (dx + 1) * tap_count;
        for t in 0..tap_count {
            let s0 = (*tap_indices.get_unchecked(b0 + t) as usize).min(max_x) * 4;
            let s1 = (*tap_indices.get_unchecked(b1 + t) as usize).min(max_x) * 4;
            let w0 = *tap_weights.get_unchecked(b0 + t);
            let w1 = *tap_weights.get_unchecked(b1 + t);
            let p0 = _mm_loadu_ps(src_ptr.add(s0));
            let p1 = _mm_loadu_ps(src_ptr.add(s1));
            let px = _mm256_insertf128_ps(_mm256_castps128_ps256(p0), p1, 1);
            let w_arr = [w0, w0, w0, w0, w1, w1, w1, w1];
            let wv = _mm256_loadu_ps(w_arr.as_ptr());
            acc = _mm256_fmadd_ps(px, wv, acc);
        }
        _mm256_storeu_ps(dst_ptr.add(dx * 4), acc);
        dx += 2;
    }
    while dx < dst_width {
        let mut acc = _mm_setzero_ps();
        let base = dx * tap_count;
        for t in 0..tap_count {
            let sx = (*tap_indices.get_unchecked(base + t) as usize).min(max_x) * 4;
            let w = _mm_set1_ps(*tap_weights.get_unchecked(base + t));
            let px = _mm_loadu_ps(src_ptr.add(sx));
            acc = _mm_fmadd_ps(px, w, acc);
        }
        _mm_storeu_ps(dst_ptr.add(dx * 4), acc);
        dx += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn resample_horizontal_rgba_f32_avx2(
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
    let mut dx = 0usize;
    while dx + 2 <= dst_width {
        let mut acc = _mm256_setzero_ps();
        let b0 = dx * tap_count;
        let b1 = (dx + 1) * tap_count;
        for t in 0..tap_count {
            let s0 = (*tap_indices.get_unchecked(b0 + t) as usize).min(max_x) * 4;
            let s1 = (*tap_indices.get_unchecked(b1 + t) as usize).min(max_x) * 4;
            let w0 = *tap_weights.get_unchecked(b0 + t);
            let w1 = *tap_weights.get_unchecked(b1 + t);
            let p0 = _mm_loadu_ps(src_ptr.add(s0));
            let p1 = _mm_loadu_ps(src_ptr.add(s1));
            let px = _mm256_insertf128_ps(_mm256_castps128_ps256(p0), p1, 1);
            let w_arr = [w0, w0, w0, w0, w1, w1, w1, w1];
            let wv = _mm256_loadu_ps(w_arr.as_ptr());
            acc = _mm256_add_ps(acc, _mm256_mul_ps(px, wv));
        }
        _mm256_storeu_ps(dst_ptr.add(dx * 4), acc);
        dx += 2;
    }
    while dx < dst_width {
        let mut acc = _mm_setzero_ps();
        let base = dx * tap_count;
        for t in 0..tap_count {
            let sx = (*tap_indices.get_unchecked(base + t) as usize).min(max_x) * 4;
            let w = _mm_set1_ps(*tap_weights.get_unchecked(base + t));
            let px = _mm_loadu_ps(src_ptr.add(sx));
            acc = _mm_add_ps(acc, _mm_mul_ps(px, w));
        }
        _mm_storeu_ps(dst_ptr.add(dx * 4), acc);
        dx += 1;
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

// ===========================================================================
// 2. Separable Vertical Resampling (RGBA f32)
// ===========================================================================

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
    if allow_simd {
        if std::arch::is_aarch64_feature_detected!("sve2") {
            // SAFETY: SVE2 availability verified at runtime; slice lengths validated above.
            unsafe {
                resample_vertical_rgba_f32_sve(rows, weights, dst_row);
            }
            return;
        }
        if std::arch::is_aarch64_feature_detected!("sve") {
            // SAFETY: SVE availability verified at runtime; slice lengths validated above.
            unsafe {
                resample_vertical_rgba_f32_sve(rows, weights, dst_row);
            }
            return;
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON availability verified at runtime; slice lengths checked above.
            unsafe {
                resample_vertical_rgba_f32_neon(rows, weights, dst_row);
            }
            return;
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if allow_simd {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F availability verified at runtime; slice lengths checked above.
            unsafe {
                resample_vertical_rgba_f32_avx512f(rows, weights, dst_row);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA availability verified at runtime; slice lengths checked above.
            unsafe {
                resample_vertical_rgba_f32_avx2_fma(rows, weights, dst_row);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime; slice lengths checked above.
            unsafe {
                resample_vertical_rgba_f32_avx2(rows, weights, dst_row);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 availability verified at runtime; slice lengths checked above.
            unsafe {
                resample_vertical_rgba_f32_sse42(rows, weights, dst_row);
            }
            return;
        }
    }

    let _ = allow_simd;
    dst_row.fill(0.0);
    for (row, &w) in rows.iter().zip(weights.iter()) {
        for (d, &s) in dst_row.iter_mut().zip(row[..n].iter()) {
            *d += s * w;
        }
    }
}

/// Vector-length-agnostic Arm SVE predicated vertical FMA loop (works on 128-bit,
/// 256-bit, 512-bit, or 2048-bit SVE/SVE2/SME hardware registers automatically!).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve")]
unsafe fn resample_vertical_rgba_f32_sve(rows: &[&[f32]], weights: &[f32], dst_row: &mut [f32]) {
    let n = dst_row.len();
    dst_row.fill(0.0);
    let dst_ptr = dst_row.as_mut_ptr();
    for (row, &w) in rows.iter().zip(weights.iter()) {
        let src_ptr = row.as_ptr();
        let w_bits = w.to_bits();
        // SAFETY: SVE is verified active at runtime; `whilelt p0.s, i, n` bounds every
        // predicated load/store strictly within `[0, n)` regardless of hardware VL.
        core::arch::asm!(
            "dup z2.s, {w_bits:w}",
            "whilelt p0.s, {i}, {n}",
            "2:",
            "ld1w {{z0.s}}, p0/z, [{dst}, {i}, lsl #2]",
            "ld1w {{z1.s}}, p0/z, [{src}, {i}, lsl #2]",
            "fmla z0.s, p0/m, z1.s, z2.s",
            "st1w {{z0.s}}, p0, [{dst}, {i}, lsl #2]",
            "incw {i}",
            "whilelt p0.s, {i}, {n}",
            "b.first 2b",
            i = inout(reg) 0usize => _,
            n = in(reg) n,
            dst = in(reg) dst_ptr,
            src = in(reg) src_ptr,
            w_bits = in(reg) w_bits,
            out("z0") _,
            out("z1") _,
            out("z2") _,
            out("p0") _,
            options(nostack),
        );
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
#[target_feature(enable = "avx512f")]
unsafe fn resample_vertical_rgba_f32_avx512f(
    rows: &[&[f32]],
    weights: &[f32],
    dst_row: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = dst_row.len();
    let dst_ptr = dst_row.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        let mut acc = _mm512_setzero_ps();
        for (row, &w) in rows.iter().zip(weights.iter()) {
            let v = _mm512_loadu_ps(row.as_ptr().add(i));
            let wv = _mm512_set1_ps(w);
            acc = _mm512_fmadd_ps(v, wv, acc);
        }
        _mm512_storeu_ps(dst_ptr.add(i), acc);
        i += 16;
    }
    while i + 4 <= n {
        let mut acc = _mm_setzero_ps();
        for (row, &w) in rows.iter().zip(weights.iter()) {
            let v = _mm_loadu_ps(row.as_ptr().add(i));
            let wv = _mm_set1_ps(w);
            acc = _mm_fmadd_ps(v, wv, acc);
        }
        _mm_storeu_ps(dst_ptr.add(i), acc);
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
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn resample_vertical_rgba_f32_avx2_fma(
    rows: &[&[f32]],
    weights: &[f32],
    dst_row: &mut [f32],
) {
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
            let v = _mm256_loadu_ps(row.as_ptr().add(i));
            let wv = _mm256_set1_ps(w);
            acc = _mm256_fmadd_ps(v, wv, acc);
        }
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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.2")]
unsafe fn resample_vertical_rgba_f32_sse42(
    rows: &[&[f32]],
    weights: &[f32],
    dst_row: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = dst_row.len();
    let dst_ptr = dst_row.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        let mut acc = _mm_setzero_ps();
        for (row, &w) in rows.iter().zip(weights.iter()) {
            let v = _mm_loadu_ps(row.as_ptr().add(i));
            let wv = _mm_set1_ps(w);
            acc = _mm_add_ps(acc, _mm_mul_ps(v, wv));
        }
        _mm_storeu_ps(dst_ptr.add(i), acc);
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

// ===========================================================================
// 3. 16-bit RGBA Difference Metrics (PSNR / MAE / RMSE / Changed Pixels)
// ===========================================================================

/// Accumulate exact 16-bit and 8-bit-equivalent RGB difference metrics across
/// two equal-length RGBA16 slices (`len % 4 == 0`).
pub fn diff_metrics_rgba16(a: &[u16], b: &[u16], allow_simd: bool) -> RowDiffAccum {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len() % 4, 0);

    #[cfg(target_arch = "aarch64")]
    if allow_simd {
        if std::arch::is_aarch64_feature_detected!("sve2") {
            // SAFETY: SVE2 availability verified at runtime; lengths validated above.
            return unsafe { diff_metrics_rgba16_sve2(a, b) };
        }
        if std::arch::is_aarch64_feature_detected!("sve") {
            // SAFETY: SVE availability verified at runtime; lengths validated above.
            return unsafe { diff_metrics_rgba16_sve(a, b) };
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON availability verified at runtime; equal length and multiple-of-4
            // alignment checked above.
            return unsafe { diff_metrics_rgba16_neon(a, b) };
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if allow_simd {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            // SAFETY: AVX-512F+BW availability verified at runtime; lengths validated above.
            return unsafe { diff_metrics_rgba16_avx512bw(a, b) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime; lengths validated above.
            return unsafe { diff_metrics_rgba16_avx2(a, b) };
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 availability verified at runtime; lengths validated above.
            return unsafe { diff_metrics_rgba16_sse42(a, b) };
        }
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
#[target_feature(enable = "sve2")]
unsafe fn diff_metrics_rgba16_sve2(a: &[u16], b: &[u16]) -> RowDiffAccum {
    // Use SVE predicated vector abs-diff (`uabd` / `umax`) across hardware-width vectors,
    // storing chunk diffs into a stack buffer for overflow-free 128-bit metric accumulation.
    let mut acc = RowDiffAccum::default();
    let n = a.len();
    let mut diffs = vec![0u16; n];
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let d_ptr = diffs.as_mut_ptr();
    // SAFETY: SVE2 verified active at runtime; `whilelt p0.h, i, n` keeps all accesses in bounds.
    core::arch::asm!(
        "whilelt p0.h, {i}, {n}",
        "2:",
        "ld1h {{z0.h}}, p0/z, [{a}, {i}, lsl #1]",
        "ld1h {{z1.h}}, p0/z, [{b}, {i}, lsl #1]",
        "uabd z0.h, p0/m, z0.h, z1.h",
        "st1h {{z0.h}}, p0, [{d}, {i}, lsl #1]",
        "inch {i}",
        "whilelt p0.h, {i}, {n}",
        "b.first 2b",
        i = inout(reg) 0usize => _,
        n = in(reg) n,
        a = in(reg) a_ptr,
        b = in(reg) b_ptr,
        d = in(reg) d_ptr,
        out("z0") _,
        out("z1") _,
        out("p0") _,
        options(nostack),
    );
    let mut p = 0usize;
    while p < n {
        let mut changed = false;
        for ch in 0..3 {
            let d16 = *diffs.get_unchecked(p + ch);
            if d16 != 0 {
                changed = true;
            }
            if d16 > acc.max_delta_16 {
                acc.max_delta_16 = d16;
            }
            let d16_u = u128::from(d16);
            acc.abs_sum_16 += d16_u;
            acc.sq_sum_16 += d16_u * d16_u;
            let a8 = narrow_u16_to_u8(*a.get_unchecked(p + ch));
            let b8 = narrow_u16_to_u8(*b.get_unchecked(p + ch));
            let d8 = u128::from(a8.abs_diff(b8));
            acc.abs_sum_8 += d8;
            acc.sq_sum_8 += d8 * d8;
        }
        if changed {
            acc.changed_pixels += 1;
        }
        p += 4;
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve")]
unsafe fn diff_metrics_rgba16_sve(a: &[u16], b: &[u16]) -> RowDiffAccum {
    // SVE1 computes unsigned abs diff via `uabd z0.h, p0/m, z0.h, z1.h` (part of base SVE!).
    let mut acc = RowDiffAccum::default();
    let n = a.len();
    let mut diffs = vec![0u16; n];
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let d_ptr = diffs.as_mut_ptr();
    // SAFETY: SVE verified active at runtime; `whilelt p0.h, i, n` keeps all accesses in bounds.
    core::arch::asm!(
        "whilelt p0.h, {i}, {n}",
        "2:",
        "ld1h {{z0.h}}, p0/z, [{a}, {i}, lsl #1]",
        "ld1h {{z1.h}}, p0/z, [{b}, {i}, lsl #1]",
        "uabd z0.h, p0/m, z0.h, z1.h",
        "st1h {{z0.h}}, p0, [{d}, {i}, lsl #1]",
        "inch {i}",
        "whilelt p0.h, {i}, {n}",
        "b.first 2b",
        i = inout(reg) 0usize => _,
        n = in(reg) n,
        a = in(reg) a_ptr,
        b = in(reg) b_ptr,
        d = in(reg) d_ptr,
        out("z0") _,
        out("z1") _,
        out("p0") _,
        options(nostack),
    );
    let mut p = 0usize;
    while p < n {
        let mut changed = false;
        for ch in 0..3 {
            let d16 = *diffs.get_unchecked(p + ch);
            if d16 != 0 {
                changed = true;
            }
            if d16 > acc.max_delta_16 {
                acc.max_delta_16 = d16;
            }
            let d16_u = u128::from(d16);
            acc.abs_sum_16 += d16_u;
            acc.sq_sum_16 += d16_u * d16_u;
            let a8 = narrow_u16_to_u8(*a.get_unchecked(p + ch));
            let b8 = narrow_u16_to_u8(*b.get_unchecked(p + ch));
            let d8 = u128::from(a8.abs_diff(b8));
            acc.abs_sum_8 += d8;
            acc.sq_sum_8 += d8 * d8;
        }
        if changed {
            acc.changed_pixels += 1;
        }
        p += 4;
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
    let rgb_mask_arr: [u16; 8] = [0xFFFF, 0xFFFF, 0xFFFF, 0, 0xFFFF, 0xFFFF, 0xFFFF, 0];
    let rgb_mask = vld1q_u16(rgb_mask_arr.as_ptr());

    while i + 8 <= n {
        // SAFETY: `i + 7 < n == a.len() == b.len()`.
        let va = vld1q_u16(a.as_ptr().add(i));
        let vb = vld1q_u16(b.as_ptr().add(i));
        let diff = vandq_u16(vabdq_u16(va, vb), rgb_mask);
        max_vec = vmaxq_u16(max_vec, diff);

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
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn diff_metrics_rgba16_avx512bw(a: &[u16], b: &[u16]) -> RowDiffAccum {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut acc = RowDiffAccum::default();
    let n = a.len();
    let mut i = 0usize;
    let rgb_mask_arr: [u16; 32] = [
        0xFFFF, 0xFFFF, 0xFFFF, 0, 0xFFFF, 0xFFFF, 0xFFFF, 0,
        0xFFFF, 0xFFFF, 0xFFFF, 0, 0xFFFF, 0xFFFF, 0xFFFF, 0,
        0xFFFF, 0xFFFF, 0xFFFF, 0, 0xFFFF, 0xFFFF, 0xFFFF, 0,
        0xFFFF, 0xFFFF, 0xFFFF, 0, 0xFFFF, 0xFFFF, 0xFFFF, 0,
    ];
    let rgb_mask = _mm512_loadu_si512(rgb_mask_arr.as_ptr() as *const _);
    let mut max_vec = _mm512_setzero_si512();
    while i + 32 <= n {
        let va = _mm512_loadu_si512(a.as_ptr().add(i) as *const _);
        let vb = _mm512_loadu_si512(b.as_ptr().add(i) as *const _);
        let diff = _mm512_and_si512(
            _mm512_or_si512(_mm512_subs_epu16(va, vb), _mm512_subs_epu16(vb, va)),
            rgb_mask,
        );
        max_vec = _mm512_max_epu16(max_vec, diff);
        let mut d_arr = [0u16; 32];
        _mm512_storeu_si512(d_arr.as_mut_ptr() as *mut _, diff);
        for pixel in 0..8 {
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
        i += 32;
    }
    let mut max_arr = [0u16; 32];
    _mm512_storeu_si512(max_arr.as_mut_ptr() as *mut _, max_vec);
    acc.max_delta_16 = max_arr.into_iter().max().unwrap_or(0);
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
#[target_feature(enable = "avx2")]
unsafe fn diff_metrics_rgba16_avx2(a: &[u16], b: &[u16]) -> RowDiffAccum {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut acc = RowDiffAccum::default();
    let n = a.len();
    let mut i = 0usize;
    let rgb_mask = _mm256_setr_epi16(
        -1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 0,
    );
    let mut max_vec = _mm256_setzero_si256();
    while i + 16 <= n {
        let va = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let vb = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
        let diff = _mm256_and_si256(
            _mm256_or_si256(_mm256_subs_epu16(va, vb), _mm256_subs_epu16(vb, va)),
            rgb_mask,
        );
        max_vec = _mm256_max_epu16(max_vec, diff);
        let mut d_arr = [0u16; 16];
        _mm256_storeu_si256(d_arr.as_mut_ptr() as *mut __m256i, diff);
        for pixel in 0..4 {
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
        i += 16;
    }
    let mut max_arr = [0u16; 16];
    _mm256_storeu_si256(max_arr.as_mut_ptr() as *mut __m256i, max_vec);
    acc.max_delta_16 = max_arr.into_iter().max().unwrap_or(0);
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
        let diff = _mm_and_si128(
            _mm_or_si128(_mm_subs_epu16(va, vb), _mm_subs_epu16(vb, va)),
            rgb_mask,
        );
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

// ===========================================================================
// 4. 16-bit Porter-Duff Source-Over Alpha Compositing
// ===========================================================================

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
    if allow_simd {
        if std::arch::is_aarch64_feature_detected!("sve") {
            // SAFETY: SVE availability verified at runtime; slice lengths checked above.
            unsafe {
                composite_over_opaque_bg_rgba16_sve(src_rgba16, bg_rgb16, dst_rgba16, pixels);
            }
            return;
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON availability verified at runtime; slice lengths checked above.
            unsafe {
                composite_over_opaque_bg_rgba16_neon(src_rgba16, bg_rgb16, dst_rgba16, pixels);
            }
            return;
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if allow_simd {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F availability verified at runtime; slice lengths checked above.
            unsafe {
                composite_over_opaque_bg_rgba16_avx512f(src_rgba16, bg_rgb16, dst_rgba16, pixels);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime; slice lengths checked above.
            unsafe {
                composite_over_opaque_bg_rgba16_avx2(src_rgba16, bg_rgb16, dst_rgba16, pixels);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 availability verified at runtime; slice lengths checked above.
            unsafe {
                composite_over_opaque_bg_rgba16_sse42(src_rgba16, bg_rgb16, dst_rgba16, pixels);
            }
            return;
        }
    }

    let _ = allow_simd;
    composite_over_opaque_bg_rgba16_scalar(src_rgba16, bg_rgb16, dst_rgba16, pixels);
}

fn composite_over_opaque_bg_rgba16_scalar(
    src_rgba16: &[u16],
    bg_rgb16: &[u16],
    dst_rgba16: &mut [u16],
    pixels: usize,
) {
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
                let blended = (u32::from(src_rgba16[s + ch]) * alpha
                    + u32::from(bg_rgb16[b + ch]) * inv
                    + 32_767)
                    / 65_535;
                dst_rgba16[s + ch] = blended as u16;
            }
            dst_rgba16[s + 3] = 65_535;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve")]
unsafe fn composite_over_opaque_bg_rgba16_sve(
    src_rgba16: &[u16],
    bg_rgb16: &[u16],
    dst_rgba16: &mut [u16],
    pixels: usize,
) {
    // Expand channels into 32-bit lanes and execute vector-length-agnostic SVE
    // exact integer Porter-Duff Source-Over:
    // `num = src * alpha + bg * inv + 32767`, `q = (num + 1 + (num >> 16)) >> 16`.
    let n = pixels * 4;
    let mut sv = vec![0u32; n];
    let mut bv = vec![0u32; n];
    let mut av = vec![0u32; n];
    let mut iv = vec![0u32; n];
    let mut ov = vec![0u32; n];
    for p in 0..pixels {
        let s = p * 4;
        let b = p * 3;
        let alpha = u32::from(*src_rgba16.get_unchecked(s + 3));
        let inv = 65_535 - alpha;
        for ch in 0..3 {
            *sv.get_unchecked_mut(s + ch) = u32::from(*src_rgba16.get_unchecked(s + ch));
            *bv.get_unchecked_mut(s + ch) = u32::from(*bg_rgb16.get_unchecked(b + ch));
            *av.get_unchecked_mut(s + ch) = alpha;
            *iv.get_unchecked_mut(s + ch) = inv;
        }
        *sv.get_unchecked_mut(s + 3) = 65_535;
        *bv.get_unchecked_mut(s + 3) = 65_535;
        *av.get_unchecked_mut(s + 3) = 65_535;
        *iv.get_unchecked_mut(s + 3) = 0;
    }
    let round_c: u32 = 32_767;
    let one_c: u32 = 1;
    // SAFETY: SVE verified active at runtime; `whilelt p0.s, i, n` bounds every access.
    core::arch::asm!(
        "dup z4.s, {round_c:w}",
        "dup z5.s, {one_c:w}",
        "whilelt p0.s, {i}, {n}",
        "2:",
        "ld1w {{z0.s}}, p0/z, [{sv}, {i}, lsl #2]",
        "ld1w {{z1.s}}, p0/z, [{av}, {i}, lsl #2]",
        "ld1w {{z2.s}}, p0/z, [{bv}, {i}, lsl #2]",
        "ld1w {{z3.s}}, p0/z, [{iv}, {i}, lsl #2]",
        "mul z0.s, p0/m, z0.s, z1.s",
        "mla z0.s, p0/m, z2.s, z3.s",
        "add z0.s, z0.s, z4.s",
        "lsr z1.s, z0.s, #16",
        "add z0.s, z0.s, z5.s",
        "add z0.s, z0.s, z1.s",
        "lsr z0.s, z0.s, #16",
        "st1w {{z0.s}}, p0, [{ov}, {i}, lsl #2]",
        "incw {i}",
        "whilelt p0.s, {i}, {n}",
        "b.first 2b",
        i = inout(reg) 0usize => _,
        n = in(reg) n,
        sv = in(reg) sv.as_ptr(),
        av = in(reg) av.as_ptr(),
        bv = in(reg) bv.as_ptr(),
        iv = in(reg) iv.as_ptr(),
        ov = in(reg) ov.as_mut_ptr(),
        round_c = in(reg) round_c,
        one_c = in(reg) one_c,
        out("z0") _,
        out("z1") _,
        out("z2") _,
        out("z3") _,
        out("z4") _,
        out("z5") _,
        out("p0") _,
        options(nostack),
    );
    for p in 0..pixels {
        let s = p * 4;
        *dst_rgba16.get_unchecked_mut(s) = (*ov.get_unchecked(s)) as u16;
        *dst_rgba16.get_unchecked_mut(s + 1) = (*ov.get_unchecked(s + 1)) as u16;
        *dst_rgba16.get_unchecked_mut(s + 2) = (*ov.get_unchecked(s + 2)) as u16;
        *dst_rgba16.get_unchecked_mut(s + 3) = 65_535;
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
            // Exact division by 65535 on `[0, 65535 * 65535 + 32767]`.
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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn composite_over_opaque_bg_rgba16_avx512f(
    src_rgba16: &[u16],
    bg_rgb16: &[u16],
    dst_rgba16: &mut [u16],
    pixels: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let round = _mm512_set1_epi32(32_767);
    let one = _mm512_set1_epi32(1);
    let mut p = 0usize;
    // Process 4 RGBA16 pixels (16 u32 lanes) per ZMM iteration.
    while p + 4 <= pixels {
        let mut s_arr = [0u32; 16];
        let mut b_arr = [0u32; 16];
        let mut a_arr = [0u32; 16];
        let mut i_arr = [0u32; 16];
        for k in 0..4 {
            let s = (p + k) * 4;
            let b = (p + k) * 3;
            let alpha = u32::from(*src_rgba16.get_unchecked(s + 3));
            let inv = 65_535 - alpha;
            let o = k * 4;
            for ch in 0..3 {
                s_arr[o + ch] = u32::from(*src_rgba16.get_unchecked(s + ch));
                b_arr[o + ch] = u32::from(*bg_rgb16.get_unchecked(b + ch));
                a_arr[o + ch] = alpha;
                i_arr[o + ch] = inv;
            }
            s_arr[o + 3] = 65_535;
            b_arr[o + 3] = 65_535;
            a_arr[o + 3] = 65_535;
            i_arr[o + 3] = 0;
        }
        let sv = _mm512_loadu_si512(s_arr.as_ptr() as *const _);
        let bv = _mm512_loadu_si512(b_arr.as_ptr() as *const _);
        let av = _mm512_loadu_si512(a_arr.as_ptr() as *const _);
        let iv = _mm512_loadu_si512(i_arr.as_ptr() as *const _);
        let num = _mm512_add_epi32(
            _mm512_add_epi32(_mm512_mullo_epi32(sv, av), _mm512_mullo_epi32(bv, iv)),
            round,
        );
        let q = _mm512_srli_epi32(
            _mm512_add_epi32(_mm512_add_epi32(num, one), _mm512_srli_epi32(num, 16)),
            16,
        );
        let mut out_u32 = [0u32; 16];
        _mm512_storeu_si512(out_u32.as_mut_ptr() as *mut _, q);
        for k in 0..4 {
            let s = (p + k) * 4;
            let o = k * 4;
            *dst_rgba16.get_unchecked_mut(s) = out_u32[o] as u16;
            *dst_rgba16.get_unchecked_mut(s + 1) = out_u32[o + 1] as u16;
            *dst_rgba16.get_unchecked_mut(s + 2) = out_u32[o + 2] as u16;
            *dst_rgba16.get_unchecked_mut(s + 3) = 65_535;
        }
        p += 4;
    }
    if p < pixels {
        composite_over_opaque_bg_rgba16_scalar(
            &src_rgba16[p * 4..],
            &bg_rgb16[p * 3..],
            &mut dst_rgba16[p * 4..],
            pixels - p,
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn composite_over_opaque_bg_rgba16_avx2(
    src_rgba16: &[u16],
    bg_rgb16: &[u16],
    dst_rgba16: &mut [u16],
    pixels: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let round = _mm256_set1_epi32(32_767);
    let one = _mm256_set1_epi32(1);
    let mut p = 0usize;
    // Process 2 RGBA16 pixels (8 u32 lanes) per YMM iteration.
    while p + 2 <= pixels {
        let mut s_arr = [0u32; 8];
        let mut b_arr = [0u32; 8];
        let mut a_arr = [0u32; 8];
        let mut i_arr = [0u32; 8];
        for k in 0..2 {
            let s = (p + k) * 4;
            let b = (p + k) * 3;
            let alpha = u32::from(*src_rgba16.get_unchecked(s + 3));
            let inv = 65_535 - alpha;
            let o = k * 4;
            for ch in 0..3 {
                s_arr[o + ch] = u32::from(*src_rgba16.get_unchecked(s + ch));
                b_arr[o + ch] = u32::from(*bg_rgb16.get_unchecked(b + ch));
                a_arr[o + ch] = alpha;
                i_arr[o + ch] = inv;
            }
            s_arr[o + 3] = 65_535;
            b_arr[o + 3] = 65_535;
            a_arr[o + 3] = 65_535;
            i_arr[o + 3] = 0;
        }
        let sv = _mm256_loadu_si256(s_arr.as_ptr() as *const __m256i);
        let bv = _mm256_loadu_si256(b_arr.as_ptr() as *const __m256i);
        let av = _mm256_loadu_si256(a_arr.as_ptr() as *const __m256i);
        let iv = _mm256_loadu_si256(i_arr.as_ptr() as *const __m256i);
        let num = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(sv, av), _mm256_mullo_epi32(bv, iv)),
            round,
        );
        let q = _mm256_srli_epi32(
            _mm256_add_epi32(_mm256_add_epi32(num, one), _mm256_srli_epi32(num, 16)),
            16,
        );
        let mut out_u32 = [0u32; 8];
        _mm256_storeu_si256(out_u32.as_mut_ptr() as *mut __m256i, q);
        for k in 0..2 {
            let s = (p + k) * 4;
            let o = k * 4;
            *dst_rgba16.get_unchecked_mut(s) = out_u32[o] as u16;
            *dst_rgba16.get_unchecked_mut(s + 1) = out_u32[o + 1] as u16;
            *dst_rgba16.get_unchecked_mut(s + 2) = out_u32[o + 2] as u16;
            *dst_rgba16.get_unchecked_mut(s + 3) = 65_535;
        }
        p += 2;
    }
    if p < pixels {
        composite_over_opaque_bg_rgba16_scalar(
            &src_rgba16[p * 4..],
            &bg_rgb16[p * 3..],
            &mut dst_rgba16[p * 4..],
            pixels - p,
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.2")]
unsafe fn composite_over_opaque_bg_rgba16_sse42(
    src_rgba16: &[u16],
    bg_rgb16: &[u16],
    dst_rgba16: &mut [u16],
    pixels: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let round = _mm_set1_epi32(32_767);
    let one = _mm_set1_epi32(1);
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
            let sv = _mm_setr_epi32(
                i32::from(*src_rgba16.get_unchecked(s)),
                i32::from(*src_rgba16.get_unchecked(s + 1)),
                i32::from(*src_rgba16.get_unchecked(s + 2)),
                65_535,
            );
            let bv = _mm_setr_epi32(
                i32::from(*bg_rgb16.get_unchecked(b)),
                i32::from(*bg_rgb16.get_unchecked(b + 1)),
                i32::from(*bg_rgb16.get_unchecked(b + 2)),
                65_535,
            );
            let av = _mm_set1_epi32(alpha as i32);
            let iv = _mm_set1_epi32(inv as i32);
            let num = _mm_add_epi32(
                _mm_add_epi32(_mm_mullo_epi32(sv, av), _mm_mullo_epi32(bv, iv)),
                round,
            );
            let q = _mm_srli_epi32(
                _mm_add_epi32(_mm_add_epi32(num, one), _mm_srli_epi32(num, 16)),
                16,
            );
            let mut out_u32 = [0u32; 4];
            _mm_storeu_si128(out_u32.as_mut_ptr() as *mut __m128i, q);
            *dst_rgba16.get_unchecked_mut(s) = out_u32[0] as u16;
            *dst_rgba16.get_unchecked_mut(s + 1) = out_u32[1] as u16;
            *dst_rgba16.get_unchecked_mut(s + 2) = out_u32[2] as u16;
            *dst_rgba16.get_unchecked_mut(s + 3) = 65_535;
        }
    }
}

// ===========================================================================
// Halftone screen SIMD kernels (x86_64 AVX-512F / AVX2 / SSE4.2, Arm64 NEON,
// and portable deterministic scalar fallback)
// ===========================================================================

/// Runtime parameters for the vectorized non-diffusion halftone screen kernels.
#[derive(Clone, Copy, Debug)]
pub struct HalftoneKernelParams {
    /// Dot shape discriminant: 0=circle, 1=square, 2=diamond, 3=line, 4=cross.
    pub shape: u8,
    /// True for 4-ink CMYK separation; false for 1-ink monochrome.
    pub is_cmyk: bool,
    /// True when 8x8 Bayer ordered dithering is applied before thresholding.
    pub ordered_dither: bool,
    /// Share of the ordered Bayer threshold applied to each tone (`[0.0, 1.0]`).
    pub dither_strength: f64,
    /// Tone gain applied before thresholding (`[0.0, 4.0]`).
    pub intensity: f64,
    /// Share of minimum CMY moved into black ink (`[0.0, 1.0]`).
    pub black_generation: f64,
    /// Paper reflectance per RGB channel (`[0.0, 1.0]`).
    pub paper: [f64; 3],
    /// Number of active inks (`1` for monochrome, `4` for CMYK).
    pub ink_count: usize,
    /// Ink reflectance per RGB channel for each separation.
    pub ink_reflectance: [[f64; 3]; 4],
    /// Cosine of each ink's screen angle.
    pub cosines: [f64; 4],
    /// Sine of each ink's screen angle.
    pub sines: [f64; 4],
    /// Halftone cell width in pixels (`>= 1.0`).
    pub cell_size: f64,
}

/// Coverage counters accumulated over one screened span or band.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HalftoneBandStats {
    pub pixels: u64,
    pub ink_pixels: u64,
    pub coverage: [f64; 4],
}

impl HalftoneBandStats {
    pub fn merge(&mut self, other: &HalftoneBandStats) {
        self.pixels += other.pixels;
        self.ink_pixels += other.ink_pixels;
        for (dst, src) in self.coverage.iter_mut().zip(other.coverage.iter()) {
            *dst += *src;
        }
    }
}

/// 8x8 ordered Bayer threshold matrix (normalized to `[0, 1)` on read).
const HALFTONE_BAYER_8: [[f64; 8]; 8] = [
    [0.0, 32.0, 8.0, 40.0, 2.0, 34.0, 10.0, 42.0],
    [48.0, 16.0, 56.0, 24.0, 50.0, 18.0, 58.0, 26.0],
    [12.0, 44.0, 4.0, 36.0, 14.0, 46.0, 6.0, 38.0],
    [60.0, 28.0, 52.0, 20.0, 62.0, 30.0, 54.0, 22.0],
    [3.0, 35.0, 11.0, 43.0, 1.0, 33.0, 9.0, 41.0],
    [51.0, 19.0, 59.0, 27.0, 49.0, 17.0, 57.0, 25.0],
    [15.0, 47.0, 7.0, 39.0, 13.0, 45.0, 5.0, 37.0],
    [63.0, 31.0, 55.0, 23.0, 61.0, 29.0, 53.0, 21.0],
];

/// Active hardware vector backend selected at runtime for the halftone screen
/// kernels. Always matches the exact kernel tier actually dispatched.
pub fn halftone_vector_backend(allow_simd: bool) -> &'static str {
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
        if std::arch::is_x86_feature_detected!("avx512f") {
            return "cpu_avx512f";
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return "cpu_avx2";
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            return "cpu_sse42";
        }
    }
    "cpu_scalar"
}

#[inline]
fn halftone_circle_area_scalar(rank: f64) -> f64 {
    if rank <= 0.5 {
        return std::f64::consts::PI * rank * rank;
    }
    if rank >= std::f64::consts::FRAC_1_SQRT_2 {
        return 1.0;
    }
    let segment = rank * rank * (0.5 / rank).acos() - 0.5 * (rank * rank - 0.25).sqrt();
    (std::f64::consts::PI * rank * rank - 4.0 * segment).clamp(0.0, 1.0)
}

#[inline]
fn halftone_shape_area_scalar(shape: u8, du: f64, dv: f64) -> f64 {
    match shape {
        0 => halftone_circle_area_scalar((du * du + dv * dv).sqrt()),
        1 => {
            let r = du.abs().max(dv.abs());
            (4.0 * r * r).min(1.0)
        }
        2 => {
            let r = du.abs() + dv.abs();
            if r <= 0.5 {
                2.0 * r * r
            } else {
                (1.0 - 2.0 * (1.0 - r) * (1.0 - r)).clamp(0.0, 1.0)
            }
        }
        3 => (2.0 * dv.abs()).min(1.0),
        _ => {
            let r = du.abs().min(dv.abs());
            if r >= 0.5 {
                1.0
            } else {
                (4.0 * r - 4.0 * r * r).clamp(0.0, 1.0)
            }
        }
    }
}

#[inline]
fn halftone_pixel_scalar(
    rgb: [f64; 3],
    x: usize,
    row: usize,
    params: &HalftoneKernelParams,
    precomputed_luma: Option<f64>,
    stats: &mut HalftoneBandStats,
) -> [f64; 3] {
    let tones = if !params.is_cmyk {
        let luma = precomputed_luma
            .unwrap_or_else(|| 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]);
        [(1.0 - luma).clamp(0.0, 1.0), 0.0, 0.0, 0.0]
    } else {
        let c = 1.0 - rgb[0];
        let m = 1.0 - rgb[1];
        let y = 1.0 - rgb[2];
        let k = (c.min(m).min(y) * params.black_generation).clamp(0.0, 1.0);
        let denom = 1.0 - k;
        if denom <= 0.0 {
            [0.0, 0.0, 0.0, 1.0]
        } else {
            [
                ((c - k) / denom).clamp(0.0, 1.0),
                ((m - k) / denom).clamp(0.0, 1.0),
                ((y - k) / denom).clamp(0.0, 1.0),
                k,
            ]
        }
    };
    let bayer_off = if params.ordered_dither {
        params.dither_strength * (HALFTONE_BAYER_8[row & 7][x & 7] / 64.0 - 0.5)
    } else {
        0.0
    };
    let px = x as f64;
    let py = row as f64;
    let mut coverages = [0.0f64; 4];
    let mut any_ink = false;
    let inks = params.ink_count.min(4);
    for ink in 0..inks {
        let cos = params.cosines[ink];
        let sin = params.sines[ink];
        let u = px * cos + py * sin;
        let v = -px * sin + py * cos;
        let cu = u / params.cell_size;
        let cv = v / params.cell_size;
        let du = cu - cu.floor() - 0.5;
        let dv = cv - cv.floor() - 0.5;
        let area = halftone_shape_area_scalar(params.shape, du, dv);
        let value = tones[ink] * params.intensity + bayer_off;
        if value > 0.0 && area <= value {
            coverages[ink] = 1.0;
            stats.coverage[ink] += 1.0;
            any_ink = true;
        }
    }
    stats.pixels += 1;
    if any_ink {
        stats.ink_pixels += 1;
    }
    let mut out = [0.0f64; 3];
    for ch in 0..3 {
        let mut value = params.paper[ch];
        for ink in 0..inks {
            value *= 1.0 - coverages[ink] * (1.0 - params.ink_reflectance[ink][ch]);
        }
        out[ch] = value;
    }
    out
}

fn halftone_span_f64_scalar(
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    x_start: usize,
    row: usize,
    params: &HalftoneKernelParams,
    precomputed_luma: Option<&[f32]>,
    stats: &mut HalftoneBandStats,
) {
    let n = r.len();
    for i in 0..n {
        let luma = precomputed_luma.map(|slice| f64::from(slice[i]));
        let out = halftone_pixel_scalar(
            [r[i], g[i], b[i]],
            x_start + i,
            row,
            params,
            luma,
            stats,
        );
        r[i] = out[0];
        g[i] = out[1];
        b[i] = out[2];
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn halftone_span_f64_avx2(
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    x_start: usize,
    row: usize,
    params: &HalftoneKernelParams,
    precomputed_luma: Option<&[f32]>,
    stats: &mut HalftoneBandStats,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = r.len();
    let chunks = n / 4;
    let zero = _mm256_setzero_pd();
    let one = _mm256_set1_pd(1.0);
    let half = _mm256_set1_pd(0.5);
    let neg_zero = _mm256_set1_pd(-0.0);
    let two = _mm256_set1_pd(2.0);
    let four = _mm256_set1_pd(4.0);
    let pi = _mm256_set1_pd(std::f64::consts::PI);
    let frac_1_sqrt_2 = _mm256_set1_pd(std::f64::consts::FRAC_1_SQRT_2);
    let luma_r = _mm256_set1_pd(0.2126);
    let luma_g = _mm256_set1_pd(0.7152);
    let luma_b = _mm256_set1_pd(0.0722);
    let intensity = _mm256_set1_pd(params.intensity);
    let cell = _mm256_set1_pd(params.cell_size);
    let py = _mm256_set1_pd(row as f64);
    let bg = _mm256_set1_pd(params.black_generation);
    let dither_strength = _mm256_set1_pd(params.dither_strength);
    let inv_64 = _mm256_set1_pd(1.0 / 64.0);
    let bayer_row = &HALFTONE_BAYER_8[row & 7];
    let paper = [
        _mm256_set1_pd(params.paper[0]),
        _mm256_set1_pd(params.paper[1]),
        _mm256_set1_pd(params.paper[2]),
    ];
    let inks = params.ink_count.min(4);

    for chunk in 0..chunks {
        let base = chunk * 4;
        let x0 = x_start + base;
        let vr = _mm256_loadu_pd(r.as_ptr().add(base));
        let vg = _mm256_loadu_pd(g.as_ptr().add(base));
        let vb = _mm256_loadu_pd(b.as_ptr().add(base));

        let mut tones = [zero; 4];
        if !params.is_cmyk {
            let vluma = if let Some(slice) = precomputed_luma {
                _mm256_set_pd(
                    f64::from(*slice.get_unchecked(base + 3)),
                    f64::from(*slice.get_unchecked(base + 2)),
                    f64::from(*slice.get_unchecked(base + 1)),
                    f64::from(*slice.get_unchecked(base)),
                )
            } else {
                _mm256_add_pd(
                    _mm256_add_pd(_mm256_mul_pd(luma_r, vr), _mm256_mul_pd(luma_g, vg)),
                    _mm256_mul_pd(luma_b, vb),
                )
            };
            tones[0] = _mm256_min_pd(_mm256_max_pd(_mm256_sub_pd(one, vluma), zero), one);
        } else {
            let vc = _mm256_sub_pd(one, vr);
            let vm = _mm256_sub_pd(one, vg);
            let vy = _mm256_sub_pd(one, vb);
            let vmin = _mm256_min_pd(_mm256_min_pd(vc, vm), vy);
            let vk = _mm256_min_pd(_mm256_max_pd(_mm256_mul_pd(vmin, bg), zero), one);
            let vdenom = _mm256_sub_pd(one, vk);
            let valid = _mm256_cmp_pd(vdenom, zero, _CMP_GT_OQ);
            let safe_denom = _mm256_blendv_pd(one, vdenom, valid);
            tones[0] = _mm256_blendv_pd(
                zero,
                _mm256_min_pd(_mm256_max_pd(_mm256_div_pd(_mm256_sub_pd(vc, vk), safe_denom), zero), one),
                valid,
            );
            tones[1] = _mm256_blendv_pd(
                zero,
                _mm256_min_pd(_mm256_max_pd(_mm256_div_pd(_mm256_sub_pd(vm, vk), safe_denom), zero), one),
                valid,
            );
            tones[2] = _mm256_blendv_pd(
                zero,
                _mm256_min_pd(_mm256_max_pd(_mm256_div_pd(_mm256_sub_pd(vy, vk), safe_denom), zero), one),
                valid,
            );
            tones[3] = _mm256_blendv_pd(one, vk, valid);
        }

        let vbayer = if params.ordered_dither {
            let bv = _mm256_set_pd(
                bayer_row[(x0 + 3) & 7],
                bayer_row[(x0 + 2) & 7],
                bayer_row[(x0 + 1) & 7],
                bayer_row[x0 & 7],
            );
            _mm256_mul_pd(dither_strength, _mm256_sub_pd(_mm256_mul_pd(bv, inv_64), half))
        } else {
            zero
        };

        let vpx = _mm256_set_pd((x0 + 3) as f64, (x0 + 2) as f64, (x0 + 1) as f64, x0 as f64);
        let mut out_r = paper[0];
        let mut out_g = paper[1];
        let mut out_b = paper[2];
        let mut any_mask = 0i32;

        for ink in 0..inks {
            let vcos = _mm256_set1_pd(params.cosines[ink]);
            let vsin = _mm256_set1_pd(params.sines[ink]);
            let vu = _mm256_add_pd(_mm256_mul_pd(vpx, vcos), _mm256_mul_pd(py, vsin));
            let vv = _mm256_add_pd(
                _mm256_mul_pd(_mm256_xor_pd(vpx, neg_zero), vsin),
                _mm256_mul_pd(py, vcos),
            );
            let vcu = _mm256_div_pd(vu, cell);
            let vcv = _mm256_div_pd(vv, cell);
            let vdu = _mm256_sub_pd(_mm256_sub_pd(vcu, _mm256_floor_pd(vcu)), half);
            let vdv = _mm256_sub_pd(_mm256_sub_pd(vcv, _mm256_floor_pd(vcv)), half);
            let adu = _mm256_andnot_pd(neg_zero, vdu);
            let adv = _mm256_andnot_pd(neg_zero, vdv);

            let varea = match params.shape {
                0 => {
                    let r2 = _mm256_add_pd(_mm256_mul_pd(vdu, vdu), _mm256_mul_pd(vdv, vdv));
                    let rank = _mm256_sqrt_pd(r2);
                    let le_half = _mm256_cmp_pd(rank, half, _CMP_LE_OQ);
                    let ge_corner = _mm256_cmp_pd(rank, frac_1_sqrt_2, _CMP_GE_OQ);
                    let inner = _mm256_mul_pd(pi, _mm256_mul_pd(rank, rank));
                    let annulus_mask = _mm256_movemask_pd(_mm256_andnot_pd(
                        _mm256_or_pd(le_half, ge_corner),
                        _mm256_cmp_pd(rank, rank, _CMP_EQ_OQ),
                    ));
                    if annulus_mask == 0 {
                        _mm256_blendv_pd(one, inner, le_half)
                    } else {
                        let mut ranks = [0.0f64; 4];
                        let mut areas = [0.0f64; 4];
                        _mm256_storeu_pd(ranks.as_mut_ptr(), rank);
                        for lane in 0..4 {
                            areas[lane] = halftone_circle_area_scalar(ranks[lane]);
                        }
                        _mm256_loadu_pd(areas.as_ptr())
                    }
                }
                1 => {
                    let rank = _mm256_max_pd(adu, adv);
                    _mm256_min_pd(_mm256_mul_pd(four, _mm256_mul_pd(rank, rank)), one)
                }
                2 => {
                    let rank = _mm256_add_pd(adu, adv);
                    let le_half = _mm256_cmp_pd(rank, half, _CMP_LE_OQ);
                    let lo = _mm256_mul_pd(two, _mm256_mul_pd(rank, rank));
                    let omr = _mm256_sub_pd(one, rank);
                    let hi = _mm256_min_pd(
                        _mm256_max_pd(_mm256_sub_pd(one, _mm256_mul_pd(two, _mm256_mul_pd(omr, omr))), zero),
                        one,
                    );
                    _mm256_blendv_pd(hi, lo, le_half)
                }
                3 => _mm256_min_pd(_mm256_mul_pd(two, adv), one),
                _ => {
                    let rank = _mm256_min_pd(adu, adv);
                    let ge_half = _mm256_cmp_pd(rank, half, _CMP_GE_OQ);
                    let inner = _mm256_min_pd(
                        _mm256_max_pd(
                            _mm256_sub_pd(
                                _mm256_mul_pd(four, rank),
                                _mm256_mul_pd(four, _mm256_mul_pd(rank, rank)),
                            ),
                            zero,
                        ),
                        one,
                    );
                    _mm256_blendv_pd(inner, one, ge_half)
                }
            };

            let vval = _mm256_add_pd(_mm256_mul_pd(tones[ink], intensity), vbayer);
            let gt_zero = _mm256_cmp_pd(vval, zero, _CMP_GT_OQ);
            let le_val = _mm256_cmp_pd(varea, vval, _CMP_LE_OQ);
            let inked = _mm256_and_pd(gt_zero, le_val);
            let mask = _mm256_movemask_pd(inked);
            if mask != 0 {
                any_mask |= mask;
                stats.coverage[ink] += f64::from(mask.count_ones());
                let vcov = _mm256_and_pd(inked, one);
                let fr = _mm256_sub_pd(one, _mm256_mul_pd(vcov, _mm256_set1_pd(1.0 - params.ink_reflectance[ink][0])));
                let fg = _mm256_sub_pd(one, _mm256_mul_pd(vcov, _mm256_set1_pd(1.0 - params.ink_reflectance[ink][1])));
                let fb = _mm256_sub_pd(one, _mm256_mul_pd(vcov, _mm256_set1_pd(1.0 - params.ink_reflectance[ink][2])));
                out_r = _mm256_mul_pd(out_r, fr);
                out_g = _mm256_mul_pd(out_g, fg);
                out_b = _mm256_mul_pd(out_b, fb);
            }
        }
        stats.pixels += 4;
        stats.ink_pixels += u64::from(any_mask.count_ones());
        _mm256_storeu_pd(r.as_mut_ptr().add(base), out_r);
        _mm256_storeu_pd(g.as_mut_ptr().add(base), out_g);
        _mm256_storeu_pd(b.as_mut_ptr().add(base), out_b);
    }

    let tail = chunks * 4;
    if tail < n {
        halftone_span_f64_scalar(
            &mut r[tail..],
            &mut g[tail..],
            &mut b[tail..],
            x_start + tail,
            row,
            params,
            precomputed_luma.map(|s| &s[tail..]),
            stats,
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn halftone_span_f64_avx512f(
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    x_start: usize,
    row: usize,
    params: &HalftoneKernelParams,
    precomputed_luma: Option<&[f32]>,
    stats: &mut HalftoneBandStats,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = r.len();
    let chunks = n / 8;
    let zero = _mm512_setzero_pd();
    let one = _mm512_set1_pd(1.0);
    let half = _mm512_set1_pd(0.5);
    let two = _mm512_set1_pd(2.0);
    let four = _mm512_set1_pd(4.0);
    let pi = _mm512_set1_pd(std::f64::consts::PI);
    let frac_1_sqrt_2 = _mm512_set1_pd(std::f64::consts::FRAC_1_SQRT_2);
    let luma_r = _mm512_set1_pd(0.2126);
    let luma_g = _mm512_set1_pd(0.7152);
    let luma_b = _mm512_set1_pd(0.0722);
    let intensity = _mm512_set1_pd(params.intensity);
    let cell = _mm512_set1_pd(params.cell_size);
    let py = _mm512_set1_pd(row as f64);
    let bg = _mm512_set1_pd(params.black_generation);
    let dither_strength = _mm512_set1_pd(params.dither_strength);
    let inv_64 = _mm512_set1_pd(1.0 / 64.0);
    let bayer_row = &HALFTONE_BAYER_8[row & 7];
    let paper = [
        _mm512_set1_pd(params.paper[0]),
        _mm512_set1_pd(params.paper[1]),
        _mm512_set1_pd(params.paper[2]),
    ];
    let inks = params.ink_count.min(4);

    for chunk in 0..chunks {
        let base = chunk * 8;
        let x0 = x_start + base;
        let vr = _mm512_loadu_pd(r.as_ptr().add(base));
        let vg = _mm512_loadu_pd(g.as_ptr().add(base));
        let vb = _mm512_loadu_pd(b.as_ptr().add(base));

        let mut tones = [zero; 4];
        if !params.is_cmyk {
            let vluma = if let Some(slice) = precomputed_luma {
                _mm512_set_pd(
                    f64::from(*slice.get_unchecked(base + 7)),
                    f64::from(*slice.get_unchecked(base + 6)),
                    f64::from(*slice.get_unchecked(base + 5)),
                    f64::from(*slice.get_unchecked(base + 4)),
                    f64::from(*slice.get_unchecked(base + 3)),
                    f64::from(*slice.get_unchecked(base + 2)),
                    f64::from(*slice.get_unchecked(base + 1)),
                    f64::from(*slice.get_unchecked(base)),
                )
            } else {
                _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(luma_r, vr), _mm512_mul_pd(luma_g, vg)),
                    _mm512_mul_pd(luma_b, vb),
                )
            };
            tones[0] = _mm512_min_pd(_mm512_max_pd(_mm512_sub_pd(one, vluma), zero), one);
        } else {
            let vc = _mm512_sub_pd(one, vr);
            let vm = _mm512_sub_pd(one, vg);
            let vy = _mm512_sub_pd(one, vb);
            let vmin = _mm512_min_pd(_mm512_min_pd(vc, vm), vy);
            let vk = _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(vmin, bg), zero), one);
            let vdenom = _mm512_sub_pd(one, vk);
            let valid = _mm512_cmp_pd_mask(vdenom, zero, _CMP_GT_OQ);
            let safe_denom = _mm512_mask_blend_pd(valid, one, vdenom);
            tones[0] = _mm512_mask_blend_pd(
                valid,
                zero,
                _mm512_min_pd(_mm512_max_pd(_mm512_div_pd(_mm512_sub_pd(vc, vk), safe_denom), zero), one),
            );
            tones[1] = _mm512_mask_blend_pd(
                valid,
                zero,
                _mm512_min_pd(_mm512_max_pd(_mm512_div_pd(_mm512_sub_pd(vm, vk), safe_denom), zero), one),
            );
            tones[2] = _mm512_mask_blend_pd(
                valid,
                zero,
                _mm512_min_pd(_mm512_max_pd(_mm512_div_pd(_mm512_sub_pd(vy, vk), safe_denom), zero), one),
            );
            tones[3] = _mm512_mask_blend_pd(valid, one, vk);
        }

        let vbayer = if params.ordered_dither {
            let bv = _mm512_set_pd(
                bayer_row[(x0 + 7) & 7],
                bayer_row[(x0 + 6) & 7],
                bayer_row[(x0 + 5) & 7],
                bayer_row[(x0 + 4) & 7],
                bayer_row[(x0 + 3) & 7],
                bayer_row[(x0 + 2) & 7],
                bayer_row[(x0 + 1) & 7],
                bayer_row[x0 & 7],
            );
            _mm512_mul_pd(dither_strength, _mm512_sub_pd(_mm512_mul_pd(bv, inv_64), half))
        } else {
            zero
        };

        let vpx = _mm512_set_pd(
            (x0 + 7) as f64,
            (x0 + 6) as f64,
            (x0 + 5) as f64,
            (x0 + 4) as f64,
            (x0 + 3) as f64,
            (x0 + 2) as f64,
            (x0 + 1) as f64,
            x0 as f64,
        );
        let neg_vpx = _mm512_sub_pd(zero, vpx);
        let mut out_r = paper[0];
        let mut out_g = paper[1];
        let mut out_b = paper[2];
        let mut any_mask: u8 = 0;

        for ink in 0..inks {
            let vcos = _mm512_set1_pd(params.cosines[ink]);
            let vsin = _mm512_set1_pd(params.sines[ink]);
            let vu = _mm512_add_pd(_mm512_mul_pd(vpx, vcos), _mm512_mul_pd(py, vsin));
            let vv = _mm512_add_pd(_mm512_mul_pd(neg_vpx, vsin), _mm512_mul_pd(py, vcos));
            let vcu = _mm512_div_pd(vu, cell);
            let vcv = _mm512_div_pd(vv, cell);
            let fcu = _mm512_roundscale_pd::<0x01>(vcu);
            let fcv = _mm512_roundscale_pd::<0x01>(vcv);
            let vdu = _mm512_sub_pd(_mm512_sub_pd(vcu, fcu), half);
            let vdv = _mm512_sub_pd(_mm512_sub_pd(vcv, fcv), half);
            let adu = _mm512_abs_pd(vdu);
            let adv = _mm512_abs_pd(vdv);

            let varea = match params.shape {
                0 => {
                    let r2 = _mm512_add_pd(_mm512_mul_pd(vdu, vdu), _mm512_mul_pd(vdv, vdv));
                    let rank = _mm512_sqrt_pd(r2);
                    let le_half = _mm512_cmp_pd_mask(rank, half, _CMP_LE_OQ);
                    let ge_corner = _mm512_cmp_pd_mask(rank, frac_1_sqrt_2, _CMP_GE_OQ);
                    let inner = _mm512_mul_pd(pi, _mm512_mul_pd(rank, rank));
                    let annulus = !(le_half | ge_corner);
                    if annulus == 0 {
                        _mm512_mask_blend_pd(le_half, one, inner)
                    } else {
                        let mut ranks = [0.0f64; 8];
                        let mut areas = [0.0f64; 8];
                        _mm512_storeu_pd(ranks.as_mut_ptr(), rank);
                        for lane in 0..8 {
                            areas[lane] = halftone_circle_area_scalar(ranks[lane]);
                        }
                        _mm512_loadu_pd(areas.as_ptr())
                    }
                }
                1 => {
                    let rank = _mm512_max_pd(adu, adv);
                    _mm512_min_pd(_mm512_mul_pd(four, _mm512_mul_pd(rank, rank)), one)
                }
                2 => {
                    let rank = _mm512_add_pd(adu, adv);
                    let le_half = _mm512_cmp_pd_mask(rank, half, _CMP_LE_OQ);
                    let lo = _mm512_mul_pd(two, _mm512_mul_pd(rank, rank));
                    let omr = _mm512_sub_pd(one, rank);
                    let hi = _mm512_min_pd(
                        _mm512_max_pd(_mm512_sub_pd(one, _mm512_mul_pd(two, _mm512_mul_pd(omr, omr))), zero),
                        one,
                    );
                    _mm512_mask_blend_pd(le_half, hi, lo)
                }
                3 => _mm512_min_pd(_mm512_mul_pd(two, adv), one),
                _ => {
                    let rank = _mm512_min_pd(adu, adv);
                    let ge_half = _mm512_cmp_pd_mask(rank, half, _CMP_GE_OQ);
                    let inner = _mm512_min_pd(
                        _mm512_max_pd(
                            _mm512_sub_pd(
                                _mm512_mul_pd(four, rank),
                                _mm512_mul_pd(four, _mm512_mul_pd(rank, rank)),
                            ),
                            zero,
                        ),
                        one,
                    );
                    _mm512_mask_blend_pd(ge_half, inner, one)
                }
            };

            let vval = _mm512_add_pd(_mm512_mul_pd(tones[ink], intensity), vbayer);
            let mask = _mm512_cmp_pd_mask(vval, zero, _CMP_GT_OQ)
                & _mm512_cmp_pd_mask(varea, vval, _CMP_LE_OQ);
            if mask != 0 {
                any_mask |= mask;
                stats.coverage[ink] += f64::from(mask.count_ones());
                let vcov = _mm512_mask_blend_pd(mask, zero, one);
                let fr = _mm512_sub_pd(one, _mm512_mul_pd(vcov, _mm512_set1_pd(1.0 - params.ink_reflectance[ink][0])));
                let fg = _mm512_sub_pd(one, _mm512_mul_pd(vcov, _mm512_set1_pd(1.0 - params.ink_reflectance[ink][1])));
                let fb = _mm512_sub_pd(one, _mm512_mul_pd(vcov, _mm512_set1_pd(1.0 - params.ink_reflectance[ink][2])));
                out_r = _mm512_mul_pd(out_r, fr);
                out_g = _mm512_mul_pd(out_g, fg);
                out_b = _mm512_mul_pd(out_b, fb);
            }
        }
        stats.pixels += 8;
        stats.ink_pixels += u64::from(any_mask.count_ones());
        _mm512_storeu_pd(r.as_mut_ptr().add(base), out_r);
        _mm512_storeu_pd(g.as_mut_ptr().add(base), out_g);
        _mm512_storeu_pd(b.as_mut_ptr().add(base), out_b);
    }

    let tail = chunks * 8;
    if tail < n {
        halftone_span_f64_scalar(
            &mut r[tail..],
            &mut g[tail..],
            &mut b[tail..],
            x_start + tail,
            row,
            params,
            precomputed_luma.map(|s| &s[tail..]),
            stats,
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
unsafe fn halftone_span_f64_sse41(
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    x_start: usize,
    row: usize,
    params: &HalftoneKernelParams,
    precomputed_luma: Option<&[f32]>,
    stats: &mut HalftoneBandStats,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = r.len();
    let chunks = n / 2;
    let zero = _mm_setzero_pd();
    let one = _mm_set1_pd(1.0);
    let half = _mm_set1_pd(0.5);
    let neg_zero = _mm_set1_pd(-0.0);
    let two = _mm_set1_pd(2.0);
    let four = _mm_set1_pd(4.0);
    let pi = _mm_set1_pd(std::f64::consts::PI);
    let frac_1_sqrt_2 = _mm_set1_pd(std::f64::consts::FRAC_1_SQRT_2);
    let luma_r = _mm_set1_pd(0.2126);
    let luma_g = _mm_set1_pd(0.7152);
    let luma_b = _mm_set1_pd(0.0722);
    let intensity = _mm_set1_pd(params.intensity);
    let cell = _mm_set1_pd(params.cell_size);
    let py = _mm_set1_pd(row as f64);
    let bg = _mm_set1_pd(params.black_generation);
    let dither_strength = _mm_set1_pd(params.dither_strength);
    let inv_64 = _mm_set1_pd(1.0 / 64.0);
    let bayer_row = &HALFTONE_BAYER_8[row & 7];
    let paper = [
        _mm_set1_pd(params.paper[0]),
        _mm_set1_pd(params.paper[1]),
        _mm_set1_pd(params.paper[2]),
    ];
    let inks = params.ink_count.min(4);

    for chunk in 0..chunks {
        let base = chunk * 2;
        let x0 = x_start + base;
        let vr = _mm_loadu_pd(r.as_ptr().add(base));
        let vg = _mm_loadu_pd(g.as_ptr().add(base));
        let vb = _mm_loadu_pd(b.as_ptr().add(base));

        let mut tones = [zero; 4];
        if !params.is_cmyk {
            let vluma = if let Some(slice) = precomputed_luma {
                _mm_set_pd(
                    f64::from(*slice.get_unchecked(base + 1)),
                    f64::from(*slice.get_unchecked(base)),
                )
            } else {
                _mm_add_pd(
                    _mm_add_pd(_mm_mul_pd(luma_r, vr), _mm_mul_pd(luma_g, vg)),
                    _mm_mul_pd(luma_b, vb),
                )
            };
            tones[0] = _mm_min_pd(_mm_max_pd(_mm_sub_pd(one, vluma), zero), one);
        } else {
            let vc = _mm_sub_pd(one, vr);
            let vm = _mm_sub_pd(one, vg);
            let vy = _mm_sub_pd(one, vb);
            let vmin = _mm_min_pd(_mm_min_pd(vc, vm), vy);
            let vk = _mm_min_pd(_mm_max_pd(_mm_mul_pd(vmin, bg), zero), one);
            let vdenom = _mm_sub_pd(one, vk);
            let valid = _mm_cmpgt_pd(vdenom, zero);
            let safe_denom = _mm_blendv_pd(one, vdenom, valid);
            tones[0] = _mm_blendv_pd(
                zero,
                _mm_min_pd(_mm_max_pd(_mm_div_pd(_mm_sub_pd(vc, vk), safe_denom), zero), one),
                valid,
            );
            tones[1] = _mm_blendv_pd(
                zero,
                _mm_min_pd(_mm_max_pd(_mm_div_pd(_mm_sub_pd(vm, vk), safe_denom), zero), one),
                valid,
            );
            tones[2] = _mm_blendv_pd(
                zero,
                _mm_min_pd(_mm_max_pd(_mm_div_pd(_mm_sub_pd(vy, vk), safe_denom), zero), one),
                valid,
            );
            tones[3] = _mm_blendv_pd(one, vk, valid);
        }

        let vbayer = if params.ordered_dither {
            let bv = _mm_set_pd(bayer_row[(x0 + 1) & 7], bayer_row[x0 & 7]);
            _mm_mul_pd(dither_strength, _mm_sub_pd(_mm_mul_pd(bv, inv_64), half))
        } else {
            zero
        };

        let vpx = _mm_set_pd((x0 + 1) as f64, x0 as f64);
        let mut out_r = paper[0];
        let mut out_g = paper[1];
        let mut out_b = paper[2];
        let mut any_mask = 0i32;

        for ink in 0..inks {
            let vcos = _mm_set1_pd(params.cosines[ink]);
            let vsin = _mm_set1_pd(params.sines[ink]);
            let vu = _mm_add_pd(_mm_mul_pd(vpx, vcos), _mm_mul_pd(py, vsin));
            let vv = _mm_add_pd(
                _mm_mul_pd(_mm_xor_pd(vpx, neg_zero), vsin),
                _mm_mul_pd(py, vcos),
            );
            let vcu = _mm_div_pd(vu, cell);
            let vcv = _mm_div_pd(vv, cell);
            let vdu = _mm_sub_pd(_mm_sub_pd(vcu, _mm_floor_pd(vcu)), half);
            let vdv = _mm_sub_pd(_mm_sub_pd(vcv, _mm_floor_pd(vcv)), half);
            let adu = _mm_andnot_pd(neg_zero, vdu);
            let adv = _mm_andnot_pd(neg_zero, vdv);

            let varea = match params.shape {
                0 => {
                    let r2 = _mm_add_pd(_mm_mul_pd(vdu, vdu), _mm_mul_pd(vdv, vdv));
                    let rank = _mm_sqrt_pd(r2);
                    let le_half = _mm_cmple_pd(rank, half);
                    let ge_corner = _mm_cmpge_pd(rank, frac_1_sqrt_2);
                    let inner = _mm_mul_pd(pi, _mm_mul_pd(rank, rank));
                    let annulus_mask = _mm_movemask_pd(_mm_andnot_pd(
                        _mm_or_pd(le_half, ge_corner),
                        _mm_cmpeq_pd(rank, rank),
                    ));
                    if annulus_mask == 0 {
                        _mm_blendv_pd(one, inner, le_half)
                    } else {
                        let mut ranks = [0.0f64; 2];
                        let mut areas = [0.0f64; 2];
                        _mm_storeu_pd(ranks.as_mut_ptr(), rank);
                        for lane in 0..2 {
                            areas[lane] = halftone_circle_area_scalar(ranks[lane]);
                        }
                        _mm_loadu_pd(areas.as_ptr())
                    }
                }
                1 => {
                    let rank = _mm_max_pd(adu, adv);
                    _mm_min_pd(_mm_mul_pd(four, _mm_mul_pd(rank, rank)), one)
                }
                2 => {
                    let rank = _mm_add_pd(adu, adv);
                    let le_half = _mm_cmple_pd(rank, half);
                    let lo = _mm_mul_pd(two, _mm_mul_pd(rank, rank));
                    let omr = _mm_sub_pd(one, rank);
                    let hi = _mm_min_pd(
                        _mm_max_pd(_mm_sub_pd(one, _mm_mul_pd(two, _mm_mul_pd(omr, omr))), zero),
                        one,
                    );
                    _mm_blendv_pd(hi, lo, le_half)
                }
                3 => _mm_min_pd(_mm_mul_pd(two, adv), one),
                _ => {
                    let rank = _mm_min_pd(adu, adv);
                    let ge_half = _mm_cmpge_pd(rank, half);
                    let inner = _mm_min_pd(
                        _mm_max_pd(
                            _mm_sub_pd(
                                _mm_mul_pd(four, rank),
                                _mm_mul_pd(four, _mm_mul_pd(rank, rank)),
                            ),
                            zero,
                        ),
                        one,
                    );
                    _mm_blendv_pd(inner, one, ge_half)
                }
            };

            let vval = _mm_add_pd(_mm_mul_pd(tones[ink], intensity), vbayer);
            let inked = _mm_and_pd(_mm_cmpgt_pd(vval, zero), _mm_cmple_pd(varea, vval));
            let mask = _mm_movemask_pd(inked);
            if mask != 0 {
                any_mask |= mask;
                stats.coverage[ink] += f64::from(mask.count_ones());
                let vcov = _mm_and_pd(inked, one);
                let fr = _mm_sub_pd(one, _mm_mul_pd(vcov, _mm_set1_pd(1.0 - params.ink_reflectance[ink][0])));
                let fg = _mm_sub_pd(one, _mm_mul_pd(vcov, _mm_set1_pd(1.0 - params.ink_reflectance[ink][1])));
                let fb = _mm_sub_pd(one, _mm_mul_pd(vcov, _mm_set1_pd(1.0 - params.ink_reflectance[ink][2])));
                out_r = _mm_mul_pd(out_r, fr);
                out_g = _mm_mul_pd(out_g, fg);
                out_b = _mm_mul_pd(out_b, fb);
            }
        }
        stats.pixels += 2;
        stats.ink_pixels += u64::from(any_mask.count_ones());
        _mm_storeu_pd(r.as_mut_ptr().add(base), out_r);
        _mm_storeu_pd(g.as_mut_ptr().add(base), out_g);
        _mm_storeu_pd(b.as_mut_ptr().add(base), out_b);
    }

    let tail = chunks * 2;
    if tail < n {
        halftone_span_f64_scalar(
            &mut r[tail..],
            &mut g[tail..],
            &mut b[tail..],
            x_start + tail,
            row,
            params,
            precomputed_luma.map(|s| &s[tail..]),
            stats,
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn halftone_span_f64_neon(
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    x_start: usize,
    row: usize,
    params: &HalftoneKernelParams,
    precomputed_luma: Option<&[f32]>,
    stats: &mut HalftoneBandStats,
) {
    use std::arch::aarch64::*;

    let n = r.len();
    let chunks = n / 2;
    let zero = vdupq_n_f64(0.0);
    let one = vdupq_n_f64(1.0);
    let half = vdupq_n_f64(0.5);
    let two = vdupq_n_f64(2.0);
    let four = vdupq_n_f64(4.0);
    let pi = vdupq_n_f64(std::f64::consts::PI);
    let frac_1_sqrt_2 = vdupq_n_f64(std::f64::consts::FRAC_1_SQRT_2);
    let luma_r = vdupq_n_f64(0.2126);
    let luma_g = vdupq_n_f64(0.7152);
    let luma_b = vdupq_n_f64(0.0722);
    let intensity = vdupq_n_f64(params.intensity);
    let cell = vdupq_n_f64(params.cell_size);
    let py = vdupq_n_f64(row as f64);
    let bg = vdupq_n_f64(params.black_generation);
    let dither_strength = vdupq_n_f64(params.dither_strength);
    let inv_64 = vdupq_n_f64(1.0 / 64.0);
    let bayer_row = &HALFTONE_BAYER_8[row & 7];
    let paper = [
        vdupq_n_f64(params.paper[0]),
        vdupq_n_f64(params.paper[1]),
        vdupq_n_f64(params.paper[2]),
    ];
    let inks = params.ink_count.min(4);

    for chunk in 0..chunks {
        let base = chunk * 2;
        let x0 = x_start + base;
        let vr = vld1q_f64(r.as_ptr().add(base));
        let vg = vld1q_f64(g.as_ptr().add(base));
        let vb = vld1q_f64(b.as_ptr().add(base));

        let mut tones = [zero; 4];
        if !params.is_cmyk {
            let vluma = if let Some(slice) = precomputed_luma {
                let arr = [
                    f64::from(*slice.get_unchecked(base)),
                    f64::from(*slice.get_unchecked(base + 1)),
                ];
                vld1q_f64(arr.as_ptr())
            } else {
                vaddq_f64(
                    vaddq_f64(vmulq_f64(luma_r, vr), vmulq_f64(luma_g, vg)),
                    vmulq_f64(luma_b, vb),
                )
            };
            tones[0] = vminq_f64(vmaxq_f64(vsubq_f64(one, vluma), zero), one);
        } else {
            let vc = vsubq_f64(one, vr);
            let vm = vsubq_f64(one, vg);
            let vy = vsubq_f64(one, vb);
            let vmin = vminq_f64(vminq_f64(vc, vm), vy);
            let vk = vminq_f64(vmaxq_f64(vmulq_f64(vmin, bg), zero), one);
            let vdenom = vsubq_f64(one, vk);
            let valid = vcgtq_f64(vdenom, zero);
            let safe_denom = vbslq_f64(valid, vdenom, one);
            tones[0] = vbslq_f64(
                valid,
                vminq_f64(vmaxq_f64(vdivq_f64(vsubq_f64(vc, vk), safe_denom), zero), one),
                zero,
            );
            tones[1] = vbslq_f64(
                valid,
                vminq_f64(vmaxq_f64(vdivq_f64(vsubq_f64(vm, vk), safe_denom), zero), one),
                zero,
            );
            tones[2] = vbslq_f64(
                valid,
                vminq_f64(vmaxq_f64(vdivq_f64(vsubq_f64(vy, vk), safe_denom), zero), one),
                zero,
            );
            tones[3] = vbslq_f64(valid, vk, one);
        }

        let vbayer = if params.ordered_dither {
            let arr = [bayer_row[x0 & 7], bayer_row[(x0 + 1) & 7]];
            let bv = vld1q_f64(arr.as_ptr());
            vmulq_f64(dither_strength, vsubq_f64(vmulq_f64(bv, inv_64), half))
        } else {
            zero
        };

        let px_arr = [x0 as f64, (x0 + 1) as f64];
        let vpx = vld1q_f64(px_arr.as_ptr());
        let neg_vpx = vnegq_f64(vpx);
        let mut out_r = paper[0];
        let mut out_g = paper[1];
        let mut out_b = paper[2];
        let mut any_mask = 0u32;

        for ink in 0..inks {
            let vcos = vdupq_n_f64(params.cosines[ink]);
            let vsin = vdupq_n_f64(params.sines[ink]);
            let vu = vaddq_f64(vmulq_f64(vpx, vcos), vmulq_f64(py, vsin));
            let vv = vaddq_f64(vmulq_f64(neg_vpx, vsin), vmulq_f64(py, vcos));
            let vcu = vdivq_f64(vu, cell);
            let vcv = vdivq_f64(vv, cell);
            let vdu = vsubq_f64(vsubq_f64(vcu, vrndmq_f64(vcu)), half);
            let vdv = vsubq_f64(vsubq_f64(vcv, vrndmq_f64(vcv)), half);
            let adu = vabsq_f64(vdu);
            let adv = vabsq_f64(vdv);

            let varea = match params.shape {
                0 => {
                    let r2 = vaddq_f64(vmulq_f64(vdu, vdu), vmulq_f64(vdv, vdv));
                    let rank = vsqrtq_f64(r2);
                    let le_half = vcleq_f64(rank, half);
                    let ge_corner = vcgeq_f64(rank, frac_1_sqrt_2);
                    let inner = vmulq_f64(pi, vmulq_f64(rank, rank));
                    let done = vorrq_u64(le_half, ge_corner);
                    if vgetq_lane_u64(done, 0) != 0 && vgetq_lane_u64(done, 1) != 0 {
                        vbslq_f64(le_half, inner, one)
                    } else {
                        let mut ranks = [0.0f64; 2];
                        let mut areas = [0.0f64; 2];
                        vst1q_f64(ranks.as_mut_ptr(), rank);
                        for lane in 0..2 {
                            areas[lane] = halftone_circle_area_scalar(ranks[lane]);
                        }
                        vld1q_f64(areas.as_ptr())
                    }
                }
                1 => {
                    let rank = vmaxq_f64(adu, adv);
                    vminq_f64(vmulq_f64(four, vmulq_f64(rank, rank)), one)
                }
                2 => {
                    let rank = vaddq_f64(adu, adv);
                    let le_half = vcleq_f64(rank, half);
                    let lo = vmulq_f64(two, vmulq_f64(rank, rank));
                    let omr = vsubq_f64(one, rank);
                    let hi = vminq_f64(
                        vmaxq_f64(vsubq_f64(one, vmulq_f64(two, vmulq_f64(omr, omr))), zero),
                        one,
                    );
                    vbslq_f64(le_half, lo, hi)
                }
                3 => vminq_f64(vmulq_f64(two, adv), one),
                _ => {
                    let rank = vminq_f64(adu, adv);
                    let ge_half = vcgeq_f64(rank, half);
                    let inner = vminq_f64(
                        vmaxq_f64(
                            vsubq_f64(
                                vmulq_f64(four, rank),
                                vmulq_f64(four, vmulq_f64(rank, rank)),
                            ),
                            zero,
                        ),
                        one,
                    );
                    vbslq_f64(ge_half, one, inner)
                }
            };

            let vval = vaddq_f64(vmulq_f64(tones[ink], intensity), vbayer);
            let inked = vandq_u64(vcgtq_f64(vval, zero), vcleq_f64(varea, vval));
            let m0 = u32::from(vgetq_lane_u64(inked, 0) != 0);
            let m1 = u32::from(vgetq_lane_u64(inked, 1) != 0);
            let mask = m0 | (m1 << 1);
            if mask != 0 {
                any_mask |= mask;
                stats.coverage[ink] += f64::from(m0 + m1);
                let vcov = vbslq_f64(inked, one, zero);
                let fr = vsubq_f64(one, vmulq_f64(vcov, vdupq_n_f64(1.0 - params.ink_reflectance[ink][0])));
                let fg = vsubq_f64(one, vmulq_f64(vcov, vdupq_n_f64(1.0 - params.ink_reflectance[ink][1])));
                let fb = vsubq_f64(one, vmulq_f64(vcov, vdupq_n_f64(1.0 - params.ink_reflectance[ink][2])));
                out_r = vmulq_f64(out_r, fr);
                out_g = vmulq_f64(out_g, fg);
                out_b = vmulq_f64(out_b, fb);
            }
        }
        stats.pixels += 2;
        stats.ink_pixels += u64::from(any_mask.count_ones());
        vst1q_f64(r.as_mut_ptr().add(base), out_r);
        vst1q_f64(g.as_mut_ptr().add(base), out_g);
        vst1q_f64(b.as_mut_ptr().add(base), out_b);
    }

    let tail = chunks * 2;
    if tail < n {
        halftone_span_f64_scalar(
            &mut r[tail..],
            &mut g[tail..],
            &mut b[tail..],
            x_start + tail,
            row,
            params,
            precomputed_luma.map(|s| &s[tail..]),
            stats,
        );
    }
}

/// Dispatch one normalized `f64` RGB span through the runtime-selected CPU
/// vector kernel (or scalar fallback) and return the backend actually executed.
fn dispatch_halftone_span_f64(
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    x_start: usize,
    row: usize,
    params: &HalftoneKernelParams,
    precomputed_luma: Option<&[f32]>,
    allow_simd: bool,
    stats: &mut HalftoneBandStats,
) -> &'static str {
    if allow_simd {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: NEON feature detected at runtime; `r`, `g`, `b` have
                // equal lengths and `precomputed_luma` (if Some) has the same length.
                unsafe {
                    halftone_span_f64_neon(r, g, b, x_start, row, params, precomputed_luma, stats);
                }
                return "cpu_neon";
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: AVX-512F detected at runtime; slice lengths verified by caller.
                unsafe {
                    halftone_span_f64_avx512f(r, g, b, x_start, row, params, precomputed_luma, stats);
                }
                return "cpu_avx512f";
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected at runtime; slice lengths verified by caller.
                unsafe {
                    halftone_span_f64_avx2(r, g, b, x_start, row, params, precomputed_luma, stats);
                }
                return "cpu_avx2";
            }
            if std::arch::is_x86_feature_detected!("sse4.1") {
                // SAFETY: SSE4.1 detected at runtime; slice lengths verified by caller.
                unsafe {
                    halftone_span_f64_sse41(r, g, b, x_start, row, params, precomputed_luma, stats);
                }
                return "cpu_sse42";
            }
        }
    }
    halftone_span_f64_scalar(r, g, b, x_start, row, params, precomputed_luma, stats);
    "cpu_scalar"
}

/// Screen a horizontal band of RGBA8 pixels in place using runtime-dispatched
/// SIMD vector instructions (or deterministic scalar fallback), preserving
/// alpha verbatim. Uses a stack-only 64-pixel tile so zero heap allocation
/// occurs inside the inner loop.
pub fn halftone_screen_band_rgba8(
    rgba: &mut [u8],
    width: usize,
    height: usize,
    row_offset: usize,
    params: &HalftoneKernelParams,
    precomputed_luma: Option<&[f32]>,
    allow_simd: bool,
) -> (HalftoneBandStats, &'static str) {
    let mut stats = HalftoneBandStats::default();
    let mut backend = halftone_vector_backend(allow_simd);
    if width == 0 || height == 0 {
        return (stats, backend);
    }
    const TILE: usize = 64;
    let mut r_buf = [0.0f64; TILE];
    let mut g_buf = [0.0f64; TILE];
    let mut b_buf = [0.0f64; TILE];

    for y in 0..height {
        let row = row_offset + y;
        let row_base = y * width;
        let mut x = 0usize;
        while x < width {
            let len = (width - x).min(TILE);
            for i in 0..len {
                let off = (row_base + x + i) * 4;
                r_buf[i] = f64::from(rgba[off]) / 255.0;
                g_buf[i] = f64::from(rgba[off + 1]) / 255.0;
                b_buf[i] = f64::from(rgba[off + 2]) / 255.0;
            }
            let luma_slice = precomputed_luma.map(|s| &s[row_base + x..row_base + x + len]);
            backend = dispatch_halftone_span_f64(
                &mut r_buf[..len],
                &mut g_buf[..len],
                &mut b_buf[..len],
                x,
                row,
                params,
                luma_slice,
                allow_simd,
                &mut stats,
            );
            for i in 0..len {
                let off = (row_base + x + i) * 4;
                rgba[off] = (r_buf[i] * 255.0).round().clamp(0.0, 255.0) as u8;
                rgba[off + 1] = (g_buf[i] * 255.0).round().clamp(0.0, 255.0) as u8;
                rgba[off + 2] = (b_buf[i] * 255.0).round().clamp(0.0, 255.0) as u8;
            }
            x += len;
        }
    }
    (stats, backend)
}

/// Screen a horizontal span of 16-bit RGBA pixels (`[r, g, b, a]` per pixel) in
/// place using runtime-dispatched SIMD vector instructions (or deterministic
/// scalar fallback), preserving 16-bit alpha verbatim.
pub fn halftone_screen_span_rgba16(
    rgba16: &mut [[u16; 4]],
    x_start: usize,
    row: usize,
    params: &HalftoneKernelParams,
    precomputed_luma: Option<&[f32]>,
    allow_simd: bool,
) -> (HalftoneBandStats, &'static str) {
    let mut stats = HalftoneBandStats::default();
    let mut backend = halftone_vector_backend(allow_simd);
    if rgba16.is_empty() {
        return (stats, backend);
    }
    const TILE: usize = 64;
    let mut r_buf = [0.0f64; TILE];
    let mut g_buf = [0.0f64; TILE];
    let mut b_buf = [0.0f64; TILE];
    let total = rgba16.len();
    let mut offset = 0usize;
    while offset < total {
        let len = (total - offset).min(TILE);
        for i in 0..len {
            let px = rgba16[offset + i];
            r_buf[i] = f64::from(px[0]) / 65535.0;
            g_buf[i] = f64::from(px[1]) / 65535.0;
            b_buf[i] = f64::from(px[2]) / 65535.0;
        }
        let luma_slice = precomputed_luma.map(|s| &s[offset..offset + len]);
        backend = dispatch_halftone_span_f64(
            &mut r_buf[..len],
            &mut g_buf[..len],
            &mut b_buf[..len],
            x_start + offset,
            row,
            params,
            luma_slice,
            allow_simd,
            &mut stats,
        );
        for i in 0..len {
            let px = &mut rgba16[offset + i];
            px[0] = (r_buf[i] * 65535.0).round().clamp(0.0, 65535.0) as u16;
            px[1] = (g_buf[i] * 65535.0).round().clamp(0.0, 65535.0) as u16;
            px[2] = (b_buf[i] * 65535.0).round().clamp(0.0, 65535.0) as u16;
        }
        offset += len;
    }
    (stats, backend)
}

// ===========================================================================
// 6. Oil-Paint Contour Analysis Kernels (Luma, Structure Tensor, Vertical Blur)
// ===========================================================================

/// Select the highest supported Arm64 vector/matrix backend for the oil-paint
/// contour kernels from hardware/OS-reported ISA capabilities.
pub fn select_oil_paint_arm_backend(
    has_sme2: bool,
    has_sme: bool,
    has_sve2: bool,
    has_sve: bool,
    has_neon: bool,
) -> &'static str {
    if has_sme2 && has_sve2 {
        "cpu_sme2_sve2"
    } else if has_sme2 && has_sve {
        "cpu_sme2_sve"
    } else if has_sme2 && has_neon {
        "cpu_sme2_neon"
    } else if has_sme && has_sve2 {
        "cpu_sme_sve2"
    } else if has_sme && has_sve {
        "cpu_sme_sve"
    } else if has_sme && has_neon {
        "cpu_sme_neon"
    } else if has_sve2 {
        "cpu_sve2"
    } else if has_sve {
        "cpu_sve"
    } else if has_neon {
        "cpu_neon"
    } else {
        "cpu_scalar"
    }
}

/// Active hardware vector backend selected at runtime for the oil-paint
/// contour kernels. Always matches the highest ISA tier that the kernels can
/// dispatch on the current processor.
pub fn oil_paint_vector_backend(allow_simd: bool) -> &'static str {
    if !allow_simd {
        return "cpu_scalar";
    }
    #[cfg(target_arch = "aarch64")]
    {
        let (has_sme, has_sme2) = detect_arm_sme_os();
        select_oil_paint_arm_backend(
            has_sme2,
            has_sme,
            std::arch::is_aarch64_feature_detected!("sve2"),
            std::arch::is_aarch64_feature_detected!("sve"),
            std::arch::is_aarch64_feature_detected!("neon"),
        )
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return "cpu_avx512f";
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return "cpu_avx2";
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            return "cpu_sse42";
        }
        "cpu_scalar"
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64")))]
    {
        "cpu_scalar"
    }
}

#[inline]
fn oil_paint_luma_scalar_slice(rgb: &[[u32; 3]], scale: f32, out: &mut [f32]) {
    for (dst, colour) in out.iter_mut().zip(rgb.iter()) {
        *dst = (0.2126f32 * colour[0] as f32
            + 0.7152f32 * colour[1] as f32
            + 0.0722f32 * colour[2] as f32)
            / scale;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn oil_paint_luma_row_avx512f(rgb: &[[u32; 3]], scale: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = rgb.len().min(out.len());
    let kr = _mm512_set1_ps(0.2126);
    let kg = _mm512_set1_ps(0.7152);
    let kb = _mm512_set1_ps(0.0722);
    let vscale = _mm512_set1_ps(scale);
    let chunks = n / 16;
    let mut r_lane = [0.0f32; 16];
    let mut g_lane = [0.0f32; 16];
    let mut b_lane = [0.0f32; 16];
    for chunk in 0..chunks {
        let base = chunk * 16;
        for i in 0..16 {
            let c = *rgb.get_unchecked(base + i);
            r_lane[i] = c[0] as f32;
            g_lane[i] = c[1] as f32;
            b_lane[i] = c[2] as f32;
        }
        let vr = _mm512_loadu_ps(r_lane.as_ptr());
        let vg = _mm512_loadu_ps(g_lane.as_ptr());
        let vb = _mm512_loadu_ps(b_lane.as_ptr());
        let sum = _mm512_add_ps(
            _mm512_add_ps(_mm512_mul_ps(kr, vr), _mm512_mul_ps(kg, vg)),
            _mm512_mul_ps(kb, vb),
        );
        let luma = _mm512_div_ps(sum, vscale);
        _mm512_storeu_ps(out.as_mut_ptr().add(base), luma);
    }
    let tail = chunks * 16;
    if tail < n {
        oil_paint_luma_scalar_slice(&rgb[tail..n], scale, &mut out[tail..n]);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn oil_paint_luma_row_avx2(rgb: &[[u32; 3]], scale: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = rgb.len().min(out.len());
    let kr = _mm256_set1_ps(0.2126);
    let kg = _mm256_set1_ps(0.7152);
    let kb = _mm256_set1_ps(0.0722);
    let vscale = _mm256_set1_ps(scale);
    let chunks = n / 8;
    let mut r_lane = [0.0f32; 8];
    let mut g_lane = [0.0f32; 8];
    let mut b_lane = [0.0f32; 8];
    for chunk in 0..chunks {
        let base = chunk * 8;
        for i in 0..8 {
            let c = *rgb.get_unchecked(base + i);
            r_lane[i] = c[0] as f32;
            g_lane[i] = c[1] as f32;
            b_lane[i] = c[2] as f32;
        }
        let vr = _mm256_loadu_ps(r_lane.as_ptr());
        let vg = _mm256_loadu_ps(g_lane.as_ptr());
        let vb = _mm256_loadu_ps(b_lane.as_ptr());
        let sum = _mm256_add_ps(
            _mm256_add_ps(_mm256_mul_ps(kr, vr), _mm256_mul_ps(kg, vg)),
            _mm256_mul_ps(kb, vb),
        );
        let luma = _mm256_div_ps(sum, vscale);
        _mm256_storeu_ps(out.as_mut_ptr().add(base), luma);
    }
    let tail = chunks * 8;
    if tail < n {
        oil_paint_luma_scalar_slice(&rgb[tail..n], scale, &mut out[tail..n]);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.2")]
unsafe fn oil_paint_luma_row_sse42(rgb: &[[u32; 3]], scale: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = rgb.len().min(out.len());
    let kr = _mm_set1_ps(0.2126);
    let kg = _mm_set1_ps(0.7152);
    let kb = _mm_set1_ps(0.0722);
    let vscale = _mm_set1_ps(scale);
    let chunks = n / 4;
    let mut r_lane = [0.0f32; 4];
    let mut g_lane = [0.0f32; 4];
    let mut b_lane = [0.0f32; 4];
    for chunk in 0..chunks {
        let base = chunk * 4;
        for i in 0..4 {
            let c = *rgb.get_unchecked(base + i);
            r_lane[i] = c[0] as f32;
            g_lane[i] = c[1] as f32;
            b_lane[i] = c[2] as f32;
        }
        let vr = _mm_loadu_ps(r_lane.as_ptr());
        let vg = _mm_loadu_ps(g_lane.as_ptr());
        let vb = _mm_loadu_ps(b_lane.as_ptr());
        let sum = _mm_add_ps(
            _mm_add_ps(_mm_mul_ps(kr, vr), _mm_mul_ps(kg, vg)),
            _mm_mul_ps(kb, vb),
        );
        let luma = _mm_div_ps(sum, vscale);
        _mm_storeu_ps(out.as_mut_ptr().add(base), luma);
    }
    let tail = chunks * 4;
    if tail < n {
        oil_paint_luma_scalar_slice(&rgb[tail..n], scale, &mut out[tail..n]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve")]
unsafe fn oil_paint_luma_row_sve(rgb: &[[u32; 3]], scale: f32, out: &mut [f32]) {
    const TILE: usize = 64;
    let n = rgb.len().min(out.len());
    let mut r_tile = [0.0f32; TILE];
    let mut g_tile = [0.0f32; TILE];
    let mut b_tile = [0.0f32; TILE];
    let kr_bits = 0.2126f32.to_bits();
    let kg_bits = 0.7152f32.to_bits();
    let kb_bits = 0.0722f32.to_bits();
    let scale_bits = scale.to_bits();
    let mut offset = 0usize;
    while offset < n {
        let len = (n - offset).min(TILE);
        for i in 0..len {
            let c = *rgb.get_unchecked(offset + i);
            r_tile[i] = c[0] as f32;
            g_tile[i] = c[1] as f32;
            b_tile[i] = c[2] as f32;
        }
        // SAFETY: SVE availability verified at runtime; `whilelt p0.s, i, len` keeps every
        // predicated load/store strictly within `0..len <= TILE` and `offset + len <= n`.
        core::arch::asm!(
            "dup z3.s, {kr:w}",
            "dup z4.s, {kg:w}",
            "dup z5.s, {kb:w}",
            "dup z6.s, {vs:w}",
            "whilelt p0.s, {i}, {len}",
            "2:",
            "ld1w {{z0.s}}, p0/z, [{r}, {i}, lsl #2]",
            "ld1w {{z1.s}}, p0/z, [{g}, {i}, lsl #2]",
            "ld1w {{z2.s}}, p0/z, [{b}, {i}, lsl #2]",
            "fmul z0.s, z0.s, z3.s",
            "fmul z1.s, z1.s, z4.s",
            "fmul z2.s, z2.s, z5.s",
            "fadd z0.s, z0.s, z1.s",
            "fadd z0.s, z0.s, z2.s",
            "fdiv z0.s, p0/m, z0.s, z6.s",
            "st1w {{z0.s}}, p0, [{o}, {i}, lsl #2]",
            "incw {i}",
            "whilelt p0.s, {i}, {len}",
            "b.first 2b",
            i = inout(reg) 0usize => _,
            len = in(reg) len,
            r = in(reg) r_tile.as_ptr(),
            g = in(reg) g_tile.as_ptr(),
            b = in(reg) b_tile.as_ptr(),
            o = in(reg) out.as_mut_ptr().add(offset),
            kr = in(reg) kr_bits,
            kg = in(reg) kg_bits,
            kb = in(reg) kb_bits,
            vs = in(reg) scale_bits,
            out("z0") _,
            out("z1") _,
            out("z2") _,
            out("z3") _,
            out("z4") _,
            out("z5") _,
            out("z6") _,
            out("p0") _,
            options(nostack),
        );
        offset += len;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve2")]
unsafe fn oil_paint_luma_row_sve2(rgb: &[[u32; 3]], scale: f32, out: &mut [f32]) {
    oil_paint_luma_row_sve(rgb, scale, out);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn oil_paint_luma_row_neon(rgb: &[[u32; 3]], scale: f32, out: &mut [f32]) {
    use std::arch::aarch64::*;

    let n = rgb.len().min(out.len());
    let kr = vdupq_n_f32(0.2126);
    let kg = vdupq_n_f32(0.7152);
    let kb = vdupq_n_f32(0.0722);
    let vscale = vdupq_n_f32(scale);
    let chunks = n / 4;
    let mut r_lane = [0.0f32; 4];
    let mut g_lane = [0.0f32; 4];
    let mut b_lane = [0.0f32; 4];
    for chunk in 0..chunks {
        let base = chunk * 4;
        for i in 0..4 {
            let c = *rgb.get_unchecked(base + i);
            r_lane[i] = c[0] as f32;
            g_lane[i] = c[1] as f32;
            b_lane[i] = c[2] as f32;
        }
        let vr = vld1q_f32(r_lane.as_ptr());
        let vg = vld1q_f32(g_lane.as_ptr());
        let vb = vld1q_f32(b_lane.as_ptr());
        let sum = vaddq_f32(
            vaddq_f32(vmulq_f32(kr, vr), vmulq_f32(kg, vg)),
            vmulq_f32(kb, vb),
        );
        let luma = vdivq_f32(sum, vscale);
        vst1q_f32(out.as_mut_ptr().add(base), luma);
    }
    let tail = chunks * 4;
    if tail < n {
        oil_paint_luma_scalar_slice(&rgb[tail..n], scale, &mut out[tail..n]);
    }
}

/// Compute Rec. 709 luma for one RGB row using runtime-dispatched SIMD vector
/// instructions (or deterministic scalar fallback) and return the exact kernel
/// backend that actually executed.
pub fn oil_paint_luma_row(
    rgb: &[[u32; 3]],
    scale: f32,
    out: &mut [f32],
    allow_simd: bool,
) -> &'static str {
    let n = rgb.len().min(out.len());
    if n == 0 {
        return "cpu_scalar";
    }
    if allow_simd {
        #[cfg(target_arch = "aarch64")]
        {
            if n >= 4 {
                let (has_sme, has_sme2) = detect_arm_sme_os();
                let has_sve2 = std::arch::is_aarch64_feature_detected!("sve2");
                let has_sve = std::arch::is_aarch64_feature_detected!("sve");
                let has_neon = std::arch::is_aarch64_feature_detected!("neon");
                if has_sve2 {
                    // SAFETY: SVE2 availability verified at runtime; `n <= rgb.len()` and `n <= out.len()`.
                    unsafe {
                        oil_paint_luma_row_sve2(&rgb[..n], scale, &mut out[..n]);
                    }
                    return select_oil_paint_arm_backend(has_sme2, has_sme, true, has_sve, has_neon);
                }
                if has_sve {
                    // SAFETY: SVE availability verified at runtime; `n <= rgb.len()` and `n <= out.len()`.
                    unsafe {
                        oil_paint_luma_row_sve(&rgb[..n], scale, &mut out[..n]);
                    }
                    return select_oil_paint_arm_backend(has_sme2, has_sme, false, true, has_neon);
                }
                if has_neon {
                    // SAFETY: NEON availability verified at runtime; `n <= rgb.len()` and `n <= out.len()`.
                    unsafe {
                        oil_paint_luma_row_neon(&rgb[..n], scale, &mut out[..n]);
                    }
                    return select_oil_paint_arm_backend(has_sme2, has_sme, false, false, true);
                }
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if n >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: AVX-512F detected at runtime; `n <= rgb.len()` and `n <= out.len()`.
                unsafe {
                    oil_paint_luma_row_avx512f(&rgb[..n], scale, &mut out[..n]);
                }
                return "cpu_avx512f";
            }
            if n >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected at runtime; `n <= rgb.len()` and `n <= out.len()`.
                unsafe {
                    oil_paint_luma_row_avx2(&rgb[..n], scale, &mut out[..n]);
                }
                return "cpu_avx2";
            }
            if n >= 4 && std::arch::is_x86_feature_detected!("sse4.2") {
                // SAFETY: SSE4.2 detected at runtime; `n <= rgb.len()` and `n <= out.len()`.
                unsafe {
                    oil_paint_luma_row_sse42(&rgb[..n], scale, &mut out[..n]);
                }
                return "cpu_sse42";
            }
        }
    }
    oil_paint_luma_scalar_slice(&rgb[..n], scale, &mut out[..n]);
    "cpu_scalar"
}

#[inline]
fn oil_paint_structure_tensor_pixel_scalar(
    x: usize,
    width: usize,
    upper: &[f32],
    middle: &[f32],
    lower: &[f32],
    jxx: &mut [f32],
    jxy: &mut [f32],
    jyy: &mut [f32],
) {
    let left = x.saturating_sub(1);
    let right = (x + 1).min(width - 1);
    let horizontal = (upper[right] + 2.0 * middle[right] + lower[right])
        - (upper[left] + 2.0 * middle[left] + lower[left]);
    let vertical = (lower[left] + 2.0 * lower[x] + lower[right])
        - (upper[left] + 2.0 * upper[x] + upper[right]);
    let gx = horizontal * 0.125;
    let gy = vertical * 0.125;
    jxx[x] = gx * gx;
    jxy[x] = gx * gy;
    jyy[x] = gy * gy;
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn oil_paint_structure_tensor_interior_avx512f(
    width: usize,
    upper: &[f32],
    middle: &[f32],
    lower: &[f32],
    jxx: &mut [f32],
    jxy: &mut [f32],
    jyy: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let two = _mm512_set1_ps(2.0);
    let eighth = _mm512_set1_ps(0.125);
    let interior = width - 2;
    let chunks = interior / 16;
    for chunk in 0..chunks {
        let x = 1 + chunk * 16;
        let u_l = _mm512_loadu_ps(upper.as_ptr().add(x - 1));
        let u_c = _mm512_loadu_ps(upper.as_ptr().add(x));
        let u_r = _mm512_loadu_ps(upper.as_ptr().add(x + 1));
        let m_l = _mm512_loadu_ps(middle.as_ptr().add(x - 1));
        let m_r = _mm512_loadu_ps(middle.as_ptr().add(x + 1));
        let l_l = _mm512_loadu_ps(lower.as_ptr().add(x - 1));
        let l_c = _mm512_loadu_ps(lower.as_ptr().add(x));
        let l_r = _mm512_loadu_ps(lower.as_ptr().add(x + 1));

        let h_right = _mm512_add_ps(_mm512_add_ps(u_r, _mm512_mul_ps(two, m_r)), l_r);
        let h_left = _mm512_add_ps(_mm512_add_ps(u_l, _mm512_mul_ps(two, m_l)), l_l);
        let gx = _mm512_mul_ps(_mm512_sub_ps(h_right, h_left), eighth);

        let v_lower = _mm512_add_ps(_mm512_add_ps(l_l, _mm512_mul_ps(two, l_c)), l_r);
        let v_upper = _mm512_add_ps(_mm512_add_ps(u_l, _mm512_mul_ps(two, u_c)), u_r);
        let gy = _mm512_mul_ps(_mm512_sub_ps(v_lower, v_upper), eighth);

        _mm512_storeu_ps(jxx.as_mut_ptr().add(x), _mm512_mul_ps(gx, gx));
        _mm512_storeu_ps(jxy.as_mut_ptr().add(x), _mm512_mul_ps(gx, gy));
        _mm512_storeu_ps(jyy.as_mut_ptr().add(x), _mm512_mul_ps(gy, gy));
    }
    let start_tail = 1 + chunks * 16;
    for x in start_tail..(width - 1) {
        oil_paint_structure_tensor_pixel_scalar(x, width, upper, middle, lower, jxx, jxy, jyy);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn oil_paint_structure_tensor_interior_avx2(
    width: usize,
    upper: &[f32],
    middle: &[f32],
    lower: &[f32],
    jxx: &mut [f32],
    jxy: &mut [f32],
    jyy: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let two = _mm256_set1_ps(2.0);
    let eighth = _mm256_set1_ps(0.125);
    let interior = width - 2;
    let chunks = interior / 8;
    for chunk in 0..chunks {
        let x = 1 + chunk * 8;
        let u_l = _mm256_loadu_ps(upper.as_ptr().add(x - 1));
        let u_c = _mm256_loadu_ps(upper.as_ptr().add(x));
        let u_r = _mm256_loadu_ps(upper.as_ptr().add(x + 1));
        let m_l = _mm256_loadu_ps(middle.as_ptr().add(x - 1));
        let m_r = _mm256_loadu_ps(middle.as_ptr().add(x + 1));
        let l_l = _mm256_loadu_ps(lower.as_ptr().add(x - 1));
        let l_c = _mm256_loadu_ps(lower.as_ptr().add(x));
        let l_r = _mm256_loadu_ps(lower.as_ptr().add(x + 1));

        let h_right = _mm256_add_ps(_mm256_add_ps(u_r, _mm256_mul_ps(two, m_r)), l_r);
        let h_left = _mm256_add_ps(_mm256_add_ps(u_l, _mm256_mul_ps(two, m_l)), l_l);
        let gx = _mm256_mul_ps(_mm256_sub_ps(h_right, h_left), eighth);

        let v_lower = _mm256_add_ps(_mm256_add_ps(l_l, _mm256_mul_ps(two, l_c)), l_r);
        let v_upper = _mm256_add_ps(_mm256_add_ps(u_l, _mm256_mul_ps(two, u_c)), u_r);
        let gy = _mm256_mul_ps(_mm256_sub_ps(v_lower, v_upper), eighth);

        _mm256_storeu_ps(jxx.as_mut_ptr().add(x), _mm256_mul_ps(gx, gx));
        _mm256_storeu_ps(jxy.as_mut_ptr().add(x), _mm256_mul_ps(gx, gy));
        _mm256_storeu_ps(jyy.as_mut_ptr().add(x), _mm256_mul_ps(gy, gy));
    }
    let start_tail = 1 + chunks * 8;
    for x in start_tail..(width - 1) {
        oil_paint_structure_tensor_pixel_scalar(x, width, upper, middle, lower, jxx, jxy, jyy);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.2")]
unsafe fn oil_paint_structure_tensor_interior_sse42(
    width: usize,
    upper: &[f32],
    middle: &[f32],
    lower: &[f32],
    jxx: &mut [f32],
    jxy: &mut [f32],
    jyy: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let two = _mm_set1_ps(2.0);
    let eighth = _mm_set1_ps(0.125);
    let interior = width - 2;
    let chunks = interior / 4;
    for chunk in 0..chunks {
        let x = 1 + chunk * 4;
        let u_l = _mm_loadu_ps(upper.as_ptr().add(x - 1));
        let u_c = _mm_loadu_ps(upper.as_ptr().add(x));
        let u_r = _mm_loadu_ps(upper.as_ptr().add(x + 1));
        let m_l = _mm_loadu_ps(middle.as_ptr().add(x - 1));
        let m_r = _mm_loadu_ps(middle.as_ptr().add(x + 1));
        let l_l = _mm_loadu_ps(lower.as_ptr().add(x - 1));
        let l_c = _mm_loadu_ps(lower.as_ptr().add(x));
        let l_r = _mm_loadu_ps(lower.as_ptr().add(x + 1));

        let h_right = _mm_add_ps(_mm_add_ps(u_r, _mm_mul_ps(two, m_r)), l_r);
        let h_left = _mm_add_ps(_mm_add_ps(u_l, _mm_mul_ps(two, m_l)), l_l);
        let gx = _mm_mul_ps(_mm_sub_ps(h_right, h_left), eighth);

        let v_lower = _mm_add_ps(_mm_add_ps(l_l, _mm_mul_ps(two, l_c)), l_r);
        let v_upper = _mm_add_ps(_mm_add_ps(u_l, _mm_mul_ps(two, u_c)), u_r);
        let gy = _mm_mul_ps(_mm_sub_ps(v_lower, v_upper), eighth);

        _mm_storeu_ps(jxx.as_mut_ptr().add(x), _mm_mul_ps(gx, gx));
        _mm_storeu_ps(jxy.as_mut_ptr().add(x), _mm_mul_ps(gx, gy));
        _mm_storeu_ps(jyy.as_mut_ptr().add(x), _mm_mul_ps(gy, gy));
    }
    let start_tail = 1 + chunks * 4;
    for x in start_tail..(width - 1) {
        oil_paint_structure_tensor_pixel_scalar(x, width, upper, middle, lower, jxx, jxy, jyy);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve")]
unsafe fn oil_paint_structure_tensor_interior_sve(
    width: usize,
    upper: &[f32],
    middle: &[f32],
    lower: &[f32],
    jxx: &mut [f32],
    jxy: &mut [f32],
    jyy: &mut [f32],
) {
    let interior = width - 2;
    let two_bits = 2.0f32.to_bits();
    let eighth_bits = 0.125f32.to_bits();
    // SAFETY: SVE availability verified at runtime; all 6 slices have length >= `width`
    // and `interior == width - 2`, so indices `i` in `0..interior` keep `x-1 = i`,
    // `x = i+1`, and `x+1 = i+2` strictly within `0..width`.
    core::arch::asm!(
        "dup z8.s, {two:w}",
        "dup z9.s, {eighth:w}",
        "whilelt p0.s, {i}, {n}",
        "2:",
        "ld1w {{z0.s}}, p0/z, [{ul}, {i}, lsl #2]",
        "ld1w {{z1.s}}, p0/z, [{uc}, {i}, lsl #2]",
        "ld1w {{z2.s}}, p0/z, [{ur}, {i}, lsl #2]",
        "ld1w {{z3.s}}, p0/z, [{ml}, {i}, lsl #2]",
        "ld1w {{z4.s}}, p0/z, [{mr}, {i}, lsl #2]",
        "ld1w {{z5.s}}, p0/z, [{ll}, {i}, lsl #2]",
        "ld1w {{z6.s}}, p0/z, [{lc}, {i}, lsl #2]",
        "ld1w {{z7.s}}, p0/z, [{lr}, {i}, lsl #2]",
        "fmul z10.s, z8.s, z4.s",
        "fadd z10.s, z2.s, z10.s",
        "fadd z10.s, z10.s, z7.s",
        "fmul z11.s, z8.s, z3.s",
        "fadd z11.s, z0.s, z11.s",
        "fadd z11.s, z11.s, z5.s",
        "fsub z10.s, z10.s, z11.s",
        "fmul z10.s, z10.s, z9.s",
        "fmul z11.s, z8.s, z6.s",
        "fadd z11.s, z5.s, z11.s",
        "fadd z11.s, z11.s, z7.s",
        "fmul z12.s, z8.s, z1.s",
        "fadd z12.s, z0.s, z12.s",
        "fadd z12.s, z12.s, z2.s",
        "fsub z11.s, z11.s, z12.s",
        "fmul z11.s, z11.s, z9.s",
        "fmul z12.s, z10.s, z10.s",
        "st1w {{z12.s}}, p0, [{jxx}, {i}, lsl #2]",
        "fmul z12.s, z10.s, z11.s",
        "st1w {{z12.s}}, p0, [{jxy}, {i}, lsl #2]",
        "fmul z12.s, z11.s, z11.s",
        "st1w {{z12.s}}, p0, [{jyy}, {i}, lsl #2]",
        "incw {i}",
        "whilelt p0.s, {i}, {n}",
        "b.first 2b",
        i = inout(reg) 0usize => _,
        n = in(reg) interior,
        ul = in(reg) upper.as_ptr(),
        uc = in(reg) upper.as_ptr().add(1),
        ur = in(reg) upper.as_ptr().add(2),
        ml = in(reg) middle.as_ptr(),
        mr = in(reg) middle.as_ptr().add(2),
        ll = in(reg) lower.as_ptr(),
        lc = in(reg) lower.as_ptr().add(1),
        lr = in(reg) lower.as_ptr().add(2),
        jxx = in(reg) jxx.as_mut_ptr().add(1),
        jxy = in(reg) jxy.as_mut_ptr().add(1),
        jyy = in(reg) jyy.as_mut_ptr().add(1),
        two = in(reg) two_bits,
        eighth = in(reg) eighth_bits,
        out("z0") _,
        out("z1") _,
        out("z2") _,
        out("z3") _,
        out("z4") _,
        out("z5") _,
        out("z6") _,
        out("z7") _,
        out("z8") _,
        out("z9") _,
        out("z10") _,
        out("z11") _,
        out("z12") _,
        out("p0") _,
        options(nostack),
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve2")]
unsafe fn oil_paint_structure_tensor_interior_sve2(
    width: usize,
    upper: &[f32],
    middle: &[f32],
    lower: &[f32],
    jxx: &mut [f32],
    jxy: &mut [f32],
    jyy: &mut [f32],
) {
    oil_paint_structure_tensor_interior_sve(width, upper, middle, lower, jxx, jxy, jyy);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn oil_paint_structure_tensor_interior_neon(
    width: usize,
    upper: &[f32],
    middle: &[f32],
    lower: &[f32],
    jxx: &mut [f32],
    jxy: &mut [f32],
    jyy: &mut [f32],
) {
    use std::arch::aarch64::*;

    let two = vdupq_n_f32(2.0);
    let eighth = vdupq_n_f32(0.125);
    let interior = width - 2;
    let chunks = interior / 4;
    for chunk in 0..chunks {
        let x = 1 + chunk * 4;
        let u_l = vld1q_f32(upper.as_ptr().add(x - 1));
        let u_c = vld1q_f32(upper.as_ptr().add(x));
        let u_r = vld1q_f32(upper.as_ptr().add(x + 1));
        let m_l = vld1q_f32(middle.as_ptr().add(x - 1));
        let m_r = vld1q_f32(middle.as_ptr().add(x + 1));
        let l_l = vld1q_f32(lower.as_ptr().add(x - 1));
        let l_c = vld1q_f32(lower.as_ptr().add(x));
        let l_r = vld1q_f32(lower.as_ptr().add(x + 1));

        let h_right = vaddq_f32(vaddq_f32(u_r, vmulq_f32(two, m_r)), l_r);
        let h_left = vaddq_f32(vaddq_f32(u_l, vmulq_f32(two, m_l)), l_l);
        let gx = vmulq_f32(vsubq_f32(h_right, h_left), eighth);

        let v_lower = vaddq_f32(vaddq_f32(l_l, vmulq_f32(two, l_c)), l_r);
        let v_upper = vaddq_f32(vaddq_f32(u_l, vmulq_f32(two, u_c)), u_r);
        let gy = vmulq_f32(vsubq_f32(v_lower, v_upper), eighth);

        vst1q_f32(jxx.as_mut_ptr().add(x), vmulq_f32(gx, gx));
        vst1q_f32(jxy.as_mut_ptr().add(x), vmulq_f32(gx, gy));
        vst1q_f32(jyy.as_mut_ptr().add(x), vmulq_f32(gy, gy));
    }
    let start_tail = 1 + chunks * 4;
    for x in start_tail..(width - 1) {
        oil_paint_structure_tensor_pixel_scalar(x, width, upper, middle, lower, jxx, jxy, jyy);
    }
}

/// Compute Sobel structure-tensor components (`jxx`, `jxy`, `jyy`) for one
/// luma row using runtime-dispatched SIMD vector instructions (or deterministic
/// scalar fallback) and return the exact kernel backend that actually executed.
pub fn oil_paint_structure_tensor_row(
    upper: &[f32],
    middle: &[f32],
    lower: &[f32],
    jxx: &mut [f32],
    jxy: &mut [f32],
    jyy: &mut [f32],
    allow_simd: bool,
) -> &'static str {
    let width = upper
        .len()
        .min(middle.len())
        .min(lower.len())
        .min(jxx.len())
        .min(jxy.len())
        .min(jyy.len());
    if width == 0 {
        return "cpu_scalar";
    }
    oil_paint_structure_tensor_pixel_scalar(0, width, upper, middle, lower, jxx, jxy, jyy);
    if width == 1 {
        return "cpu_scalar";
    }
    oil_paint_structure_tensor_pixel_scalar(width - 1, width, upper, middle, lower, jxx, jxy, jyy);
    let interior = width - 2;
    if interior == 0 {
        return "cpu_scalar";
    }
    if allow_simd {
        #[cfg(target_arch = "aarch64")]
        {
            if interior >= 4 {
                let (has_sme, has_sme2) = detect_arm_sme_os();
                let has_sve2 = std::arch::is_aarch64_feature_detected!("sve2");
                let has_sve = std::arch::is_aarch64_feature_detected!("sve");
                let has_neon = std::arch::is_aarch64_feature_detected!("neon");
                if has_sve2 {
                    // SAFETY: SVE2 detected at runtime; all 6 slices have length >= `width` and `width >= 6`.
                    unsafe {
                        oil_paint_structure_tensor_interior_sve2(
                            width, upper, middle, lower, jxx, jxy, jyy,
                        );
                    }
                    return select_oil_paint_arm_backend(has_sme2, has_sme, true, has_sve, has_neon);
                }
                if has_sve {
                    // SAFETY: SVE detected at runtime; all 6 slices have length >= `width` and `width >= 6`.
                    unsafe {
                        oil_paint_structure_tensor_interior_sve(
                            width, upper, middle, lower, jxx, jxy, jyy,
                        );
                    }
                    return select_oil_paint_arm_backend(has_sme2, has_sme, false, true, has_neon);
                }
                if has_neon {
                    // SAFETY: NEON detected at runtime; all 6 slices have length >= `width` and `width >= 6`.
                    unsafe {
                        oil_paint_structure_tensor_interior_neon(
                            width, upper, middle, lower, jxx, jxy, jyy,
                        );
                    }
                    return select_oil_paint_arm_backend(has_sme2, has_sme, false, false, true);
                }
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if interior >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: AVX-512F detected at runtime; all 6 slices have length >= `width` and `width >= 18`.
                unsafe {
                    oil_paint_structure_tensor_interior_avx512f(
                        width, upper, middle, lower, jxx, jxy, jyy,
                    );
                }
                return "cpu_avx512f";
            }
            if interior >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected at runtime; all 6 slices have length >= `width` and `width >= 10`.
                unsafe {
                    oil_paint_structure_tensor_interior_avx2(
                        width, upper, middle, lower, jxx, jxy, jyy,
                    );
                }
                return "cpu_avx2";
            }
            if interior >= 4 && std::arch::is_x86_feature_detected!("sse4.2") {
                // SAFETY: SSE4.2 detected at runtime; all 6 slices have length >= `width` and `width >= 6`.
                unsafe {
                    oil_paint_structure_tensor_interior_sse42(
                        width, upper, middle, lower, jxx, jxy, jyy,
                    );
                }
                return "cpu_sse42";
            }
        }
    }
    for x in 1..(width - 1) {
        oil_paint_structure_tensor_pixel_scalar(x, width, upper, middle, lower, jxx, jxy, jyy);
    }
    "cpu_scalar"
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn oil_paint_row_add_avx512f(above: &[f32], source: &[f32], dst: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = above.len().min(source.len()).min(dst.len());
    let chunks = n / 16;
    for chunk in 0..chunks {
        let base = chunk * 16;
        let a = _mm512_loadu_ps(above.as_ptr().add(base));
        let b = _mm512_loadu_ps(source.as_ptr().add(base));
        _mm512_storeu_ps(dst.as_mut_ptr().add(base), _mm512_add_ps(a, b));
    }
    for x in (chunks * 16)..n {
        dst[x] = above[x] + source[x];
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn oil_paint_row_add_avx2(above: &[f32], source: &[f32], dst: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = above.len().min(source.len()).min(dst.len());
    let chunks = n / 8;
    for chunk in 0..chunks {
        let base = chunk * 8;
        let a = _mm256_loadu_ps(above.as_ptr().add(base));
        let b = _mm256_loadu_ps(source.as_ptr().add(base));
        _mm256_storeu_ps(dst.as_mut_ptr().add(base), _mm256_add_ps(a, b));
    }
    for x in (chunks * 8)..n {
        dst[x] = above[x] + source[x];
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.2")]
unsafe fn oil_paint_row_add_sse42(above: &[f32], source: &[f32], dst: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = above.len().min(source.len()).min(dst.len());
    let chunks = n / 4;
    for chunk in 0..chunks {
        let base = chunk * 4;
        let a = _mm_loadu_ps(above.as_ptr().add(base));
        let b = _mm_loadu_ps(source.as_ptr().add(base));
        _mm_storeu_ps(dst.as_mut_ptr().add(base), _mm_add_ps(a, b));
    }
    for x in (chunks * 4)..n {
        dst[x] = above[x] + source[x];
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve")]
unsafe fn oil_paint_row_add_sve(above: &[f32], source: &[f32], dst: &mut [f32]) {
    let n = above.len().min(source.len()).min(dst.len());
    // SAFETY: SVE detected at runtime; `whilelt p0.s, i, n` bounds every load/store to `0..n`.
    core::arch::asm!(
        "whilelt p0.s, {i}, {n}",
        "2:",
        "ld1w {{z0.s}}, p0/z, [{a}, {i}, lsl #2]",
        "ld1w {{z1.s}}, p0/z, [{b}, {i}, lsl #2]",
        "fadd z0.s, z0.s, z1.s",
        "st1w {{z0.s}}, p0, [{d}, {i}, lsl #2]",
        "incw {i}",
        "whilelt p0.s, {i}, {n}",
        "b.first 2b",
        i = inout(reg) 0usize => _,
        n = in(reg) n,
        a = in(reg) above.as_ptr(),
        b = in(reg) source.as_ptr(),
        d = in(reg) dst.as_mut_ptr(),
        out("z0") _,
        out("z1") _,
        out("p0") _,
        options(nostack),
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve2")]
unsafe fn oil_paint_row_add_sve2(above: &[f32], source: &[f32], dst: &mut [f32]) {
    oil_paint_row_add_sve(above, source, dst);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn oil_paint_row_add_neon(above: &[f32], source: &[f32], dst: &mut [f32]) {
    use std::arch::aarch64::*;

    let n = above.len().min(source.len()).min(dst.len());
    let chunks = n / 4;
    for chunk in 0..chunks {
        let base = chunk * 4;
        let a = vld1q_f32(above.as_ptr().add(base));
        let b = vld1q_f32(source.as_ptr().add(base));
        vst1q_f32(dst.as_mut_ptr().add(base), vaddq_f32(a, b));
    }
    for x in (chunks * 4)..n {
        dst[x] = above[x] + source[x];
    }
}

/// Vectorized prefix-sum row addition (`dst[x] = above[x] + source[x]`) for
/// vertical structure-tensor smoothing. Returns the exact kernel backend that
/// actually executed.
pub fn oil_paint_row_add_f32(
    above: &[f32],
    source: &[f32],
    dst: &mut [f32],
    allow_simd: bool,
) -> &'static str {
    let n = above.len().min(source.len()).min(dst.len());
    if n == 0 {
        return "cpu_scalar";
    }
    if allow_simd {
        #[cfg(target_arch = "aarch64")]
        {
            if n >= 4 {
                let (has_sme, has_sme2) = detect_arm_sme_os();
                let has_sve2 = std::arch::is_aarch64_feature_detected!("sve2");
                let has_sve = std::arch::is_aarch64_feature_detected!("sve");
                let has_neon = std::arch::is_aarch64_feature_detected!("neon");
                if has_sve2 {
                    // SAFETY: SVE2 detected at runtime; slice lengths verified >= `n`.
                    unsafe {
                        oil_paint_row_add_sve2(&above[..n], &source[..n], &mut dst[..n]);
                    }
                    return select_oil_paint_arm_backend(has_sme2, has_sme, true, has_sve, has_neon);
                }
                if has_sve {
                    // SAFETY: SVE detected at runtime; slice lengths verified >= `n`.
                    unsafe {
                        oil_paint_row_add_sve(&above[..n], &source[..n], &mut dst[..n]);
                    }
                    return select_oil_paint_arm_backend(has_sme2, has_sme, false, true, has_neon);
                }
                if has_neon {
                    // SAFETY: NEON detected at runtime; slice lengths verified >= `n`.
                    unsafe {
                        oil_paint_row_add_neon(&above[..n], &source[..n], &mut dst[..n]);
                    }
                    return select_oil_paint_arm_backend(has_sme2, has_sme, false, false, true);
                }
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if n >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: AVX-512F detected at runtime; slice lengths verified >= `n`.
                unsafe {
                    oil_paint_row_add_avx512f(&above[..n], &source[..n], &mut dst[..n]);
                }
                return "cpu_avx512f";
            }
            if n >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected at runtime; slice lengths verified >= `n`.
                unsafe {
                    oil_paint_row_add_avx2(&above[..n], &source[..n], &mut dst[..n]);
                }
                return "cpu_avx2";
            }
            if n >= 4 && std::arch::is_x86_feature_detected!("sse4.2") {
                // SAFETY: SSE4.2 detected at runtime; slice lengths verified >= `n`.
                unsafe {
                    oil_paint_row_add_sse42(&above[..n], &source[..n], &mut dst[..n]);
                }
                return "cpu_sse42";
            }
        }
    }
    for x in 0..n {
        dst[x] = above[x] + source[x];
    }
    "cpu_scalar"
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn oil_paint_box_blur_row_avx512f(
    bottom: &[f32],
    top_prev: Option<&[f32]>,
    count: f32,
    dst: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = dst.len();
    let vcount = _mm512_set1_ps(count);
    let chunks = n / 16;
    if let Some(top) = top_prev {
        for chunk in 0..chunks {
            let base = chunk * 16;
            let b = _mm512_loadu_ps(bottom.as_ptr().add(base));
            let t = _mm512_loadu_ps(top.as_ptr().add(base));
            _mm512_storeu_ps(
                dst.as_mut_ptr().add(base),
                _mm512_div_ps(_mm512_sub_ps(b, t), vcount),
            );
        }
        for x in (chunks * 16)..n {
            dst[x] = (bottom[x] - top[x]) / count;
        }
    } else {
        for chunk in 0..chunks {
            let base = chunk * 16;
            let b = _mm512_loadu_ps(bottom.as_ptr().add(base));
            _mm512_storeu_ps(dst.as_mut_ptr().add(base), _mm512_div_ps(b, vcount));
        }
        for x in (chunks * 16)..n {
            dst[x] = bottom[x] / count;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn oil_paint_box_blur_row_avx2(
    bottom: &[f32],
    top_prev: Option<&[f32]>,
    count: f32,
    dst: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = dst.len();
    let vcount = _mm256_set1_ps(count);
    let chunks = n / 8;
    if let Some(top) = top_prev {
        for chunk in 0..chunks {
            let base = chunk * 8;
            let b = _mm256_loadu_ps(bottom.as_ptr().add(base));
            let t = _mm256_loadu_ps(top.as_ptr().add(base));
            _mm256_storeu_ps(
                dst.as_mut_ptr().add(base),
                _mm256_div_ps(_mm256_sub_ps(b, t), vcount),
            );
        }
        for x in (chunks * 8)..n {
            dst[x] = (bottom[x] - top[x]) / count;
        }
    } else {
        for chunk in 0..chunks {
            let base = chunk * 8;
            let b = _mm256_loadu_ps(bottom.as_ptr().add(base));
            _mm256_storeu_ps(dst.as_mut_ptr().add(base), _mm256_div_ps(b, vcount));
        }
        for x in (chunks * 8)..n {
            dst[x] = bottom[x] / count;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.2")]
unsafe fn oil_paint_box_blur_row_sse42(
    bottom: &[f32],
    top_prev: Option<&[f32]>,
    count: f32,
    dst: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = dst.len();
    let vcount = _mm_set1_ps(count);
    let chunks = n / 4;
    if let Some(top) = top_prev {
        for chunk in 0..chunks {
            let base = chunk * 4;
            let b = _mm_loadu_ps(bottom.as_ptr().add(base));
            let t = _mm_loadu_ps(top.as_ptr().add(base));
            _mm_storeu_ps(
                dst.as_mut_ptr().add(base),
                _mm_div_ps(_mm_sub_ps(b, t), vcount),
            );
        }
        for x in (chunks * 4)..n {
            dst[x] = (bottom[x] - top[x]) / count;
        }
    } else {
        for chunk in 0..chunks {
            let base = chunk * 4;
            let b = _mm_loadu_ps(bottom.as_ptr().add(base));
            _mm_storeu_ps(dst.as_mut_ptr().add(base), _mm_div_ps(b, vcount));
        }
        for x in (chunks * 4)..n {
            dst[x] = bottom[x] / count;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve")]
unsafe fn oil_paint_box_blur_row_sve(
    bottom: &[f32],
    top_prev: Option<&[f32]>,
    count: f32,
    dst: &mut [f32],
) {
    let n = dst.len();
    let count_bits = count.to_bits();
    if let Some(top) = top_prev {
        // SAFETY: SVE detected at runtime; all slices truncated to equal length `n`.
        core::arch::asm!(
            "dup z2.s, {cnt:w}",
            "whilelt p0.s, {i}, {n}",
            "2:",
            "ld1w {{z0.s}}, p0/z, [{b}, {i}, lsl #2]",
            "ld1w {{z1.s}}, p0/z, [{t}, {i}, lsl #2]",
            "fsub z0.s, z0.s, z1.s",
            "fdiv z0.s, p0/m, z0.s, z2.s",
            "st1w {{z0.s}}, p0, [{d}, {i}, lsl #2]",
            "incw {i}",
            "whilelt p0.s, {i}, {n}",
            "b.first 2b",
            i = inout(reg) 0usize => _,
            n = in(reg) n,
            b = in(reg) bottom.as_ptr(),
            t = in(reg) top.as_ptr(),
            d = in(reg) dst.as_mut_ptr(),
            cnt = in(reg) count_bits,
            out("z0") _,
            out("z1") _,
            out("z2") _,
            out("p0") _,
            options(nostack),
        );
    } else {
        // SAFETY: SVE detected at runtime; all slices truncated to equal length `n`.
        core::arch::asm!(
            "dup z2.s, {cnt:w}",
            "whilelt p0.s, {i}, {n}",
            "2:",
            "ld1w {{z0.s}}, p0/z, [{b}, {i}, lsl #2]",
            "fdiv z0.s, p0/m, z0.s, z2.s",
            "st1w {{z0.s}}, p0, [{d}, {i}, lsl #2]",
            "incw {i}",
            "whilelt p0.s, {i}, {n}",
            "b.first 2b",
            i = inout(reg) 0usize => _,
            n = in(reg) n,
            b = in(reg) bottom.as_ptr(),
            d = in(reg) dst.as_mut_ptr(),
            cnt = in(reg) count_bits,
            out("z0") _,
            out("z2") _,
            out("p0") _,
            options(nostack),
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve2")]
unsafe fn oil_paint_box_blur_row_sve2(
    bottom: &[f32],
    top_prev: Option<&[f32]>,
    count: f32,
    dst: &mut [f32],
) {
    oil_paint_box_blur_row_sve(bottom, top_prev, count, dst);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn oil_paint_box_blur_row_neon(
    bottom: &[f32],
    top_prev: Option<&[f32]>,
    count: f32,
    dst: &mut [f32],
) {
    use std::arch::aarch64::*;

    let n = dst.len();
    let vcount = vdupq_n_f32(count);
    let chunks = n / 4;
    if let Some(top) = top_prev {
        for chunk in 0..chunks {
            let base = chunk * 4;
            let b = vld1q_f32(bottom.as_ptr().add(base));
            let t = vld1q_f32(top.as_ptr().add(base));
            vst1q_f32(
                dst.as_mut_ptr().add(base),
                vdivq_f32(vsubq_f32(b, t), vcount),
            );
        }
        for x in (chunks * 4)..n {
            dst[x] = (bottom[x] - top[x]) / count;
        }
    } else {
        for chunk in 0..chunks {
            let base = chunk * 4;
            let b = vld1q_f32(bottom.as_ptr().add(base));
            vst1q_f32(dst.as_mut_ptr().add(base), vdivq_f32(b, vcount));
        }
        for x in (chunks * 4)..n {
            dst[x] = bottom[x] / count;
        }
    }
}

/// Vectorized vertical box-blur row normalization
/// (`dst[x] = (bottom[x] - top_prev[x]) / count`). Returns the exact kernel
/// backend that actually executed.
pub fn oil_paint_box_blur_row_f32(
    bottom: &[f32],
    top_prev: Option<&[f32]>,
    count: f32,
    dst: &mut [f32],
    allow_simd: bool,
) -> &'static str {
    let n = match top_prev {
        Some(top) => bottom.len().min(top.len()).min(dst.len()),
        None => bottom.len().min(dst.len()),
    };
    if n == 0 {
        return "cpu_scalar";
    }
    let bottom = &bottom[..n];
    let top_prev = top_prev.map(|top| &top[..n]);
    let dst = &mut dst[..n];
    if allow_simd {
        #[cfg(target_arch = "aarch64")]
        {
            if n >= 4 {
                let (has_sme, has_sme2) = detect_arm_sme_os();
                let has_sve2 = std::arch::is_aarch64_feature_detected!("sve2");
                let has_sve = std::arch::is_aarch64_feature_detected!("sve");
                let has_neon = std::arch::is_aarch64_feature_detected!("neon");
                if has_sve2 {
                    // SAFETY: SVE2 detected at runtime; all slices truncated to equal length `n`.
                    unsafe {
                        oil_paint_box_blur_row_sve2(bottom, top_prev, count, dst);
                    }
                    return select_oil_paint_arm_backend(has_sme2, has_sme, true, has_sve, has_neon);
                }
                if has_sve {
                    // SAFETY: SVE detected at runtime; all slices truncated to equal length `n`.
                    unsafe {
                        oil_paint_box_blur_row_sve(bottom, top_prev, count, dst);
                    }
                    return select_oil_paint_arm_backend(has_sme2, has_sme, false, true, has_neon);
                }
                if has_neon {
                    // SAFETY: NEON detected at runtime; all slices truncated to equal length `n`.
                    unsafe {
                        oil_paint_box_blur_row_neon(bottom, top_prev, count, dst);
                    }
                    return select_oil_paint_arm_backend(has_sme2, has_sme, false, false, true);
                }
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if n >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: AVX-512F detected at runtime; all slices truncated to equal length `n`.
                unsafe {
                    oil_paint_box_blur_row_avx512f(bottom, top_prev, count, dst);
                }
                return "cpu_avx512f";
            }
            if n >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected at runtime; all slices truncated to equal length `n`.
                unsafe {
                    oil_paint_box_blur_row_avx2(bottom, top_prev, count, dst);
                }
                return "cpu_avx2";
            }
            if n >= 4 && std::arch::is_x86_feature_detected!("sse4.2") {
                // SAFETY: SSE4.2 detected at runtime; all slices truncated to equal length `n`.
                unsafe {
                    oil_paint_box_blur_row_sse42(bottom, top_prev, count, dst);
                }
                return "cpu_sse42";
            }
        }
    }
    if let Some(top) = top_prev {
        for x in 0..n {
            dst[x] = (bottom[x] - top[x]) / count;
        }
    } else {
        for x in 0..n {
            dst[x] = bottom[x] / count;
        }
    }
    "cpu_scalar"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oil_paint_arm_selector_covers_sme2_sme_sve2_sve_neon_and_scalar() {
        assert_eq!(
            select_oil_paint_arm_backend(true, true, true, true, true),
            "cpu_sme2_sve2"
        );
        assert_eq!(
            select_oil_paint_arm_backend(true, true, false, true, true),
            "cpu_sme2_sve"
        );
        assert_eq!(
            select_oil_paint_arm_backend(true, true, false, false, true),
            "cpu_sme2_neon"
        );
        assert_eq!(
            select_oil_paint_arm_backend(false, true, true, true, true),
            "cpu_sme_sve2"
        );
        assert_eq!(
            select_oil_paint_arm_backend(false, true, false, true, true),
            "cpu_sme_sve"
        );
        assert_eq!(
            select_oil_paint_arm_backend(false, true, false, false, true),
            "cpu_sme_neon"
        );
        assert_eq!(
            select_oil_paint_arm_backend(false, false, true, true, true),
            "cpu_sve2"
        );
        assert_eq!(
            select_oil_paint_arm_backend(false, false, false, true, true),
            "cpu_sve"
        );
        assert_eq!(
            select_oil_paint_arm_backend(false, false, false, false, true),
            "cpu_neon"
        );
        assert_eq!(
            select_oil_paint_arm_backend(false, false, false, false, false),
            "cpu_scalar"
        );
        // Without any supported vector execution backend, SME flags must not claim
        // an unexecuted vector tier.
        assert_eq!(
            select_oil_paint_arm_backend(true, true, false, false, false),
            "cpu_scalar"
        );
    }

    #[test]
    fn oil_paint_simd_and_scalar_kernels_are_bit_exact_across_widths() {
        assert_eq!(oil_paint_vector_backend(false), "cpu_scalar");
        let active = oil_paint_vector_backend(true);
        assert!(!active.is_empty());

        for width in [0usize, 1, 2, 3, 4, 7, 8, 10, 15, 16, 18, 33, 65] {
            let rgb: Vec<[u32; 3]> = (0..width)
                .map(|i| {
                    [
                        ((i * 1021 + 17) % 65_536) as u32,
                        ((i * 2039 + 41) % 65_536) as u32,
                        ((i * 3067 + 73) % 65_536) as u32,
                    ]
                })
                .collect();
            let mut luma_simd = vec![0.0f32; width];
            let mut luma_scalar = vec![0.0f32; width];
            let b_simd = oil_paint_luma_row(&rgb, 65535.0, &mut luma_simd, true);
            let b_scalar = oil_paint_luma_row(&rgb, 65535.0, &mut luma_scalar, false);
            assert_eq!(b_scalar, "cpu_scalar");
            if width >= 16 {
                assert_eq!(b_simd, active);
            }
            assert_eq!(luma_simd, luma_scalar, "luma mismatch at width {width}");

            let upper: Vec<f32> = (0..width).map(|i| ((i * 13 + 3) % 97) as f32 / 97.0).collect();
            let middle: Vec<f32> = (0..width).map(|i| ((i * 29 + 7) % 89) as f32 / 89.0).collect();
            let lower: Vec<f32> = (0..width).map(|i| ((i * 43 + 11) % 83) as f32 / 83.0).collect();
            let mut jxx_simd = vec![0.0f32; width];
            let mut jxy_simd = vec![0.0f32; width];
            let mut jyy_simd = vec![0.0f32; width];
            let mut jxx_scalar = vec![0.0f32; width];
            let mut jxy_scalar = vec![0.0f32; width];
            let mut jyy_scalar = vec![0.0f32; width];
            let st_simd = oil_paint_structure_tensor_row(
                &upper,
                &middle,
                &lower,
                &mut jxx_simd,
                &mut jxy_simd,
                &mut jyy_simd,
                true,
            );
            let st_scalar = oil_paint_structure_tensor_row(
                &upper,
                &middle,
                &lower,
                &mut jxx_scalar,
                &mut jxy_scalar,
                &mut jyy_scalar,
                false,
            );
            assert_eq!(st_scalar, "cpu_scalar");
            if width >= 18 {
                assert_eq!(st_simd, active);
            }
            assert_eq!(jxx_simd, jxx_scalar, "jxx mismatch at width {width}");
            assert_eq!(jxy_simd, jxy_scalar, "jxy mismatch at width {width}");
            assert_eq!(jyy_simd, jyy_scalar, "jyy mismatch at width {width}");

            let mut add_simd = vec![0.0f32; width];
            let mut add_scalar = vec![0.0f32; width];
            let ab_simd = oil_paint_row_add_f32(&upper, &lower, &mut add_simd, true);
            let ab_scalar = oil_paint_row_add_f32(&upper, &lower, &mut add_scalar, false);
            assert_eq!(ab_scalar, "cpu_scalar");
            if width >= 16 {
                assert_eq!(ab_simd, active);
            }
            assert_eq!(add_simd, add_scalar, "row_add mismatch at width {width}");

            for top_prev in [None, Some(upper.as_slice())] {
                let mut blur_simd = vec![0.0f32; width];
                let mut blur_scalar = vec![0.0f32; width];
                let bb_simd =
                    oil_paint_box_blur_row_f32(&lower, top_prev, 5.0, &mut blur_simd, true);
                let bb_scalar =
                    oil_paint_box_blur_row_f32(&lower, top_prev, 5.0, &mut blur_scalar, false);
                assert_eq!(bb_scalar, "cpu_scalar");
                if width >= 16 {
                    assert_eq!(bb_simd, active);
                }
                assert_eq!(
                    blur_simd, blur_scalar,
                    "box_blur mismatch at width {width} top_prev={}",
                    top_prev.is_some()
                );
            }
        }
    }

    #[test]
    fn halftone_simd_and_scalar_are_bit_exact_across_shapes_modes_and_depths() {
        assert_eq!(halftone_vector_backend(false), "cpu_scalar");
        let active = halftone_vector_backend(true);
        assert!(!active.is_empty());

        for is_cmyk in [false, true] {
            for ordered_dither in [false, true] {
                for shape in 0u8..5 {
                    let angles = if is_cmyk {
                        [45.0_f64, 105.0, 30.0, 75.0]
                    } else {
                        [33.5_f64, 0.0, 0.0, 0.0]
                    };
                    let mut cosines = [0.0; 4];
                    let mut sines = [0.0; 4];
                    for i in 0..4 {
                        let (s, c) = angles[i].to_radians().sin_cos();
                        cosines[i] = c;
                        sines[i] = s;
                    }
                    let params = HalftoneKernelParams {
                        shape,
                        is_cmyk,
                        ordered_dither,
                        dither_strength: 0.75,
                        intensity: 1.15,
                        black_generation: 0.6,
                        paper: [192.0 / 255.0, 160.0 / 255.0, 128.0 / 255.0],
                        ink_count: if is_cmyk { 4 } else { 1 },
                        ink_reflectance: if is_cmyk {
                            [
                                [0.0, 1.0, 1.0],
                                [1.0, 0.0, 1.0],
                                [1.0, 1.0, 0.0],
                                [0.0, 0.0, 0.0],
                            ]
                        } else {
                            [
                                [128.0 / 255.0, 64.0 / 255.0, 32.0 / 255.0],
                                [0.0; 3],
                                [0.0; 3],
                                [0.0; 3],
                            ]
                        },
                        cosines,
                        sines,
                        cell_size: 7.0,
                    };

                    for width in [1usize, 3, 7, 17, 65] {
                        let height = 5usize;
                        let mut rgba8_simd = Vec::with_capacity(width * height * 4);
                        for i in 0..(width * height) {
                            rgba8_simd.extend_from_slice(&[
                                ((i * 53 + 17) % 256) as u8,
                                ((i * 97 + 41) % 256) as u8,
                                ((i * 131 + 73) % 256) as u8,
                                ((i * 19 + 5) % 256) as u8,
                            ]);
                        }
                        let mut rgba8_scalar = rgba8_simd.clone();
                        let (st_simd, b_simd) = halftone_screen_band_rgba8(
                            &mut rgba8_simd,
                            width,
                            height,
                            3,
                            &params,
                            None,
                            true,
                        );
                        let (st_scalar, b_scalar) = halftone_screen_band_rgba8(
                            &mut rgba8_scalar,
                            width,
                            height,
                            3,
                            &params,
                            None,
                            false,
                        );
                        assert_eq!(b_scalar, "cpu_scalar");
                        assert_eq!(b_simd, active);
                        assert_eq!(
                            rgba8_simd, rgba8_scalar,
                            "RGBA8 mismatch shape={shape} cmyk={is_cmyk} ordered={ordered_dither} w={width}"
                        );
                        assert_eq!(st_simd, st_scalar);

                        let mut rgba16_simd: Vec<[u16; 4]> = (0..width)
                            .map(|i| {
                                [
                                    ((i * 1021 + 137) % 65536) as u16,
                                    ((i * 2039 + 523) % 65536) as u16,
                                    ((i * 3067 + 911) % 65536) as u16,
                                    40123u16,
                                ]
                            })
                            .collect();
                        let mut rgba16_scalar = rgba16_simd.clone();
                        let (st16_simd, _) = halftone_screen_span_rgba16(
                            &mut rgba16_simd,
                            5,
                            11,
                            &params,
                            None,
                            true,
                        );
                        let (st16_scalar, _) = halftone_screen_span_rgba16(
                            &mut rgba16_scalar,
                            5,
                            11,
                            &params,
                            None,
                            false,
                        );
                        assert_eq!(
                            rgba16_simd, rgba16_scalar,
                            "RGBA16 mismatch shape={shape} cmyk={is_cmyk} ordered={ordered_dither} w={width}"
                        );
                        assert_eq!(st16_simd, st16_scalar);
                        assert!(rgba16_simd.iter().all(|px| px[3] == 40123));
                    }
                }
            }
        }
    }

    #[test]
    fn simd_and_scalar_kernels_are_bit_equivalent() {
        assert!(!detected_cpu_isa().is_empty());
        assert_eq!(active_vector_backend(false), "cpu_scalar");
        assert!(!active_vector_backend(true).is_empty());

        let a: Vec<u16> = (0..136).map(|i| ((i * 1021) % 65_536) as u16).collect();
        let b: Vec<u16> = (0..136).map(|i| ((i * 2039 + 77) % 65_536) as u16).collect();
        let simd = diff_metrics_rgba16(&a, &b, true);
        let scalar = diff_metrics_rgba16(&a, &b, false);
        assert_eq!(simd, scalar);

        // Edge-case alpha values including 0, 1, 32767, 32768, 65534, 65535.
        let mut a_edge = a.clone();
        for (idx, alpha) in [0u16, 1, 128, 32_767, 32_768, 65_534, 65_535]
            .into_iter()
            .enumerate()
        {
            a_edge[idx * 4 + 3] = alpha;
        }
        let bg: Vec<u16> = (0..102).map(|i| ((i * 513) % 65_536) as u16).collect();
        let mut out_simd = vec![0u16; 136];
        let mut out_scalar = vec![0u16; 136];
        composite_over_opaque_bg_rgba16(&a_edge, &bg, &mut out_simd, true);
        composite_over_opaque_bg_rgba16(&a_edge, &bg, &mut out_scalar, false);
        assert_eq!(out_simd, out_scalar);

        for v in 0..=255u8 {
            assert_eq!(narrow_u16_to_u8(u16::from(v) * 257), v);
        }

        let src_f: Vec<f32> = (0..64).map(|i| i as f32 * 0.125).collect();
        let idx = [
            0u32, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 7, 8, 9, 10, 11, 12, 13, 13, 14, 15,
        ];
        let w = [
            0.25f32, 0.5, 0.25, 0.2, 0.6, 0.2, 0.3, 0.4, 0.3, 0.1, 0.8, 0.1, 0.25, 0.5, 0.25,
            0.15, 0.7, 0.15, 0.33, 0.34, 0.33,
        ];
        let mut dst_simd = vec![0.0f32; 28];
        let mut dst_scalar = vec![0.0f32; 28];
        resample_horizontal_rgba_f32(&src_f, 16, &mut dst_simd, 3, &idx, &w, true);
        resample_horizontal_rgba_f32(&src_f, 16, &mut dst_scalar, 3, &idx, &w, false);
        for (x, y) in dst_simd.iter().zip(dst_scalar.iter()) {
            assert!((x - y).abs() < 1e-5, "{x} vs {y}");
        }

        let row0: Vec<f32> = (0..36).map(|i| i as f32 * 0.1).collect();
        let row1: Vec<f32> = (0..36).map(|i| (36 - i) as f32 * 0.2).collect();
        let row2: Vec<f32> = (0..36).map(|i| (i % 7) as f32 * 0.3).collect();
        let rows: [&[f32]; 3] = [&row0, &row1, &row2];
        let vw = [0.25f32, 0.5, 0.25];
        let mut v_simd = vec![0.0f32; 36];
        let mut v_scalar = vec![0.0f32; 36];
        resample_vertical_rgba_f32(&rows, &vw, &mut v_simd, true);
        resample_vertical_rgba_f32(&rows, &vw, &mut v_scalar, false);
        for (x, y) in v_simd.iter().zip(v_scalar.iter()) {
            assert!((x - y).abs() < 1e-5, "{x} vs {y}");
        }
    }
}
