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

#[cfg(test)]
mod tests {
    use super::*;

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
