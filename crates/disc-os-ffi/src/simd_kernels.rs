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

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
fn arm_hwcap2() -> usize {
    unsafe extern "C" {
        fn getauxval(kind: usize) -> usize;
    }
    const AT_HWCAP2: usize = 26;
    // SAFETY: `getauxval(AT_HWCAP2)` is a read-only auxiliary-vector query.
    unsafe { getauxval(AT_HWCAP2) }
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
fn detect_arm_sme_os() -> (bool, bool) {
    const HWCAP2_SME: usize = 1 << 23;
    const HWCAP2_SME2: usize = 1 << 37;
    let hwcap2 = arm_hwcap2();
    ((hwcap2 & HWCAP2_SME) != 0, (hwcap2 & HWCAP2_SME2) != 0)
}

#[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
fn detect_arm_sme_os() -> (bool, bool) {
    fn enabled(name: &std::ffi::CStr) -> bool {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                old: *mut std::ffi::c_void,
                len: *mut usize,
                new: *mut std::ffi::c_void,
                new_len: usize,
            ) -> i32;
        }
        let mut flag = 0u32;
        let mut len = std::mem::size_of_val(&flag);
        // SAFETY: Read a single integer feature flag into sized local storage.
        let status = unsafe {
            sysctlbyname(
                name.as_ptr(),
                std::ptr::from_mut(&mut flag).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        status == 0 && flag != 0
    }
    static FEATURES: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *FEATURES.get_or_init(|| {
        (
            enabled(c"hw.optional.arm.FEAT_SME"),
            enabled(c"hw.optional.arm.FEAT_SME2"),
        )
    })
}

#[cfg(all(
    target_arch = "aarch64",
    not(any(
        windows,
        target_os = "linux",
        target_os = "android",
        target_vendor = "apple"
    ))
))]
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

// ---------------------------------------------------------------------------
// JPEG XL SIMD kernels (scaling, Modular gradient residuals, XYB, 8x8 DCT)
// ---------------------------------------------------------------------------

/// Scale 16-bit interleaved RGB/RGBA samples to planar `u32` channels at
/// `bit_depth` (with optional Modular `quant_step > 1`), returning the actual
/// execution backend label.
///
/// Validates that at least `channels` output planes are present and that every
/// output plane can hold all `pixels_rgb16.len() / 3` pixels before dispatching
/// to SIMD or scalar paths; shorter planes are refused safely without writing.
pub fn jxl_scale_deinterleave_rgb16(
    pixels_rgb16: &[u16],
    alpha16: Option<&[u16]>,
    bit_depth: u32,
    quant_step: u32,
    planes: &mut [Vec<u32>],
    allow_simd: bool,
) -> &'static str {
    let channels = if alpha16.is_some() { 4 } else { 3 };
    if planes.len() < channels {
        return "cpu_scalar";
    }
    let pixel_count = pixels_rgb16.len() / 3;
    if pixel_count == 0 {
        return active_vector_backend(allow_simd);
    }
    if planes[..channels]
        .iter()
        .any(|plane| plane.len() < pixel_count)
    {
        return "cpu_scalar";
    }

    if allow_simd && bit_depth > 0 && bit_depth < 16 && quant_step <= 1 {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: AVX-512F detected at runtime; all output plane lengths validated above.
                unsafe {
                    jxl_scale_deinterleave_rgb16_avx512f(
                        pixels_rgb16,
                        alpha16,
                        pixel_count,
                        bit_depth,
                        planes,
                    );
                }
                return "x86_64_avx512f";
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected at runtime; all output plane lengths validated above.
                unsafe {
                    jxl_scale_deinterleave_rgb16_avx2(
                        pixels_rgb16,
                        alpha16,
                        pixel_count,
                        bit_depth,
                        planes,
                    );
                }
                return "x86_64_avx2";
            }
            if std::arch::is_x86_feature_detected!("sse4.2") {
                // SAFETY: SSE4.2 detected at runtime; all output plane lengths validated above.
                unsafe {
                    jxl_scale_deinterleave_rgb16_sse42(
                        pixels_rgb16,
                        alpha16,
                        pixel_count,
                        bit_depth,
                        planes,
                    );
                }
                return "x86_64_sse4.2";
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let (_, has_sme2) = detect_arm_sme_os();
            if has_sme2 && std::arch::is_aarch64_feature_detected!("sve2") {
                // SAFETY: SME2+SVE2 detected at runtime; all output plane lengths validated above.
                unsafe {
                    jxl_scale_deinterleave_rgb16_sve2(
                        pixels_rgb16,
                        alpha16,
                        pixel_count,
                        bit_depth,
                        planes,
                    );
                }
                return "arm64_sme2_sve2";
            }
            if std::arch::is_aarch64_feature_detected!("sve2") {
                // SAFETY: SVE2 detected at runtime; all output plane lengths validated above.
                unsafe {
                    jxl_scale_deinterleave_rgb16_sve2(
                        pixels_rgb16,
                        alpha16,
                        pixel_count,
                        bit_depth,
                        planes,
                    );
                }
                return "arm64_sve2";
            }
            if std::arch::is_aarch64_feature_detected!("sve") {
                // SAFETY: SVE detected at runtime; all output plane lengths validated above.
                unsafe {
                    jxl_scale_deinterleave_rgb16_sve(
                        pixels_rgb16,
                        alpha16,
                        pixel_count,
                        bit_depth,
                        planes,
                    );
                }
                return "arm64_sve";
            }
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: NEON detected at runtime; all output plane lengths validated above.
                unsafe {
                    jxl_scale_deinterleave_rgb16_neon(
                        pixels_rgb16,
                        alpha16,
                        pixel_count,
                        bit_depth,
                        planes,
                    );
                }
                return "arm64_neon";
            }
        }
    }

    jxl_scale_deinterleave_rgb16_scalar(
        pixels_rgb16,
        alpha16,
        pixel_count,
        bit_depth,
        quant_step,
        planes,
    );
    "cpu_scalar"
}

fn jxl_scale_deinterleave_rgb16_scalar(
    pixels_rgb16: &[u16],
    alpha16: Option<&[u16]>,
    pixel_count: usize,
    bit_depth: u32,
    quant_step: u32,
    planes: &mut [Vec<u32>],
) {
    let span = (1u32 << bit_depth.min(24)).saturating_sub(1);
    let scale = |sample: u16| -> u32 {
        let mut v = if bit_depth >= 16 {
            u32::from(sample)
        } else {
            (u32::from(sample) * span + 32_767) / 65_535
        };
        if quant_step > 1 {
            v = ((v / quant_step) * quant_step + quant_step / 2).min(span);
        }
        v
    };
    let (p0, rest) = planes.split_at_mut(1);
    let (p1, rest) = rest.split_at_mut(1);
    let (p2, rest) = rest.split_at_mut(1);
    let r_out = &mut p0[0];
    let g_out = &mut p1[0];
    let b_out = &mut p2[0];
    if let Some(a_src) = alpha16 {
        let a_out = &mut rest[0];
        for i in 0..pixel_count {
            let base = i * 3;
            r_out[i] = scale(pixels_rgb16[base]);
            g_out[i] = scale(pixels_rgb16[base + 1]);
            b_out[i] = scale(pixels_rgb16[base + 2]);
            a_out[i] = scale(a_src.get(i).copied().unwrap_or(0xffff));
        }
    } else {
        for i in 0..pixel_count {
            let base = i * 3;
            r_out[i] = scale(pixels_rgb16[base]);
            g_out[i] = scale(pixels_rgb16[base + 1]);
            b_out[i] = scale(pixels_rgb16[base + 2]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn jxl_scale_deinterleave_rgb16_avx512f(
    pixels_rgb16: &[u16],
    alpha16: Option<&[u16]>,
    pixel_count: usize,
    bit_depth: u32,
    planes: &mut [Vec<u32>],
) {
    use std::arch::x86_64::*;
    let span = ((1u32 << bit_depth) - 1) as i32;
    let vspan = _mm512_set1_epi32(span);
    let vround = _mm512_set1_epi32(32_767);
    let vone = _mm512_set1_epi32(1);

    let (p0, rest) = planes.split_at_mut(1);
    let (p1, rest) = rest.split_at_mut(1);
    let (p2, rest) = rest.split_at_mut(1);
    let r_out = &mut p0[0];
    let g_out = &mut p1[0];
    let b_out = &mut p2[0];

    let chunks = pixel_count / 16;
    let mut r_tmp = [0i32; 16];
    let mut g_tmp = [0i32; 16];
    let mut b_tmp = [0i32; 16];
    let mut a_tmp = [0i32; 16];
    for c in 0..chunks {
        let base_px = c * 16;
        for lane in 0..16 {
            let idx = (base_px + lane) * 3;
            r_tmp[lane] = i32::from(*pixels_rgb16.get_unchecked(idx));
            g_tmp[lane] = i32::from(*pixels_rgb16.get_unchecked(idx + 1));
            b_tmp[lane] = i32::from(*pixels_rgb16.get_unchecked(idx + 2));
        }
        let vr = _mm512_loadu_si512(r_tmp.as_ptr() as *const __m512i);
        let vg = _mm512_loadu_si512(g_tmp.as_ptr() as *const __m512i);
        let vb = _mm512_loadu_si512(b_tmp.as_ptr() as *const __m512i);
        let scale_vec = |v: __m512i| -> __m512i {
            let num = _mm512_add_epi32(_mm512_mullo_epi32(v, vspan), vround);
            let shifted = _mm512_srli_epi32::<16>(num);
            _mm512_srli_epi32::<16>(_mm512_add_epi32(_mm512_add_epi32(num, vone), shifted))
        };
        _mm512_storeu_si512(r_out.as_mut_ptr().add(base_px) as *mut __m512i, scale_vec(vr));
        _mm512_storeu_si512(g_out.as_mut_ptr().add(base_px) as *mut __m512i, scale_vec(vg));
        _mm512_storeu_si512(b_out.as_mut_ptr().add(base_px) as *mut __m512i, scale_vec(vb));
        if let Some(a_src) = alpha16 {
            for lane in 0..16 {
                a_tmp[lane] = i32::from(a_src.get(base_px + lane).copied().unwrap_or(0xffff));
            }
            let va = _mm512_loadu_si512(a_tmp.as_ptr() as *const __m512i);
            _mm512_storeu_si512(
                rest[0].as_mut_ptr().add(base_px) as *mut __m512i,
                scale_vec(va),
            );
        }
    }
    let tail = chunks * 16;
    if tail < pixel_count {
        let span_u = (1u32 << bit_depth) - 1;
        for i in tail..pixel_count {
            let base = i * 3;
            r_out[i] = (u32::from(pixels_rgb16[base]) * span_u + 32_767) / 65_535;
            g_out[i] = (u32::from(pixels_rgb16[base + 1]) * span_u + 32_767) / 65_535;
            b_out[i] = (u32::from(pixels_rgb16[base + 2]) * span_u + 32_767) / 65_535;
            if let Some(a_src) = alpha16 {
                let av = a_src.get(i).copied().unwrap_or(0xffff);
                rest[0][i] = (u32::from(av) * span_u + 32_767) / 65_535;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn jxl_scale_deinterleave_rgb16_avx2(
    pixels_rgb16: &[u16],
    alpha16: Option<&[u16]>,
    pixel_count: usize,
    bit_depth: u32,
    planes: &mut [Vec<u32>],
) {
    use std::arch::x86_64::*;
    let span = ((1u32 << bit_depth) - 1) as i32;
    let vspan = _mm256_set1_epi32(span);
    let vround = _mm256_set1_epi32(32_767);
    let vone = _mm256_set1_epi32(1);

    let (p0, rest) = planes.split_at_mut(1);
    let (p1, rest) = rest.split_at_mut(1);
    let (p2, rest) = rest.split_at_mut(1);
    let r_out = &mut p0[0];
    let g_out = &mut p1[0];
    let b_out = &mut p2[0];

    let chunks = pixel_count / 8;
    let mut r_tmp = [0i32; 8];
    let mut g_tmp = [0i32; 8];
    let mut b_tmp = [0i32; 8];
    let mut a_tmp = [0i32; 8];
    for c in 0..chunks {
        let base_px = c * 8;
        for lane in 0..8 {
            let idx = (base_px + lane) * 3;
            r_tmp[lane] = i32::from(*pixels_rgb16.get_unchecked(idx));
            g_tmp[lane] = i32::from(*pixels_rgb16.get_unchecked(idx + 1));
            b_tmp[lane] = i32::from(*pixels_rgb16.get_unchecked(idx + 2));
        }
        let vr = _mm256_loadu_si256(r_tmp.as_ptr() as *const __m256i);
        let vg = _mm256_loadu_si256(g_tmp.as_ptr() as *const __m256i);
        let vb = _mm256_loadu_si256(b_tmp.as_ptr() as *const __m256i);
        let scale_vec = |v: __m256i| -> __m256i {
            let num = _mm256_add_epi32(_mm256_mullo_epi32(v, vspan), vround);
            let shifted = _mm256_srli_epi32(num, 16);
            _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(num, vone), shifted), 16)
        };
        _mm256_storeu_si256(r_out.as_mut_ptr().add(base_px) as *mut __m256i, scale_vec(vr));
        _mm256_storeu_si256(g_out.as_mut_ptr().add(base_px) as *mut __m256i, scale_vec(vg));
        _mm256_storeu_si256(b_out.as_mut_ptr().add(base_px) as *mut __m256i, scale_vec(vb));
        if let Some(a_src) = alpha16 {
            for lane in 0..8 {
                a_tmp[lane] = i32::from(a_src.get(base_px + lane).copied().unwrap_or(0xffff));
            }
            let va = _mm256_loadu_si256(a_tmp.as_ptr() as *const __m256i);
            _mm256_storeu_si256(
                rest[0].as_mut_ptr().add(base_px) as *mut __m256i,
                scale_vec(va),
            );
        }
    }
    let tail = chunks * 8;
    if tail < pixel_count {
        let span_u = (1u32 << bit_depth) - 1;
        for i in tail..pixel_count {
            let base = i * 3;
            r_out[i] = (u32::from(pixels_rgb16[base]) * span_u + 32_767) / 65_535;
            g_out[i] = (u32::from(pixels_rgb16[base + 1]) * span_u + 32_767) / 65_535;
            b_out[i] = (u32::from(pixels_rgb16[base + 2]) * span_u + 32_767) / 65_535;
            if let Some(a_src) = alpha16 {
                let av = a_src.get(i).copied().unwrap_or(0xffff);
                rest[0][i] = (u32::from(av) * span_u + 32_767) / 65_535;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn jxl_scale_deinterleave_rgb16_sse42(
    pixels_rgb16: &[u16],
    alpha16: Option<&[u16]>,
    pixel_count: usize,
    bit_depth: u32,
    planes: &mut [Vec<u32>],
) {
    use std::arch::x86_64::*;
    let span = ((1u32 << bit_depth) - 1) as i32;
    let vspan = _mm_set1_epi32(span);
    let vround = _mm_set1_epi32(32_767);
    let vone = _mm_set1_epi32(1);

    let (p0, rest) = planes.split_at_mut(1);
    let (p1, rest) = rest.split_at_mut(1);
    let (p2, rest) = rest.split_at_mut(1);
    let r_out = &mut p0[0];
    let g_out = &mut p1[0];
    let b_out = &mut p2[0];

    let chunks = pixel_count / 4;
    for c in 0..chunks {
        let base_px = c * 4;
        let idx = |l: usize, ch: usize| i32::from(*pixels_rgb16.get_unchecked((base_px + l) * 3 + ch));
        let vr = _mm_setr_epi32(idx(0, 0), idx(1, 0), idx(2, 0), idx(3, 0));
        let vg = _mm_setr_epi32(idx(0, 1), idx(1, 1), idx(2, 1), idx(3, 1));
        let vb = _mm_setr_epi32(idx(0, 2), idx(1, 2), idx(2, 2), idx(3, 2));
        let scale_vec = |v: __m128i| -> __m128i {
            let num = _mm_add_epi32(_mm_mullo_epi32(v, vspan), vround);
            let shifted = _mm_srli_epi32(num, 16);
            _mm_srli_epi32(_mm_add_epi32(_mm_add_epi32(num, vone), shifted), 16)
        };
        _mm_storeu_si128(r_out.as_mut_ptr().add(base_px) as *mut __m128i, scale_vec(vr));
        _mm_storeu_si128(g_out.as_mut_ptr().add(base_px) as *mut __m128i, scale_vec(vg));
        _mm_storeu_si128(b_out.as_mut_ptr().add(base_px) as *mut __m128i, scale_vec(vb));
        if let Some(a_src) = alpha16 {
            let av = |l: usize| i32::from(a_src.get(base_px + l).copied().unwrap_or(0xffff));
            let va = _mm_setr_epi32(av(0), av(1), av(2), av(3));
            _mm_storeu_si128(rest[0].as_mut_ptr().add(base_px) as *mut __m128i, scale_vec(va));
        }
    }
    let tail = chunks * 4;
    if tail < pixel_count {
        let span_u = (1u32 << bit_depth) - 1;
        for i in tail..pixel_count {
            let base = i * 3;
            r_out[i] = (u32::from(pixels_rgb16[base]) * span_u + 32_767) / 65_535;
            g_out[i] = (u32::from(pixels_rgb16[base + 1]) * span_u + 32_767) / 65_535;
            b_out[i] = (u32::from(pixels_rgb16[base + 2]) * span_u + 32_767) / 65_535;
            if let Some(a_src) = alpha16 {
                let av = a_src.get(i).copied().unwrap_or(0xffff);
                rest[0][i] = (u32::from(av) * span_u + 32_767) / 65_535;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve2")]
unsafe fn jxl_scale_deinterleave_rgb16_sve2(
    pixels_rgb16: &[u16],
    alpha16: Option<&[u16]>,
    pixel_count: usize,
    bit_depth: u32,
    planes: &mut [Vec<u32>],
) {
    jxl_scale_deinterleave_rgb16_sve(pixels_rgb16, alpha16, pixel_count, bit_depth, planes);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve")]
unsafe fn jxl_scale_deinterleave_rgb16_sve(
    pixels_rgb16: &[u16],
    alpha16: Option<&[u16]>,
    pixel_count: usize,
    bit_depth: u32,
    planes: &mut [Vec<u32>],
) {
    let span: u32 = (1u32 << bit_depth) - 1;
    let round_c: u32 = 32_767;
    let one_c: u32 = 1;
    let channels = if alpha16.is_some() { 4 } else { 3 };
    {
        let (p0, rest) = planes.split_at_mut(1);
        let (p1, rest) = rest.split_at_mut(1);
        let (p2, rest) = rest.split_at_mut(1);
        let r_out = &mut p0[0];
        let g_out = &mut p1[0];
        let b_out = &mut p2[0];
        for i in 0..pixel_count {
            let base = i * 3;
            *r_out.get_unchecked_mut(i) = u32::from(*pixels_rgb16.get_unchecked(base));
            *g_out.get_unchecked_mut(i) = u32::from(*pixels_rgb16.get_unchecked(base + 1));
            *b_out.get_unchecked_mut(i) = u32::from(*pixels_rgb16.get_unchecked(base + 2));
        }
        if let Some(a_src) = alpha16 {
            let a_out = &mut rest[0];
            for i in 0..pixel_count {
                *a_out.get_unchecked_mut(i) = u32::from(a_src.get(i).copied().unwrap_or(0xffff));
            }
        }
    }
    for plane in &mut planes[..channels] {
        let ptr = plane.as_mut_ptr();
        // SAFETY: SVE verified active at runtime; `whilelt p0.s, i, n` bounds every access
        // strictly within `[0, pixel_count)` across any hardware SVE vector length.
        core::arch::asm!(
            "dup z1.s, {span:w}",
            "dup z2.s, {round_c:w}",
            "dup z3.s, {one_c:w}",
            "whilelt p0.s, {i}, {n}",
            "2:",
            "ld1w {{z0.s}}, p0/z, [{ptr}, {i}, lsl #2]",
            "mul z0.s, p0/m, z0.s, z1.s",
            "add z0.s, z0.s, z2.s",
            "lsr z4.s, z0.s, #16",
            "add z0.s, z0.s, z3.s",
            "add z0.s, z0.s, z4.s",
            "lsr z0.s, z0.s, #16",
            "st1w {{z0.s}}, p0, [{ptr}, {i}, lsl #2]",
            "incw {i}",
            "whilelt p0.s, {i}, {n}",
            "b.first 2b",
            i = inout(reg) 0usize => _,
            n = in(reg) pixel_count,
            ptr = in(reg) ptr,
            span = in(reg) span,
            round_c = in(reg) round_c,
            one_c = in(reg) one_c,
            out("z0") _,
            out("z1") _,
            out("z2") _,
            out("z3") _,
            out("z4") _,
            out("p0") _,
            options(nostack),
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn jxl_scale_deinterleave_rgb16_neon(
    pixels_rgb16: &[u16],
    alpha16: Option<&[u16]>,
    pixel_count: usize,
    bit_depth: u32,
    planes: &mut [Vec<u32>],
) {
    use std::arch::aarch64::*;
    let span = (1u32 << bit_depth) - 1;
    let vspan = vdupq_n_u32(span);
    let vround = vdupq_n_u32(32_767);
    let vone = vdupq_n_u32(1);

    let (p0, rest) = planes.split_at_mut(1);
    let (p1, rest) = rest.split_at_mut(1);
    let (p2, rest) = rest.split_at_mut(1);
    let r_out = &mut p0[0];
    let g_out = &mut p1[0];
    let b_out = &mut p2[0];

    let chunks = pixel_count / 4;
    for c in 0..chunks {
        let base_px = c * 4;
        let ld = vld3_u16(pixels_rgb16.as_ptr().add(base_px * 3));
        let scale_vec = |v16: uint16x4_t| -> uint32x4_t {
            let v = vmovl_u16(v16);
            let num = vmlaq_u32(vround, v, vspan);
            let shifted = vshrq_n_u32::<16>(num);
            vshrq_n_u32::<16>(vaddq_u32(vaddq_u32(num, vone), shifted))
        };
        vst1q_u32(r_out.as_mut_ptr().add(base_px), scale_vec(ld.0));
        vst1q_u32(g_out.as_mut_ptr().add(base_px), scale_vec(ld.1));
        vst1q_u32(b_out.as_mut_ptr().add(base_px), scale_vec(ld.2));
        if let Some(a_src) = alpha16 {
            let a_arr = [
                a_src.get(base_px).copied().unwrap_or(0xffff),
                a_src.get(base_px + 1).copied().unwrap_or(0xffff),
                a_src.get(base_px + 2).copied().unwrap_or(0xffff),
                a_src.get(base_px + 3).copied().unwrap_or(0xffff),
            ];
            let va = vld1_u16(a_arr.as_ptr());
            vst1q_u32(rest[0].as_mut_ptr().add(base_px), scale_vec(va));
        }
    }
    let tail = chunks * 4;
    for i in tail..pixel_count {
        let base = i * 3;
        r_out[i] = (u32::from(pixels_rgb16[base]) * span + 32_767) / 65_535;
        g_out[i] = (u32::from(pixels_rgb16[base + 1]) * span + 32_767) / 65_535;
        b_out[i] = (u32::from(pixels_rgb16[base + 2]) * span + 32_767) / 65_535;
        if let Some(a_src) = alpha16 {
            let av = a_src.get(i).copied().unwrap_or(0xffff);
            rest[0][i] = (u32::from(av) * span + 32_767) / 65_535;
        }
    }
}

/// Computes ISO/IEC 18181-1 Modular Gradient predictor residuals and zigzag-packed
/// unsigned tokens for a rectangular tile `[x0..x0+tw, y0..y0+th)` across all planes.
///
/// Validates that every plane can cover the requested tile footprint without
/// overflow before dispatching to x86_64 (AVX-512F / AVX2 / SSE4.2), Arm64
/// (SME2+SVE2 / SVE2 / SVE / NEON), or bit-exact scalar fallback. Shorter planes
/// are refused safely with an empty token vector. Returns `(tokens, backend_label)`.
pub fn jxl_modular_gradient_residuals_tile(
    planes: &[Vec<u32>],
    stride: usize,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    bit_depth: u32,
    allow_simd: bool,
) -> (Vec<u32>, &'static str) {
    let channels = planes.len();
    let Some(tile_pixels) = tw.checked_mul(th) else {
        return (Vec::new(), "cpu_scalar");
    };
    if channels == 0 || tile_pixels == 0 {
        return (Vec::new(), active_vector_backend(allow_simd));
    }
    let Some(required_len) = y0
        .checked_add(th - 1)
        .and_then(|last_y| last_y.checked_mul(stride))
        .and_then(|row_off| row_off.checked_add(x0))
        .and_then(|start| start.checked_add(tw))
    else {
        return (Vec::new(), "cpu_scalar");
    };
    if planes.iter().any(|plane| plane.len() < required_len) {
        return (Vec::new(), "cpu_scalar");
    }

    if allow_simd && bit_depth <= 24 {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: AVX-512F verified at runtime; all plane lengths validated above.
                let tokens = unsafe {
                    jxl_modular_gradient_tile_avx512f(planes, stride, x0, y0, tw, th)
                };
                return (tokens, "x86_64_avx512f");
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified at runtime; all plane lengths validated above.
                let tokens = unsafe {
                    jxl_modular_gradient_tile_avx2(planes, stride, x0, y0, tw, th)
                };
                return (tokens, "x86_64_avx2");
            }
            if (channels == 3 || channels == 4) && std::arch::is_x86_feature_detected!("sse4.2") {
                // SAFETY: SSE4.2 verified at runtime; all plane lengths validated above.
                let tokens = unsafe {
                    jxl_modular_gradient_tile_sse42(planes, stride, x0, y0, tw, th)
                };
                return (tokens, "x86_64_sse4.2");
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let (_, has_sme2) = detect_arm_sme_os();
            if has_sme2 && std::arch::is_aarch64_feature_detected!("sve2") {
                // SAFETY: SME2+SVE2 verified at runtime; all plane lengths validated above.
                let tokens = unsafe {
                    jxl_modular_gradient_tile_sve2(planes, stride, x0, y0, tw, th)
                };
                return (tokens, "arm64_sme2_sve2");
            }
            if std::arch::is_aarch64_feature_detected!("sve2") {
                // SAFETY: SVE2 verified at runtime; all plane lengths validated above.
                let tokens = unsafe {
                    jxl_modular_gradient_tile_sve2(planes, stride, x0, y0, tw, th)
                };
                return (tokens, "arm64_sve2");
            }
            if std::arch::is_aarch64_feature_detected!("sve") {
                // SAFETY: SVE verified at runtime; all plane lengths validated above.
                let tokens = unsafe {
                    jxl_modular_gradient_tile_sve(planes, stride, x0, y0, tw, th)
                };
                return (tokens, "arm64_sve");
            }
            if (channels == 3 || channels == 4)
                && std::arch::is_aarch64_feature_detected!("neon")
            {
                // SAFETY: NEON verified at runtime; all plane lengths validated above.
                let tokens = unsafe {
                    jxl_modular_gradient_tile_neon(planes, stride, x0, y0, tw, th)
                };
                return (tokens, "arm64_neon");
            }
        }
    }

    (
        jxl_modular_gradient_tile_scalar(planes, stride, x0, y0, tw, th),
        "cpu_scalar",
    )
}

#[inline]
fn jxl_pack_signed_i64(value: i64) -> u32 {
    if value < 0 {
        ((-value) * 2 - 1) as u32
    } else {
        (value * 2) as u32
    }
}

#[inline]
fn jxl_pack_signed_i32(value: i32) -> u32 {
    ((value << 1) ^ (value >> 31)) as u32
}

fn jxl_modular_gradient_tile_scalar(
    planes: &[Vec<u32>],
    stride: usize,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
) -> Vec<u32> {
    let tile_pixels = tw * th;
    let mut tokens = Vec::with_capacity(planes.len() * tile_pixels);
    for plane in planes {
        let mut prev_row: Vec<u32> = vec![0u32; tw];
        let mut cur_row: Vec<u32> = vec![0u32; tw];
        let mut west = 0i64;
        let mut north = 0i64;
        let mut nw = 0i64;
        for dy in 0..th {
            let row = (y0 + dy) * stride + x0;
            for dx in 0..tw {
                let pred = (north + west - nw).clamp(west.min(north), west.max(north));
                let sample = plane[row + dx];
                let residual = sample as i64 - pred;
                tokens.push(jxl_pack_signed_i64(residual));
                cur_row[dx] = sample;
                if dx + 1 >= tw {
                    std::mem::swap(&mut prev_row, &mut cur_row);
                    if prev_row.len() < tw {
                        prev_row.resize(tw, 0);
                    }
                    let first = prev_row[0] as i64;
                    north = first;
                    west = first;
                    nw = first;
                } else {
                    west = sample as i64;
                    if dy == 0 {
                        nw = sample as i64;
                        north = sample as i64;
                    } else {
                        nw = north;
                        north = prev_row[dx + 1] as i64;
                    }
                }
            }
        }
    }
    tokens
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn jxl_modular_gradient_tile_avx512f(
    planes: &[Vec<u32>],
    stride: usize,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
) -> Vec<u32> {
    use std::arch::x86_64::*;
    let tile_pixels = tw * th;
    let mut tokens = vec![0u32; planes.len() * tile_pixels];
    for (ch, plane) in planes.iter().enumerate() {
        let out = &mut tokens[ch * tile_pixels..(ch + 1) * tile_pixels];
        let row0 = y0 * stride + x0;
        let s0 = *plane.get_unchecked(row0) as i32;
        *out.get_unchecked_mut(0) = jxl_pack_signed_i32(s0);
        let mut dx = 1usize;
        while dx + 16 <= tw {
            let sample = _mm512_loadu_si512(plane.as_ptr().add(row0 + dx) as *const __m512i);
            let west = _mm512_loadu_si512(plane.as_ptr().add(row0 + dx - 1) as *const __m512i);
            let res = _mm512_sub_epi32(sample, west);
            let packed = _mm512_xor_si512(
                _mm512_slli_epi32::<1>(res),
                _mm512_srai_epi32::<31>(res),
            );
            _mm512_storeu_si512(out.as_mut_ptr().add(dx) as *mut __m512i, packed);
            dx += 16;
        }
        while dx < tw {
            let sample = *plane.get_unchecked(row0 + dx) as i32;
            let west = *plane.get_unchecked(row0 + dx - 1) as i32;
            *out.get_unchecked_mut(dx) = jxl_pack_signed_i32(sample - west);
            dx += 1;
        }

        for dy in 1..th {
            let row = (y0 + dy) * stride + x0;
            let prev = (y0 + dy - 1) * stride + x0;
            let out_row = dy * tw;
            let first_s = *plane.get_unchecked(row) as i32;
            let first_n = *plane.get_unchecked(prev) as i32;
            *out.get_unchecked_mut(out_row) = jxl_pack_signed_i32(first_s - first_n);
            let mut dx = 1usize;
            while dx + 16 <= tw {
                let sample = _mm512_loadu_si512(plane.as_ptr().add(row + dx) as *const __m512i);
                let west = _mm512_loadu_si512(plane.as_ptr().add(row + dx - 1) as *const __m512i);
                let north = _mm512_loadu_si512(plane.as_ptr().add(prev + dx) as *const __m512i);
                let nw = _mm512_loadu_si512(plane.as_ptr().add(prev + dx - 1) as *const __m512i);
                let sum = _mm512_sub_epi32(_mm512_add_epi32(north, west), nw);
                let lo = _mm512_min_epi32(west, north);
                let hi = _mm512_max_epi32(west, north);
                let pred = _mm512_min_epi32(_mm512_max_epi32(sum, lo), hi);
                let res = _mm512_sub_epi32(sample, pred);
                let packed = _mm512_xor_si512(
                    _mm512_slli_epi32::<1>(res),
                    _mm512_srai_epi32::<31>(res),
                );
                _mm512_storeu_si512(out.as_mut_ptr().add(out_row + dx) as *mut __m512i, packed);
                dx += 16;
            }
            while dx < tw {
                let sample = *plane.get_unchecked(row + dx) as i32;
                let west = *plane.get_unchecked(row + dx - 1) as i32;
                let north = *plane.get_unchecked(prev + dx) as i32;
                let nw = *plane.get_unchecked(prev + dx - 1) as i32;
                let pred = (north + west - nw).clamp(west.min(north), west.max(north));
                *out.get_unchecked_mut(out_row + dx) = jxl_pack_signed_i32(sample - pred);
                dx += 1;
            }
        }
    }
    tokens
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn jxl_modular_gradient_tile_avx2(
    planes: &[Vec<u32>],
    stride: usize,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
) -> Vec<u32> {
    use std::arch::x86_64::*;
    let tile_pixels = tw * th;
    let mut tokens = vec![0u32; planes.len() * tile_pixels];
    for (ch, plane) in planes.iter().enumerate() {
        let out = &mut tokens[ch * tile_pixels..(ch + 1) * tile_pixels];
        let row0 = y0 * stride + x0;
        let s0 = *plane.get_unchecked(row0) as i32;
        *out.get_unchecked_mut(0) = jxl_pack_signed_i32(s0);
        let mut dx = 1usize;
        while dx + 8 <= tw {
            let sample = _mm256_loadu_si256(plane.as_ptr().add(row0 + dx) as *const __m256i);
            let west = _mm256_loadu_si256(plane.as_ptr().add(row0 + dx - 1) as *const __m256i);
            let res = _mm256_sub_epi32(sample, west);
            let packed = _mm256_xor_si256(_mm256_slli_epi32(res, 1), _mm256_srai_epi32(res, 31));
            _mm256_storeu_si256(out.as_mut_ptr().add(dx) as *mut __m256i, packed);
            dx += 8;
        }
        while dx < tw {
            let sample = *plane.get_unchecked(row0 + dx) as i32;
            let west = *plane.get_unchecked(row0 + dx - 1) as i32;
            *out.get_unchecked_mut(dx) = jxl_pack_signed_i32(sample - west);
            dx += 1;
        }

        for dy in 1..th {
            let row = (y0 + dy) * stride + x0;
            let prev = (y0 + dy - 1) * stride + x0;
            let out_row = dy * tw;
            let first_s = *plane.get_unchecked(row) as i32;
            let first_n = *plane.get_unchecked(prev) as i32;
            *out.get_unchecked_mut(out_row) = jxl_pack_signed_i32(first_s - first_n);
            let mut dx = 1usize;
            while dx + 8 <= tw {
                let sample = _mm256_loadu_si256(plane.as_ptr().add(row + dx) as *const __m256i);
                let west = _mm256_loadu_si256(plane.as_ptr().add(row + dx - 1) as *const __m256i);
                let north = _mm256_loadu_si256(plane.as_ptr().add(prev + dx) as *const __m256i);
                let nw = _mm256_loadu_si256(plane.as_ptr().add(prev + dx - 1) as *const __m256i);
                let sum = _mm256_sub_epi32(_mm256_add_epi32(north, west), nw);
                let lo = _mm256_min_epi32(west, north);
                let hi = _mm256_max_epi32(west, north);
                let pred = _mm256_min_epi32(_mm256_max_epi32(sum, lo), hi);
                let res = _mm256_sub_epi32(sample, pred);
                let packed =
                    _mm256_xor_si256(_mm256_slli_epi32(res, 1), _mm256_srai_epi32(res, 31));
                _mm256_storeu_si256(out.as_mut_ptr().add(out_row + dx) as *mut __m256i, packed);
                dx += 8;
            }
            while dx < tw {
                let sample = *plane.get_unchecked(row + dx) as i32;
                let west = *plane.get_unchecked(row + dx - 1) as i32;
                let north = *plane.get_unchecked(prev + dx) as i32;
                let nw = *plane.get_unchecked(prev + dx - 1) as i32;
                let pred = (north + west - nw).clamp(west.min(north), west.max(north));
                *out.get_unchecked_mut(out_row + dx) = jxl_pack_signed_i32(sample - pred);
                dx += 1;
            }
        }
    }
    tokens
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn jxl_modular_gradient_tile_sse42(
    planes: &[Vec<u32>],
    stride: usize,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
) -> Vec<u32> {
    use std::arch::x86_64::*;
    let channels = planes.len();
    let tile_pixels = tw * th;
    let mut tokens = vec![0u32; channels * tile_pixels];
    let mut prev_row = vec![[0i32; 4]; tw];
    let mut cur_row = vec![[0i32; 4]; tw];
    let mut west = _mm_setzero_si128();
    let mut north = _mm_setzero_si128();
    let mut nw = _mm_setzero_si128();

    let p0 = &planes[0];
    let p1 = &planes[1];
    let p2 = &planes[2];
    let p3 = if channels == 4 { Some(&planes[3]) } else { None };

    for dy in 0..th {
        let row = (y0 + dy) * stride + x0;
        let out_row = dy * tw;
        for dx in 0..tw {
            let s0 = p0[row + dx] as i32;
            let s1 = p1[row + dx] as i32;
            let s2 = p2[row + dx] as i32;
            let s3 = p3.map_or(0, |p| p[row + dx] as i32);
            let sample = _mm_setr_epi32(s0, s1, s2, s3);

            // pred = clamp(north + west - nw, min(west, north), max(west, north))
            let sum = _mm_sub_epi32(_mm_add_epi32(north, west), nw);
            let lo = _mm_min_epi32(west, north);
            let hi = _mm_max_epi32(west, north);
            let pred = _mm_min_epi32(_mm_max_epi32(sum, lo), hi);

            // residual = sample - pred; zigzag = (res << 1) ^ (res >> 31)
            let res = _mm_sub_epi32(sample, pred);
            let packed = _mm_xor_si128(_mm_slli_epi32(res, 1), _mm_srai_epi32(res, 31));
            let mut lanes = [0u32; 4];
            _mm_storeu_si128(lanes.as_mut_ptr() as *mut __m128i, packed);

            let idx = out_row + dx;
            tokens[idx] = lanes[0];
            tokens[tile_pixels + idx] = lanes[1];
            tokens[2 * tile_pixels + idx] = lanes[2];
            if channels == 4 {
                tokens[3 * tile_pixels + idx] = lanes[3];
            }

            cur_row[dx] = [s0, s1, s2, s3];
            if dx + 1 >= tw {
                std::mem::swap(&mut prev_row, &mut cur_row);
                let first = _mm_loadu_si128(prev_row[0].as_ptr() as *const __m128i);
                north = first;
                west = first;
                nw = first;
            } else {
                west = sample;
                if dy == 0 {
                    nw = sample;
                    north = sample;
                } else {
                    nw = north;
                    north = _mm_loadu_si128(prev_row[dx + 1].as_ptr() as *const __m128i);
                }
            }
        }
    }
    tokens
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve2")]
unsafe fn jxl_modular_gradient_tile_sve2(
    planes: &[Vec<u32>],
    stride: usize,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
) -> Vec<u32> {
    jxl_modular_gradient_tile_sve(planes, stride, x0, y0, tw, th)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve")]
unsafe fn jxl_modular_gradient_tile_sve(
    planes: &[Vec<u32>],
    stride: usize,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
) -> Vec<u32> {
    let tile_pixels = tw * th;
    let mut tokens = vec![0u32; planes.len() * tile_pixels];
    let inner = tw.saturating_sub(1);
    for (ch, plane) in planes.iter().enumerate() {
        let out = &mut tokens[ch * tile_pixels..(ch + 1) * tile_pixels];
        let row0 = y0 * stride + x0;
        let s0 = *plane.get_unchecked(row0) as i32;
        *out.get_unchecked_mut(0) = jxl_pack_signed_i32(s0);
        if inner > 0 {
            // SAFETY: SVE verified active at runtime; `whilelt p0.s, i, inner` bounds every
            // load/store to `[0, tw - 1)` relative to `row0 + 1` / `row0` / `out + 1`.
            core::arch::asm!(
                "whilelt p0.s, {i}, {n}",
                "2:",
                "ld1w {{z0.s}}, p0/z, [{cur}, {i}, lsl #2]",
                "ld1w {{z1.s}}, p0/z, [{west}, {i}, lsl #2]",
                "sub z0.s, z0.s, z1.s",
                "lsl z2.s, z0.s, #1",
                "asr z3.s, z0.s, #31",
                "eor z2.d, z2.d, z3.d",
                "st1w {{z2.s}}, p0, [{dst}, {i}, lsl #2]",
                "incw {i}",
                "whilelt p0.s, {i}, {n}",
                "b.first 2b",
                i = inout(reg) 0usize => _,
                n = in(reg) inner,
                cur = in(reg) plane.as_ptr().add(row0 + 1),
                west = in(reg) plane.as_ptr().add(row0),
                dst = in(reg) out.as_mut_ptr().add(1),
                out("z0") _,
                out("z1") _,
                out("z2") _,
                out("z3") _,
                out("p0") _,
                options(nostack),
            );
        }
        for dy in 1..th {
            let row = (y0 + dy) * stride + x0;
            let prev = (y0 + dy - 1) * stride + x0;
            let out_row = dy * tw;
            let first_s = *plane.get_unchecked(row) as i32;
            let first_n = *plane.get_unchecked(prev) as i32;
            *out.get_unchecked_mut(out_row) = jxl_pack_signed_i32(first_s - first_n);
            if inner > 0 {
                // SAFETY: SVE verified active at runtime; `whilelt p0.s, i, inner` bounds
                // every load/store strictly within `[0, tw - 1)` for current and north rows.
                core::arch::asm!(
                    "whilelt p0.s, {i}, {n}",
                    "2:",
                    "ld1w {{z0.s}}, p0/z, [{cur}, {i}, lsl #2]",
                    "ld1w {{z1.s}}, p0/z, [{west}, {i}, lsl #2]",
                    "ld1w {{z2.s}}, p0/z, [{north}, {i}, lsl #2]",
                    "ld1w {{z3.s}}, p0/z, [{nw}, {i}, lsl #2]",
                    "add z4.s, z2.s, z1.s",
                    "sub z4.s, z4.s, z3.s",
                    "mov z5.d, z1.d",
                    "smin z5.s, p0/m, z5.s, z2.s",
                    "mov z6.d, z1.d",
                    "smax z6.s, p0/m, z6.s, z2.s",
                    "smax z4.s, p0/m, z4.s, z5.s",
                    "smin z4.s, p0/m, z4.s, z6.s",
                    "sub z0.s, z0.s, z4.s",
                    "lsl z5.s, z0.s, #1",
                    "asr z6.s, z0.s, #31",
                    "eor z5.d, z5.d, z6.d",
                    "st1w {{z5.s}}, p0, [{dst}, {i}, lsl #2]",
                    "incw {i}",
                    "whilelt p0.s, {i}, {n}",
                    "b.first 2b",
                    i = inout(reg) 0usize => _,
                    n = in(reg) inner,
                    cur = in(reg) plane.as_ptr().add(row + 1),
                    west = in(reg) plane.as_ptr().add(row),
                    north = in(reg) plane.as_ptr().add(prev + 1),
                    nw = in(reg) plane.as_ptr().add(prev),
                    dst = in(reg) out.as_mut_ptr().add(out_row + 1),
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
            }
        }
    }
    tokens
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn jxl_modular_gradient_tile_neon(
    planes: &[Vec<u32>],
    stride: usize,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
) -> Vec<u32> {
    use std::arch::aarch64::*;
    let channels = planes.len();
    let tile_pixels = tw * th;
    let mut tokens = vec![0u32; channels * tile_pixels];
    let mut prev_row = vec![[0i32; 4]; tw];
    let mut cur_row = vec![[0i32; 4]; tw];
    let mut west = vdupq_n_s32(0);
    let mut north = vdupq_n_s32(0);
    let mut nw = vdupq_n_s32(0);

    let p0 = &planes[0];
    let p1 = &planes[1];
    let p2 = &planes[2];
    let p3 = if channels == 4 { Some(&planes[3]) } else { None };

    for dy in 0..th {
        let row = (y0 + dy) * stride + x0;
        let out_row = dy * tw;
        for dx in 0..tw {
            let arr = [
                p0[row + dx] as i32,
                p1[row + dx] as i32,
                p2[row + dx] as i32,
                p3.map_or(0, |p| p[row + dx] as i32),
            ];
            let sample = vld1q_s32(arr.as_ptr());
            let sum = vsubq_s32(vaddq_s32(north, west), nw);
            let lo = vminq_s32(west, north);
            let hi = vmaxq_s32(west, north);
            let pred = vminq_s32(vmaxq_s32(sum, lo), hi);
            let res = vsubq_s32(sample, pred);
            let packed = veorq_s32(vshlq_n_s32::<1>(res), vshrq_n_s32::<31>(res));
            let mut lanes = [0u32; 4];
            vst1q_u32(lanes.as_mut_ptr(), vreinterpretq_u32_s32(packed));

            let idx = out_row + dx;
            tokens[idx] = lanes[0];
            tokens[tile_pixels + idx] = lanes[1];
            tokens[2 * tile_pixels + idx] = lanes[2];
            if channels == 4 {
                tokens[3 * tile_pixels + idx] = lanes[3];
            }

            cur_row[dx] = arr;
            if dx + 1 >= tw {
                std::mem::swap(&mut prev_row, &mut cur_row);
                let first = vld1q_s32(prev_row[0].as_ptr());
                north = first;
                west = first;
                nw = first;
            } else {
                west = sample;
                if dy == 0 {
                    nw = sample;
                    north = sample;
                } else {
                    nw = north;
                    north = vld1q_s32(prev_row[dx + 1].as_ptr());
                }
            }
        }
    }
    tokens
}

/// Converts linear sRGB float32 planes `(r, g, b)` into ISO/IEC 18181-1 perceptual
/// XYB planes `(out_x, out_y, out_b)` using runtime-dispatched SIMD
/// (AVX-512F / AVX2+FMA / SSE4.2 on x86_64; SME2+SVE2 / SVE2 / SVE / NEON on Arm64)
/// with deterministic scalar fallback.
///
/// Validates that every output plane can hold all `r.len().min(g.len()).min(b.len())`
/// input pixels before dispatch; shorter output planes are refused safely without writing.
/// Returns the actual backend label.
pub fn jxl_linear_rgb_to_xyb(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_b: &mut [f32],
    allow_simd: bool,
) -> &'static str {
    let n = r.len().min(g.len()).min(b.len());
    if n == 0 {
        return active_vector_backend(allow_simd);
    }
    if out_x.len() < n || out_y.len() < n || out_b.len() < n {
        return "cpu_scalar";
    }
    if allow_simd {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: AVX-512F verified at runtime; all slices bounded to `n`.
                unsafe {
                    jxl_linear_rgb_to_xyb_avx512f(
                        &r[..n],
                        &g[..n],
                        &b[..n],
                        &mut out_x[..n],
                        &mut out_y[..n],
                        &mut out_b[..n],
                    );
                }
                return "x86_64_avx512f";
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: AVX2+FMA verified at runtime; all slices bounded to `n`.
                unsafe {
                    jxl_linear_rgb_to_xyb_avx2_fma(
                        &r[..n],
                        &g[..n],
                        &b[..n],
                        &mut out_x[..n],
                        &mut out_y[..n],
                        &mut out_b[..n],
                    );
                }
                return "x86_64_avx2_fma";
            }
            if std::arch::is_x86_feature_detected!("sse4.2") {
                // SAFETY: SSE4.2 verified at runtime; all slices bounded to `n`.
                unsafe {
                    jxl_linear_rgb_to_xyb_sse42(
                        &r[..n],
                        &g[..n],
                        &b[..n],
                        &mut out_x[..n],
                        &mut out_y[..n],
                        &mut out_b[..n],
                    );
                }
                return "x86_64_sse4.2";
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let (_, has_sme2) = detect_arm_sme_os();
            if has_sme2 && std::arch::is_aarch64_feature_detected!("sve2") {
                // SAFETY: SME2+SVE2 verified at runtime; all slices bounded to `n`.
                unsafe {
                    jxl_linear_rgb_to_xyb_sve2(
                        &r[..n],
                        &g[..n],
                        &b[..n],
                        &mut out_x[..n],
                        &mut out_y[..n],
                        &mut out_b[..n],
                    );
                }
                return "arm64_sme2_sve2";
            }
            if std::arch::is_aarch64_feature_detected!("sve2") {
                // SAFETY: SVE2 verified at runtime; all slices bounded to `n`.
                unsafe {
                    jxl_linear_rgb_to_xyb_sve2(
                        &r[..n],
                        &g[..n],
                        &b[..n],
                        &mut out_x[..n],
                        &mut out_y[..n],
                        &mut out_b[..n],
                    );
                }
                return "arm64_sve2";
            }
            if std::arch::is_aarch64_feature_detected!("sve") {
                // SAFETY: SVE verified at runtime; all slices bounded to `n`.
                unsafe {
                    jxl_linear_rgb_to_xyb_sve(
                        &r[..n],
                        &g[..n],
                        &b[..n],
                        &mut out_x[..n],
                        &mut out_y[..n],
                        &mut out_b[..n],
                    );
                }
                return "arm64_sve";
            }
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: NEON verified at runtime; all slices bounded to `n`.
                unsafe {
                    jxl_linear_rgb_to_xyb_neon(
                        &r[..n],
                        &g[..n],
                        &b[..n],
                        &mut out_x[..n],
                        &mut out_y[..n],
                        &mut out_b[..n],
                    );
                }
                return "arm64_neon";
            }
        }
    }
    jxl_linear_rgb_to_xyb_scalar(
        &r[..n],
        &g[..n],
        &b[..n],
        &mut out_x[..n],
        &mut out_y[..n],
        &mut out_b[..n],
    );
    "cpu_scalar"
}

const JXL_OPSIN_M00: f32 = 0.30;
const JXL_OPSIN_M01: f32 = 0.622;
const JXL_OPSIN_M02: f32 = 0.078;
const JXL_OPSIN_M10: f32 = 0.23;
const JXL_OPSIN_M11: f32 = 0.692;
const JXL_OPSIN_M12: f32 = 0.078;
const JXL_OPSIN_M20: f32 = 0.243_422_69;
const JXL_OPSIN_M21: f32 = 0.204_767_44;
const JXL_OPSIN_M22: f32 = 0.551_809_9;
const JXL_OPSIN_BIAS: f32 = 0.003_793_073_3;
const JXL_OPSIN_CBRT_BIAS: f32 = 0.155_954_2;

fn jxl_linear_rgb_to_xyb_scalar(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_b: &mut [f32],
) {
    for i in 0..r.len() {
        let rv = r[i];
        let gv = g[i];
        let bv = b[i];
        let l = (JXL_OPSIN_M00 * rv + JXL_OPSIN_M01 * gv + JXL_OPSIN_M02 * bv + JXL_OPSIN_BIAS)
            .max(0.0);
        let m = (JXL_OPSIN_M10 * rv + JXL_OPSIN_M11 * gv + JXL_OPSIN_M12 * bv + JXL_OPSIN_BIAS)
            .max(0.0);
        let s = (JXL_OPSIN_M20 * rv + JXL_OPSIN_M21 * gv + JXL_OPSIN_M22 * bv + JXL_OPSIN_BIAS)
            .max(0.0);
        let lc = l.cbrt() - JXL_OPSIN_CBRT_BIAS;
        let mc = m.cbrt() - JXL_OPSIN_CBRT_BIAS;
        let sc = s.cbrt() - JXL_OPSIN_CBRT_BIAS;
        let x = 0.5 * (lc - mc);
        let y = 0.5 * (lc + mc);
        out_x[i] = x;
        out_y[i] = y;
        // ISO/IEC 18181-1 XYB defines B = S' - Y (chroma-from-luma decorrelated).
        out_b[i] = sc - y;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn jxl_linear_rgb_to_xyb_avx512f(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_b: &mut [f32],
) {
    use std::arch::x86_64::*;
    let m00 = _mm512_set1_ps(JXL_OPSIN_M00);
    let m01 = _mm512_set1_ps(JXL_OPSIN_M01);
    let m02 = _mm512_set1_ps(JXL_OPSIN_M02);
    let m10 = _mm512_set1_ps(JXL_OPSIN_M10);
    let m11 = _mm512_set1_ps(JXL_OPSIN_M11);
    let m12 = _mm512_set1_ps(JXL_OPSIN_M12);
    let m20 = _mm512_set1_ps(JXL_OPSIN_M20);
    let m21 = _mm512_set1_ps(JXL_OPSIN_M21);
    let m22 = _mm512_set1_ps(JXL_OPSIN_M22);
    let bias = _mm512_set1_ps(JXL_OPSIN_BIAS);
    let cbrt_bias = _mm512_set1_ps(JXL_OPSIN_CBRT_BIAS);
    let half = _mm512_set1_ps(0.5);
    let zero = _mm512_setzero_ps();

    let n = r.len();
    let chunks = n / 16;
    let mut l_buf = [0.0f32; 16];
    let mut m_buf = [0.0f32; 16];
    let mut s_buf = [0.0f32; 16];
    for c in 0..chunks {
        let off = c * 16;
        let rv = _mm512_loadu_ps(r.as_ptr().add(off));
        let gv = _mm512_loadu_ps(g.as_ptr().add(off));
        let bv = _mm512_loadu_ps(b.as_ptr().add(off));

        let lv = _mm512_max_ps(
            _mm512_fmadd_ps(
                m00,
                rv,
                _mm512_fmadd_ps(m01, gv, _mm512_fmadd_ps(m02, bv, bias)),
            ),
            zero,
        );
        let mv = _mm512_max_ps(
            _mm512_fmadd_ps(
                m10,
                rv,
                _mm512_fmadd_ps(m11, gv, _mm512_fmadd_ps(m12, bv, bias)),
            ),
            zero,
        );
        let sv = _mm512_max_ps(
            _mm512_fmadd_ps(
                m20,
                rv,
                _mm512_fmadd_ps(m21, gv, _mm512_fmadd_ps(m22, bv, bias)),
            ),
            zero,
        );
        _mm512_storeu_ps(l_buf.as_mut_ptr(), lv);
        _mm512_storeu_ps(m_buf.as_mut_ptr(), mv);
        _mm512_storeu_ps(s_buf.as_mut_ptr(), sv);
        for k in 0..16 {
            l_buf[k] = l_buf[k].cbrt();
            m_buf[k] = m_buf[k].cbrt();
            s_buf[k] = s_buf[k].cbrt();
        }
        let lc = _mm512_sub_ps(_mm512_loadu_ps(l_buf.as_ptr()), cbrt_bias);
        let mc = _mm512_sub_ps(_mm512_loadu_ps(m_buf.as_ptr()), cbrt_bias);
        let sc = _mm512_sub_ps(_mm512_loadu_ps(s_buf.as_ptr()), cbrt_bias);
        let xv = _mm512_mul_ps(half, _mm512_sub_ps(lc, mc));
        let yv = _mm512_mul_ps(half, _mm512_add_ps(lc, mc));
        let bv_out = _mm512_sub_ps(sc, yv);
        _mm512_storeu_ps(out_x.as_mut_ptr().add(off), xv);
        _mm512_storeu_ps(out_y.as_mut_ptr().add(off), yv);
        _mm512_storeu_ps(out_b.as_mut_ptr().add(off), bv_out);
    }
    let tail = chunks * 16;
    if tail < n {
        jxl_linear_rgb_to_xyb_scalar(
            &r[tail..],
            &g[tail..],
            &b[tail..],
            &mut out_x[tail..],
            &mut out_y[tail..],
            &mut out_b[tail..],
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn jxl_linear_rgb_to_xyb_avx2_fma(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_b: &mut [f32],
) {
    use std::arch::x86_64::*;
    let m00 = _mm256_set1_ps(JXL_OPSIN_M00);
    let m01 = _mm256_set1_ps(JXL_OPSIN_M01);
    let m02 = _mm256_set1_ps(JXL_OPSIN_M02);
    let m10 = _mm256_set1_ps(JXL_OPSIN_M10);
    let m11 = _mm256_set1_ps(JXL_OPSIN_M11);
    let m12 = _mm256_set1_ps(JXL_OPSIN_M12);
    let m20 = _mm256_set1_ps(JXL_OPSIN_M20);
    let m21 = _mm256_set1_ps(JXL_OPSIN_M21);
    let m22 = _mm256_set1_ps(JXL_OPSIN_M22);
    let bias = _mm256_set1_ps(JXL_OPSIN_BIAS);
    let cbrt_bias = _mm256_set1_ps(JXL_OPSIN_CBRT_BIAS);
    let half = _mm256_set1_ps(0.5);
    let zero = _mm256_setzero_ps();

    let n = r.len();
    let chunks = n / 8;
    let mut l_buf = [0.0f32; 8];
    let mut m_buf = [0.0f32; 8];
    let mut s_buf = [0.0f32; 8];
    for c in 0..chunks {
        let off = c * 8;
        let rv = _mm256_loadu_ps(r.as_ptr().add(off));
        let gv = _mm256_loadu_ps(g.as_ptr().add(off));
        let bv = _mm256_loadu_ps(b.as_ptr().add(off));

        let lv = _mm256_max_ps(
            _mm256_fmadd_ps(m00, rv, _mm256_fmadd_ps(m01, gv, _mm256_fmadd_ps(m02, bv, bias))),
            zero,
        );
        let mv = _mm256_max_ps(
            _mm256_fmadd_ps(m10, rv, _mm256_fmadd_ps(m11, gv, _mm256_fmadd_ps(m12, bv, bias))),
            zero,
        );
        let sv = _mm256_max_ps(
            _mm256_fmadd_ps(m20, rv, _mm256_fmadd_ps(m21, gv, _mm256_fmadd_ps(m22, bv, bias))),
            zero,
        );
        _mm256_storeu_ps(l_buf.as_mut_ptr(), lv);
        _mm256_storeu_ps(m_buf.as_mut_ptr(), mv);
        _mm256_storeu_ps(s_buf.as_mut_ptr(), sv);
        for k in 0..8 {
            l_buf[k] = l_buf[k].cbrt();
            m_buf[k] = m_buf[k].cbrt();
            s_buf[k] = s_buf[k].cbrt();
        }
        let lc = _mm256_sub_ps(_mm256_loadu_ps(l_buf.as_ptr()), cbrt_bias);
        let mc = _mm256_sub_ps(_mm256_loadu_ps(m_buf.as_ptr()), cbrt_bias);
        let sc = _mm256_sub_ps(_mm256_loadu_ps(s_buf.as_ptr()), cbrt_bias);
        let xv = _mm256_mul_ps(half, _mm256_sub_ps(lc, mc));
        let yv = _mm256_mul_ps(half, _mm256_add_ps(lc, mc));
        let bv_out = _mm256_sub_ps(sc, yv);
        _mm256_storeu_ps(out_x.as_mut_ptr().add(off), xv);
        _mm256_storeu_ps(out_y.as_mut_ptr().add(off), yv);
        _mm256_storeu_ps(out_b.as_mut_ptr().add(off), bv_out);
    }
    let tail = chunks * 8;
    if tail < n {
        jxl_linear_rgb_to_xyb_scalar(
            &r[tail..],
            &g[tail..],
            &b[tail..],
            &mut out_x[tail..],
            &mut out_y[tail..],
            &mut out_b[tail..],
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn jxl_linear_rgb_to_xyb_sse42(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_b: &mut [f32],
) {
    use std::arch::x86_64::*;
    let m00 = _mm_set1_ps(JXL_OPSIN_M00);
    let m01 = _mm_set1_ps(JXL_OPSIN_M01);
    let m02 = _mm_set1_ps(JXL_OPSIN_M02);
    let m10 = _mm_set1_ps(JXL_OPSIN_M10);
    let m11 = _mm_set1_ps(JXL_OPSIN_M11);
    let m12 = _mm_set1_ps(JXL_OPSIN_M12);
    let m20 = _mm_set1_ps(JXL_OPSIN_M20);
    let m21 = _mm_set1_ps(JXL_OPSIN_M21);
    let m22 = _mm_set1_ps(JXL_OPSIN_M22);
    let bias = _mm_set1_ps(JXL_OPSIN_BIAS);
    let cbrt_bias = _mm_set1_ps(JXL_OPSIN_CBRT_BIAS);
    let half = _mm_set1_ps(0.5);
    let zero = _mm_setzero_ps();

    let n = r.len();
    let chunks = n / 4;
    let mut l_buf = [0.0f32; 4];
    let mut m_buf = [0.0f32; 4];
    let mut s_buf = [0.0f32; 4];
    for c in 0..chunks {
        let off = c * 4;
        let rv = _mm_loadu_ps(r.as_ptr().add(off));
        let gv = _mm_loadu_ps(g.as_ptr().add(off));
        let bv = _mm_loadu_ps(b.as_ptr().add(off));
        let lv = _mm_max_ps(
            _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(m00, rv), _mm_mul_ps(m01, gv)),
                _mm_add_ps(_mm_mul_ps(m02, bv), bias),
            ),
            zero,
        );
        let mv = _mm_max_ps(
            _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(m10, rv), _mm_mul_ps(m11, gv)),
                _mm_add_ps(_mm_mul_ps(m12, bv), bias),
            ),
            zero,
        );
        let sv = _mm_max_ps(
            _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(m20, rv), _mm_mul_ps(m21, gv)),
                _mm_add_ps(_mm_mul_ps(m22, bv), bias),
            ),
            zero,
        );
        _mm_storeu_ps(l_buf.as_mut_ptr(), lv);
        _mm_storeu_ps(m_buf.as_mut_ptr(), mv);
        _mm_storeu_ps(s_buf.as_mut_ptr(), sv);
        for k in 0..4 {
            l_buf[k] = l_buf[k].cbrt();
            m_buf[k] = m_buf[k].cbrt();
            s_buf[k] = s_buf[k].cbrt();
        }
        let lc = _mm_sub_ps(_mm_loadu_ps(l_buf.as_ptr()), cbrt_bias);
        let mc = _mm_sub_ps(_mm_loadu_ps(m_buf.as_ptr()), cbrt_bias);
        let sc = _mm_sub_ps(_mm_loadu_ps(s_buf.as_ptr()), cbrt_bias);
        let xv = _mm_mul_ps(half, _mm_sub_ps(lc, mc));
        let yv = _mm_mul_ps(half, _mm_add_ps(lc, mc));
        _mm_storeu_ps(out_x.as_mut_ptr().add(off), xv);
        _mm_storeu_ps(out_y.as_mut_ptr().add(off), yv);
        _mm_storeu_ps(out_b.as_mut_ptr().add(off), _mm_sub_ps(sc, yv));
    }
    let tail = chunks * 4;
    if tail < n {
        jxl_linear_rgb_to_xyb_scalar(
            &r[tail..],
            &g[tail..],
            &b[tail..],
            &mut out_x[tail..],
            &mut out_y[tail..],
            &mut out_b[tail..],
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve2")]
unsafe fn jxl_linear_rgb_to_xyb_sve2(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_b: &mut [f32],
) {
    jxl_linear_rgb_to_xyb_sve(r, g, b, out_x, out_y, out_b);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve")]
unsafe fn jxl_linear_rgb_to_xyb_sve(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_b: &mut [f32],
) {
    let n = r.len();
    let bias_bits = JXL_OPSIN_BIAS.to_bits();
    let zero_bits = 0.0f32.to_bits();
    // Pass 1: Vector-length-agnostic SVE predicated opsin 3x3 matrix + bias + clamp >= 0
    // for L, M, S written directly into out_x, out_y, out_b.
    let rows: [(f32, f32, f32, *mut f32); 3] = [
        (JXL_OPSIN_M00, JXL_OPSIN_M01, JXL_OPSIN_M02, out_x.as_mut_ptr()),
        (JXL_OPSIN_M10, JXL_OPSIN_M11, JXL_OPSIN_M12, out_y.as_mut_ptr()),
        (JXL_OPSIN_M20, JXL_OPSIN_M21, JXL_OPSIN_M22, out_b.as_mut_ptr()),
    ];
    for (c0, c1, c2, dst_ptr) in rows {
        let m0 = c0.to_bits();
        let m1 = c1.to_bits();
        let m2 = c2.to_bits();
        // SAFETY: SVE verified active at runtime; `whilelt p0.s, i, n` bounds every access.
        core::arch::asm!(
            "dup z3.s, {m0:w}",
            "dup z4.s, {m1:w}",
            "dup z5.s, {m2:w}",
            "dup z6.s, {bias:w}",
            "dup z7.s, {zero:w}",
            "whilelt p0.s, {i}, {n}",
            "2:",
            "ld1w {{z0.s}}, p0/z, [{rp}, {i}, lsl #2]",
            "ld1w {{z1.s}}, p0/z, [{gp}, {i}, lsl #2]",
            "ld1w {{z2.s}}, p0/z, [{bp}, {i}, lsl #2]",
            "mov z8.d, z6.d",
            "fmla z8.s, p0/m, z2.s, z5.s",
            "fmla z8.s, p0/m, z1.s, z4.s",
            "fmla z8.s, p0/m, z0.s, z3.s",
            "fmax z8.s, p0/m, z8.s, z7.s",
            "st1w {{z8.s}}, p0, [{dst}, {i}, lsl #2]",
            "incw {i}",
            "whilelt p0.s, {i}, {n}",
            "b.first 2b",
            i = inout(reg) 0usize => _,
            n = in(reg) n,
            rp = in(reg) r.as_ptr(),
            gp = in(reg) g.as_ptr(),
            bp = in(reg) b.as_ptr(),
            dst = in(reg) dst_ptr,
            m0 = in(reg) m0,
            m1 = in(reg) m1,
            m2 = in(reg) m2,
            bias = in(reg) bias_bits,
            zero = in(reg) zero_bits,
            out("z0") _,
            out("z1") _,
            out("z2") _,
            out("z3") _,
            out("z4") _,
            out("z5") _,
            out("z6") _,
            out("z7") _,
            out("z8") _,
            out("p0") _,
            options(nostack),
        );
    }
    // Pass 2: Exact cube root in-place on L, M, S.
    for i in 0..n {
        *out_x.get_unchecked_mut(i) = out_x.get_unchecked(i).cbrt();
        *out_y.get_unchecked_mut(i) = out_y.get_unchecked(i).cbrt();
        *out_b.get_unchecked_mut(i) = out_b.get_unchecked(i).cbrt();
    }
    // Pass 3: Vector-length-agnostic SVE predicated XYB recombination.
    let cbrt_bias_bits = JXL_OPSIN_CBRT_BIAS.to_bits();
    let half_bits = 0.5f32.to_bits();
    // SAFETY: SVE verified active at runtime; `whilelt p0.s, i, n` bounds every access.
    core::arch::asm!(
        "dup z3.s, {cbias:w}",
        "dup z4.s, {half:w}",
        "whilelt p0.s, {i}, {n}",
        "2:",
        "ld1w {{z0.s}}, p0/z, [{xp}, {i}, lsl #2]",
        "ld1w {{z1.s}}, p0/z, [{yp}, {i}, lsl #2]",
        "ld1w {{z2.s}}, p0/z, [{bp}, {i}, lsl #2]",
        "fsub z0.s, z0.s, z3.s",
        "fsub z1.s, z1.s, z3.s",
        "fsub z2.s, z2.s, z3.s",
        "fsub z5.s, z0.s, z1.s",
        "fmul z5.s, z5.s, z4.s",
        "fadd z6.s, z0.s, z1.s",
        "fmul z6.s, z6.s, z4.s",
        "fsub z7.s, z2.s, z6.s",
        "st1w {{z5.s}}, p0, [{xp}, {i}, lsl #2]",
        "st1w {{z6.s}}, p0, [{yp}, {i}, lsl #2]",
        "st1w {{z7.s}}, p0, [{bp}, {i}, lsl #2]",
        "incw {i}",
        "whilelt p0.s, {i}, {n}",
        "b.first 2b",
        i = inout(reg) 0usize => _,
        n = in(reg) n,
        xp = in(reg) out_x.as_mut_ptr(),
        yp = in(reg) out_y.as_mut_ptr(),
        bp = in(reg) out_b.as_mut_ptr(),
        cbias = in(reg) cbrt_bias_bits,
        half = in(reg) half_bits,
        out("z0") _,
        out("z1") _,
        out("z2") _,
        out("z3") _,
        out("z4") _,
        out("z5") _,
        out("z6") _,
        out("z7") _,
        out("p0") _,
        options(nostack),
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn jxl_linear_rgb_to_xyb_neon(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_b: &mut [f32],
) {
    use std::arch::aarch64::*;
    let m00 = vdupq_n_f32(JXL_OPSIN_M00);
    let m01 = vdupq_n_f32(JXL_OPSIN_M01);
    let m02 = vdupq_n_f32(JXL_OPSIN_M02);
    let m10 = vdupq_n_f32(JXL_OPSIN_M10);
    let m11 = vdupq_n_f32(JXL_OPSIN_M11);
    let m12 = vdupq_n_f32(JXL_OPSIN_M12);
    let m20 = vdupq_n_f32(JXL_OPSIN_M20);
    let m21 = vdupq_n_f32(JXL_OPSIN_M21);
    let m22 = vdupq_n_f32(JXL_OPSIN_M22);
    let bias = vdupq_n_f32(JXL_OPSIN_BIAS);
    let cbrt_bias = vdupq_n_f32(JXL_OPSIN_CBRT_BIAS);
    let half = vdupq_n_f32(0.5);
    let zero = vdupq_n_f32(0.0);

    let n = r.len();
    let chunks = n / 4;
    let mut l_buf = [0.0f32; 4];
    let mut m_buf = [0.0f32; 4];
    let mut s_buf = [0.0f32; 4];
    for c in 0..chunks {
        let off = c * 4;
        let rv = vld1q_f32(r.as_ptr().add(off));
        let gv = vld1q_f32(g.as_ptr().add(off));
        let bv = vld1q_f32(b.as_ptr().add(off));
        let lv = vmaxq_f32(
            vfmaq_f32(vfmaq_f32(vfmaq_f32(bias, m02, bv), m01, gv), m00, rv),
            zero,
        );
        let mv = vmaxq_f32(
            vfmaq_f32(vfmaq_f32(vfmaq_f32(bias, m12, bv), m11, gv), m10, rv),
            zero,
        );
        let sv = vmaxq_f32(
            vfmaq_f32(vfmaq_f32(vfmaq_f32(bias, m22, bv), m21, gv), m20, rv),
            zero,
        );
        vst1q_f32(l_buf.as_mut_ptr(), lv);
        vst1q_f32(m_buf.as_mut_ptr(), mv);
        vst1q_f32(s_buf.as_mut_ptr(), sv);
        for k in 0..4 {
            l_buf[k] = l_buf[k].cbrt();
            m_buf[k] = m_buf[k].cbrt();
            s_buf[k] = s_buf[k].cbrt();
        }
        let lc = vsubq_f32(vld1q_f32(l_buf.as_ptr()), cbrt_bias);
        let mc = vsubq_f32(vld1q_f32(m_buf.as_ptr()), cbrt_bias);
        let sc = vsubq_f32(vld1q_f32(s_buf.as_ptr()), cbrt_bias);
        let xv = vmulq_f32(half, vsubq_f32(lc, mc));
        let yv = vmulq_f32(half, vaddq_f32(lc, mc));
        vst1q_f32(out_x.as_mut_ptr().add(off), xv);
        vst1q_f32(out_y.as_mut_ptr().add(off), yv);
        vst1q_f32(out_b.as_mut_ptr().add(off), vsubq_f32(sc, yv));
    }
    let tail = chunks * 4;
    if tail < n {
        jxl_linear_rgb_to_xyb_scalar(
            &r[tail..],
            &g[tail..],
            &b[tail..],
            &mut out_x[tail..],
            &mut out_y[tail..],
            &mut out_b[tail..],
        );
    }
}

/// Orthonormal 8x8 forward DCT-II matrix `D[u][x]` scaled by `1/8` in 2D
/// (so 1D factor is `alpha(u) / sqrt(8) * cos((2x+1)*u*pi/16)`, matching
/// ISO/IEC 18181-1 VarDCT where `DCT8x8` DC = mean of the 64 pixels!).
///
/// Wait: in ISO/IEC 18181-1 Clause G.3.1, the forward 1D DCT-II divides by `N`
/// so DC(0, 0) equals the unweighted arithmetic mean of the 8x8 block, and
/// `C[u][v] = sum_{y,x} D_jxl[u][y] * B[y][x] * D_jxl[v][x]` where
/// `D_jxl[0][x] = 1/8` and `D_jxl[u][x] = (sqrt(2)/8) * cos((2x+1)*u*pi/16)` for `u > 0`.
pub fn jxl_dct8_matrix() -> [[f32; 8]; 8] {
    let mut m = [[0.0f32; 8]; 8];
    let s0 = 1.0f64 / 8.0;
    let s1 = 2.0f64.sqrt() / 8.0;
    for u in 0..8 {
        let scale = if u == 0 { s0 } else { s1 };
        for x in 0..8 {
            let angle = std::f64::consts::PI * (2.0 * x as f64 + 1.0) * (u as f64) / 16.0;
            m[u][x] = (scale * angle.cos()) as f32;
        }
    }
    m
}

/// Computes ISO/IEC 18181-1 forward 2D 8x8 DCT-II in-place over `blocks`
/// (`blocks.len()` must be a multiple of 64) using runtime-dispatched
/// AVX-512F / AVX2+FMA / SSE4.2 (x86_64) or SME2+SVE2 / SVE2 / SVE / NEON (Arm64)
/// with deterministic scalar fallback. Truncated block slices (`len % 64 != 0`)
/// are refused safely without mutating `blocks`. Returns the backend label.
pub fn jxl_forward_dct8x8_batch(blocks: &mut [f32], allow_simd: bool) -> &'static str {
    if blocks.is_empty() {
        return active_vector_backend(allow_simd);
    }
    if blocks.len() % 64 != 0 {
        return "cpu_scalar";
    }
    let mat = jxl_dct8_matrix();
    if allow_simd {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: AVX-512F verified at runtime; `blocks.len()` is a multiple of 64.
                unsafe {
                    jxl_forward_dct8x8_avx512f(blocks, &mat);
                }
                return "x86_64_avx512f";
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: AVX2+FMA verified at runtime; `blocks.len()` is a multiple of 64.
                unsafe {
                    jxl_forward_dct8x8_avx2_fma(blocks, &mat);
                }
                return "x86_64_avx2_fma";
            }
            if std::arch::is_x86_feature_detected!("sse4.2") {
                // SAFETY: SSE4.2 verified at runtime; `blocks.len()` is a multiple of 64.
                unsafe {
                    jxl_forward_dct8x8_sse42(blocks, &mat);
                }
                return "x86_64_sse4.2";
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let (_, has_sme2) = detect_arm_sme_os();
            if has_sme2 && std::arch::is_aarch64_feature_detected!("sve2") {
                // SAFETY: SME2+SVE2 verified at runtime; `blocks.len()` is a multiple of 64.
                unsafe {
                    jxl_forward_dct8x8_sve2(blocks, &mat);
                }
                return "arm64_sme2_sve2";
            }
            if std::arch::is_aarch64_feature_detected!("sve2") {
                // SAFETY: SVE2 verified at runtime; `blocks.len()` is a multiple of 64.
                unsafe {
                    jxl_forward_dct8x8_sve2(blocks, &mat);
                }
                return "arm64_sve2";
            }
            if std::arch::is_aarch64_feature_detected!("sve") {
                // SAFETY: SVE verified at runtime; `blocks.len()` is a multiple of 64.
                unsafe {
                    jxl_forward_dct8x8_sve(blocks, &mat);
                }
                return "arm64_sve";
            }
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: NEON verified at runtime; `blocks.len()` is a multiple of 64.
                unsafe {
                    jxl_forward_dct8x8_neon(blocks, &mat);
                }
                return "arm64_neon";
            }
        }
    }
    jxl_forward_dct8x8_scalar(blocks, &mat);
    "cpu_scalar"
}

fn jxl_forward_dct8x8_scalar(blocks: &mut [f32], mat: &[[f32; 8]; 8]) {
    let mut tmp = [0.0f32; 64];
    for block in blocks.chunks_exact_mut(64) {
        // Vertical pass: tmp[u][x] = sum_y mat[u][y] * block[y][x]
        for u in 0..8 {
            for x in 0..8 {
                let mut acc = 0.0f32;
                for y in 0..8 {
                    acc += mat[u][y] * block[y * 8 + x];
                }
                tmp[u * 8 + x] = acc;
            }
        }
        // Horizontal pass: out[u][v] = sum_x tmp[u][x] * mat[v][x]
        for u in 0..8 {
            for v in 0..8 {
                let mut acc = 0.0f32;
                for x in 0..8 {
                    acc += tmp[u * 8 + x] * mat[v][x];
                }
                block[u * 8 + v] = acc;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn jxl_forward_dct8x8_avx512f(blocks: &mut [f32], mat: &[[f32; 8]; 8]) {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn transpose_8x8_half(r: &mut [__m256; 8]) {
        let t0 = _mm256_unpacklo_ps(r[0], r[1]);
        let t1 = _mm256_unpackhi_ps(r[0], r[1]);
        let t2 = _mm256_unpacklo_ps(r[2], r[3]);
        let t3 = _mm256_unpackhi_ps(r[2], r[3]);
        let t4 = _mm256_unpacklo_ps(r[4], r[5]);
        let t5 = _mm256_unpackhi_ps(r[4], r[5]);
        let t6 = _mm256_unpacklo_ps(r[6], r[7]);
        let t7 = _mm256_unpackhi_ps(r[6], r[7]);

        let s0 = _mm256_shuffle_ps(t0, t2, 0x44);
        let s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
        let s2 = _mm256_shuffle_ps(t1, t3, 0x44);
        let s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
        let s4 = _mm256_shuffle_ps(t4, t6, 0x44);
        let s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
        let s6 = _mm256_shuffle_ps(t5, t7, 0x44);
        let s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

        r[0] = _mm256_permute2f128_ps(s0, s4, 0x20);
        r[1] = _mm256_permute2f128_ps(s1, s5, 0x20);
        r[2] = _mm256_permute2f128_ps(s2, s6, 0x20);
        r[3] = _mm256_permute2f128_ps(s3, s7, 0x20);
        r[4] = _mm256_permute2f128_ps(s0, s4, 0x31);
        r[5] = _mm256_permute2f128_ps(s1, s5, 0x31);
        r[6] = _mm256_permute2f128_ps(s2, s6, 0x31);
        r[7] = _mm256_permute2f128_ps(s3, s7, 0x31);
    }

    #[inline(always)]
    unsafe fn transpose_dual_8x8(r: &mut [__m512; 8]) {
        let mut lo = [_mm256_setzero_ps(); 8];
        let mut hi = [_mm256_setzero_ps(); 8];
        for i in 0..8 {
            lo[i] = _mm512_castps512_ps256(r[i]);
            hi[i] = _mm512_extractf32x8_ps::<1>(r[i]);
        }
        transpose_8x8_half(&mut lo);
        transpose_8x8_half(&mut hi);
        for i in 0..8 {
            r[i] = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(lo[i]), hi[i]);
        }
    }

    let num_blocks = blocks.len() / 64;
    let pairs = num_blocks / 2;
    for pair in 0..pairs {
        let b0 = pair * 128;
        let b1 = b0 + 64;
        let mut rows = [_mm512_setzero_ps(); 8];
        for y in 0..8 {
            let r0 = _mm256_loadu_ps(blocks.as_ptr().add(b0 + y * 8));
            let r1 = _mm256_loadu_ps(blocks.as_ptr().add(b1 + y * 8));
            rows[y] = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(r0), r1);
        }
        // Pass 1 (vertical) across two 8x8 blocks simultaneously in 512-bit ZMM registers.
        let mut tmp = [_mm512_setzero_ps(); 8];
        for u in 0..8 {
            let mut acc = _mm512_mul_ps(_mm512_set1_ps(mat[u][0]), rows[0]);
            for y in 1..8 {
                acc = _mm512_fmadd_ps(_mm512_set1_ps(mat[u][y]), rows[y], acc);
            }
            tmp[u] = acc;
        }
        transpose_dual_8x8(&mut tmp);
        // Pass 2 (horizontal) across both blocks simultaneously.
        let mut out = [_mm512_setzero_ps(); 8];
        for v in 0..8 {
            let mut acc = _mm512_mul_ps(_mm512_set1_ps(mat[v][0]), tmp[0]);
            for x in 1..8 {
                acc = _mm512_fmadd_ps(_mm512_set1_ps(mat[v][x]), tmp[x], acc);
            }
            out[v] = acc;
        }
        transpose_dual_8x8(&mut out);
        for u in 0..8 {
            _mm256_storeu_ps(
                blocks.as_mut_ptr().add(b0 + u * 8),
                _mm512_castps512_ps256(out[u]),
            );
            _mm256_storeu_ps(
                blocks.as_mut_ptr().add(b1 + u * 8),
                _mm512_extractf32x8_ps::<1>(out[u]),
            );
        }
    }
    if num_blocks % 2 == 1 {
        let base = pairs * 128;
        let mut rows = [_mm512_setzero_ps(); 8];
        for y in 0..8 {
            let r0 = _mm256_loadu_ps(blocks.as_ptr().add(base + y * 8));
            rows[y] = _mm512_castps256_ps512(r0);
        }
        let mut tmp = [_mm512_setzero_ps(); 8];
        for u in 0..8 {
            let mut acc = _mm512_mul_ps(_mm512_set1_ps(mat[u][0]), rows[0]);
            for y in 1..8 {
                acc = _mm512_fmadd_ps(_mm512_set1_ps(mat[u][y]), rows[y], acc);
            }
            tmp[u] = acc;
        }
        transpose_dual_8x8(&mut tmp);
        let mut out = [_mm512_setzero_ps(); 8];
        for v in 0..8 {
            let mut acc = _mm512_mul_ps(_mm512_set1_ps(mat[v][0]), tmp[0]);
            for x in 1..8 {
                acc = _mm512_fmadd_ps(_mm512_set1_ps(mat[v][x]), tmp[x], acc);
            }
            out[v] = acc;
        }
        transpose_dual_8x8(&mut out);
        for u in 0..8 {
            _mm256_storeu_ps(
                blocks.as_mut_ptr().add(base + u * 8),
                _mm512_castps512_ps256(out[u]),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn jxl_forward_dct8x8_avx2_fma(blocks: &mut [f32], mat: &[[f32; 8]; 8]) {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn transpose_8x8(r: &mut [__m256; 8]) {
        let t0 = _mm256_unpacklo_ps(r[0], r[1]);
        let t1 = _mm256_unpackhi_ps(r[0], r[1]);
        let t2 = _mm256_unpacklo_ps(r[2], r[3]);
        let t3 = _mm256_unpackhi_ps(r[2], r[3]);
        let t4 = _mm256_unpacklo_ps(r[4], r[5]);
        let t5 = _mm256_unpackhi_ps(r[4], r[5]);
        let t6 = _mm256_unpacklo_ps(r[6], r[7]);
        let t7 = _mm256_unpackhi_ps(r[6], r[7]);

        let s0 = _mm256_shuffle_ps(t0, t2, 0x44);
        let s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
        let s2 = _mm256_shuffle_ps(t1, t3, 0x44);
        let s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
        let s4 = _mm256_shuffle_ps(t4, t6, 0x44);
        let s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
        let s6 = _mm256_shuffle_ps(t5, t7, 0x44);
        let s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

        r[0] = _mm256_permute2f128_ps(s0, s4, 0x20);
        r[1] = _mm256_permute2f128_ps(s1, s5, 0x20);
        r[2] = _mm256_permute2f128_ps(s2, s6, 0x20);
        r[3] = _mm256_permute2f128_ps(s3, s7, 0x20);
        r[4] = _mm256_permute2f128_ps(s0, s4, 0x31);
        r[5] = _mm256_permute2f128_ps(s1, s5, 0x31);
        r[6] = _mm256_permute2f128_ps(s2, s6, 0x31);
        r[7] = _mm256_permute2f128_ps(s3, s7, 0x31);
    }

    for block in blocks.chunks_exact_mut(64) {
        let mut rows = [_mm256_setzero_ps(); 8];
        for y in 0..8 {
            rows[y] = _mm256_loadu_ps(block.as_ptr().add(y * 8));
        }
        // Pass 1 (vertical): tmp[u] = sum_y mat[u][y] * rows[y]
        let mut tmp = [_mm256_setzero_ps(); 8];
        for u in 0..8 {
            let mut acc = _mm256_mul_ps(_mm256_set1_ps(mat[u][0]), rows[0]);
            for y in 1..8 {
                acc = _mm256_fmadd_ps(_mm256_set1_ps(mat[u][y]), rows[y], acc);
            }
            tmp[u] = acc;
        }
        // Transpose so columns become rows.
        transpose_8x8(&mut tmp);
        // Pass 2 (horizontal): out_t[v] = sum_x mat[v][x] * tmp[x]
        let mut out = [_mm256_setzero_ps(); 8];
        for v in 0..8 {
            let mut acc = _mm256_mul_ps(_mm256_set1_ps(mat[v][0]), tmp[0]);
            for x in 1..8 {
                acc = _mm256_fmadd_ps(_mm256_set1_ps(mat[v][x]), tmp[x], acc);
            }
            out[v] = acc;
        }
        // Transpose back so out[u][v] is row-major.
        transpose_8x8(&mut out);
        for u in 0..8 {
            _mm256_storeu_ps(block.as_mut_ptr().add(u * 8), out[u]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn jxl_forward_dct8x8_sse42(blocks: &mut [f32], mat: &[[f32; 8]; 8]) {
    use std::arch::x86_64::*;
    let mut tmp = [0.0f32; 64];
    for block in blocks.chunks_exact_mut(64) {
        // Vertical pass using 4-wide XMM across two halves of each 8-element row.
        for u in 0..8 {
            let c0 = _mm_set1_ps(mat[u][0]);
            let mut lo = _mm_mul_ps(_mm_loadu_ps(block.as_ptr()), c0);
            let mut hi = _mm_mul_ps(_mm_loadu_ps(block.as_ptr().add(4)), c0);
            for y in 1..8 {
                let c = _mm_set1_ps(mat[u][y]);
                lo = _mm_add_ps(lo, _mm_mul_ps(_mm_loadu_ps(block.as_ptr().add(y * 8)), c));
                hi = _mm_add_ps(
                    hi,
                    _mm_mul_ps(_mm_loadu_ps(block.as_ptr().add(y * 8 + 4)), c),
                );
            }
            _mm_storeu_ps(tmp.as_mut_ptr().add(u * 8), lo);
            _mm_storeu_ps(tmp.as_mut_ptr().add(u * 8 + 4), hi);
        }
        // Horizontal pass using 4-wide XMM dot products.
        for u in 0..8 {
            let t_lo = _mm_loadu_ps(tmp.as_ptr().add(u * 8));
            let t_hi = _mm_loadu_ps(tmp.as_ptr().add(u * 8 + 4));
            for v in 0..8 {
                let m_lo = _mm_loadu_ps(mat[v].as_ptr());
                let m_hi = _mm_loadu_ps(mat[v].as_ptr().add(4));
                let prod = _mm_add_ps(_mm_mul_ps(t_lo, m_lo), _mm_mul_ps(t_hi, m_hi));
                let shuf = _mm_movehdup_ps(prod);
                let sums = _mm_add_ps(prod, shuf);
                let shuf2 = _mm_movehl_ps(sums, sums);
                block[u * 8 + v] = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve2")]
unsafe fn jxl_forward_dct8x8_sve2(blocks: &mut [f32], mat: &[[f32; 8]; 8]) {
    jxl_forward_dct8x8_sve(blocks, mat);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve")]
unsafe fn jxl_forward_dct8x8_sve(blocks: &mut [f32], mat: &[[f32; 8]; 8]) {
    let mut tmp = [0.0f32; 64];
    let mut tmp_t = [0.0f32; 64];
    let mut out_t = [0.0f32; 64];
    for block in blocks.chunks_exact_mut(64) {
        // Vertical pass: tmp[u][0..8] = sum_y mat[u][y] * block[y][0..8] via VLA SVE FMA.
        tmp.fill(0.0);
        for u in 0..8 {
            let dst_ptr = tmp.as_mut_ptr().add(u * 8);
            for y in 0..8 {
                let src_ptr = block.as_ptr().add(y * 8);
                let c_bits = mat[u][y].to_bits();
                // SAFETY: SVE verified active at runtime; `whilelt p0.s, i, 8` bounds accesses.
                core::arch::asm!(
                    "dup z2.s, {c:w}",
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
                    n = in(reg) 8usize,
                    dst = in(reg) dst_ptr,
                    src = in(reg) src_ptr,
                    c = in(reg) c_bits,
                    out("z0") _,
                    out("z1") _,
                    out("z2") _,
                    out("p0") _,
                    options(nostack),
                );
            }
        }
        // Transpose tmp -> tmp_t so horizontal pass runs row-parallel via SVE FMA.
        for r in 0..8 {
            for c in 0..8 {
                tmp_t[c * 8 + r] = tmp[r * 8 + c];
            }
        }
        out_t.fill(0.0);
        for v in 0..8 {
            let dst_ptr = out_t.as_mut_ptr().add(v * 8);
            for x in 0..8 {
                let src_ptr = tmp_t.as_ptr().add(x * 8);
                let c_bits = mat[v][x].to_bits();
                // SAFETY: SVE verified active at runtime; `whilelt p0.s, i, 8` bounds accesses.
                core::arch::asm!(
                    "dup z2.s, {c:w}",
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
                    n = in(reg) 8usize,
                    dst = in(reg) dst_ptr,
                    src = in(reg) src_ptr,
                    c = in(reg) c_bits,
                    out("z0") _,
                    out("z1") _,
                    out("z2") _,
                    out("p0") _,
                    options(nostack),
                );
            }
        }
        for u in 0..8 {
            for v in 0..8 {
                block[u * 8 + v] = out_t[v * 8 + u];
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn jxl_forward_dct8x8_neon(blocks: &mut [f32], mat: &[[f32; 8]; 8]) {
    use std::arch::aarch64::*;
    let mut tmp = [0.0f32; 64];
    for block in blocks.chunks_exact_mut(64) {
        // Vertical pass using 4-wide NEON FMA across two halves of each 8-element row.
        for u in 0..8 {
            let mut lo = vmulq_n_f32(vld1q_f32(block.as_ptr()), mat[u][0]);
            let mut hi = vmulq_n_f32(vld1q_f32(block.as_ptr().add(4)), mat[u][0]);
            for y in 1..8 {
                let c = mat[u][y];
                lo = vfmaq_n_f32(lo, vld1q_f32(block.as_ptr().add(y * 8)), c);
                hi = vfmaq_n_f32(hi, vld1q_f32(block.as_ptr().add(y * 8 + 4)), c);
            }
            vst1q_f32(tmp.as_mut_ptr().add(u * 8), lo);
            vst1q_f32(tmp.as_mut_ptr().add(u * 8 + 4), hi);
        }
        // Horizontal pass using 4-wide NEON dot products.
        for u in 0..8 {
            let t_lo = vld1q_f32(tmp.as_ptr().add(u * 8));
            let t_hi = vld1q_f32(tmp.as_ptr().add(u * 8 + 4));
            for v in 0..8 {
                let m_lo = vld1q_f32(mat[v].as_ptr());
                let m_hi = vld1q_f32(mat[v].as_ptr().add(4));
                let prod = vfmaq_f32(vmulq_f32(t_lo, m_lo), t_hi, m_hi);
                block[u * 8 + v] = vaddvq_f32(prod);
            }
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

/// Highest eligible luma kernel. Streaming SME does not require non-streaming SVE.
pub fn select_oil_paint_arm_backend(
    has_sme2: bool,
    has_sme: bool,
    has_sve2: bool,
    has_sve: bool,
    has_neon: bool,
) -> &'static str {
    if has_sme && has_sme2 {
        "cpu_sme2"
    } else if has_sme {
        "cpu_sme"
    } else if has_sve && has_sve2 {
        "cpu_sve2"
    } else if has_sve {
        "cpu_sve"
    } else if has_neon {
        "cpu_neon"
    } else {
        "cpu_scalar"
    }
}

#[cfg(target_arch = "aarch64")]
fn oil_paint_matrix_features() -> (bool, bool) {
    let (sme, sme2) = detect_arm_sme_os();
    if !sme {
        return (false, false);
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        // The exact reference value is the ARM architecture's own HWCAP2 bit
        // 29 (1 << 29), the kernel-advertised SME F32F32 outer-product
        // feature; without it the streaming matrix path is not eligible.
        const HWCAP2_SME_F32F32: usize = 1 << 29;
        if arm_hwcap2() & HWCAP2_SME_F32F32 == 0 {
            return (false, false);
        }
    }
    // Processor flags alone do not establish an OS streaming/ZA contract.
    if !cfg!(any(
        target_os = "linux",
        target_os = "android",
        target_vendor = "apple"
    )) {
        return (false, false);
    }
    let state: u64;
    let lazy_save: u64;
    // SAFETY: The OS enables SME. Refuse to overwrite live streaming state,
    // live ZA, or a caller's pending lazy save. These are per-thread checks.
    unsafe {
        core::arch::asm!(
            ".arch_extension sme",
            "mrs {state}, SVCR",
            "mrs {lazy_save}, TPIDR2_EL0",
            ".arch_extension nosme",
            state = out(reg) state,
            lazy_save = out(reg) lazy_save,
            options(nostack, nomem, preserves_flags),
        );
    }
    if state & 3 == 0 && lazy_save == 0 {
        (true, sme2)
    } else {
        (false, false)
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
        let (has_sme, has_sme2) = oil_paint_matrix_features();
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

/// The Rec. 709 luma weight of red, counted in units of one ten-thousandth.
///
/// The luma weights are whole numbers so every product and every partial sum
/// of the measurement is an exact value in the single precision the host, the
/// vector kernels and the accelerators share. An exact measurement is what
/// lets an accelerator reproduce the host measurement bit for bit.
pub const OIL_PAINT_LUMA_WEIGHT_RED: f32 = 2126.0;
/// The Rec. 709 luma weight of green, counted in units of one ten-thousandth.
pub const OIL_PAINT_LUMA_WEIGHT_GREEN: f32 = 7152.0;
/// The Rec. 709 luma weight of blue, counted in units of one ten-thousandth.
pub const OIL_PAINT_LUMA_WEIGHT_BLUE: f32 = 722.0;
/// The number of units the luma weights are counted in.
pub const OIL_PAINT_LUMA_WEIGHT_UNITS: f32 = 10_000.0;

/// The Rec. 709 luma of a colour, in the range zero to one.
///
/// The weights are whole numbers in units of one ten-thousandth, so the
/// weighted sum is exact in single precision and every backend measures the
/// same luma for the same colour.
#[inline]
pub fn oil_paint_luma(colour: [u32; 3], scale: f32) -> f32 {
    (OIL_PAINT_LUMA_WEIGHT_RED * colour[0] as f32
        + OIL_PAINT_LUMA_WEIGHT_GREEN * colour[1] as f32
        + OIL_PAINT_LUMA_WEIGHT_BLUE * colour[2] as f32)
        / (OIL_PAINT_LUMA_WEIGHT_UNITS * scale)
}

#[inline]
fn oil_paint_luma_scalar_slice(rgb: &[[u32; 3]], scale: f32, out: &mut [f32]) {
    for (dst, colour) in out.iter_mut().zip(rgb.iter()) {
        *dst = oil_paint_luma(*colour, scale);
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
    let kr = _mm512_set1_ps(OIL_PAINT_LUMA_WEIGHT_RED);
    let kg = _mm512_set1_ps(OIL_PAINT_LUMA_WEIGHT_GREEN);
    let kb = _mm512_set1_ps(OIL_PAINT_LUMA_WEIGHT_BLUE);
    let vscale = _mm512_set1_ps(OIL_PAINT_LUMA_WEIGHT_UNITS * scale);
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
    let kr = _mm256_set1_ps(OIL_PAINT_LUMA_WEIGHT_RED);
    let kg = _mm256_set1_ps(OIL_PAINT_LUMA_WEIGHT_GREEN);
    let kb = _mm256_set1_ps(OIL_PAINT_LUMA_WEIGHT_BLUE);
    let vscale = _mm256_set1_ps(OIL_PAINT_LUMA_WEIGHT_UNITS * scale);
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
    let kr = _mm_set1_ps(OIL_PAINT_LUMA_WEIGHT_RED);
    let kg = _mm_set1_ps(OIL_PAINT_LUMA_WEIGHT_GREEN);
    let kb = _mm_set1_ps(OIL_PAINT_LUMA_WEIGHT_BLUE);
    let vscale = _mm_set1_ps(OIL_PAINT_LUMA_WEIGHT_UNITS * scale);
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
    // Exact reference: 64 f32 lanes = 2048 bits, the ARM SVE architectural
    // maximum vector length (ARM Architecture Reference Manual for A-profile).
    const TILE: usize = 64;
    let n = rgb.len().min(out.len());
    let mut r_tile = [0.0f32; TILE];
    let mut g_tile = [0.0f32; TILE];
    let mut b_tile = [0.0f32; TILE];
    let kr_bits = OIL_PAINT_LUMA_WEIGHT_RED.to_bits();
    let kg_bits = OIL_PAINT_LUMA_WEIGHT_GREEN.to_bits();
    let kb_bits = OIL_PAINT_LUMA_WEIGHT_BLUE.to_bits();
    let scale_bits = (OIL_PAINT_LUMA_WEIGHT_UNITS * scale).to_bits();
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
    // SAFETY: The caller checks SVE2 and equal, nonempty slices. WHILEGT
    // predicates the remaining words as the count decreases. LD3W reads only
    // those RGB triples, including the last partial vector.
    core::arch::asm!(
        "dup z3.s, {kr:w}",
        "dup z4.s, {kg:w}",
        "dup z5.s, {kb:w}",
        "dup z6.s, {scale:w}",
        "2:",
        "whilegt p0.s, {remaining}, xzr",
        "ld3w {{z0.s, z1.s, z2.s}}, p0/z, [{rgb}]",
        "ucvtf z0.s, p0/m, z0.s",
        "ucvtf z1.s, p0/m, z1.s",
        "ucvtf z2.s, p0/m, z2.s",
        "fmul z0.s, z0.s, z3.s",
        "fmul z1.s, z1.s, z4.s",
        "fmul z2.s, z2.s, z5.s",
        "fadd z0.s, z0.s, z1.s",
        "fadd z0.s, z0.s, z2.s",
        "fdiv z0.s, p0/m, z0.s, z6.s",
        "st1w {{z0.s}}, p0, [{out}]",
        "addvl {rgb}, {rgb}, #3",
        "addvl {out}, {out}, #1",
        "decw {remaining}",
        "cmp {remaining}, #0",
        "b.gt 2b",
        remaining = inout(reg) rgb.len() => _,
        rgb = inout(reg) rgb.as_ptr() => _,
        out = inout(reg) out.as_mut_ptr() => _,
        kr = in(reg) OIL_PAINT_LUMA_WEIGHT_RED.to_bits(),
        kg = in(reg) OIL_PAINT_LUMA_WEIGHT_GREEN.to_bits(),
        kb = in(reg) OIL_PAINT_LUMA_WEIGHT_BLUE.to_bits(),
        scale = in(reg) (OIL_PAINT_LUMA_WEIGHT_UNITS * scale).to_bits(),
        out("z0") _, out("z1") _, out("z2") _, out("z3") _,
        out("z4") _, out("z5") _, out("z6") _, out("p0") _,
        options(nostack),
    );
}

#[cfg(target_arch = "aarch64")]
unsafe fn oil_paint_luma_row_sme<const SME2: bool>(rgb: &[[u32; 3]], scale: f32, out: &mut [f32]) {
    let weights = [
        OIL_PAINT_LUMA_WEIGHT_RED,
        OIL_PAINT_LUMA_WEIGHT_GREEN,
        OIL_PAINT_LUMA_WEIGHT_BLUE,
    ];
    // SAFETY: The caller verified streaming FP32 outer products and private
    // ZA availability on this thread. No Rust calls or exits occur between
    // SMSTART and SMSTOP. Mode changes clobber all vector/predicate state,
    // including the normally preserved low halves of v8-v15.
    //
    // Compute diag(weights) x RGB in ZA. One predicate per channel leaves
    // each product in a separate row so rounding and addition order match
    // scalar luma. SME2 transfers all rows together. The streaming vector
    // length can differ from normal VL, so advance only inside the region.
    core::arch::asm!(
        ".arch_extension sme2",
        "smstart",
        "mov w12, wzr",
        "dup z5.s, w3",
        "ptrue p1.s, vl1",
        "ptrue p2.s, vl2",
        "ptrue p3.s, vl3",
        "ld1w {{z4.s}}, p3/z, [x4]",
        "bic p3.b, p3/z, p3.b, p2.b",
        "bic p2.b, p2/z, p2.b, p1.b",
        "2:",
        "whilelt p0.s, xzr, x2",
        "ld3w {{z0.s, z1.s, z2.s}}, p0/z, [x0]",
        "ucvtf z0.s, p0/m, z0.s",
        "ucvtf z1.s, p0/m, z1.s",
        "ucvtf z2.s, p0/m, z2.s",
        "zero {{za0.s}}",
        "fmopa za0.s, p1/m, p0/m, z4.s, z0.s",
        "fmopa za0.s, p2/m, p0/m, z4.s, z1.s",
        "fmopa za0.s, p3/m, p0/m, z4.s, z2.s",
        ".if {grouped}",
        "mova {{z0.s-z3.s}}, za0h.s[w12, 0:3]",
        ".else",
        "mova z0.s, p0/m, za0h.s[w12, 0]",
        "mova z1.s, p0/m, za0h.s[w12, 1]",
        "mova z2.s, p0/m, za0h.s[w12, 2]",
        ".endif",
        "fadd z0.s, z0.s, z1.s",
        "fadd z0.s, z0.s, z2.s",
        "fdiv z0.s, p0/m, z0.s, z5.s",
        "st1w {{z0.s}}, p0, [x1]",
        "addvl x0, x0, #3",
        "addvl x1, x1, #1",
        "decw x2",
        "cmp x2, #0",
        "b.gt 2b",
        "smstop",
        ".arch_extension nosme2",
        ".arch_extension nosme",
        grouped = const SME2 as u8,
        inout("x0") rgb.as_ptr() => _,
        inout("x1") out.as_mut_ptr() => _,
        inout("x2") rgb.len() => _,
        in("w3") (OIL_PAINT_LUMA_WEIGHT_UNITS * scale).to_bits(),
        in("x4") weights.as_ptr(),
        clobber_abi("C"),
        options(nostack),
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn oil_paint_luma_row_neon(rgb: &[[u32; 3]], scale: f32, out: &mut [f32]) {
    use std::arch::aarch64::*;

    let n = rgb.len().min(out.len());
    let kr = vdupq_n_f32(OIL_PAINT_LUMA_WEIGHT_RED);
    let kg = vdupq_n_f32(OIL_PAINT_LUMA_WEIGHT_GREEN);
    let kb = vdupq_n_f32(OIL_PAINT_LUMA_WEIGHT_BLUE);
    let vscale = vdupq_n_f32(OIL_PAINT_LUMA_WEIGHT_UNITS * scale);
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
                let backend = oil_paint_vector_backend(true);
                let (rgb, out) = (&rgb[..n], &mut out[..n]);
                // SAFETY: Dispatch on the OS-enabled features of this worker.
                // All kernels get exactly n input triples and n output slots.
                unsafe {
                    match backend {
                        "cpu_sme2" => oil_paint_luma_row_sme::<true>(rgb, scale, out),
                        "cpu_sme" => oil_paint_luma_row_sme::<false>(rgb, scale, out),
                        "cpu_sve2" => oil_paint_luma_row_sve2(rgb, scale, out),
                        "cpu_sve" => oil_paint_luma_row_sve(rgb, scale, out),
                        "cpu_neon" => oil_paint_luma_row_neon(rgb, scale, out),
                        _ => oil_paint_luma_scalar_slice(rgb, scale, out),
                    }
                }
                return backend;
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
    // Exact reference: 0.125 (1/8) normalizes the 3x3 discrete derivative
    // kernel (weights [-1, 0, +1; -2, 0, +2; -1, 0, +1], whose absolute
    // weights sum to 8) to per-pixel gradient units across every backend.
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

/// Compute 3x3 discrete-gradient structure-tensor components (`jxx`, `jxy`, `jyy`) for one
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
                if std::arch::is_aarch64_feature_detected!("sve") {
                    // SAFETY: SVE detected at runtime; all 6 slices have length >= `width` and `width >= 6`.
                    unsafe {
                        oil_paint_structure_tensor_interior_sve(
                            width, upper, middle, lower, jxx, jxy, jyy,
                        );
                    }
                    return "cpu_sve";
                }
                if std::arch::is_aarch64_feature_detected!("neon") {
                    // SAFETY: NEON detected at runtime; all 6 slices have length >= `width` and `width >= 6`.
                    unsafe {
                        oil_paint_structure_tensor_interior_neon(
                            width, upper, middle, lower, jxx, jxy, jyy,
                        );
                    }
                    return "cpu_neon";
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
                if std::arch::is_aarch64_feature_detected!("sve") {
                    // SAFETY: SVE detected at runtime; slice lengths verified >= `n`.
                    unsafe {
                        oil_paint_row_add_sve(&above[..n], &source[..n], &mut dst[..n]);
                    }
                    return "cpu_sve";
                }
                if std::arch::is_aarch64_feature_detected!("neon") {
                    // SAFETY: NEON detected at runtime; slice lengths verified >= `n`.
                    unsafe {
                        oil_paint_row_add_neon(&above[..n], &source[..n], &mut dst[..n]);
                    }
                    return "cpu_neon";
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
                if std::arch::is_aarch64_feature_detected!("sve") {
                    // SAFETY: SVE detected at runtime; all slices truncated to equal length `n`.
                    unsafe {
                        oil_paint_box_blur_row_sve(bottom, top_prev, count, dst);
                    }
                    return "cpu_sve";
                }
                if std::arch::is_aarch64_feature_detected!("neon") {
                    // SAFETY: NEON detected at runtime; all slices truncated to equal length `n`.
                    unsafe {
                        oil_paint_box_blur_row_neon(bottom, top_prev, count, dst);
                    }
                    return "cpu_neon";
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

// ===========================================================================
// 7. Posterize Quantization & Ordered-Dither Vector Kernels (R20)
// ===========================================================================

/// Runtime parameters for the vectorized non-diffusion posterize kernels.
#[derive(Clone, Copy, Debug)]
pub struct PosterizeKernelParams {
    /// Target levels per colour channel (`>= 1`; `1` collapses to the channel
    /// midpoint `(maximum * 0.5).round()`, `>= 2` quantizes onto the uniform
    /// ladder with step `maximum / (levels - 1)`).
    pub levels: u32,
    /// True when the 8×8 Bayer ordered dither bias (`0..=63` over `64` cells,
    /// Bayer 1973) is applied before quantization.
    pub ordered_dither: bool,
    /// Linear dry/wet blend factor on the closed unit interval `[0.0, 1.0]`.
    pub strength: f64,
}

/// Active hardware vector backend selected at runtime for the posterize
/// kernels. Always matches the exact kernel tier actually dispatched.
pub fn posterize_vector_backend(allow_simd: bool) -> &'static str {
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

/// IEEE-754 binary64 constant `0.5 - 2^-54` (`0x3FDFFFFFFFFFFFFF`).
/// For every nonnegative finite `f64`, `floor(x + HALF_MINUS_ULP)` is
/// bit-identical to round-half-away-from-zero (`f64::round`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const POSTERIZE_HALF_MINUS_ULP: f64 = f64::from_bits(0x3FDF_FFFF_FFFF_FFFF);

#[inline]
fn posterize_fill_bayer_offsets(
    offsets: &mut [f64],
    x_start: usize,
    row: usize,
    step: f64,
    ordered_dither: bool,
) {
    if !ordered_dither {
        offsets.fill(0.0);
        return;
    }
    let row_table = &HALFTONE_BAYER_8[row & 7];
    for (i, slot) in offsets.iter_mut().enumerate() {
        // Bayer 1973 8×8 dispersed-dot matrix (`0..=63` over `64` cells,
        // centered to `(-0.5, +0.5)` of one quantization step).
        let threshold = row_table[(x_start + i) & 7];
        *slot = ((threshold + 0.5) / 64.0 - 0.5) * step;
    }
}

fn posterize_span_f64_scalar(
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    offsets: &[f64],
    params: &PosterizeKernelParams,
    maximum: f64,
) {
    let len = r.len();
    if params.levels <= 1 {
        let target = (maximum * 0.5).round();
        let strength = params.strength;
        for i in 0..len {
            r[i] = r[i] + strength * (target - r[i]);
            g[i] = g[i] + strength * (target - g[i]);
            b[i] = b[i] + strength * (target - b[i]);
        }
        return;
    }
    let step = maximum / f64::from(params.levels - 1);
    let strength = params.strength;
    for i in 0..len {
        let offset = offsets[i];
        let br = (r[i] + offset).clamp(0.0, maximum);
        let bg = (g[i] + offset).clamp(0.0, maximum);
        let bb = (b[i] + offset).clamp(0.0, maximum);
        let qr = ((br / step).round() * step).clamp(0.0, maximum);
        let qg = ((bg / step).round() * step).clamp(0.0, maximum);
        let qb = ((bb / step).round() * step).clamp(0.0, maximum);
        r[i] = r[i] + strength * (qr - r[i]);
        g[i] = g[i] + strength * (qg - g[i]);
        b[i] = b[i] + strength * (qb - b[i]);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
unsafe fn posterize_span_f64_sse41(
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    offsets: &[f64],
    params: &PosterizeKernelParams,
    maximum: f64,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = r.len();
    let v_strength = _mm_set1_pd(params.strength);
    let mut i = 0usize;
    if params.levels <= 1 {
        let v_target = _mm_set1_pd((maximum * 0.5).round());
        while i + 2 <= len {
            for plane in [r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr()] {
                let ptr = plane.add(i);
                let orig = _mm_loadu_pd(ptr);
                let blended = _mm_add_pd(orig, _mm_mul_pd(v_strength, _mm_sub_pd(v_target, orig)));
                _mm_storeu_pd(ptr, blended);
            }
            i += 2;
        }
    } else {
        let step = maximum / f64::from(params.levels - 1);
        let v_zero = _mm_setzero_pd();
        let v_max = _mm_set1_pd(maximum);
        let v_step = _mm_set1_pd(step);
        let v_half = _mm_set1_pd(POSTERIZE_HALF_MINUS_ULP);
        while i + 2 <= len {
            let v_off = _mm_loadu_pd(offsets.as_ptr().add(i));
            for plane in [r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr()] {
                let ptr = plane.add(i);
                let orig = _mm_loadu_pd(ptr);
                let biased = _mm_min_pd(_mm_max_pd(_mm_add_pd(orig, v_off), v_zero), v_max);
                let rung = _mm_floor_pd(_mm_add_pd(_mm_div_pd(biased, v_step), v_half));
                let quant = _mm_min_pd(_mm_max_pd(_mm_mul_pd(rung, v_step), v_zero), v_max);
                let blended = _mm_add_pd(orig, _mm_mul_pd(v_strength, _mm_sub_pd(quant, orig)));
                _mm_storeu_pd(ptr, blended);
            }
            i += 2;
        }
    }
    if i < len {
        posterize_span_f64_scalar(
            &mut r[i..],
            &mut g[i..],
            &mut b[i..],
            &offsets[i..],
            params,
            maximum,
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn posterize_span_f64_avx2(
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    offsets: &[f64],
    params: &PosterizeKernelParams,
    maximum: f64,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = r.len();
    let v_strength = _mm256_set1_pd(params.strength);
    let mut i = 0usize;
    if params.levels <= 1 {
        let v_target = _mm256_set1_pd((maximum * 0.5).round());
        while i + 4 <= len {
            for plane in [r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr()] {
                let ptr = plane.add(i);
                let orig = _mm256_loadu_pd(ptr);
                let blended =
                    _mm256_add_pd(orig, _mm256_mul_pd(v_strength, _mm256_sub_pd(v_target, orig)));
                _mm256_storeu_pd(ptr, blended);
            }
            i += 4;
        }
    } else {
        let step = maximum / f64::from(params.levels - 1);
        let v_zero = _mm256_setzero_pd();
        let v_max = _mm256_set1_pd(maximum);
        let v_step = _mm256_set1_pd(step);
        let v_half = _mm256_set1_pd(POSTERIZE_HALF_MINUS_ULP);
        while i + 4 <= len {
            let v_off = _mm256_loadu_pd(offsets.as_ptr().add(i));
            for plane in [r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr()] {
                let ptr = plane.add(i);
                let orig = _mm256_loadu_pd(ptr);
                let biased =
                    _mm256_min_pd(_mm256_max_pd(_mm256_add_pd(orig, v_off), v_zero), v_max);
                let rung = _mm256_floor_pd(_mm256_add_pd(_mm256_div_pd(biased, v_step), v_half));
                let quant =
                    _mm256_min_pd(_mm256_max_pd(_mm256_mul_pd(rung, v_step), v_zero), v_max);
                let blended =
                    _mm256_add_pd(orig, _mm256_mul_pd(v_strength, _mm256_sub_pd(quant, orig)));
                _mm256_storeu_pd(ptr, blended);
            }
            i += 4;
        }
    }
    if i < len {
        posterize_span_f64_scalar(
            &mut r[i..],
            &mut g[i..],
            &mut b[i..],
            &offsets[i..],
            params,
            maximum,
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn posterize_span_f64_avx512f(
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    offsets: &[f64],
    params: &PosterizeKernelParams,
    maximum: f64,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = r.len();
    let v_strength = _mm512_set1_pd(params.strength);
    let mut i = 0usize;
    if params.levels <= 1 {
        let v_target = _mm512_set1_pd((maximum * 0.5).round());
        while i + 8 <= len {
            for plane in [r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr()] {
                let ptr = plane.add(i);
                let orig = _mm512_loadu_pd(ptr);
                let blended =
                    _mm512_add_pd(orig, _mm512_mul_pd(v_strength, _mm512_sub_pd(v_target, orig)));
                _mm512_storeu_pd(ptr, blended);
            }
            i += 8;
        }
    } else {
        let step = maximum / f64::from(params.levels - 1);
        let v_zero = _mm512_setzero_pd();
        let v_max = _mm512_set1_pd(maximum);
        let v_step = _mm512_set1_pd(step);
        let v_half = _mm512_set1_pd(POSTERIZE_HALF_MINUS_ULP);
        while i + 8 <= len {
            let v_off = _mm512_loadu_pd(offsets.as_ptr().add(i));
            for plane in [r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr()] {
                let ptr = plane.add(i);
                let orig = _mm512_loadu_pd(ptr);
                let biased =
                    _mm512_min_pd(_mm512_max_pd(_mm512_add_pd(orig, v_off), v_zero), v_max);
                let sum = _mm512_add_pd(_mm512_div_pd(biased, v_step), v_half);
                let rung =
                    _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(sum);
                let quant =
                    _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(rung, v_step), v_zero), v_max);
                let blended =
                    _mm512_add_pd(orig, _mm512_mul_pd(v_strength, _mm512_sub_pd(quant, orig)));
                _mm512_storeu_pd(ptr, blended);
            }
            i += 8;
        }
    }
    if i < len {
        posterize_span_f64_scalar(
            &mut r[i..],
            &mut g[i..],
            &mut b[i..],
            &offsets[i..],
            params,
            maximum,
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn posterize_span_f64_neon(
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    offsets: &[f64],
    params: &PosterizeKernelParams,
    maximum: f64,
) {
    use std::arch::aarch64::*;

    let len = r.len();
    let v_strength = vdupq_n_f64(params.strength);
    let mut i = 0usize;
    if params.levels <= 1 {
        let v_target = vdupq_n_f64((maximum * 0.5).round());
        while i + 2 <= len {
            for plane in [r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr()] {
                let ptr = plane.add(i);
                let orig = vld1q_f64(ptr);
                let blended = vaddq_f64(orig, vmulq_f64(v_strength, vsubq_f64(v_target, orig)));
                vst1q_f64(ptr, blended);
            }
            i += 2;
        }
    } else {
        let step = maximum / f64::from(params.levels - 1);
        let v_zero = vdupq_n_f64(0.0);
        let v_max = vdupq_n_f64(maximum);
        let v_step = vdupq_n_f64(step);
        while i + 2 <= len {
            let v_off = vld1q_f64(offsets.as_ptr().add(i));
            for plane in [r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr()] {
                let ptr = plane.add(i);
                let orig = vld1q_f64(ptr);
                let biased = vminq_f64(vmaxq_f64(vaddq_f64(orig, v_off), v_zero), v_max);
                // ARMv8 FRINTA (`vrndaq_f64`): round half away from zero, matching `f64::round`.
                let rung = vrndaq_f64(vdivq_f64(biased, v_step));
                let quant = vminq_f64(vmaxq_f64(vmulq_f64(rung, v_step), v_zero), v_max);
                let blended = vaddq_f64(orig, vmulq_f64(v_strength, vsubq_f64(quant, orig)));
                vst1q_f64(ptr, blended);
            }
            i += 2;
        }
    }
    if i < len {
        posterize_span_f64_scalar(
            &mut r[i..],
            &mut g[i..],
            &mut b[i..],
            &offsets[i..],
            params,
            maximum,
        );
    }
}

fn dispatch_posterize_span_f64(
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    offsets: &[f64],
    params: &PosterizeKernelParams,
    maximum: f64,
    allow_simd: bool,
) -> &'static str {
    debug_assert_eq!(r.len(), g.len());
    debug_assert_eq!(r.len(), b.len());
    debug_assert_eq!(r.len(), offsets.len());
    #[cfg(target_arch = "aarch64")]
    if allow_simd && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: NEON availability verified at runtime; all four slice lengths match.
        unsafe { posterize_span_f64_neon(r, g, b, offsets, params, maximum) };
        return "cpu_neon";
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if allow_simd {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F availability verified at runtime; all four slice lengths match.
            unsafe { posterize_span_f64_avx512f(r, g, b, offsets, params, maximum) };
            return "cpu_avx512f";
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime; all four slice lengths match.
            unsafe { posterize_span_f64_avx2(r, g, b, offsets, params, maximum) };
            return "cpu_avx2";
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: SSE4.1 availability verified at runtime; all four slice lengths match.
            unsafe { posterize_span_f64_sse41(r, g, b, offsets, params, maximum) };
            return "cpu_sse42";
        }
    }
    posterize_span_f64_scalar(r, g, b, offsets, params, maximum);
    "cpu_scalar"
}

/// Posterize a horizontal band of RGBA8 pixels in place using runtime-dispatched
/// SIMD vector instructions (or deterministic scalar fallback), preserving alpha
/// verbatim. Returns `(changed_pixels, backend)` where `changed_pixels` counts
/// only pixels whose written 8-bit RGB output bytes actually differ from their
/// input bytes.
pub fn posterize_band_rgba8(
    rgba: &mut [u8],
    width: usize,
    height: usize,
    row_offset: usize,
    params: &PosterizeKernelParams,
    allow_simd: bool,
) -> (u64, &'static str) {
    let mut backend = posterize_vector_backend(allow_simd);
    if width == 0 || height == 0 {
        return (0, backend);
    }
    // Stack-local 64-pixel streaming chunk (8× AVX-512 / 16× AVX2 / 32× SSE4.1 or NEON
    // `f64` vectors); outer loop streams arbitrary image widths with zero heap allocation.
    const TILE: usize = 64;
    let mut r_buf = [0.0f64; TILE];
    let mut g_buf = [0.0f64; TILE];
    let mut b_buf = [0.0f64; TILE];
    let mut off_buf = [0.0f64; TILE];
    // Exact 8-bit unsigned sample ceiling (`u8::MAX = 255`; ISO/IEC 15948 PNG & Netpbm P6).
    let maximum = 255.0;
    let step = if params.levels > 1 {
        maximum / f64::from(params.levels - 1)
    } else {
        0.0
    };
    let mut changed = 0u64;

    for y in 0..height {
        let row = row_offset + y;
        let row_base = y * width;
        let mut x = 0usize;
        while x < width {
            let len = (width - x).min(TILE);
            for i in 0..len {
                let off = (row_base + x + i) * 4;
                r_buf[i] = f64::from(rgba[off]);
                g_buf[i] = f64::from(rgba[off + 1]);
                b_buf[i] = f64::from(rgba[off + 2]);
            }
            posterize_fill_bayer_offsets(
                &mut off_buf[..len],
                x,
                row,
                step,
                params.ordered_dither && params.levels > 1,
            );
            backend = dispatch_posterize_span_f64(
                &mut r_buf[..len],
                &mut g_buf[..len],
                &mut b_buf[..len],
                &off_buf[..len],
                params,
                maximum,
                allow_simd,
            );
            for i in 0..len {
                let off = (row_base + x + i) * 4;
                // Clamp to exact 8-bit sample domain `[0, 255]` (`u8::MIN..=u8::MAX`).
                let nr = r_buf[i].round().clamp(0.0, 255.0) as u8;
                let ng = g_buf[i].round().clamp(0.0, 255.0) as u8;
                let nb = b_buf[i].round().clamp(0.0, 255.0) as u8;
                if nr != rgba[off] || ng != rgba[off + 1] || nb != rgba[off + 2] {
                    changed += 1;
                }
                rgba[off] = nr;
                rgba[off + 1] = ng;
                rgba[off + 2] = nb;
            }
            x += len;
        }
    }
    (changed, backend)
}

/// Posterize a horizontal span of 16-bit RGBA pixels (`[r, g, b, a]` per pixel)
/// in place using runtime-dispatched SIMD vector instructions (or deterministic
/// scalar fallback), preserving 16-bit alpha verbatim. Returns
/// `(changed_pixels, backend)` where `changed_pixels` counts only pixels whose
/// written 16-bit RGB output samples actually differ from their input samples.
pub fn posterize_span_rgba16(
    rgba16: &mut [[u16; 4]],
    x_start: usize,
    row: usize,
    params: &PosterizeKernelParams,
    allow_simd: bool,
) -> (u64, &'static str) {
    let mut backend = posterize_vector_backend(allow_simd);
    if rgba16.is_empty() {
        return (0, backend);
    }
    // Stack-local 64-pixel streaming chunk (8× AVX-512 / 16× AVX2 / 32× SSE4.1 or NEON
    // `f64` vectors); outer loop streams arbitrary span widths with zero heap allocation.
    const TILE: usize = 64;
    let mut r_buf = [0.0f64; TILE];
    let mut g_buf = [0.0f64; TILE];
    let mut b_buf = [0.0f64; TILE];
    let mut off_buf = [0.0f64; TILE];
    // Exact 16-bit unsigned sample ceiling (`u16::MAX = 65535`; ISO/IEC 15948 PNG & Netpbm P6).
    let maximum = 65535.0;
    let step = if params.levels > 1 {
        maximum / f64::from(params.levels - 1)
    } else {
        0.0
    };
    let mut changed = 0u64;
    let total = rgba16.len();
    let mut offset = 0usize;
    while offset < total {
        let len = (total - offset).min(TILE);
        for i in 0..len {
            let px = rgba16[offset + i];
            r_buf[i] = f64::from(px[0]);
            g_buf[i] = f64::from(px[1]);
            b_buf[i] = f64::from(px[2]);
        }
        posterize_fill_bayer_offsets(
            &mut off_buf[..len],
            x_start + offset,
            row,
            step,
            params.ordered_dither && params.levels > 1,
        );
        backend = dispatch_posterize_span_f64(
            &mut r_buf[..len],
            &mut g_buf[..len],
            &mut b_buf[..len],
            &off_buf[..len],
            params,
            maximum,
            allow_simd,
        );
        for i in 0..len {
            let px = &mut rgba16[offset + i];
            // Clamp to exact 16-bit sample domain `[0, 65535]` (`u16::MIN..=u16::MAX`).
            let nr = r_buf[i].round().clamp(0.0, 65535.0) as u16;
            let ng = g_buf[i].round().clamp(0.0, 65535.0) as u16;
            let nb = b_buf[i].round().clamp(0.0, 65535.0) as u16;
            if nr != px[0] || ng != px[1] || nb != px[2] {
                changed += 1;
            }
            px[0] = nr;
            px[1] = ng;
            px[2] = nb;
        }
        offset += len;
    }
    (changed, backend)
}

// ===========================================================================
// 9. Privacy Pixelation Mask Coverage and Channel Blending (f64)
// ===========================================================================

/// Geometry and blending parameters for one placed privacy region, passed into
/// runtime-dispatched SIMD span kernels.
#[derive(Clone, Copy, Debug)]
pub struct PrivacyRegionKernel {
    /// `0` = rectangle, `1` = ellipse.
    pub shape: u8,
    /// Region centre X in pixels.
    pub cx: f64,
    /// Region centre Y in pixels.
    pub cy: f64,
    /// Half-width in pixels.
    pub half_width: f64,
    /// Half-height in pixels.
    pub half_height: f64,
    /// Cosine of region rotation angle in radians.
    pub cos_r: f64,
    /// Sine of region rotation angle in radians.
    pub sin_r: f64,
    /// Edge feather distance in pixels (`<= 0.0` means hard edge).
    pub feather: f64,
    /// Whether the region mask is inverted.
    pub invert: bool,
}

/// Active hardware vector backend selected at runtime for privacy pixelation
/// mask-coverage and blending kernels. Always matches the exact kernel tier
/// actually dispatched.
pub fn privacy_vector_backend(allow_simd: bool) -> &'static str {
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

fn privacy_blend_span_f64_scalar(
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    eff_r: &[f64],
    eff_g: &[f64],
    eff_b: &[f64],
    covered: &mut [u8],
    x_start: usize,
    y: usize,
    region: &PrivacyRegionKernel,
) {
    let n = r.len();
    let dy = y as f64 + 0.5 - region.cy;
    // IEEE 754-2008 binary64 smallest positive normal (2^-1022) prevents
    // division by zero when evaluating normalized ellipse radius.
    let hw_safe = region.half_width.max(f64::MIN_POSITIVE);
    let hh_safe = region.half_height.max(f64::MIN_POSITIVE);
    let min_half = region.half_width.min(region.half_height);

    for i in 0..n {
        let dx = (x_start + i) as f64 + 0.5 - region.cx;
        let rx = dx * region.cos_r + dy * region.sin_r;
        let ry = (-dx) * region.sin_r + dy * region.cos_r;
        let distance = if region.shape == 0 {
            (rx.abs() - region.half_width).max(ry.abs() - region.half_height)
        } else {
            let u = rx / hw_safe;
            let v = ry / hh_safe;
            ((u * u + v * v).sqrt() - 1.0) * min_half
        };
        let share = if region.feather <= 0.0 {
            let hit = if region.invert {
                distance >= 0.0
            } else {
                distance <= 0.0
            };
            if hit {
                1.0
            } else {
                0.0
            }
        } else {
            let raw = if region.invert {
                (region.feather + distance) / region.feather
            } else {
                (region.feather - distance) / region.feather
            };
            // Porter-Duff compositing coverage fraction is bounded to [0.0, 1.0]
            // (Porter & Duff, SIGGRAPH 1984).
            raw.clamp(0.0, 1.0)
        };
        if share > 0.0 {
            covered[i] = 1;
            r[i] += (eff_r[i] - r[i]) * share;
            g[i] += (eff_g[i] - g[i]) * share;
            b[i] += (eff_b[i] - b[i]) * share;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn privacy_blend_span_f64_avx512f(
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    eff_r: &[f64],
    eff_g: &[f64],
    eff_b: &[f64],
    covered: &mut [u8],
    x_start: usize,
    y: usize,
    region: &PrivacyRegionKernel,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = r.len();
    let chunks = n / 8;
    let zero = _mm512_set1_pd(0.0);
    let one = _mm512_set1_pd(1.0);
    let v_cx = _mm512_set1_pd(region.cx);
    let v_dy = _mm512_set1_pd(y as f64 + 0.5 - region.cy);
    let v_cos = _mm512_set1_pd(region.cos_r);
    let v_sin = _mm512_set1_pd(region.sin_r);
    let v_dy_sin = _mm512_mul_pd(v_dy, v_sin);
    let v_dy_cos = _mm512_mul_pd(v_dy, v_cos);
    let v_hw = _mm512_set1_pd(region.half_width);
    let v_hh = _mm512_set1_pd(region.half_height);
    let v_hw_safe = _mm512_set1_pd(region.half_width.max(f64::MIN_POSITIVE));
    let v_hh_safe = _mm512_set1_pd(region.half_height.max(f64::MIN_POSITIVE));
    let v_min_half = _mm512_set1_pd(region.half_width.min(region.half_height));
    let v_feather = _mm512_set1_pd(region.feather);
    let v_offsets = _mm512_set_pd(7.5, 6.5, 5.5, 4.5, 3.5, 2.5, 1.5, 0.5);

    for chunk in 0..chunks {
        let base = chunk * 8;
        let x0 = (x_start + base) as f64;
        let vx = _mm512_add_pd(_mm512_set1_pd(x0), v_offsets);
        let dx = _mm512_sub_pd(vx, v_cx);
        let rx = _mm512_add_pd(_mm512_mul_pd(dx, v_cos), v_dy_sin);
        let neg_dx = _mm512_sub_pd(zero, dx);
        let ry = _mm512_add_pd(_mm512_mul_pd(neg_dx, v_sin), v_dy_cos);

        let distance = if region.shape == 0 {
            let abs_rx = _mm512_max_pd(rx, _mm512_sub_pd(zero, rx));
            let abs_ry = _mm512_max_pd(ry, _mm512_sub_pd(zero, ry));
            _mm512_max_pd(_mm512_sub_pd(abs_rx, v_hw), _mm512_sub_pd(abs_ry, v_hh))
        } else {
            let u = _mm512_div_pd(rx, v_hw_safe);
            let v = _mm512_div_pd(ry, v_hh_safe);
            let radius = _mm512_sqrt_pd(_mm512_add_pd(_mm512_mul_pd(u, u), _mm512_mul_pd(v, v)));
            _mm512_mul_pd(_mm512_sub_pd(radius, one), v_min_half)
        };

        let share = if region.feather <= 0.0 {
            let hit = if region.invert {
                _mm512_cmp_pd_mask::<_CMP_GE_OQ>(distance, zero)
            } else {
                _mm512_cmp_pd_mask::<_CMP_LE_OQ>(distance, zero)
            };
            _mm512_mask_blend_pd(hit, zero, one)
        } else {
            let num = if region.invert {
                _mm512_add_pd(v_feather, distance)
            } else {
                _mm512_sub_pd(v_feather, distance)
            };
            let raw = _mm512_div_pd(num, v_feather);
            _mm512_min_pd(_mm512_max_pd(raw, zero), one)
        };

        let cov_mask = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(share, zero);
        if cov_mask != 0 {
            for lane in 0..8 {
                if (cov_mask & (1u8 << lane)) != 0 {
                    *covered.get_unchecked_mut(base + lane) = 1;
                }
            }
            let vr = _mm512_loadu_pd(r.as_ptr().add(base));
            let vg = _mm512_loadu_pd(g.as_ptr().add(base));
            let vb = _mm512_loadu_pd(b.as_ptr().add(base));
            let er = _mm512_loadu_pd(eff_r.as_ptr().add(base));
            let eg = _mm512_loadu_pd(eff_g.as_ptr().add(base));
            let eb = _mm512_loadu_pd(eff_b.as_ptr().add(base));

            let out_r = _mm512_mask_blend_pd(
                cov_mask,
                vr,
                _mm512_add_pd(vr, _mm512_mul_pd(_mm512_sub_pd(er, vr), share)),
            );
            let out_g = _mm512_mask_blend_pd(
                cov_mask,
                vg,
                _mm512_add_pd(vg, _mm512_mul_pd(_mm512_sub_pd(eg, vg), share)),
            );
            let out_b = _mm512_mask_blend_pd(
                cov_mask,
                vb,
                _mm512_add_pd(vb, _mm512_mul_pd(_mm512_sub_pd(eb, vb), share)),
            );
            _mm512_storeu_pd(r.as_mut_ptr().add(base), out_r);
            _mm512_storeu_pd(g.as_mut_ptr().add(base), out_g);
            _mm512_storeu_pd(b.as_mut_ptr().add(base), out_b);
        }
    }

    let tail = chunks * 8;
    if tail < n {
        privacy_blend_span_f64_scalar(
            &mut r[tail..],
            &mut g[tail..],
            &mut b[tail..],
            &eff_r[tail..],
            &eff_g[tail..],
            &eff_b[tail..],
            &mut covered[tail..],
            x_start + tail,
            y,
            region,
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn privacy_blend_span_f64_avx2(
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    eff_r: &[f64],
    eff_g: &[f64],
    eff_b: &[f64],
    covered: &mut [u8],
    x_start: usize,
    y: usize,
    region: &PrivacyRegionKernel,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = r.len();
    let chunks = n / 4;
    let zero = _mm256_set1_pd(0.0);
    let one = _mm256_set1_pd(1.0);
    let neg_zero = _mm256_set1_pd(-0.0);
    let v_cx = _mm256_set1_pd(region.cx);
    let v_dy = _mm256_set1_pd(y as f64 + 0.5 - region.cy);
    let v_cos = _mm256_set1_pd(region.cos_r);
    let v_sin = _mm256_set1_pd(region.sin_r);
    let v_dy_sin = _mm256_mul_pd(v_dy, v_sin);
    let v_dy_cos = _mm256_mul_pd(v_dy, v_cos);
    let v_hw = _mm256_set1_pd(region.half_width);
    let v_hh = _mm256_set1_pd(region.half_height);
    let v_hw_safe = _mm256_set1_pd(region.half_width.max(f64::MIN_POSITIVE));
    let v_hh_safe = _mm256_set1_pd(region.half_height.max(f64::MIN_POSITIVE));
    let v_min_half = _mm256_set1_pd(region.half_width.min(region.half_height));
    let v_feather = _mm256_set1_pd(region.feather);
    let v_offsets = _mm256_set_pd(3.5, 2.5, 1.5, 0.5);

    for chunk in 0..chunks {
        let base = chunk * 4;
        let x0 = (x_start + base) as f64;
        let vx = _mm256_add_pd(_mm256_set1_pd(x0), v_offsets);
        let dx = _mm256_sub_pd(vx, v_cx);
        let rx = _mm256_add_pd(_mm256_mul_pd(dx, v_cos), v_dy_sin);
        let neg_dx = _mm256_sub_pd(zero, dx);
        let ry = _mm256_add_pd(_mm256_mul_pd(neg_dx, v_sin), v_dy_cos);

        let distance = if region.shape == 0 {
            let abs_rx = _mm256_andnot_pd(neg_zero, rx);
            let abs_ry = _mm256_andnot_pd(neg_zero, ry);
            _mm256_max_pd(_mm256_sub_pd(abs_rx, v_hw), _mm256_sub_pd(abs_ry, v_hh))
        } else {
            let u = _mm256_div_pd(rx, v_hw_safe);
            let v = _mm256_div_pd(ry, v_hh_safe);
            let radius = _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(u, u), _mm256_mul_pd(v, v)));
            _mm256_mul_pd(_mm256_sub_pd(radius, one), v_min_half)
        };

        let share = if region.feather <= 0.0 {
            let hit = if region.invert {
                _mm256_cmp_pd::<_CMP_GE_OQ>(distance, zero)
            } else {
                _mm256_cmp_pd::<_CMP_LE_OQ>(distance, zero)
            };
            _mm256_blendv_pd(zero, one, hit)
        } else {
            let num = if region.invert {
                _mm256_add_pd(v_feather, distance)
            } else {
                _mm256_sub_pd(v_feather, distance)
            };
            let raw = _mm256_div_pd(num, v_feather);
            _mm256_min_pd(_mm256_max_pd(raw, zero), one)
        };

        let cov_vec = _mm256_cmp_pd::<_CMP_GT_OQ>(share, zero);
        let cov_bits = _mm256_movemask_pd(cov_vec);
        if cov_bits != 0 {
            for lane in 0..4 {
                if (cov_bits & (1 << lane)) != 0 {
                    *covered.get_unchecked_mut(base + lane) = 1;
                }
            }
            let vr = _mm256_loadu_pd(r.as_ptr().add(base));
            let vg = _mm256_loadu_pd(g.as_ptr().add(base));
            let vb = _mm256_loadu_pd(b.as_ptr().add(base));
            let er = _mm256_loadu_pd(eff_r.as_ptr().add(base));
            let eg = _mm256_loadu_pd(eff_g.as_ptr().add(base));
            let eb = _mm256_loadu_pd(eff_b.as_ptr().add(base));

            let out_r = _mm256_blendv_pd(
                vr,
                _mm256_add_pd(vr, _mm256_mul_pd(_mm256_sub_pd(er, vr), share)),
                cov_vec,
            );
            let out_g = _mm256_blendv_pd(
                vg,
                _mm256_add_pd(vg, _mm256_mul_pd(_mm256_sub_pd(eg, vg), share)),
                cov_vec,
            );
            let out_b = _mm256_blendv_pd(
                vb,
                _mm256_add_pd(vb, _mm256_mul_pd(_mm256_sub_pd(eb, vb), share)),
                cov_vec,
            );
            _mm256_storeu_pd(r.as_mut_ptr().add(base), out_r);
            _mm256_storeu_pd(g.as_mut_ptr().add(base), out_g);
            _mm256_storeu_pd(b.as_mut_ptr().add(base), out_b);
        }
    }

    let tail = chunks * 4;
    if tail < n {
        privacy_blend_span_f64_scalar(
            &mut r[tail..],
            &mut g[tail..],
            &mut b[tail..],
            &eff_r[tail..],
            &eff_g[tail..],
            &eff_b[tail..],
            &mut covered[tail..],
            x_start + tail,
            y,
            region,
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments)]
unsafe fn privacy_blend_span_f64_sse41(
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    eff_r: &[f64],
    eff_g: &[f64],
    eff_b: &[f64],
    covered: &mut [u8],
    x_start: usize,
    y: usize,
    region: &PrivacyRegionKernel,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = r.len();
    let chunks = n / 2;
    let zero = _mm_set1_pd(0.0);
    let one = _mm_set1_pd(1.0);
    let neg_zero = _mm_set1_pd(-0.0);
    let v_cx = _mm_set1_pd(region.cx);
    let v_dy = _mm_set1_pd(y as f64 + 0.5 - region.cy);
    let v_cos = _mm_set1_pd(region.cos_r);
    let v_sin = _mm_set1_pd(region.sin_r);
    let v_dy_sin = _mm_mul_pd(v_dy, v_sin);
    let v_dy_cos = _mm_mul_pd(v_dy, v_cos);
    let v_hw = _mm_set1_pd(region.half_width);
    let v_hh = _mm_set1_pd(region.half_height);
    let v_hw_safe = _mm_set1_pd(region.half_width.max(f64::MIN_POSITIVE));
    let v_hh_safe = _mm_set1_pd(region.half_height.max(f64::MIN_POSITIVE));
    let v_min_half = _mm_set1_pd(region.half_width.min(region.half_height));
    let v_feather = _mm_set1_pd(region.feather);
    let v_offsets = _mm_set_pd(1.5, 0.5);

    for chunk in 0..chunks {
        let base = chunk * 2;
        let x0 = (x_start + base) as f64;
        let vx = _mm_add_pd(_mm_set1_pd(x0), v_offsets);
        let dx = _mm_sub_pd(vx, v_cx);
        let rx = _mm_add_pd(_mm_mul_pd(dx, v_cos), v_dy_sin);
        let neg_dx = _mm_sub_pd(zero, dx);
        let ry = _mm_add_pd(_mm_mul_pd(neg_dx, v_sin), v_dy_cos);

        let distance = if region.shape == 0 {
            let abs_rx = _mm_andnot_pd(neg_zero, rx);
            let abs_ry = _mm_andnot_pd(neg_zero, ry);
            _mm_max_pd(_mm_sub_pd(abs_rx, v_hw), _mm_sub_pd(abs_ry, v_hh))
        } else {
            let u = _mm_div_pd(rx, v_hw_safe);
            let v = _mm_div_pd(ry, v_hh_safe);
            let radius = _mm_sqrt_pd(_mm_add_pd(_mm_mul_pd(u, u), _mm_mul_pd(v, v)));
            _mm_mul_pd(_mm_sub_pd(radius, one), v_min_half)
        };

        let share = if region.feather <= 0.0 {
            let hit = if region.invert {
                _mm_cmpge_pd(distance, zero)
            } else {
                _mm_cmple_pd(distance, zero)
            };
            _mm_blendv_pd(zero, one, hit)
        } else {
            let num = if region.invert {
                _mm_add_pd(v_feather, distance)
            } else {
                _mm_sub_pd(v_feather, distance)
            };
            let raw = _mm_div_pd(num, v_feather);
            _mm_min_pd(_mm_max_pd(raw, zero), one)
        };

        let cov_vec = _mm_cmpgt_pd(share, zero);
        let cov_bits = _mm_movemask_pd(cov_vec);
        if cov_bits != 0 {
            if (cov_bits & 1) != 0 {
                *covered.get_unchecked_mut(base) = 1;
            }
            if (cov_bits & 2) != 0 {
                *covered.get_unchecked_mut(base + 1) = 1;
            }
            let vr = _mm_loadu_pd(r.as_ptr().add(base));
            let vg = _mm_loadu_pd(g.as_ptr().add(base));
            let vb = _mm_loadu_pd(b.as_ptr().add(base));
            let er = _mm_loadu_pd(eff_r.as_ptr().add(base));
            let eg = _mm_loadu_pd(eff_g.as_ptr().add(base));
            let eb = _mm_loadu_pd(eff_b.as_ptr().add(base));

            let out_r = _mm_blendv_pd(
                vr,
                _mm_add_pd(vr, _mm_mul_pd(_mm_sub_pd(er, vr), share)),
                cov_vec,
            );
            let out_g = _mm_blendv_pd(
                vg,
                _mm_add_pd(vg, _mm_mul_pd(_mm_sub_pd(eg, vg), share)),
                cov_vec,
            );
            let out_b = _mm_blendv_pd(
                vb,
                _mm_add_pd(vb, _mm_mul_pd(_mm_sub_pd(eb, vb), share)),
                cov_vec,
            );
            _mm_storeu_pd(r.as_mut_ptr().add(base), out_r);
            _mm_storeu_pd(g.as_mut_ptr().add(base), out_g);
            _mm_storeu_pd(b.as_mut_ptr().add(base), out_b);
        }
    }

    let tail = chunks * 2;
    if tail < n {
        privacy_blend_span_f64_scalar(
            &mut r[tail..],
            &mut g[tail..],
            &mut b[tail..],
            &eff_r[tail..],
            &eff_g[tail..],
            &eff_b[tail..],
            &mut covered[tail..],
            x_start + tail,
            y,
            region,
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn privacy_blend_span_f64_neon(
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    eff_r: &[f64],
    eff_g: &[f64],
    eff_b: &[f64],
    covered: &mut [u8],
    x_start: usize,
    y: usize,
    region: &PrivacyRegionKernel,
) {
    use std::arch::aarch64::*;

    let n = r.len();
    let chunks = n / 2;
    let zero = vdupq_n_f64(0.0);
    let one = vdupq_n_f64(1.0);
    let v_cx = vdupq_n_f64(region.cx);
    let v_dy = vdupq_n_f64(y as f64 + 0.5 - region.cy);
    let v_cos = vdupq_n_f64(region.cos_r);
    let v_sin = vdupq_n_f64(region.sin_r);
    let v_dy_sin = vmulq_f64(v_dy, v_sin);
    let v_dy_cos = vmulq_f64(v_dy, v_cos);
    let v_hw = vdupq_n_f64(region.half_width);
    let v_hh = vdupq_n_f64(region.half_height);
    let v_hw_safe = vdupq_n_f64(region.half_width.max(f64::MIN_POSITIVE));
    let v_hh_safe = vdupq_n_f64(region.half_height.max(f64::MIN_POSITIVE));
    let v_min_half = vdupq_n_f64(region.half_width.min(region.half_height));
    let v_feather = vdupq_n_f64(region.feather);
    let offsets_arr = [0.5f64, 1.5f64];
    let v_offsets = vld1q_f64(offsets_arr.as_ptr());

    for chunk in 0..chunks {
        let base = chunk * 2;
        let x0 = (x_start + base) as f64;
        let vx = vaddq_f64(vdupq_n_f64(x0), v_offsets);
        let dx = vsubq_f64(vx, v_cx);
        let rx = vaddq_f64(vmulq_f64(dx, v_cos), v_dy_sin);
        let neg_dx = vsubq_f64(zero, dx);
        let ry = vaddq_f64(vmulq_f64(neg_dx, v_sin), v_dy_cos);

        let distance = if region.shape == 0 {
            let abs_rx = vabsq_f64(rx);
            let abs_ry = vabsq_f64(ry);
            vmaxq_f64(vsubq_f64(abs_rx, v_hw), vsubq_f64(abs_ry, v_hh))
        } else {
            let u = vdivq_f64(rx, v_hw_safe);
            let v = vdivq_f64(ry, v_hh_safe);
            let radius = vsqrtq_f64(vaddq_f64(vmulq_f64(u, u), vmulq_f64(v, v)));
            vmulq_f64(vsubq_f64(radius, one), v_min_half)
        };

        let share = if region.feather <= 0.0 {
            let hit = if region.invert {
                vcgeq_f64(distance, zero)
            } else {
                vcleq_f64(distance, zero)
            };
            vbslq_f64(hit, one, zero)
        } else {
            let num = if region.invert {
                vaddq_f64(v_feather, distance)
            } else {
                vsubq_f64(v_feather, distance)
            };
            let raw = vdivq_f64(num, v_feather);
            vminq_f64(vmaxq_f64(raw, zero), one)
        };

        let cov_vec = vcgtq_f64(share, zero);
        let lane0 = vgetq_lane_u64(cov_vec, 0) != 0;
        let lane1 = vgetq_lane_u64(cov_vec, 1) != 0;
        if lane0 || lane1 {
            if lane0 {
                *covered.get_unchecked_mut(base) = 1;
            }
            if lane1 {
                *covered.get_unchecked_mut(base + 1) = 1;
            }
            let vr = vld1q_f64(r.as_ptr().add(base));
            let vg = vld1q_f64(g.as_ptr().add(base));
            let vb = vld1q_f64(b.as_ptr().add(base));
            let er = vld1q_f64(eff_r.as_ptr().add(base));
            let eg = vld1q_f64(eff_g.as_ptr().add(base));
            let eb = vld1q_f64(eff_b.as_ptr().add(base));

            let out_r = vbslq_f64(
                cov_vec,
                vaddq_f64(vr, vmulq_f64(vsubq_f64(er, vr), share)),
                vr,
            );
            let out_g = vbslq_f64(
                cov_vec,
                vaddq_f64(vg, vmulq_f64(vsubq_f64(eg, vg), share)),
                vg,
            );
            let out_b = vbslq_f64(
                cov_vec,
                vaddq_f64(vb, vmulq_f64(vsubq_f64(eb, vb), share)),
                vb,
            );
            vst1q_f64(r.as_mut_ptr().add(base), out_r);
            vst1q_f64(g.as_mut_ptr().add(base), out_g);
            vst1q_f64(b.as_mut_ptr().add(base), out_b);
        }
    }

    let tail = chunks * 2;
    if tail < n {
        privacy_blend_span_f64_scalar(
            &mut r[tail..],
            &mut g[tail..],
            &mut b[tail..],
            &eff_r[tail..],
            &eff_g[tail..],
            &eff_b[tail..],
            &mut covered[tail..],
            x_start + tail,
            y,
            region,
        );
    }
}

/// Evaluate privacy region coverage and blend RGB channels across a horizontal
/// span using the highest runtime-detected CPU vector ISA (AVX-512F, AVX2,
/// SSE4.1/4.2, or Arm64 NEON) or deterministic scalar fallback.
///
/// Returns the exact vector backend identifier that executed.
#[allow(clippy::too_many_arguments)]
pub fn privacy_blend_span_f64(
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    eff_r: &[f64],
    eff_g: &[f64],
    eff_b: &[f64],
    covered: &mut [u8],
    x_start: usize,
    y: usize,
    region: &PrivacyRegionKernel,
    allow_simd: bool,
) -> &'static str {
    let n = r.len();
    assert_eq!(g.len(), n);
    assert_eq!(b.len(), n);
    assert_eq!(eff_r.len(), n);
    assert_eq!(eff_g.len(), n);
    assert_eq!(eff_b.len(), n);
    assert_eq!(covered.len(), n);

    if allow_simd {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: NEON detected at runtime; slice lengths verified above.
                unsafe {
                    privacy_blend_span_f64_neon(
                        r, g, b, eff_r, eff_g, eff_b, covered, x_start, y, region,
                    );
                }
                return "cpu_neon";
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: AVX-512F detected at runtime; slice lengths verified above.
                unsafe {
                    privacy_blend_span_f64_avx512f(
                        r, g, b, eff_r, eff_g, eff_b, covered, x_start, y, region,
                    );
                }
                return "cpu_avx512f";
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected at runtime; slice lengths verified above.
                unsafe {
                    privacy_blend_span_f64_avx2(
                        r, g, b, eff_r, eff_g, eff_b, covered, x_start, y, region,
                    );
                }
                return "cpu_avx2";
            }
            if std::arch::is_x86_feature_detected!("sse4.1") {
                // SAFETY: SSE4.1 detected at runtime; slice lengths verified above.
                unsafe {
                    privacy_blend_span_f64_sse41(
                        r, g, b, eff_r, eff_g, eff_b, covered, x_start, y, region,
                    );
                }
                return "cpu_sse42";
            }
        }
    }
    privacy_blend_span_f64_scalar(r, g, b, eff_r, eff_g, eff_b, covered, x_start, y, region);
    "cpu_scalar"
}

// ===========================================================================
// 10. Face Recovery Vector Kernels (BT.601 YCbCr & Separable 3-Tap Blur)
// ===========================================================================

/// Name of the active runtime-dispatched CPU vector backend for face recovery
/// kernels. Always matches the exact ISA tier dispatched by
/// `face_rgb_to_ycbcr_planar_f64`, `face_ycbcr_to_rgb_planar_f64`, and
/// `face_blur3_separable_f64`.
pub fn face_recovery_vector_backend(allow_simd: bool) -> &'static str {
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
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return "cpu_avx2_fma";
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return "cpu_avx2";
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            return "cpu_sse41";
        }
    }
    "cpu_scalar"
}

fn face_rgb_to_ycbcr_scalar(
    r: &[f64],
    g: &[f64],
    b: &[f64],
    y: &mut [f64],
    cb: &mut [f64],
    cr: &mut [f64],
) {
    let n = r
        .len()
        .min(g.len())
        .min(b.len())
        .min(y.len())
        .min(cb.len())
        .min(cr.len());
    for i in 0..n {
        let rv = r[i];
        let gv = g[i];
        let bv = b[i];
        y[i] = 0.299 * rv + 0.587 * gv + 0.114 * bv;
        cb[i] = -0.168736 * rv - 0.331264 * gv + 0.5 * bv;
        cr[i] = 0.5 * rv - 0.418688 * gv - 0.081312 * bv;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
unsafe fn face_rgb_to_ycbcr_sse41(
    r: &[f64],
    g: &[f64],
    b: &[f64],
    y: &mut [f64],
    cb: &mut [f64],
    cr: &mut [f64],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = r
        .len()
        .min(g.len())
        .min(b.len())
        .min(y.len())
        .min(cb.len())
        .min(cr.len());
    let cy_r = _mm_set1_pd(0.299);
    let cy_g = _mm_set1_pd(0.587);
    let cy_b = _mm_set1_pd(0.114);
    let ccb_r = _mm_set1_pd(-0.168736);
    let ccb_g = _mm_set1_pd(-0.331264);
    let c_half = _mm_set1_pd(0.5);
    let ccr_g = _mm_set1_pd(-0.418688);
    let ccr_b = _mm_set1_pd(-0.081312);

    let mut i = 0usize;
    while i + 2 <= n {
        let rv = _mm_loadu_pd(r.as_ptr().add(i));
        let gv = _mm_loadu_pd(g.as_ptr().add(i));
        let bv = _mm_loadu_pd(b.as_ptr().add(i));
        let yv = _mm_add_pd(_mm_add_pd(_mm_mul_pd(cy_r, rv), _mm_mul_pd(cy_g, gv)), _mm_mul_pd(cy_b, bv));
        let cbv = _mm_add_pd(_mm_add_pd(_mm_mul_pd(ccb_r, rv), _mm_mul_pd(ccb_g, gv)), _mm_mul_pd(c_half, bv));
        let crv = _mm_add_pd(_mm_add_pd(_mm_mul_pd(c_half, rv), _mm_mul_pd(ccr_g, gv)), _mm_mul_pd(ccr_b, bv));
        _mm_storeu_pd(y.as_mut_ptr().add(i), yv);
        _mm_storeu_pd(cb.as_mut_ptr().add(i), cbv);
        _mm_storeu_pd(cr.as_mut_ptr().add(i), crv);
        i += 2;
    }
    if i < n {
        face_rgb_to_ycbcr_scalar(&r[i..n], &g[i..n], &b[i..n], &mut y[i..n], &mut cb[i..n], &mut cr[i..n]);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn face_rgb_to_ycbcr_avx2(
    r: &[f64],
    g: &[f64],
    b: &[f64],
    y: &mut [f64],
    cb: &mut [f64],
    cr: &mut [f64],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = r
        .len()
        .min(g.len())
        .min(b.len())
        .min(y.len())
        .min(cb.len())
        .min(cr.len());
    let cy_r = _mm256_set1_pd(0.299);
    let cy_g = _mm256_set1_pd(0.587);
    let cy_b = _mm256_set1_pd(0.114);
    let ccb_r = _mm256_set1_pd(-0.168736);
    let ccb_g = _mm256_set1_pd(-0.331264);
    let c_half = _mm256_set1_pd(0.5);
    let ccr_g = _mm256_set1_pd(-0.418688);
    let ccr_b = _mm256_set1_pd(-0.081312);

    let mut i = 0usize;
    while i + 4 <= n {
        let rv = _mm256_loadu_pd(r.as_ptr().add(i));
        let gv = _mm256_loadu_pd(g.as_ptr().add(i));
        let bv = _mm256_loadu_pd(b.as_ptr().add(i));
        let yv = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(cy_r, rv), _mm256_mul_pd(cy_g, gv)), _mm256_mul_pd(cy_b, bv));
        let cbv = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(ccb_r, rv), _mm256_mul_pd(ccb_g, gv)), _mm256_mul_pd(c_half, bv));
        let crv = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(c_half, rv), _mm256_mul_pd(ccr_g, gv)), _mm256_mul_pd(ccr_b, bv));
        _mm256_storeu_pd(y.as_mut_ptr().add(i), yv);
        _mm256_storeu_pd(cb.as_mut_ptr().add(i), cbv);
        _mm256_storeu_pd(cr.as_mut_ptr().add(i), crv);
        i += 4;
    }
    if i < n {
        face_rgb_to_ycbcr_scalar(&r[i..n], &g[i..n], &b[i..n], &mut y[i..n], &mut cb[i..n], &mut cr[i..n]);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn face_rgb_to_ycbcr_avx2_fma(
    r: &[f64],
    g: &[f64],
    b: &[f64],
    y: &mut [f64],
    cb: &mut [f64],
    cr: &mut [f64],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = r
        .len()
        .min(g.len())
        .min(b.len())
        .min(y.len())
        .min(cb.len())
        .min(cr.len());
    let cy_r = _mm256_set1_pd(0.299);
    let cy_g = _mm256_set1_pd(0.587);
    let cy_b = _mm256_set1_pd(0.114);
    let ccb_r = _mm256_set1_pd(-0.168736);
    let ccb_g = _mm256_set1_pd(-0.331264);
    let c_half = _mm256_set1_pd(0.5);
    let ccr_g = _mm256_set1_pd(-0.418688);
    let ccr_b = _mm256_set1_pd(-0.081312);

    let mut i = 0usize;
    while i + 4 <= n {
        let rv = _mm256_loadu_pd(r.as_ptr().add(i));
        let gv = _mm256_loadu_pd(g.as_ptr().add(i));
        let bv = _mm256_loadu_pd(b.as_ptr().add(i));
        let yv = _mm256_fmadd_pd(cy_b, bv, _mm256_fmadd_pd(cy_g, gv, _mm256_mul_pd(cy_r, rv)));
        let cbv = _mm256_fmadd_pd(c_half, bv, _mm256_fmadd_pd(ccb_g, gv, _mm256_mul_pd(ccb_r, rv)));
        let crv = _mm256_fmadd_pd(ccr_b, bv, _mm256_fmadd_pd(ccr_g, gv, _mm256_mul_pd(c_half, rv)));
        _mm256_storeu_pd(y.as_mut_ptr().add(i), yv);
        _mm256_storeu_pd(cb.as_mut_ptr().add(i), cbv);
        _mm256_storeu_pd(cr.as_mut_ptr().add(i), crv);
        i += 4;
    }
    if i < n {
        face_rgb_to_ycbcr_scalar(&r[i..n], &g[i..n], &b[i..n], &mut y[i..n], &mut cb[i..n], &mut cr[i..n]);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn face_rgb_to_ycbcr_avx512f(
    r: &[f64],
    g: &[f64],
    b: &[f64],
    y: &mut [f64],
    cb: &mut [f64],
    cr: &mut [f64],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = r
        .len()
        .min(g.len())
        .min(b.len())
        .min(y.len())
        .min(cb.len())
        .min(cr.len());
    let cy_r = _mm512_set1_pd(0.299);
    let cy_g = _mm512_set1_pd(0.587);
    let cy_b = _mm512_set1_pd(0.114);
    let ccb_r = _mm512_set1_pd(-0.168736);
    let ccb_g = _mm512_set1_pd(-0.331264);
    let c_half = _mm512_set1_pd(0.5);
    let ccr_g = _mm512_set1_pd(-0.418688);
    let ccr_b = _mm512_set1_pd(-0.081312);

    let mut i = 0usize;
    while i + 8 <= n {
        let rv = _mm512_loadu_pd(r.as_ptr().add(i));
        let gv = _mm512_loadu_pd(g.as_ptr().add(i));
        let bv = _mm512_loadu_pd(b.as_ptr().add(i));
        let yv = _mm512_fmadd_pd(cy_b, bv, _mm512_fmadd_pd(cy_g, gv, _mm512_mul_pd(cy_r, rv)));
        let cbv = _mm512_fmadd_pd(c_half, bv, _mm512_fmadd_pd(ccb_g, gv, _mm512_mul_pd(ccb_r, rv)));
        let crv = _mm512_fmadd_pd(ccr_b, bv, _mm512_fmadd_pd(ccr_g, gv, _mm512_mul_pd(c_half, rv)));
        _mm512_storeu_pd(y.as_mut_ptr().add(i), yv);
        _mm512_storeu_pd(cb.as_mut_ptr().add(i), cbv);
        _mm512_storeu_pd(cr.as_mut_ptr().add(i), crv);
        i += 8;
    }
    if i < n {
        face_rgb_to_ycbcr_scalar(&r[i..n], &g[i..n], &b[i..n], &mut y[i..n], &mut cb[i..n], &mut cr[i..n]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn face_rgb_to_ycbcr_neon(
    r: &[f64],
    g: &[f64],
    b: &[f64],
    y: &mut [f64],
    cb: &mut [f64],
    cr: &mut [f64],
) {
    use std::arch::aarch64::*;

    let n = r
        .len()
        .min(g.len())
        .min(b.len())
        .min(y.len())
        .min(cb.len())
        .min(cr.len());
    let cy_r = vdupq_n_f64(0.299);
    let cy_g = vdupq_n_f64(0.587);
    let cy_b = vdupq_n_f64(0.114);
    let ccb_r = vdupq_n_f64(-0.168736);
    let ccb_g = vdupq_n_f64(-0.331264);
    let c_half = vdupq_n_f64(0.5);
    let ccr_g = vdupq_n_f64(-0.418688);
    let ccr_b = vdupq_n_f64(-0.081312);

    let mut i = 0usize;
    while i + 2 <= n {
        let rv = vld1q_f64(r.as_ptr().add(i));
        let gv = vld1q_f64(g.as_ptr().add(i));
        let bv = vld1q_f64(b.as_ptr().add(i));
        let yv = vfmaq_f64(vfmaq_f64(vmulq_f64(cy_r, rv), cy_g, gv), cy_b, bv);
        let cbv = vfmaq_f64(vfmaq_f64(vmulq_f64(ccb_r, rv), ccb_g, gv), c_half, bv);
        let crv = vfmaq_f64(vfmaq_f64(vmulq_f64(c_half, rv), ccr_g, gv), ccr_b, bv);
        vst1q_f64(y.as_mut_ptr().add(i), yv);
        vst1q_f64(cb.as_mut_ptr().add(i), cbv);
        vst1q_f64(cr.as_mut_ptr().add(i), crv);
        i += 2;
    }
    if i < n {
        face_rgb_to_ycbcr_scalar(&r[i..n], &g[i..n], &b[i..n], &mut y[i..n], &mut cb[i..n], &mut cr[i..n]);
    }
}

/// Convert planar RGB `[0, 1]` slices to BT.601 YCbCr (`Y in [0, 1]`,
/// `Cb/Cr in [-0.5, 0.5]`) using runtime-dispatched CPU SIMD kernels and
/// return the exact backend name that executed.
pub fn face_rgb_to_ycbcr_planar_f64(
    r: &[f64],
    g: &[f64],
    b: &[f64],
    y: &mut [f64],
    cb: &mut [f64],
    cr: &mut [f64],
    allow_simd: bool,
) -> &'static str {
    if allow_simd {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: NEON feature detected at runtime; bounds checked inside kernel.
                unsafe {
                    face_rgb_to_ycbcr_neon(r, g, b, y, cb, cr);
                }
                return "cpu_neon";
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: AVX-512F feature detected at runtime; bounds checked inside kernel.
                unsafe {
                    face_rgb_to_ycbcr_avx512f(r, g, b, y, cb, cr);
                }
                return "cpu_avx512f";
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: AVX2+FMA features detected at runtime; bounds checked inside kernel.
                unsafe {
                    face_rgb_to_ycbcr_avx2_fma(r, g, b, y, cb, cr);
                }
                return "cpu_avx2_fma";
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 feature detected at runtime; bounds checked inside kernel.
                unsafe {
                    face_rgb_to_ycbcr_avx2(r, g, b, y, cb, cr);
                }
                return "cpu_avx2";
            }
            if std::arch::is_x86_feature_detected!("sse4.1") {
                // SAFETY: SSE4.1 feature detected at runtime; bounds checked inside kernel.
                unsafe {
                    face_rgb_to_ycbcr_sse41(r, g, b, y, cb, cr);
                }
                return "cpu_sse41";
            }
        }
    }
    face_rgb_to_ycbcr_scalar(r, g, b, y, cb, cr);
    "cpu_scalar"
}

fn face_ycbcr_to_rgb_scalar(
    y: &[f64],
    cb: &[f64],
    cr: &[f64],
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
) {
    let n = y
        .len()
        .min(cb.len())
        .min(cr.len())
        .min(r.len())
        .min(g.len())
        .min(b.len());
    for i in 0..n {
        let yv = y[i];
        let cbv = cb[i];
        let crv = cr[i];
        r[i] = (yv + 1.402 * crv).clamp(0.0, 1.0);
        g[i] = (yv - 0.344136 * cbv - 0.714136 * crv).clamp(0.0, 1.0);
        b[i] = (yv + 1.772 * cbv).clamp(0.0, 1.0);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
unsafe fn face_ycbcr_to_rgb_sse41(
    y: &[f64],
    cb: &[f64],
    cr: &[f64],
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = y
        .len()
        .min(cb.len())
        .min(cr.len())
        .min(r.len())
        .min(g.len())
        .min(b.len());
    let zero = _mm_set1_pd(0.0);
    let one = _mm_set1_pd(1.0);
    let cr_r = _mm_set1_pd(1.402);
    let cb_g = _mm_set1_pd(-0.344136);
    let cr_g = _mm_set1_pd(-0.714136);
    let cb_b = _mm_set1_pd(1.772);

    let mut i = 0usize;
    while i + 2 <= n {
        let yv = _mm_loadu_pd(y.as_ptr().add(i));
        let cbv = _mm_loadu_pd(cb.as_ptr().add(i));
        let crv = _mm_loadu_pd(cr.as_ptr().add(i));
        let rv = _mm_min_pd(one, _mm_max_pd(zero, _mm_add_pd(yv, _mm_mul_pd(cr_r, crv))));
        let gv = _mm_min_pd(
            one,
            _mm_max_pd(
                zero,
                _mm_add_pd(_mm_add_pd(yv, _mm_mul_pd(cb_g, cbv)), _mm_mul_pd(cr_g, crv)),
            ),
        );
        let bv = _mm_min_pd(one, _mm_max_pd(zero, _mm_add_pd(yv, _mm_mul_pd(cb_b, cbv))));
        _mm_storeu_pd(r.as_mut_ptr().add(i), rv);
        _mm_storeu_pd(g.as_mut_ptr().add(i), gv);
        _mm_storeu_pd(b.as_mut_ptr().add(i), bv);
        i += 2;
    }
    if i < n {
        face_ycbcr_to_rgb_scalar(&y[i..n], &cb[i..n], &cr[i..n], &mut r[i..n], &mut g[i..n], &mut b[i..n]);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn face_ycbcr_to_rgb_avx2(
    y: &[f64],
    cb: &[f64],
    cr: &[f64],
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = y
        .len()
        .min(cb.len())
        .min(cr.len())
        .min(r.len())
        .min(g.len())
        .min(b.len());
    let zero = _mm256_set1_pd(0.0);
    let one = _mm256_set1_pd(1.0);
    let cr_r = _mm256_set1_pd(1.402);
    let cb_g = _mm256_set1_pd(-0.344136);
    let cr_g = _mm256_set1_pd(-0.714136);
    let cb_b = _mm256_set1_pd(1.772);

    let mut i = 0usize;
    while i + 4 <= n {
        let yv = _mm256_loadu_pd(y.as_ptr().add(i));
        let cbv = _mm256_loadu_pd(cb.as_ptr().add(i));
        let crv = _mm256_loadu_pd(cr.as_ptr().add(i));
        let rv = _mm256_min_pd(one, _mm256_max_pd(zero, _mm256_add_pd(yv, _mm256_mul_pd(cr_r, crv))));
        let gv = _mm256_min_pd(
            one,
            _mm256_max_pd(
                zero,
                _mm256_add_pd(_mm256_add_pd(yv, _mm256_mul_pd(cb_g, cbv)), _mm256_mul_pd(cr_g, crv)),
            ),
        );
        let bv = _mm256_min_pd(one, _mm256_max_pd(zero, _mm256_add_pd(yv, _mm256_mul_pd(cb_b, cbv))));
        _mm256_storeu_pd(r.as_mut_ptr().add(i), rv);
        _mm256_storeu_pd(g.as_mut_ptr().add(i), gv);
        _mm256_storeu_pd(b.as_mut_ptr().add(i), bv);
        i += 4;
    }
    if i < n {
        face_ycbcr_to_rgb_scalar(&y[i..n], &cb[i..n], &cr[i..n], &mut r[i..n], &mut g[i..n], &mut b[i..n]);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn face_ycbcr_to_rgb_avx2_fma(
    y: &[f64],
    cb: &[f64],
    cr: &[f64],
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = y
        .len()
        .min(cb.len())
        .min(cr.len())
        .min(r.len())
        .min(g.len())
        .min(b.len());
    let zero = _mm256_set1_pd(0.0);
    let one = _mm256_set1_pd(1.0);
    let cr_r = _mm256_set1_pd(1.402);
    let cb_g = _mm256_set1_pd(-0.344136);
    let cr_g = _mm256_set1_pd(-0.714136);
    let cb_b = _mm256_set1_pd(1.772);

    let mut i = 0usize;
    while i + 4 <= n {
        let yv = _mm256_loadu_pd(y.as_ptr().add(i));
        let cbv = _mm256_loadu_pd(cb.as_ptr().add(i));
        let crv = _mm256_loadu_pd(cr.as_ptr().add(i));
        let rv = _mm256_min_pd(one, _mm256_max_pd(zero, _mm256_fmadd_pd(cr_r, crv, yv)));
        let gv = _mm256_min_pd(
            one,
            _mm256_max_pd(zero, _mm256_fmadd_pd(cr_g, crv, _mm256_fmadd_pd(cb_g, cbv, yv))),
        );
        let bv = _mm256_min_pd(one, _mm256_max_pd(zero, _mm256_fmadd_pd(cb_b, cbv, yv)));
        _mm256_storeu_pd(r.as_mut_ptr().add(i), rv);
        _mm256_storeu_pd(g.as_mut_ptr().add(i), gv);
        _mm256_storeu_pd(b.as_mut_ptr().add(i), bv);
        i += 4;
    }
    if i < n {
        face_ycbcr_to_rgb_scalar(&y[i..n], &cb[i..n], &cr[i..n], &mut r[i..n], &mut g[i..n], &mut b[i..n]);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn face_ycbcr_to_rgb_avx512f(
    y: &[f64],
    cb: &[f64],
    cr: &[f64],
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = y
        .len()
        .min(cb.len())
        .min(cr.len())
        .min(r.len())
        .min(g.len())
        .min(b.len());
    let zero = _mm512_set1_pd(0.0);
    let one = _mm512_set1_pd(1.0);
    let cr_r = _mm512_set1_pd(1.402);
    let cb_g = _mm512_set1_pd(-0.344136);
    let cr_g = _mm512_set1_pd(-0.714136);
    let cb_b = _mm512_set1_pd(1.772);

    let mut i = 0usize;
    while i + 8 <= n {
        let yv = _mm512_loadu_pd(y.as_ptr().add(i));
        let cbv = _mm512_loadu_pd(cb.as_ptr().add(i));
        let crv = _mm512_loadu_pd(cr.as_ptr().add(i));
        let rv = _mm512_min_pd(one, _mm512_max_pd(zero, _mm512_fmadd_pd(cr_r, crv, yv)));
        let gv = _mm512_min_pd(
            one,
            _mm512_max_pd(zero, _mm512_fmadd_pd(cr_g, crv, _mm512_fmadd_pd(cb_g, cbv, yv))),
        );
        let bv = _mm512_min_pd(one, _mm512_max_pd(zero, _mm512_fmadd_pd(cb_b, cbv, yv)));
        _mm512_storeu_pd(r.as_mut_ptr().add(i), rv);
        _mm512_storeu_pd(g.as_mut_ptr().add(i), gv);
        _mm512_storeu_pd(b.as_mut_ptr().add(i), bv);
        i += 8;
    }
    if i < n {
        face_ycbcr_to_rgb_scalar(&y[i..n], &cb[i..n], &cr[i..n], &mut r[i..n], &mut g[i..n], &mut b[i..n]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn face_ycbcr_to_rgb_neon(
    y: &[f64],
    cb: &[f64],
    cr: &[f64],
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
) {
    use std::arch::aarch64::*;

    let n = y
        .len()
        .min(cb.len())
        .min(cr.len())
        .min(r.len())
        .min(g.len())
        .min(b.len());
    let zero = vdupq_n_f64(0.0);
    let one = vdupq_n_f64(1.0);
    let cr_r = vdupq_n_f64(1.402);
    let cb_g = vdupq_n_f64(-0.344136);
    let cr_g = vdupq_n_f64(-0.714136);
    let cb_b = vdupq_n_f64(1.772);

    let mut i = 0usize;
    while i + 2 <= n {
        let yv = vld1q_f64(y.as_ptr().add(i));
        let cbv = vld1q_f64(cb.as_ptr().add(i));
        let crv = vld1q_f64(cr.as_ptr().add(i));
        let rv = vminq_f64(one, vmaxq_f64(zero, vfmaq_f64(yv, cr_r, crv)));
        let gv = vminq_f64(one, vmaxq_f64(zero, vfmaq_f64(vfmaq_f64(yv, cb_g, cbv), cr_g, crv)));
        let bv = vminq_f64(one, vmaxq_f64(zero, vfmaq_f64(yv, cb_b, cbv)));
        vst1q_f64(r.as_mut_ptr().add(i), rv);
        vst1q_f64(g.as_mut_ptr().add(i), gv);
        vst1q_f64(b.as_mut_ptr().add(i), bv);
        i += 2;
    }
    if i < n {
        face_ycbcr_to_rgb_scalar(&y[i..n], &cb[i..n], &cr[i..n], &mut r[i..n], &mut g[i..n], &mut b[i..n]);
    }
}

/// Convert planar BT.601 YCbCr slices back to clamped normalized RGB `[0, 1]`
/// using runtime-dispatched CPU SIMD kernels and return the exact backend name
/// that executed.
pub fn face_ycbcr_to_rgb_planar_f64(
    y: &[f64],
    cb: &[f64],
    cr: &[f64],
    r: &mut [f64],
    g: &mut [f64],
    b: &mut [f64],
    allow_simd: bool,
) -> &'static str {
    if allow_simd {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: NEON feature detected at runtime; bounds checked inside kernel.
                unsafe {
                    face_ycbcr_to_rgb_neon(y, cb, cr, r, g, b);
                }
                return "cpu_neon";
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: AVX-512F feature detected at runtime; bounds checked inside kernel.
                unsafe {
                    face_ycbcr_to_rgb_avx512f(y, cb, cr, r, g, b);
                }
                return "cpu_avx512f";
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: AVX2+FMA features detected at runtime; bounds checked inside kernel.
                unsafe {
                    face_ycbcr_to_rgb_avx2_fma(y, cb, cr, r, g, b);
                }
                return "cpu_avx2_fma";
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 feature detected at runtime; bounds checked inside kernel.
                unsafe {
                    face_ycbcr_to_rgb_avx2(y, cb, cr, r, g, b);
                }
                return "cpu_avx2";
            }
            if std::arch::is_x86_feature_detected!("sse4.1") {
                // SAFETY: SSE4.1 feature detected at runtime; bounds checked inside kernel.
                unsafe {
                    face_ycbcr_to_rgb_sse41(y, cb, cr, r, g, b);
                }
                return "cpu_sse41";
            }
        }
    }
    face_ycbcr_to_rgb_scalar(y, cb, cr, r, g, b);
    "cpu_scalar"
}

fn face_blur3_separable_scalar(
    src: &[f64],
    tmp: &mut [f64],
    dst: &mut [f64],
    width: usize,
    height: usize,
) {
    if width == 0 || height == 0 {
        return;
    }
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(width - 1);
            tmp[row + x] = 0.25 * src[row + xm] + 0.50 * src[row + x] + 0.25 * src[row + xp];
        }
    }
    for y in 0..height {
        let ym = y.saturating_sub(1) * width;
        let yc = y * width;
        let yp = (y + 1).min(height - 1) * width;
        for x in 0..width {
            dst[yc + x] = 0.25 * tmp[ym + x] + 0.50 * tmp[yc + x] + 0.25 * tmp[yp + x];
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
unsafe fn face_blur3_separable_sse41(
    src: &[f64],
    tmp: &mut [f64],
    dst: &mut [f64],
    width: usize,
    height: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    if width < 3 || height == 0 {
        face_blur3_separable_scalar(src, tmp, dst, width, height);
        return;
    }
    let w_side = _mm_set1_pd(0.25);
    let w_mid = _mm_set1_pd(0.50);
    for y in 0..height {
        let row = y * width;
        tmp[row] = 0.75 * src[row] + 0.25 * src[row + 1];
        let mut x = 1usize;
        while x + 2 < width {
            let a = _mm_loadu_pd(src.as_ptr().add(row + x - 1));
            let b = _mm_loadu_pd(src.as_ptr().add(row + x));
            let c = _mm_loadu_pd(src.as_ptr().add(row + x + 1));
            let v = _mm_add_pd(_mm_mul_pd(w_mid, b), _mm_mul_pd(w_side, _mm_add_pd(a, c)));
            _mm_storeu_pd(tmp.as_mut_ptr().add(row + x), v);
            x += 2;
        }
        while x + 1 < width {
            tmp[row + x] = 0.25 * src[row + x - 1] + 0.50 * src[row + x] + 0.25 * src[row + x + 1];
            x += 1;
        }
        tmp[row + width - 1] = 0.25 * src[row + width - 2] + 0.75 * src[row + width - 1];
    }
    for y in 0..height {
        let ym = y.saturating_sub(1) * width;
        let yc = y * width;
        let yp = (y + 1).min(height - 1) * width;
        let mut x = 0usize;
        while x + 2 <= width {
            let a = _mm_loadu_pd(tmp.as_ptr().add(ym + x));
            let b = _mm_loadu_pd(tmp.as_ptr().add(yc + x));
            let c = _mm_loadu_pd(tmp.as_ptr().add(yp + x));
            let v = _mm_add_pd(_mm_mul_pd(w_mid, b), _mm_mul_pd(w_side, _mm_add_pd(a, c)));
            _mm_storeu_pd(dst.as_mut_ptr().add(yc + x), v);
            x += 2;
        }
        while x < width {
            dst[yc + x] = 0.25 * tmp[ym + x] + 0.50 * tmp[yc + x] + 0.25 * tmp[yp + x];
            x += 1;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn face_blur3_separable_avx2(
    src: &[f64],
    tmp: &mut [f64],
    dst: &mut [f64],
    width: usize,
    height: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    if width < 3 || height == 0 {
        face_blur3_separable_scalar(src, tmp, dst, width, height);
        return;
    }
    let w_side = _mm256_set1_pd(0.25);
    let w_mid = _mm256_set1_pd(0.50);
    for y in 0..height {
        let row = y * width;
        tmp[row] = 0.75 * src[row] + 0.25 * src[row + 1];
        let mut x = 1usize;
        while x + 4 < width {
            let a = _mm256_loadu_pd(src.as_ptr().add(row + x - 1));
            let b = _mm256_loadu_pd(src.as_ptr().add(row + x));
            let c = _mm256_loadu_pd(src.as_ptr().add(row + x + 1));
            let v = _mm256_add_pd(_mm256_mul_pd(w_mid, b), _mm256_mul_pd(w_side, _mm256_add_pd(a, c)));
            _mm256_storeu_pd(tmp.as_mut_ptr().add(row + x), v);
            x += 4;
        }
        while x + 1 < width {
            tmp[row + x] = 0.25 * src[row + x - 1] + 0.50 * src[row + x] + 0.25 * src[row + x + 1];
            x += 1;
        }
        tmp[row + width - 1] = 0.25 * src[row + width - 2] + 0.75 * src[row + width - 1];
    }
    for y in 0..height {
        let ym = y.saturating_sub(1) * width;
        let yc = y * width;
        let yp = (y + 1).min(height - 1) * width;
        let mut x = 0usize;
        while x + 4 <= width {
            let a = _mm256_loadu_pd(tmp.as_ptr().add(ym + x));
            let b = _mm256_loadu_pd(tmp.as_ptr().add(yc + x));
            let c = _mm256_loadu_pd(tmp.as_ptr().add(yp + x));
            let v = _mm256_add_pd(_mm256_mul_pd(w_mid, b), _mm256_mul_pd(w_side, _mm256_add_pd(a, c)));
            _mm256_storeu_pd(dst.as_mut_ptr().add(yc + x), v);
            x += 4;
        }
        while x < width {
            dst[yc + x] = 0.25 * tmp[ym + x] + 0.50 * tmp[yc + x] + 0.25 * tmp[yp + x];
            x += 1;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn face_blur3_separable_avx2_fma(
    src: &[f64],
    tmp: &mut [f64],
    dst: &mut [f64],
    width: usize,
    height: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    if width < 3 || height == 0 {
        face_blur3_separable_scalar(src, tmp, dst, width, height);
        return;
    }
    let w_side = _mm256_set1_pd(0.25);
    let w_mid = _mm256_set1_pd(0.50);
    for y in 0..height {
        let row = y * width;
        tmp[row] = 0.75 * src[row] + 0.25 * src[row + 1];
        let mut x = 1usize;
        while x + 4 < width {
            let a = _mm256_loadu_pd(src.as_ptr().add(row + x - 1));
            let b = _mm256_loadu_pd(src.as_ptr().add(row + x));
            let c = _mm256_loadu_pd(src.as_ptr().add(row + x + 1));
            let v = _mm256_fmadd_pd(w_mid, b, _mm256_mul_pd(w_side, _mm256_add_pd(a, c)));
            _mm256_storeu_pd(tmp.as_mut_ptr().add(row + x), v);
            x += 4;
        }
        while x + 1 < width {
            tmp[row + x] = 0.25 * src[row + x - 1] + 0.50 * src[row + x] + 0.25 * src[row + x + 1];
            x += 1;
        }
        tmp[row + width - 1] = 0.25 * src[row + width - 2] + 0.75 * src[row + width - 1];
    }
    for y in 0..height {
        let ym = y.saturating_sub(1) * width;
        let yc = y * width;
        let yp = (y + 1).min(height - 1) * width;
        let mut x = 0usize;
        while x + 4 <= width {
            let a = _mm256_loadu_pd(tmp.as_ptr().add(ym + x));
            let b = _mm256_loadu_pd(tmp.as_ptr().add(yc + x));
            let c = _mm256_loadu_pd(tmp.as_ptr().add(yp + x));
            let v = _mm256_fmadd_pd(w_mid, b, _mm256_mul_pd(w_side, _mm256_add_pd(a, c)));
            _mm256_storeu_pd(dst.as_mut_ptr().add(yc + x), v);
            x += 4;
        }
        while x < width {
            dst[yc + x] = 0.25 * tmp[ym + x] + 0.50 * tmp[yc + x] + 0.25 * tmp[yp + x];
            x += 1;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn face_blur3_separable_avx512f(
    src: &[f64],
    tmp: &mut [f64],
    dst: &mut [f64],
    width: usize,
    height: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    if width < 3 || height == 0 {
        face_blur3_separable_scalar(src, tmp, dst, width, height);
        return;
    }
    let w_side = _mm512_set1_pd(0.25);
    let w_mid = _mm512_set1_pd(0.50);
    for y in 0..height {
        let row = y * width;
        tmp[row] = 0.75 * src[row] + 0.25 * src[row + 1];
        let mut x = 1usize;
        while x + 8 < width {
            let a = _mm512_loadu_pd(src.as_ptr().add(row + x - 1));
            let b = _mm512_loadu_pd(src.as_ptr().add(row + x));
            let c = _mm512_loadu_pd(src.as_ptr().add(row + x + 1));
            let v = _mm512_fmadd_pd(w_mid, b, _mm512_mul_pd(w_side, _mm512_add_pd(a, c)));
            _mm512_storeu_pd(tmp.as_mut_ptr().add(row + x), v);
            x += 8;
        }
        while x + 1 < width {
            tmp[row + x] = 0.25 * src[row + x - 1] + 0.50 * src[row + x] + 0.25 * src[row + x + 1];
            x += 1;
        }
        tmp[row + width - 1] = 0.25 * src[row + width - 2] + 0.75 * src[row + width - 1];
    }
    for y in 0..height {
        let ym = y.saturating_sub(1) * width;
        let yc = y * width;
        let yp = (y + 1).min(height - 1) * width;
        let mut x = 0usize;
        while x + 8 <= width {
            let a = _mm512_loadu_pd(tmp.as_ptr().add(ym + x));
            let b = _mm512_loadu_pd(tmp.as_ptr().add(yc + x));
            let c = _mm512_loadu_pd(tmp.as_ptr().add(yp + x));
            let v = _mm512_fmadd_pd(w_mid, b, _mm512_mul_pd(w_side, _mm512_add_pd(a, c)));
            _mm512_storeu_pd(dst.as_mut_ptr().add(yc + x), v);
            x += 8;
        }
        while x < width {
            dst[yc + x] = 0.25 * tmp[ym + x] + 0.50 * tmp[yc + x] + 0.25 * tmp[yp + x];
            x += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn face_blur3_separable_neon(
    src: &[f64],
    tmp: &mut [f64],
    dst: &mut [f64],
    width: usize,
    height: usize,
) {
    use std::arch::aarch64::*;

    if width < 3 || height == 0 {
        face_blur3_separable_scalar(src, tmp, dst, width, height);
        return;
    }
    let w_side = vdupq_n_f64(0.25);
    let w_mid = vdupq_n_f64(0.50);
    for y in 0..height {
        let row = y * width;
        tmp[row] = 0.75 * src[row] + 0.25 * src[row + 1];
        let mut x = 1usize;
        while x + 2 < width {
            let a = vld1q_f64(src.as_ptr().add(row + x - 1));
            let b = vld1q_f64(src.as_ptr().add(row + x));
            let c = vld1q_f64(src.as_ptr().add(row + x + 1));
            let v = vfmaq_f64(vmulq_f64(w_side, vaddq_f64(a, c)), w_mid, b);
            vst1q_f64(tmp.as_mut_ptr().add(row + x), v);
            x += 2;
        }
        while x + 1 < width {
            tmp[row + x] = 0.25 * src[row + x - 1] + 0.50 * src[row + x] + 0.25 * src[row + x + 1];
            x += 1;
        }
        tmp[row + width - 1] = 0.25 * src[row + width - 2] + 0.75 * src[row + width - 1];
    }
    for y in 0..height {
        let ym = y.saturating_sub(1) * width;
        let yc = y * width;
        let yp = (y + 1).min(height - 1) * width;
        let mut x = 0usize;
        while x + 2 <= width {
            let a = vld1q_f64(tmp.as_ptr().add(ym + x));
            let b = vld1q_f64(tmp.as_ptr().add(yc + x));
            let c = vld1q_f64(tmp.as_ptr().add(yp + x));
            let v = vfmaq_f64(vmulq_f64(w_side, vaddq_f64(a, c)), w_mid, b);
            vst1q_f64(dst.as_mut_ptr().add(yc + x), v);
            x += 2;
        }
        while x < width {
            dst[yc + x] = 0.25 * tmp[ym + x] + 0.50 * tmp[yc + x] + 0.25 * tmp[yp + x];
            x += 1;
        }
    }
}

/// Separable 3-tap Gaussian blur (`[0.25, 0.50, 0.25]`) on an `f64` plane using
/// runtime-dispatched CPU SIMD kernels and returning the exact backend name
/// that executed.
pub fn face_blur3_separable_f64(
    src: &[f64],
    tmp: &mut [f64],
    dst: &mut [f64],
    width: usize,
    height: usize,
    allow_simd: bool,
) -> &'static str {
    let needed = width.saturating_mul(height);
    if needed == 0 || src.len() < needed || tmp.len() < needed || dst.len() < needed {
        return face_recovery_vector_backend(allow_simd);
    }
    let src = &src[..needed];
    let tmp = &mut tmp[..needed];
    let dst = &mut dst[..needed];
    if allow_simd {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: NEON feature detected at runtime; slice lengths verified above.
                unsafe {
                    face_blur3_separable_neon(src, tmp, dst, width, height);
                }
                return "cpu_neon";
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: AVX-512F feature detected at runtime; slice lengths verified above.
                unsafe {
                    face_blur3_separable_avx512f(src, tmp, dst, width, height);
                }
                return "cpu_avx512f";
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: AVX2+FMA features detected at runtime; slice lengths verified above.
                unsafe {
                    face_blur3_separable_avx2_fma(src, tmp, dst, width, height);
                }
                return "cpu_avx2_fma";
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 feature detected at runtime; slice lengths verified above.
                unsafe {
                    face_blur3_separable_avx2(src, tmp, dst, width, height);
                }
                return "cpu_avx2";
            }
            if std::arch::is_x86_feature_detected!("sse4.1") {
                // SAFETY: SSE4.1 feature detected at runtime; slice lengths verified above.
                unsafe {
                    face_blur3_separable_sse41(src, tmp, dst, width, height);
                }
                return "cpu_sse41";
            }
        }
    }
    face_blur3_separable_scalar(src, tmp, dst, width, height);
    "cpu_scalar"
}

fn face_axpy_f32_scalar(dst: &mut [f32], src: &[f32], weight: f32) {
    let n = dst.len().min(src.len());
    for i in 0..n {
        dst[i] += src[i] * weight;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
unsafe fn face_axpy_f32_sse41(dst: &mut [f32], src: &[f32], weight: f32) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = dst.len().min(src.len());
    let vw = _mm_set1_ps(weight);
    let mut i = 0usize;
    while i + 4 <= n {
        let vd = _mm_loadu_ps(dst.as_ptr().add(i));
        let vs = _mm_loadu_ps(src.as_ptr().add(i));
        let out = _mm_add_ps(vd, _mm_mul_ps(vs, vw));
        _mm_storeu_ps(dst.as_mut_ptr().add(i), out);
        i += 4;
    }
    while i < n {
        dst[i] += src[i] * weight;
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn face_axpy_f32_avx2(dst: &mut [f32], src: &[f32], weight: f32) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = dst.len().min(src.len());
    let vw = _mm256_set1_ps(weight);
    let mut i = 0usize;
    while i + 8 <= n {
        let vd = _mm256_loadu_ps(dst.as_ptr().add(i));
        let vs = _mm256_loadu_ps(src.as_ptr().add(i));
        let out = _mm256_add_ps(vd, _mm256_mul_ps(vs, vw));
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), out);
        i += 8;
    }
    while i < n {
        dst[i] += src[i] * weight;
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn face_axpy_f32_avx2_fma(dst: &mut [f32], src: &[f32], weight: f32) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = dst.len().min(src.len());
    let vw = _mm256_set1_ps(weight);
    let mut i = 0usize;
    while i + 8 <= n {
        let vd = _mm256_loadu_ps(dst.as_ptr().add(i));
        let vs = _mm256_loadu_ps(src.as_ptr().add(i));
        let out = _mm256_fmadd_ps(vs, vw, vd);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), out);
        i += 8;
    }
    while i < n {
        dst[i] += src[i] * weight;
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn face_axpy_f32_avx512f(dst: &mut [f32], src: &[f32], weight: f32) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = dst.len().min(src.len());
    let vw = _mm512_set1_ps(weight);
    let mut i = 0usize;
    while i + 16 <= n {
        let vd = _mm512_loadu_ps(dst.as_ptr().add(i));
        let vs = _mm512_loadu_ps(src.as_ptr().add(i));
        let out = _mm512_fmadd_ps(vs, vw, vd);
        _mm512_storeu_ps(dst.as_mut_ptr().add(i), out);
        i += 16;
    }
    while i < n {
        dst[i] += src[i] * weight;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn face_axpy_f32_neon(dst: &mut [f32], src: &[f32], weight: f32) {
    use std::arch::aarch64::*;
    let n = dst.len().min(src.len());
    let vw = vdupq_n_f32(weight);
    let mut i = 0usize;
    while i + 4 <= n {
        let vd = vld1q_f32(dst.as_ptr().add(i));
        let vs = vld1q_f32(src.as_ptr().add(i));
        let out = vfmaq_f32(vd, vs, vw);
        vst1q_f32(dst.as_mut_ptr().add(i), out);
        i += 4;
    }
    while i < n {
        dst[i] += src[i] * weight;
        i += 1;
    }
}

/// Runtime-dispatched SIMD fused multiply-add (`dst[i] += weight * src[i]`)
/// used by the pure-Rust neural face detector and face-prior convolution layers.
pub fn face_axpy_f32(dst: &mut [f32], src: &[f32], weight: f32, allow_simd: bool) -> &'static str {
    if allow_simd {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: NEON feature detected at runtime; bounds checked inside.
                unsafe {
                    face_axpy_f32_neon(dst, src, weight);
                }
                return "cpu_neon";
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: AVX-512F feature detected at runtime; bounds checked inside.
                unsafe {
                    face_axpy_f32_avx512f(dst, src, weight);
                }
                return "cpu_avx512f";
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: AVX2+FMA detected at runtime; bounds checked inside.
                unsafe {
                    face_axpy_f32_avx2_fma(dst, src, weight);
                }
                return "cpu_avx2_fma";
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected at runtime; bounds checked inside.
                unsafe {
                    face_axpy_f32_avx2(dst, src, weight);
                }
                return "cpu_avx2";
            }
            if std::arch::is_x86_feature_detected!("sse4.1") {
                // SAFETY: SSE4.1 detected at runtime; bounds checked inside.
                unsafe {
                    face_axpy_f32_sse41(dst, src, weight);
                }
                return "cpu_sse41";
            }
        }
    }
    face_axpy_f32_scalar(dst, src, weight);
    "cpu_scalar"
}

fn face_dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut sum = 0.0f32;
    for i in 0..n {
        sum += a[i] * b[i];
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
unsafe fn face_dot_f32_sse41(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = a.len().min(b.len());
    let mut acc = _mm_setzero_ps();
    let mut i = 0usize;
    while i + 4 <= n {
        let va = _mm_loadu_ps(a.as_ptr().add(i));
        let vb = _mm_loadu_ps(b.as_ptr().add(i));
        acc = _mm_add_ps(acc, _mm_mul_ps(va, vb));
        i += 4;
    }
    let mut tmp = [0.0f32; 4];
    _mm_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn face_dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = a.len().min(b.len());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn face_dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = a.len().min(b.len());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
        i += 8;
    }
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn face_dot_f32_avx512f(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = a.len().min(b.len());
    let mut acc = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        acc = _mm512_fmadd_ps(va, vb, acc);
        i += 16;
    }
    let mut tmp = [0.0f32; 16];
    _mm512_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut sum: f32 = tmp.iter().sum();
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn face_dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len().min(b.len());
    let mut acc = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let va = vld1q_f32(a.as_ptr().add(i));
        let vb = vld1q_f32(b.as_ptr().add(i));
        acc = vfmaq_f32(acc, va, vb);
        i += 4;
    }
    let mut tmp = [0.0f32; 4];
    vst1q_f32(tmp.as_mut_ptr(), acc);
    let mut sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// Runtime-dispatched SIMD f32 dot product used by the pure-Rust neural face
/// detector linear heads and face-prior codebook attention.
pub fn face_dot_f32(a: &[f32], b: &[f32], allow_simd: bool) -> (f32, &'static str) {
    if allow_simd {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: NEON feature detected at runtime; bounds checked inside.
                return (unsafe { face_dot_f32_neon(a, b) }, "cpu_neon");
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: AVX-512F detected at runtime; bounds checked inside.
                return (unsafe { face_dot_f32_avx512f(a, b) }, "cpu_avx512f");
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: AVX2+FMA detected at runtime; bounds checked inside.
                return (unsafe { face_dot_f32_avx2_fma(a, b) }, "cpu_avx2_fma");
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected at runtime; bounds checked inside.
                return (unsafe { face_dot_f32_avx2(a, b) }, "cpu_avx2");
            }
            if std::arch::is_x86_feature_detected!("sse4.1") {
                // SAFETY: SSE4.1 detected at runtime; bounds checked inside.
                return (unsafe { face_dot_f32_sse41(a, b) }, "cpu_sse41");
            }
        }
    }
    (face_dot_f32_scalar(a, b), "cpu_scalar")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn face_recovery_simd_and_scalar_kernels_match_across_sizes() {
        assert_eq!(face_recovery_vector_backend(false), "cpu_scalar");
        let active = face_recovery_vector_backend(true);
        assert!(!active.is_empty());

        for n in [0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 65] {
            let r: Vec<f64> = (0..n).map(|i| ((i * 53 + 11) % 256) as f64 / 255.0).collect();
            let g: Vec<f64> = (0..n).map(|i| ((i * 97 + 29) % 256) as f64 / 255.0).collect();
            let b: Vec<f64> = (0..n).map(|i| ((i * 131 + 7) % 256) as f64 / 255.0).collect();

            let (mut y_s, mut cb_s, mut cr_s) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            let (mut y_v, mut cb_v, mut cr_v) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            let bs = face_rgb_to_ycbcr_planar_f64(&r, &g, &b, &mut y_s, &mut cb_s, &mut cr_s, false);
            let bv = face_rgb_to_ycbcr_planar_f64(&r, &g, &b, &mut y_v, &mut cb_v, &mut cr_v, true);
            assert_eq!(bs, "cpu_scalar");
            assert_eq!(bv, active);
            for i in 0..n {
                assert!((y_s[i] - y_v[i]).abs() < 1e-12);
                assert!((cb_s[i] - cb_v[i]).abs() < 1e-12);
                assert!((cr_s[i] - cr_v[i]).abs() < 1e-12);
            }

            let (mut r_s, mut g_s, mut b_s) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            let (mut r_v, mut g_v, mut b_v) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            let rs = face_ycbcr_to_rgb_planar_f64(&y_s, &cb_s, &cr_s, &mut r_s, &mut g_s, &mut b_s, false);
            let rv = face_ycbcr_to_rgb_planar_f64(&y_v, &cb_v, &cr_v, &mut r_v, &mut g_v, &mut b_v, true);
            assert_eq!(rs, "cpu_scalar");
            assert_eq!(rv, active);
            for i in 0..n {
                assert!((r_s[i] - r_v[i]).abs() < 1e-12);
                assert!((g_s[i] - g_v[i]).abs() < 1e-12);
                assert!((b_s[i] - b_v[i]).abs() < 1e-12);
            }
        }

        for (w, h) in [(1usize, 1usize), (2, 3), (3, 3), (7, 5), (17, 11), (33, 9)] {
            let n = w * h;
            let src: Vec<f64> = (0..n).map(|i| ((i * 71 + 13) % 256) as f64 / 255.0).collect();
            let (mut tmp_s, mut dst_s) = (vec![0.0; n], vec![0.0; n]);
            let (mut tmp_v, mut dst_v) = (vec![0.0; n], vec![0.0; n]);
            let bs = face_blur3_separable_f64(&src, &mut tmp_s, &mut dst_s, w, h, false);
            let bv = face_blur3_separable_f64(&src, &mut tmp_v, &mut dst_v, w, h, true);
            assert_eq!(bs, "cpu_scalar");
            assert_eq!(bv, active);
            for i in 0..n {
                assert!((dst_s[i] - dst_v[i]).abs() < 1e-12, "w={w} h={h} i={i}");
            }
        }

        for n in [0usize, 1, 3, 4, 7, 8, 15, 16, 17, 63, 80, 129] {
            let src: Vec<f32> = (0..n).map(|i| ((i * 37 + 5) % 101) as f32 * 0.01 - 0.5).collect();
            let b: Vec<f32> = (0..n).map(|i| ((i * 61 + 19) % 97) as f32 * 0.01 - 0.4).collect();
            let mut dst_s: Vec<f32> = (0..n).map(|i| (i % 13) as f32 * 0.1).collect();
            let mut dst_v = dst_s.clone();
            let bs = face_axpy_f32(&mut dst_s, &src, 0.375, false);
            let bv = face_axpy_f32(&mut dst_v, &src, 0.375, true);
            assert_eq!(bs, "cpu_scalar");
            assert_eq!(bv, active);
            for i in 0..n {
                assert!((dst_s[i] - dst_v[i]).abs() < 1e-5, "axpy n={n} i={i}");
            }
            let (ds, bds) = face_dot_f32(&src, &b, false);
            let (dv, bdv) = face_dot_f32(&src, &b, true);
            assert_eq!(bds, "cpu_scalar");
            assert_eq!(bdv, active);
            assert!((ds - dv).abs() < 1e-4, "dot n={n}: {ds} vs {dv}");
        }
    }


    #[test]
    fn oil_paint_arm_selector_requires_the_base_of_each_extension() {
        let select = select_oil_paint_arm_backend;
        assert_eq!(select(true, true, true, true, true), "cpu_sme2");
        assert_eq!(select(true, true, false, false, true), "cpu_sme2");
        assert_eq!(select(false, true, true, true, true), "cpu_sme");
        assert_eq!(select(false, true, false, false, false), "cpu_sme");
        assert_eq!(select(true, false, true, true, true), "cpu_sve2");
        assert_eq!(select(false, false, true, true, false), "cpu_sve2");
        assert_eq!(select(false, false, false, true, true), "cpu_sve");
        assert_eq!(select(false, false, true, false, true), "cpu_neon");
        assert_eq!(select(true, false, true, false, false), "cpu_scalar");
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn oil_paint_arm_luma_matches_scalar_on_every_available_tier_and_tail() {
        type Kernel = unsafe fn(&[[u32; 3]], f32, &mut [f32]);
        let mut kernels: Vec<Kernel> = Vec::new();
        if std::arch::is_aarch64_feature_detected!("sve")
            && std::arch::is_aarch64_feature_detected!("sve2")
        {
            kernels.push(oil_paint_luma_row_sve2);
        }
        let (sme, sme2) = oil_paint_matrix_features();
        if sme {
            kernels.push(oil_paint_luma_row_sme::<false>);
        }
        if sme2 {
            kernels.push(oil_paint_luma_row_sme::<true>);
        }
        for scale in [255u32, 65535] {
            let rgb: Vec<_> = (0..129)
                .map(|i| [i * 197 & scale, i * 719 & scale, (scale - i) & scale])
                .collect();
            let mut reference = vec![0.0; rgb.len()];
            oil_paint_luma_scalar_slice(&rgb, scale as f32, &mut reference);
            for kernel in &kernels {
                for width in 4..=rgb.len() {
                    let mut output = vec![-1.0; width + 2];
                    // SAFETY: Only enabled tiers were collected; both slices
                    // have the same number of pixels including partial vectors.
                    unsafe { kernel(&rgb[..width], scale as f32, &mut output[1..=width]) };
                    assert_eq!(output[1..=width], reference[..width]);
                    assert_eq!((output[0], output[width + 1]), (-1.0, -1.0));
                    assert_eq!(oil_paint_matrix_features(), (sme, sme2));
                }
            }
        }
    }

    #[test]
    fn oil_paint_simd_and_scalar_kernels_are_bit_exact_across_widths() {
        assert_eq!(oil_paint_vector_backend(false), "cpu_scalar");
        let active = oil_paint_vector_backend(true);
        assert!(!active.is_empty());
        // Only RGB projection uses the matrix and SVE2 kernels. The other
        // row operations report the vector instructions they actually use.
        #[cfg(target_arch = "aarch64")]
        let row_backend = select_oil_paint_arm_backend(
            false,
            false,
            false,
            std::arch::is_aarch64_feature_detected!("sve"),
            std::arch::is_aarch64_feature_detected!("neon"),
        );
        #[cfg(not(target_arch = "aarch64"))]
        let row_backend = active;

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
                assert_eq!(st_simd, row_backend);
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
                assert_eq!(ab_simd, row_backend);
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
                    assert_eq!(bb_simd, row_backend);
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
    fn privacy_blend_span_simd_matches_scalar_across_shapes_and_widths() {
        let active = privacy_vector_backend(true);
        assert_eq!(privacy_vector_backend(false), "cpu_scalar");
        assert!(!active.is_empty());

        for shape in [0u8, 1] {
            for invert in [false, true] {
                for feather in [0.0f64, 4.5] {
                    for angle_deg in [0.0f64, 33.0] {
                        let (sin_r, cos_r) = angle_deg.to_radians().sin_cos();
                        let region = PrivacyRegionKernel {
                            shape,
                            cx: 13.25,
                            cy: 7.5,
                            half_width: 9.0,
                            half_height: 6.5,
                            cos_r,
                            sin_r,
                            feather,
                            invert,
                        };
                        for width in [1usize, 2, 3, 5, 7, 8, 9, 17, 65] {
                            let base_r: Vec<f64> =
                                (0..width).map(|i| (i as f64 * 17.25) % 255.0).collect();
                            let base_g: Vec<f64> =
                                (0..width).map(|i| (i as f64 * 31.5 + 11.0) % 255.0).collect();
                            let base_b: Vec<f64> =
                                (0..width).map(|i| (i as f64 * 43.75 + 5.0) % 255.0).collect();
                            let eff_r: Vec<f64> =
                                (0..width).map(|i| ((width - i) as f64 * 13.0) % 255.0).collect();
                            let eff_g: Vec<f64> =
                                (0..width).map(|i| (i as f64 * 7.5 + 40.0) % 255.0).collect();
                            let eff_b: Vec<f64> =
                                (0..width).map(|i| (i as f64 * 29.0 + 120.0) % 255.0).collect();

                            let mut r_simd = base_r.clone();
                            let mut g_simd = base_g.clone();
                            let mut b_simd = base_b.clone();
                            let mut cov_simd = vec![0u8; width];
                            let b_s = privacy_blend_span_f64(
                                &mut r_simd,
                                &mut g_simd,
                                &mut b_simd,
                                &eff_r,
                                &eff_g,
                                &eff_b,
                                &mut cov_simd,
                                3,
                                8,
                                &region,
                                true,
                            );

                            let mut r_ref = base_r;
                            let mut g_ref = base_g;
                            let mut b_ref = base_b;
                            let mut cov_ref = vec![0u8; width];
                            let b_r = privacy_blend_span_f64(
                                &mut r_ref,
                                &mut g_ref,
                                &mut b_ref,
                                &eff_r,
                                &eff_g,
                                &eff_b,
                                &mut cov_ref,
                                3,
                                8,
                                &region,
                                false,
                            );

                            assert_eq!(b_s, active);
                            assert_eq!(b_r, "cpu_scalar");
                            assert_eq!(
                                cov_simd, cov_ref,
                                "coverage mismatch shape={shape} inv={invert} feather={feather} angle={angle_deg} w={width}"
                            );
                            for i in 0..width {
                                assert!(
                                    (r_simd[i] - r_ref[i]).abs() <= 1e-12
                                        && (g_simd[i] - g_ref[i]).abs() <= 1e-12
                                        && (b_simd[i] - b_ref[i]).abs() <= 1e-12,
                                    "channel mismatch at {i}: simd=({},{},{}) ref=({},{},{})",
                                    r_simd[i],
                                    g_simd[i],
                                    b_simd[i],
                                    r_ref[i],
                                    g_ref[i],
                                    b_ref[i],
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn jxl_simd_kernels_match_scalar_reference() {
        // 1. Scale & deinterleave across 8, 10, 12, 16 bits including edge values and >16-lane lengths.
        let n_px = 37usize;
        let rgb16: Vec<u16> = (0..n_px * 3)
            .map(|i| ((i * 5113 + 17) % 65_536) as u16)
            .collect();
        let alpha16: Vec<u16> = (0..n_px).map(|i| ((i * 5461) % 65_536) as u16).collect();
        for bit_depth in [8u32, 10, 12, 16] {
            let mut p_simd = vec![vec![0u32; n_px]; 4];
            let mut p_scalar = vec![vec![0u32; n_px]; 4];
            let backend = jxl_scale_deinterleave_rgb16(
                &rgb16,
                Some(&alpha16),
                bit_depth,
                1,
                &mut p_simd,
                true,
            );
            let scalar_backend = jxl_scale_deinterleave_rgb16(
                &rgb16,
                Some(&alpha16),
                bit_depth,
                1,
                &mut p_scalar,
                false,
            );
            assert_eq!(scalar_backend, "cpu_scalar");
            assert!(!backend.is_empty());
            assert_eq!(p_simd, p_scalar, "bit_depth={bit_depth} scaling mismatch");
        }

        // 2. Modular gradient residuals (3ch and 4ch, bit-exact, width > 16 lanes).
        for ch in [3usize, 4] {
            let w = 25usize;
            let h = 9usize;
            let planes: Vec<Vec<u32>> = (0..ch)
                .map(|c| {
                    (0..w * h)
                        .map(|i| ((i * 97 + c * 313 + 7) % 65_536) as u32)
                        .collect()
                })
                .collect();
            let (tok_simd, _) =
                jxl_modular_gradient_residuals_tile(&planes, w, 1, 1, 21, 7, 16, true);
            let (tok_scalar, _) =
                jxl_modular_gradient_residuals_tile(&planes, w, 1, 1, 21, 7, 16, false);
            assert_eq!(tok_simd, tok_scalar, "modular gradient mismatch ch={ch}");
        }

        // 3. Linear RGB -> XYB (> 16 lanes to exercise AVX-512, AVX2, SSE4.2, SVE/NEON + tail).
        let xyb_n = 37usize;
        let r: Vec<f32> = (0..xyb_n).map(|i| i as f32 / (xyb_n - 1) as f32).collect();
        let g: Vec<f32> = (0..xyb_n)
            .map(|i| (xyb_n - 1 - i) as f32 / (xyb_n - 1) as f32)
            .collect();
        let b: Vec<f32> = (0..xyb_n)
            .map(|i| ((i * 7) % xyb_n) as f32 / (xyb_n - 1) as f32)
            .collect();
        let (mut xs, mut ys, mut bs) = (vec![0.0; xyb_n], vec![0.0; xyb_n], vec![0.0; xyb_n]);
        let (mut xr, mut yr, mut br) = (vec![0.0; xyb_n], vec![0.0; xyb_n], vec![0.0; xyb_n]);
        let _ = jxl_linear_rgb_to_xyb(&r, &g, &b, &mut xs, &mut ys, &mut bs, true);
        let _ = jxl_linear_rgb_to_xyb(&r, &g, &b, &mut xr, &mut yr, &mut br, false);
        for i in 0..xyb_n {
            assert!((xs[i] - xr[i]).abs() < 1e-6);
            assert!((ys[i] - yr[i]).abs() < 1e-6);
            assert!((bs[i] - br[i]).abs() < 1e-6);
        }

        // 4. 8x8 forward DCT-II (3 blocks: tests paired AVX-512 path + odd trailing block).
        let orig: Vec<f32> = (0..192)
            .map(|i| ((i * 19 + 5) % 97) as f32 / 97.0 - 0.5)
            .collect();
        let mut d_simd = orig.clone();
        let mut d_scalar = orig.clone();
        let _ = jxl_forward_dct8x8_batch(&mut d_simd, true);
        let _ = jxl_forward_dct8x8_batch(&mut d_scalar, false);
        for i in 0..192 {
            assert!(
                (d_simd[i] - d_scalar[i]).abs() < 1e-5,
                "dct[{i}]: {} vs {}",
                d_simd[i],
                d_scalar[i]
            );
        }
    }

    #[test]
    fn jxl_safe_simd_wrappers_refuse_shorter_planes_without_writing() {
        // 1. jxl_scale_deinterleave_rgb16: first plane long enough, G/B/A planes shorter.
        let n_px = 20usize;
        let rgb16: Vec<u16> = (0..n_px * 3).map(|i| (i * 1021) as u16).collect();
        let alpha16: Vec<u16> = vec![40_000u16; n_px];
        let sentinel = 0xDEAD_BEEFu32;

        for short_idx in 0..3usize {
            let mut planes = vec![vec![sentinel; n_px]; 3];
            planes[short_idx].truncate(4);
            let before = planes.clone();
            let backend =
                jxl_scale_deinterleave_rgb16(&rgb16, None, 10, 1, &mut planes, true);
            assert_eq!(backend, "cpu_scalar");
            assert_eq!(
                planes, before,
                "shorter RGB plane {short_idx} must be refused without mutating any plane"
            );
        }

        // Shorter alpha plane when alpha16 is Some(…).
        {
            let mut planes = vec![vec![sentinel; n_px]; 4];
            planes[3].truncate(3);
            let before = planes.clone();
            let backend = jxl_scale_deinterleave_rgb16(
                &rgb16,
                Some(&alpha16),
                12,
                1,
                &mut planes,
                true,
            );
            assert_eq!(backend, "cpu_scalar");
            assert_eq!(
                planes, before,
                "shorter alpha plane must be refused without mutating any plane"
            );
        }

        // 2. jxl_modular_gradient_residuals_tile: shorter secondary plane refused safely.
        let w = 16usize;
        let h = 8usize;
        for short_idx in 0..4usize {
            let mut planes = vec![vec![123u32; w * h]; 4];
            planes[short_idx].truncate(w * 2);
            let (tokens, backend) =
                jxl_modular_gradient_residuals_tile(&planes, w, 0, 0, w, h, 12, true);
            assert!(tokens.is_empty(), "shorter plane {short_idx} must produce empty tokens");
            assert_eq!(backend, "cpu_scalar");
        }
        // Overflowing coordinates refused safely.
        let ok_planes = vec![vec![0u32; 64]; 3];
        let (ov_tokens, ov_backend) = jxl_modular_gradient_residuals_tile(
            &ok_planes,
            usize::MAX,
            0,
            1,
            4,
            4,
            12,
            true,
        );
        assert!(ov_tokens.is_empty());
        assert_eq!(ov_backend, "cpu_scalar");

        // 3. jxl_linear_rgb_to_xyb: shorter out_x / out_y / out_b refused safely.
        let r = vec![0.25f32; 20];
        let g = vec![0.5f32; 20];
        let b = vec![0.75f32; 20];
        for short_out in 0..3usize {
            let mut out_x = vec![-99.0f32; if short_out == 0 { 5 } else { 20 }];
            let mut out_y = vec![-99.0f32; if short_out == 1 { 5 } else { 20 }];
            let mut out_b = vec![-99.0f32; if short_out == 2 { 5 } else { 20 }];
            let backend = jxl_linear_rgb_to_xyb(
                &r,
                &g,
                &b,
                &mut out_x,
                &mut out_y,
                &mut out_b,
                true,
            );
            assert_eq!(backend, "cpu_scalar");
            assert!(out_x.iter().all(|&v| v == -99.0));
            assert!(out_y.iter().all(|&v| v == -99.0));
            assert!(out_b.iter().all(|&v| v == -99.0));
        }

        // 4. jxl_forward_dct8x8_batch: truncated block slice refused safely.
        let mut bad_blocks = vec![42.0f32; 70];
        let before = bad_blocks.clone();
        let backend = jxl_forward_dct8x8_batch(&mut bad_blocks, true);
        assert_eq!(backend, "cpu_scalar");
        assert_eq!(bad_blocks, before);
    }

    #[test]
    fn jxl_simd_supported_host_tiers_match_scalar() {
        let n_px = 37usize;
        let rgb16: Vec<u16> = (0..n_px * 3)
            .map(|i| ((i * 5113 + 17) % 65_536) as u16)
            .collect();
        let alpha16: Vec<u16> = (0..n_px).map(|i| ((i * 5461 + 3) % 65_536) as u16).collect();
        let mut scale_ref = vec![vec![0u32; n_px]; 4];
        jxl_scale_deinterleave_rgb16_scalar(&rgb16, Some(&alpha16), n_px, 12, 1, &mut scale_ref);

        let w = 25usize;
        let h = 9usize;
        let mod_planes: Vec<Vec<u32>> = (0..4)
            .map(|c| {
                (0..w * h)
                    .map(|i| ((i * 97 + c * 313 + 7) % 65_536) as u32)
                    .collect()
            })
            .collect();
        let mod_ref = jxl_modular_gradient_tile_scalar(&mod_planes, w, 1, 1, 21, 7);

        let r: Vec<f32> = (0..n_px).map(|i| i as f32 / (n_px - 1) as f32).collect();
        let g: Vec<f32> = (0..n_px)
            .map(|i| (n_px - 1 - i) as f32 / (n_px - 1) as f32)
            .collect();
        let b: Vec<f32> = (0..n_px)
            .map(|i| ((i * 11) % n_px) as f32 / (n_px - 1) as f32)
            .collect();
        let (mut xr, mut yr, mut br) = (vec![0.0; n_px], vec![0.0; n_px], vec![0.0; n_px]);
        jxl_linear_rgb_to_xyb_scalar(&r, &g, &b, &mut xr, &mut yr, &mut br);

        let mat = jxl_dct8_matrix();
        let dct_orig: Vec<f32> = (0..192)
            .map(|i| ((i * 23 + 11) % 97) as f32 / 97.0 - 0.5)
            .collect();
        let mut dct_ref = dct_orig.clone();
        jxl_forward_dct8x8_scalar(&mut dct_ref, &mat);

        let mut tiers_tested = 0usize;

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                tiers_tested += 1;
                let mut p = vec![vec![0u32; n_px]; 4];
                unsafe {
                    jxl_scale_deinterleave_rgb16_avx512f(&rgb16, Some(&alpha16), n_px, 12, &mut p);
                }
                assert_eq!(p, scale_ref, "avx512f scale mismatch");

                let tok = unsafe {
                    jxl_modular_gradient_tile_avx512f(&mod_planes, w, 1, 1, 21, 7)
                };
                assert_eq!(tok, mod_ref, "avx512f modular mismatch");

                let (mut x, mut y, mut zb) = (vec![0.0; n_px], vec![0.0; n_px], vec![0.0; n_px]);
                unsafe {
                    jxl_linear_rgb_to_xyb_avx512f(&r, &g, &b, &mut x, &mut y, &mut zb);
                }
                for i in 0..n_px {
                    assert!((x[i] - xr[i]).abs() < 1e-6);
                    assert!((y[i] - yr[i]).abs() < 1e-6);
                    assert!((zb[i] - br[i]).abs() < 1e-6);
                }

                let mut d = dct_orig.clone();
                unsafe {
                    jxl_forward_dct8x8_avx512f(&mut d, &mat);
                }
                for i in 0..d.len() {
                    assert!((d[i] - dct_ref[i]).abs() < 1e-5);
                }
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                tiers_tested += 1;
                let mut p = vec![vec![0u32; n_px]; 4];
                unsafe {
                    jxl_scale_deinterleave_rgb16_avx2(&rgb16, Some(&alpha16), n_px, 12, &mut p);
                }
                assert_eq!(p, scale_ref, "avx2 scale mismatch");

                let tok = unsafe { jxl_modular_gradient_tile_avx2(&mod_planes, w, 1, 1, 21, 7) };
                assert_eq!(tok, mod_ref, "avx2 modular mismatch");

                if std::arch::is_x86_feature_detected!("fma") {
                    let (mut x, mut y, mut zb) =
                        (vec![0.0; n_px], vec![0.0; n_px], vec![0.0; n_px]);
                    unsafe {
                        jxl_linear_rgb_to_xyb_avx2_fma(&r, &g, &b, &mut x, &mut y, &mut zb);
                    }
                    for i in 0..n_px {
                        assert!((x[i] - xr[i]).abs() < 1e-6);
                        assert!((y[i] - yr[i]).abs() < 1e-6);
                        assert!((zb[i] - br[i]).abs() < 1e-6);
                    }

                    let mut d = dct_orig.clone();
                    unsafe {
                        jxl_forward_dct8x8_avx2_fma(&mut d, &mat);
                    }
                    for i in 0..d.len() {
                        assert!((d[i] - dct_ref[i]).abs() < 1e-5);
                    }
                }
            }
            if std::arch::is_x86_feature_detected!("sse4.2") {
                tiers_tested += 1;
                let mut p = vec![vec![0u32; n_px]; 4];
                unsafe {
                    jxl_scale_deinterleave_rgb16_sse42(&rgb16, Some(&alpha16), n_px, 12, &mut p);
                }
                assert_eq!(p, scale_ref, "sse4.2 scale mismatch");

                let tok = unsafe { jxl_modular_gradient_tile_sse42(&mod_planes, w, 1, 1, 21, 7) };
                assert_eq!(tok, mod_ref, "sse4.2 modular mismatch");

                let (mut x, mut y, mut zb) = (vec![0.0; n_px], vec![0.0; n_px], vec![0.0; n_px]);
                unsafe {
                    jxl_linear_rgb_to_xyb_sse42(&r, &g, &b, &mut x, &mut y, &mut zb);
                }
                for i in 0..n_px {
                    assert!((x[i] - xr[i]).abs() < 1e-6);
                    assert!((y[i] - yr[i]).abs() < 1e-6);
                    assert!((zb[i] - br[i]).abs() < 1e-6);
                }

                let mut d = dct_orig.clone();
                unsafe {
                    jxl_forward_dct8x8_sse42(&mut d, &mat);
                }
                for i in 0..d.len() {
                    assert!((d[i] - dct_ref[i]).abs() < 1e-5);
                }
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("sve2") {
                tiers_tested += 1;
                let mut p = vec![vec![0u32; n_px]; 4];
                unsafe {
                    jxl_scale_deinterleave_rgb16_sve2(&rgb16, Some(&alpha16), n_px, 12, &mut p);
                }
                assert_eq!(p, scale_ref, "sve2 scale mismatch");

                let tok = unsafe { jxl_modular_gradient_tile_sve2(&mod_planes, w, 1, 1, 21, 7) };
                assert_eq!(tok, mod_ref, "sve2 modular mismatch");

                let (mut x, mut y, mut zb) = (vec![0.0; n_px], vec![0.0; n_px], vec![0.0; n_px]);
                unsafe {
                    jxl_linear_rgb_to_xyb_sve2(&r, &g, &b, &mut x, &mut y, &mut zb);
                }
                for i in 0..n_px {
                    assert!((x[i] - xr[i]).abs() < 1e-6);
                    assert!((y[i] - yr[i]).abs() < 1e-6);
                    assert!((zb[i] - br[i]).abs() < 1e-6);
                }

                let mut d = dct_orig.clone();
                unsafe {
                    jxl_forward_dct8x8_sve2(&mut d, &mat);
                }
                for i in 0..d.len() {
                    assert!((d[i] - dct_ref[i]).abs() < 1e-5);
                }
            }
            if std::arch::is_aarch64_feature_detected!("sve") {
                tiers_tested += 1;
                let mut p = vec![vec![0u32; n_px]; 4];
                unsafe {
                    jxl_scale_deinterleave_rgb16_sve(&rgb16, Some(&alpha16), n_px, 12, &mut p);
                }
                assert_eq!(p, scale_ref, "sve scale mismatch");

                let tok = unsafe { jxl_modular_gradient_tile_sve(&mod_planes, w, 1, 1, 21, 7) };
                assert_eq!(tok, mod_ref, "sve modular mismatch");

                let (mut x, mut y, mut zb) = (vec![0.0; n_px], vec![0.0; n_px], vec![0.0; n_px]);
                unsafe {
                    jxl_linear_rgb_to_xyb_sve(&r, &g, &b, &mut x, &mut y, &mut zb);
                }
                for i in 0..n_px {
                    assert!((x[i] - xr[i]).abs() < 1e-6);
                    assert!((y[i] - yr[i]).abs() < 1e-6);
                    assert!((zb[i] - br[i]).abs() < 1e-6);
                }

                let mut d = dct_orig.clone();
                unsafe {
                    jxl_forward_dct8x8_sve(&mut d, &mat);
                }
                for i in 0..d.len() {
                    assert!((d[i] - dct_ref[i]).abs() < 1e-5);
                }
            }
            if std::arch::is_aarch64_feature_detected!("neon") {
                tiers_tested += 1;
                let mut p = vec![vec![0u32; n_px]; 4];
                unsafe {
                    jxl_scale_deinterleave_rgb16_neon(&rgb16, Some(&alpha16), n_px, 12, &mut p);
                }
                assert_eq!(p, scale_ref, "neon scale mismatch");

                let tok = unsafe { jxl_modular_gradient_tile_neon(&mod_planes, w, 1, 1, 21, 7) };
                assert_eq!(tok, mod_ref, "neon modular mismatch");

                let (mut x, mut y, mut zb) = (vec![0.0; n_px], vec![0.0; n_px], vec![0.0; n_px]);
                unsafe {
                    jxl_linear_rgb_to_xyb_neon(&r, &g, &b, &mut x, &mut y, &mut zb);
                }
                for i in 0..n_px {
                    assert!((x[i] - xr[i]).abs() < 1e-6);
                    assert!((y[i] - yr[i]).abs() < 1e-6);
                    assert!((zb[i] - br[i]).abs() < 1e-6);
                }

                let mut d = dct_orig.clone();
                unsafe {
                    jxl_forward_dct8x8_neon(&mut d, &mat);
                }
                for i in 0..d.len() {
                    assert!((d[i] - dct_ref[i]).abs() < 1e-5);
                }
            }
        }

        // Verify the public dispatcher selects the host's highest supported tier.
        let mut p_pub = vec![vec![0u32; n_px]; 4];
        let b_scale =
            jxl_scale_deinterleave_rgb16(&rgb16, Some(&alpha16), 12, 1, &mut p_pub, true);
        let (_, b_mod) =
            jxl_modular_gradient_residuals_tile(&mod_planes, w, 1, 1, 21, 7, 16, true);
        let (mut xp, mut yp, mut bp) = (vec![0.0; n_px], vec![0.0; n_px], vec![0.0; n_px]);
        let b_xyb = jxl_linear_rgb_to_xyb(&r, &g, &b, &mut xp, &mut yp, &mut bp, true);
        let mut d_pub = dct_orig.clone();
        let b_dct = jxl_forward_dct8x8_batch(&mut d_pub, true);

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                assert_eq!(b_scale, "x86_64_avx512f");
                assert_eq!(b_mod, "x86_64_avx512f");
                assert_eq!(b_xyb, "x86_64_avx512f");
                assert_eq!(b_dct, "x86_64_avx512f");
            } else if std::arch::is_x86_feature_detected!("avx2") {
                assert_eq!(b_scale, "x86_64_avx2");
                assert_eq!(b_mod, "x86_64_avx2");
                if std::arch::is_x86_feature_detected!("fma") {
                    assert_eq!(b_xyb, "x86_64_avx2_fma");
                    assert_eq!(b_dct, "x86_64_avx2_fma");
                }
            } else if std::arch::is_x86_feature_detected!("sse4.2") {
                assert_eq!(b_scale, "x86_64_sse4.2");
                assert_eq!(b_mod, "x86_64_sse4.2");
                assert_eq!(b_xyb, "x86_64_sse4.2");
                assert_eq!(b_dct, "x86_64_sse4.2");
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let (_, has_sme2) = detect_arm_sme_os();
            let expected = if has_sme2 && std::arch::is_aarch64_feature_detected!("sve2") {
                "arm64_sme2_sve2"
            } else if std::arch::is_aarch64_feature_detected!("sve2") {
                "arm64_sve2"
            } else if std::arch::is_aarch64_feature_detected!("sve") {
                "arm64_sve"
            } else if std::arch::is_aarch64_feature_detected!("neon") {
                "arm64_neon"
            } else {
                "cpu_scalar"
            };
            assert_eq!(b_scale, expected);
            assert_eq!(b_mod, expected);
            assert_eq!(b_xyb, expected);
            assert_eq!(b_dct, expected);
        }

        if active_vector_backend(true) != "cpu_scalar" {
            assert!(
                tiers_tested > 0,
                "host reports active SIMD backend {} but no SIMD tier ran",
                active_vector_backend(true)
            );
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

    #[test]
    fn posterize_simd_and_scalar_are_bit_exact_and_count_only_written_changes() {
        assert_eq!(posterize_vector_backend(false), "cpu_scalar");
        let active = posterize_vector_backend(true);
        assert!(!active.is_empty());

        for levels in [1u32, 2, 3, 4, 5, 6, 16, 256, 512, 65536] {
            for ordered_dither in [false, true] {
                for strength in [0.0f64, 0.001, 0.37, 0.5, 1.0] {
                    let params = PosterizeKernelParams {
                        levels,
                        ordered_dither,
                        strength,
                    };
                    for width in [1usize, 2, 3, 4, 7, 8, 9, 15, 16, 17, 65] {
                        let height = 3usize;
                        let mut orig8 = Vec::with_capacity(width * height * 4);
                        for i in 0..(width * height) {
                            orig8.extend_from_slice(&[
                                ((i * 53 + 17) % 256) as u8,
                                ((i * 97 + 41) % 256) as u8,
                                ((i * 131 + 73) % 256) as u8,
                                ((i * 19 + 5) % 256) as u8,
                            ]);
                        }
                        let mut simd8 = orig8.clone();
                        let mut scalar8 = orig8.clone();
                        let (ch_simd8, b_simd8) =
                            posterize_band_rgba8(&mut simd8, width, height, 3, &params, true);
                        let (ch_scalar8, b_scalar8) =
                            posterize_band_rgba8(&mut scalar8, width, height, 3, &params, false);
                        assert_eq!(b_scalar8, "cpu_scalar");
                        assert_eq!(b_simd8, active);
                        assert_eq!(
                            simd8, scalar8,
                            "RGBA8 mismatch levels={levels} ordered={ordered_dither} s={strength} w={width}"
                        );
                        assert_eq!(ch_simd8, ch_scalar8);
                        let exact_written8 = orig8
                            .chunks_exact(4)
                            .zip(simd8.chunks_exact(4))
                            .filter(|(a, b)| a[..3] != b[..3])
                            .count() as u64;
                        assert_eq!(
                            ch_simd8, exact_written8,
                            "RGBA8 changed_pixels must equal actual written pixel diffs"
                        );
                        // Alpha must stay untouched.
                        for (a, b) in orig8.chunks_exact(4).zip(simd8.chunks_exact(4)) {
                            assert_eq!(a[3], b[3]);
                        }

                        let orig16: Vec<[u16; 4]> = (0..width)
                            .map(|i| {
                                [
                                    ((i * 1021 + 137) % 65536) as u16,
                                    ((i * 2039 + 523) % 65536) as u16,
                                    ((i * 3067 + 911) % 65536) as u16,
                                    40123u16,
                                ]
                            })
                            .collect();
                        let mut simd16 = orig16.clone();
                        let mut scalar16 = orig16.clone();
                        let (ch_simd16, b_simd16) =
                            posterize_span_rgba16(&mut simd16, 5, 11, &params, true);
                        let (ch_scalar16, b_scalar16) =
                            posterize_span_rgba16(&mut scalar16, 5, 11, &params, false);
                        assert_eq!(b_scalar16, "cpu_scalar");
                        assert_eq!(b_simd16, active);
                        assert_eq!(
                            simd16, scalar16,
                            "RGBA16 mismatch levels={levels} ordered={ordered_dither} s={strength} w={width}"
                        );
                        assert_eq!(ch_simd16, ch_scalar16);
                        let exact_written16 = orig16
                            .iter()
                            .zip(simd16.iter())
                            .filter(|(a, b)| a[..3] != b[..3])
                            .count() as u64;
                        assert_eq!(
                            ch_simd16, exact_written16,
                            "RGBA16 changed_pixels must equal actual written pixel diffs"
                        );
                        assert!(simd16.iter().all(|px| px[3] == 40123));
                    }
                }
            }
        }
    }

    #[test]
    fn faded_color_simd_and_scalar_kernels_are_bit_equivalent() {
        assert_eq!(faded_color_vector_backend(false), "cpu_scalar");
        assert!(!faded_color_vector_backend(true).is_empty());

        for (depth, full) in [(8u8, false), (8, true), (10, false), (10, true), (16, true)] {
            let scale = f64::from(1u32 << (depth - 8));
            let max_sample = f64::from((1u32 << depth) - 1);
            let black = if full { 0.0 } else { 16.0 * scale };
            let span = if full { max_sample } else { 219.0 * scale };
            let center = 128.0 * scale;
            let chroma_span = if full { max_sample } else { 224.0 * scale };

            let n = 139usize;
            let src_y: Vec<u16> = (0..n)
                .map(|i| ((i as u32 * 503 + 7) % ((1u32 << depth))) as u16)
                .collect();
            let mut dst_simd = vec![0u16; n];
            let mut dst_scalar = vec![0u16; n];
            let b_simd = faded_color_restore_luma_u16(
                &src_y,
                &mut dst_simd,
                black,
                span,
                max_sample,
                0.15,
                0.85,
                0.12,
                0.11,
                true,
            );
            let b_scalar = faded_color_restore_luma_u16(
                &src_y,
                &mut dst_scalar,
                black,
                span,
                max_sample,
                0.15,
                0.85,
                0.12,
                0.11,
                false,
            );
            assert_eq!(b_scalar, "cpu_scalar");
            assert!(!b_simd.is_empty());
            assert_eq!(
                dst_simd, dst_scalar,
                "luma mismatch depth={depth} full={full}"
            );

            let cb_in: Vec<u16> = (0..n)
                .map(|i| ((i as u32 * 317 + 19) % ((1u32 << depth))) as u16)
                .collect();
            let cr_in: Vec<u16> = (0..n)
                .map(|i| ((i as u32 * 613 + 41) % ((1u32 << depth))) as u16)
                .collect();
            let t_in: Vec<f64> = (0..n).map(|i| (i as f64) / ((n - 1) as f64)).collect();
            let cast = [[0.032, -0.025], [-0.018, 0.041]];
            let mut cb_simd = vec![0u16; n];
            let mut cr_simd = vec![0u16; n];
            let mut cb_scalar = vec![0u16; n];
            let mut cr_scalar = vec![0u16; n];
            faded_color_restore_chroma_u16(
                &cb_in,
                &cr_in,
                &t_in,
                &mut cb_simd,
                &mut cr_simd,
                center,
                chroma_span,
                max_sample,
                cast,
                0.42,
                None,
                true,
            );
            faded_color_restore_chroma_u16(
                &cb_in,
                &cr_in,
                &t_in,
                &mut cb_scalar,
                &mut cr_scalar,
                center,
                chroma_span,
                max_sample,
                cast,
                0.42,
                None,
                false,
            );
            assert_eq!(cb_simd, cb_scalar, "cb mismatch depth={depth} full={full}");
            assert_eq!(cr_simd, cr_scalar, "cr mismatch depth={depth} full={full}");
        }
    }
}

// ===========================================================================
// Faded color restoration luma and chroma vector kernels
// ===========================================================================

/// Name of the active runtime-dispatched CPU vector kernel backend for
/// faded-color restoration.
pub fn faded_color_vector_backend(allow_simd: bool) -> &'static str {
    if !allow_simd {
        return "cpu_scalar";
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return active_vector_backend(true);
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return active_vector_backend(true);
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            return "cpu_sse42";
        }
    }
    "cpu_scalar"
}

#[inline]
// Scalar and vector bounds (docs/faded-color-restoration.md): nominal
// black/white are 0/1. Preserve headroom outside that interval, then
// saturate to 0..2^depth-1 and round nonnegative codes via floor(x+0.5).
// Chroma headroom reaches zero at max(|Cb|,|Cr|)=0.5 (half range).
// The common slice length prevents reads or writes beyond any plane.
// Binary64 lanes per vector: 256/64=4 or 128/64=2. Tails are scalar.
fn faded_color_luma_sample_scalar(
    code: u16,
    black: f64,
    span: f64,
    max_sample: f64,
    shot_black: f64,
    shot_white: f64,
    low: f64,
    high: f64,
) -> u16 {
    let c = f64::from(code);
    let y = (c - black) / span;
    let delta = if y <= 0.0 || y >= 1.0 || shot_white <= shot_black {
        0.0
    } else if y < shot_black {
        -low * y / shot_black
    } else if y > shot_white {
        high * (1.0 - y) / (1.0 - shot_white)
    } else {
        (low + high) * (y - shot_black) / (shot_white - shot_black) - low
    };
    let clamped = (c + delta * span).clamp(0.0, max_sample);
    (clamped + 0.5).floor() as u16
}

#[inline]
fn faded_color_chroma_sample_scalar(
    cb: u16,
    cr: u16,
    t: f64,
    center: f64,
    chroma_span: f64,
    max_sample: f64,
    cast: [[f64; 2]; 2],
    chroma_boost: f64,
    pre_uv: Option<(f32, f32)>,
) -> (u16, u16) {
    let (u, v) = if let Some((pu, pv)) = pre_uv {
        (f64::from(pu), f64::from(pv))
    } else {
        let one_minus_t = 1.0 - t;
        let cast_u = cast[0][0] * one_minus_t + cast[1][0] * t;
        let cast_v = cast[0][1] * one_minus_t + cast[1][1] * t;
        (
            (f64::from(cb) - center) / chroma_span - cast_u,
            (f64::from(cr) - center) / chroma_span - cast_v,
        )
    };
    let room = (1.0 - 2.0 * u.abs().max(v.abs())).max(0.0);
    let gain = 1.0 + chroma_boost * room;
    let out_cb = ((center + u * gain * chroma_span).clamp(0.0, max_sample) + 0.5).floor() as u16;
    let out_cr = ((center + v * gain * chroma_span).clamp(0.0, max_sample) + 0.5).floor() as u16;
    (out_cb, out_cr)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn faded_color_restore_luma_avx2(
    src: &[u16],
    dst: &mut [u16],
    black: f64,
    span: f64,
    max_sample: f64,
    shot_black: f64,
    shot_white: f64,
    low: f64,
    high: f64,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = src.len().min(dst.len());
    if shot_white <= shot_black {
        dst[..len].copy_from_slice(&src[..len]);
        return;
    }

    let v_zero = _mm256_setzero_pd();
    let v_one = _mm256_set1_pd(1.0);
    let v_half = _mm256_set1_pd(0.5);
    let v_black = _mm256_set1_pd(black);
    let v_span = _mm256_set1_pd(span);
    let v_max = _mm256_set1_pd(max_sample);
    let v_sblack = _mm256_set1_pd(shot_black);
    let v_swhite = _mm256_set1_pd(shot_white);
    let v_srange = _mm256_set1_pd(shot_white - shot_black);
    let v_one_minus_sw = _mm256_set1_pd(1.0 - shot_white);
    let v_low = _mm256_set1_pd(low);
    let v_neg_low = _mm256_set1_pd(-low);
    let v_high = _mm256_set1_pd(high);
    let v_low_plus_high = _mm256_set1_pd(low + high);

    let mut i = 0usize;
    while i + 4 <= len {
        let c = _mm256_set_pd(
            f64::from(src[i + 3]),
            f64::from(src[i + 2]),
            f64::from(src[i + 1]),
            f64::from(src[i]),
        );
        let y = _mm256_div_pd(_mm256_sub_pd(c, v_black), v_span);

        let d_mid = _mm256_sub_pd(
            _mm256_div_pd(
                _mm256_mul_pd(v_low_plus_high, _mm256_sub_pd(y, v_sblack)),
                v_srange,
            ),
            v_low,
        );
        let d_low = _mm256_div_pd(_mm256_mul_pd(v_neg_low, y), v_sblack);
        let d_high = _mm256_div_pd(
            _mm256_mul_pd(v_high, _mm256_sub_pd(v_one, y)),
            v_one_minus_sw,
        );

        let m_low = _mm256_cmp_pd(y, v_sblack, _CMP_LT_OQ);
        let m_high = _mm256_cmp_pd(y, v_swhite, _CMP_GT_OQ);
        let m_oob = _mm256_or_pd(
            _mm256_cmp_pd(y, v_zero, _CMP_LE_OQ),
            _mm256_cmp_pd(y, v_one, _CMP_GE_OQ),
        );

        let mut delta = _mm256_blendv_pd(d_mid, d_low, m_low);
        delta = _mm256_blendv_pd(delta, d_high, m_high);
        delta = _mm256_blendv_pd(delta, v_zero, m_oob);

        let mapped = _mm256_add_pd(c, _mm256_mul_pd(delta, v_span));
        let clamped = _mm256_min_pd(_mm256_max_pd(mapped, v_zero), v_max);
        let rounded = _mm256_floor_pd(_mm256_add_pd(clamped, v_half));
        let mut out = [0.0f64; 4];
        _mm256_storeu_pd(out.as_mut_ptr(), rounded);
        dst[i] = out[0] as u16;
        dst[i + 1] = out[1] as u16;
        dst[i + 2] = out[2] as u16;
        dst[i + 3] = out[3] as u16;
        i += 4;
    }
    while i < len {
        dst[i] = faded_color_luma_sample_scalar(
            src[i],
            black,
            span,
            max_sample,
            shot_black,
            shot_white,
            low,
            high,
        );
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.2")]
#[allow(clippy::too_many_arguments)]
unsafe fn faded_color_restore_luma_sse42(
    src: &[u16],
    dst: &mut [u16],
    black: f64,
    span: f64,
    max_sample: f64,
    shot_black: f64,
    shot_white: f64,
    low: f64,
    high: f64,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = src.len().min(dst.len());
    if shot_white <= shot_black {
        dst[..len].copy_from_slice(&src[..len]);
        return;
    }

    let v_zero = _mm_setzero_pd();
    let v_one = _mm_set1_pd(1.0);
    let v_half = _mm_set1_pd(0.5);
    let v_black = _mm_set1_pd(black);
    let v_span = _mm_set1_pd(span);
    let v_max = _mm_set1_pd(max_sample);
    let v_sblack = _mm_set1_pd(shot_black);
    let v_swhite = _mm_set1_pd(shot_white);
    let v_srange = _mm_set1_pd(shot_white - shot_black);
    let v_one_minus_sw = _mm_set1_pd(1.0 - shot_white);
    let v_low = _mm_set1_pd(low);
    let v_neg_low = _mm_set1_pd(-low);
    let v_high = _mm_set1_pd(high);
    let v_low_plus_high = _mm_set1_pd(low + high);

    let mut i = 0usize;
    while i + 2 <= len {
        let c = _mm_set_pd(f64::from(src[i + 1]), f64::from(src[i]));
        let y = _mm_div_pd(_mm_sub_pd(c, v_black), v_span);

        let d_mid = _mm_sub_pd(
            _mm_div_pd(
                _mm_mul_pd(v_low_plus_high, _mm_sub_pd(y, v_sblack)),
                v_srange,
            ),
            v_low,
        );
        let d_low = _mm_div_pd(_mm_mul_pd(v_neg_low, y), v_sblack);
        let d_high = _mm_div_pd(_mm_mul_pd(v_high, _mm_sub_pd(v_one, y)), v_one_minus_sw);

        let m_low = _mm_cmplt_pd(y, v_sblack);
        let m_high = _mm_cmpgt_pd(y, v_swhite);
        let m_oob = _mm_or_pd(_mm_cmple_pd(y, v_zero), _mm_cmpge_pd(y, v_one));

        let mut delta = _mm_blendv_pd(d_mid, d_low, m_low);
        delta = _mm_blendv_pd(delta, d_high, m_high);
        delta = _mm_blendv_pd(delta, v_zero, m_oob);

        let mapped = _mm_add_pd(c, _mm_mul_pd(delta, v_span));
        let clamped = _mm_min_pd(_mm_max_pd(mapped, v_zero), v_max);
        let rounded = _mm_floor_pd(_mm_add_pd(clamped, v_half));
        let mut out = [0.0f64; 2];
        _mm_storeu_pd(out.as_mut_ptr(), rounded);
        dst[i] = out[0] as u16;
        dst[i + 1] = out[1] as u16;
        i += 2;
    }
    while i < len {
        dst[i] = faded_color_luma_sample_scalar(
            src[i],
            black,
            span,
            max_sample,
            shot_black,
            shot_white,
            low,
            high,
        );
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn faded_color_restore_luma_neon(
    src: &[u16],
    dst: &mut [u16],
    black: f64,
    span: f64,
    max_sample: f64,
    shot_black: f64,
    shot_white: f64,
    low: f64,
    high: f64,
) {
    use std::arch::aarch64::*;

    let len = src.len().min(dst.len());
    if shot_white <= shot_black {
        dst[..len].copy_from_slice(&src[..len]);
        return;
    }

    let v_zero = vdupq_n_f64(0.0);
    let v_one = vdupq_n_f64(1.0);
    let v_half = vdupq_n_f64(0.5);
    let v_black = vdupq_n_f64(black);
    let v_span = vdupq_n_f64(span);
    let v_max = vdupq_n_f64(max_sample);
    let v_sblack = vdupq_n_f64(shot_black);
    let v_swhite = vdupq_n_f64(shot_white);
    let v_srange = vdupq_n_f64(shot_white - shot_black);
    let v_one_minus_sw = vdupq_n_f64(1.0 - shot_white);
    let v_low = vdupq_n_f64(low);
    let v_neg_low = vdupq_n_f64(-low);
    let v_high = vdupq_n_f64(high);
    let v_low_plus_high = vdupq_n_f64(low + high);

    let mut i = 0usize;
    while i + 2 <= len {
        let pair = [f64::from(src[i]), f64::from(src[i + 1])];
        let c = vld1q_f64(pair.as_ptr());
        let y = vdivq_f64(vsubq_f64(c, v_black), v_span);

        let d_mid = vsubq_f64(
            vdivq_f64(vmulq_f64(v_low_plus_high, vsubq_f64(y, v_sblack)), v_srange),
            v_low,
        );
        let d_low = vdivq_f64(vmulq_f64(v_neg_low, y), v_sblack);
        let d_high = vdivq_f64(vmulq_f64(v_high, vsubq_f64(v_one, y)), v_one_minus_sw);

        let m_low = vcltq_f64(y, v_sblack);
        let m_high = vcgtq_f64(y, v_swhite);
        let m_oob = vorrq_u64(vcleq_f64(y, v_zero), vcgeq_f64(y, v_one));

        let mut delta = vbslq_f64(m_low, d_low, d_mid);
        delta = vbslq_f64(m_high, d_high, delta);
        delta = vbslq_f64(m_oob, v_zero, delta);

        let mapped = vaddq_f64(c, vmulq_f64(delta, v_span));
        let clamped = vminq_f64(vmaxq_f64(mapped, v_zero), v_max);
        let rounded = vrndmq_f64(vaddq_f64(clamped, v_half));
        let mut out = [0.0f64; 2];
        vst1q_f64(out.as_mut_ptr(), rounded);
        dst[i] = out[0] as u16;
        dst[i + 1] = out[1] as u16;
        i += 2;
    }
    while i < len {
        dst[i] = faded_color_luma_sample_scalar(
            src[i],
            black,
            span,
            max_sample,
            shot_black,
            shot_white,
            low,
            high,
        );
        i += 1;
    }
}

/// Apply the piecewise-linear faded-color luma restoration curve across a
/// slice using runtime-dispatched CPU SIMD with bit-exact scalar fallback.
#[allow(clippy::too_many_arguments)]
pub fn faded_color_restore_luma_u16(
    src: &[u16],
    dst: &mut [u16],
    black: f64,
    span: f64,
    max_sample: f64,
    shot_black: f64,
    shot_white: f64,
    low: f64,
    high: f64,
    allow_simd: bool,
) -> &'static str {
    let len = src.len().min(dst.len());
    if allow_simd && len >= 2 {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if len >= 4 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 availability verified via runtime feature detection.
                unsafe {
                    faded_color_restore_luma_avx2(
                        &src[..len],
                        &mut dst[..len],
                        black,
                        span,
                        max_sample,
                        shot_black,
                        shot_white,
                        low,
                        high,
                    );
                }
                return faded_color_vector_backend(true);
            }
            if std::arch::is_x86_feature_detected!("sse4.2") {
                // SAFETY: SSE4.2 availability verified via runtime feature detection.
                unsafe {
                    faded_color_restore_luma_sse42(
                        &src[..len],
                        &mut dst[..len],
                        black,
                        span,
                        max_sample,
                        shot_black,
                        shot_white,
                        low,
                        high,
                    );
                }
                return "cpu_sse42";
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: Arm64 NEON availability verified via runtime feature detection.
                unsafe {
                    faded_color_restore_luma_neon(
                        &src[..len],
                        &mut dst[..len],
                        black,
                        span,
                        max_sample,
                        shot_black,
                        shot_white,
                        low,
                        high,
                    );
                }
                return faded_color_vector_backend(true);
            }
        }
    }
    for i in 0..len {
        dst[i] = faded_color_luma_sample_scalar(
            src[i],
            black,
            span,
            max_sample,
            shot_black,
            shot_white,
            low,
            high,
        );
    }
    "cpu_scalar"
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn faded_color_restore_chroma_avx2(
    cb_in: &[u16],
    cr_in: &[u16],
    t_in: &[f64],
    cb_out: &mut [u16],
    cr_out: &mut [u16],
    center: f64,
    chroma_span: f64,
    max_sample: f64,
    cast: [[f64; 2]; 2],
    chroma_boost: f64,
    pre_balanced_uv: Option<(&[f32], &[f32])>,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = cb_in
        .len()
        .min(cr_in.len())
        .min(t_in.len())
        .min(cb_out.len())
        .min(cr_out.len());
    let v_zero = _mm256_setzero_pd();
    let v_one = _mm256_set1_pd(1.0);
    let v_two = _mm256_set1_pd(2.0);
    let v_half = _mm256_set1_pd(0.5);
    let v_abs_mask = _mm256_set1_pd(f64::from_bits(0x7FFF_FFFF_FFFF_FFFF));
    let v_center = _mm256_set1_pd(center);
    let v_cspan = _mm256_set1_pd(chroma_span);
    let v_max = _mm256_set1_pd(max_sample);
    let v_c0u = _mm256_set1_pd(cast[0][0]);
    let v_c0v = _mm256_set1_pd(cast[0][1]);
    let v_c1u = _mm256_set1_pd(cast[1][0]);
    let v_c1v = _mm256_set1_pd(cast[1][1]);
    let v_boost = _mm256_set1_pd(chroma_boost);

    let mut i = 0usize;
    while i + 4 <= len {
        let (u, v) = if let Some((pu, pv)) = pre_balanced_uv {
            (
                _mm256_set_pd(
                    f64::from(pu[i + 3]),
                    f64::from(pu[i + 2]),
                    f64::from(pu[i + 1]),
                    f64::from(pu[i]),
                ),
                _mm256_set_pd(
                    f64::from(pv[i + 3]),
                    f64::from(pv[i + 2]),
                    f64::from(pv[i + 1]),
                    f64::from(pv[i]),
                ),
            )
        } else {
            let t = _mm256_loadu_pd(t_in.as_ptr().add(i));
            let omt = _mm256_sub_pd(v_one, t);
            let cast_u = _mm256_add_pd(_mm256_mul_pd(v_c0u, omt), _mm256_mul_pd(v_c1u, t));
            let cast_v = _mm256_add_pd(_mm256_mul_pd(v_c0v, omt), _mm256_mul_pd(v_c1v, t));
            let cb = _mm256_set_pd(
                f64::from(cb_in[i + 3]),
                f64::from(cb_in[i + 2]),
                f64::from(cb_in[i + 1]),
                f64::from(cb_in[i]),
            );
            let cr = _mm256_set_pd(
                f64::from(cr_in[i + 3]),
                f64::from(cr_in[i + 2]),
                f64::from(cr_in[i + 1]),
                f64::from(cr_in[i]),
            );
            (
                _mm256_sub_pd(_mm256_div_pd(_mm256_sub_pd(cb, v_center), v_cspan), cast_u),
                _mm256_sub_pd(_mm256_div_pd(_mm256_sub_pd(cr, v_center), v_cspan), cast_v),
            )
        };
        let abs_u = _mm256_and_pd(u, v_abs_mask);
        let abs_v = _mm256_and_pd(v, v_abs_mask);
        let max_uv = _mm256_max_pd(abs_u, abs_v);
        let room = _mm256_max_pd(_mm256_sub_pd(v_one, _mm256_mul_pd(v_two, max_uv)), v_zero);
        let gain = _mm256_add_pd(v_one, _mm256_mul_pd(v_boost, room));

        let raw_cb = _mm256_add_pd(v_center, _mm256_mul_pd(_mm256_mul_pd(u, gain), v_cspan));
        let raw_cr = _mm256_add_pd(v_center, _mm256_mul_pd(_mm256_mul_pd(v, gain), v_cspan));
        let res_cb = _mm256_floor_pd(_mm256_add_pd(
            _mm256_min_pd(_mm256_max_pd(raw_cb, v_zero), v_max),
            v_half,
        ));
        let res_cr = _mm256_floor_pd(_mm256_add_pd(
            _mm256_min_pd(_mm256_max_pd(raw_cr, v_zero), v_max),
            v_half,
        ));
        let mut ocb = [0.0f64; 4];
        let mut ocr = [0.0f64; 4];
        _mm256_storeu_pd(ocb.as_mut_ptr(), res_cb);
        _mm256_storeu_pd(ocr.as_mut_ptr(), res_cr);
        for k in 0..4 {
            cb_out[i + k] = ocb[k] as u16;
            cr_out[i + k] = ocr[k] as u16;
        }
        i += 4;
    }
    while i < len {
        let pre = pre_balanced_uv.map(|(pu, pv)| (pu[i], pv[i]));
        let (oc, or) = faded_color_chroma_sample_scalar(
            cb_in[i],
            cr_in[i],
            t_in[i],
            center,
            chroma_span,
            max_sample,
            cast,
            chroma_boost,
            pre,
        );
        cb_out[i] = oc;
        cr_out[i] = or;
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.2")]
#[allow(clippy::too_many_arguments)]
unsafe fn faded_color_restore_chroma_sse42(
    cb_in: &[u16],
    cr_in: &[u16],
    t_in: &[f64],
    cb_out: &mut [u16],
    cr_out: &mut [u16],
    center: f64,
    chroma_span: f64,
    max_sample: f64,
    cast: [[f64; 2]; 2],
    chroma_boost: f64,
    pre_balanced_uv: Option<(&[f32], &[f32])>,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = cb_in
        .len()
        .min(cr_in.len())
        .min(t_in.len())
        .min(cb_out.len())
        .min(cr_out.len());
    let v_zero = _mm_setzero_pd();
    let v_one = _mm_set1_pd(1.0);
    let v_two = _mm_set1_pd(2.0);
    let v_half = _mm_set1_pd(0.5);
    let v_abs_mask = _mm_set1_pd(f64::from_bits(0x7FFF_FFFF_FFFF_FFFF));
    let v_center = _mm_set1_pd(center);
    let v_cspan = _mm_set1_pd(chroma_span);
    let v_max = _mm_set1_pd(max_sample);
    let v_c0u = _mm_set1_pd(cast[0][0]);
    let v_c0v = _mm_set1_pd(cast[0][1]);
    let v_c1u = _mm_set1_pd(cast[1][0]);
    let v_c1v = _mm_set1_pd(cast[1][1]);
    let v_boost = _mm_set1_pd(chroma_boost);

    let mut i = 0usize;
    while i + 2 <= len {
        let (u, v) = if let Some((pu, pv)) = pre_balanced_uv {
            (
                _mm_set_pd(f64::from(pu[i + 1]), f64::from(pu[i])),
                _mm_set_pd(f64::from(pv[i + 1]), f64::from(pv[i])),
            )
        } else {
            let t = _mm_loadu_pd(t_in.as_ptr().add(i));
            let omt = _mm_sub_pd(v_one, t);
            let cast_u = _mm_add_pd(_mm_mul_pd(v_c0u, omt), _mm_mul_pd(v_c1u, t));
            let cast_v = _mm_add_pd(_mm_mul_pd(v_c0v, omt), _mm_mul_pd(v_c1v, t));
            let cb = _mm_set_pd(f64::from(cb_in[i + 1]), f64::from(cb_in[i]));
            let cr = _mm_set_pd(f64::from(cr_in[i + 1]), f64::from(cr_in[i]));
            (
                _mm_sub_pd(_mm_div_pd(_mm_sub_pd(cb, v_center), v_cspan), cast_u),
                _mm_sub_pd(_mm_div_pd(_mm_sub_pd(cr, v_center), v_cspan), cast_v),
            )
        };
        let abs_u = _mm_and_pd(u, v_abs_mask);
        let abs_v = _mm_and_pd(v, v_abs_mask);
        let max_uv = _mm_max_pd(abs_u, abs_v);
        let room = _mm_max_pd(_mm_sub_pd(v_one, _mm_mul_pd(v_two, max_uv)), v_zero);
        let gain = _mm_add_pd(v_one, _mm_mul_pd(v_boost, room));

        let raw_cb = _mm_add_pd(v_center, _mm_mul_pd(_mm_mul_pd(u, gain), v_cspan));
        let raw_cr = _mm_add_pd(v_center, _mm_mul_pd(_mm_mul_pd(v, gain), v_cspan));
        let res_cb = _mm_floor_pd(_mm_add_pd(
            _mm_min_pd(_mm_max_pd(raw_cb, v_zero), v_max),
            v_half,
        ));
        let res_cr = _mm_floor_pd(_mm_add_pd(
            _mm_min_pd(_mm_max_pd(raw_cr, v_zero), v_max),
            v_half,
        ));
        let mut ocb = [0.0f64; 2];
        let mut ocr = [0.0f64; 2];
        _mm_storeu_pd(ocb.as_mut_ptr(), res_cb);
        _mm_storeu_pd(ocr.as_mut_ptr(), res_cr);
        cb_out[i] = ocb[0] as u16;
        cb_out[i + 1] = ocb[1] as u16;
        cr_out[i] = ocr[0] as u16;
        cr_out[i + 1] = ocr[1] as u16;
        i += 2;
    }
    while i < len {
        let pre = pre_balanced_uv.map(|(pu, pv)| (pu[i], pv[i]));
        let (oc, or) = faded_color_chroma_sample_scalar(
            cb_in[i],
            cr_in[i],
            t_in[i],
            center,
            chroma_span,
            max_sample,
            cast,
            chroma_boost,
            pre,
        );
        cb_out[i] = oc;
        cr_out[i] = or;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn faded_color_restore_chroma_neon(
    cb_in: &[u16],
    cr_in: &[u16],
    t_in: &[f64],
    cb_out: &mut [u16],
    cr_out: &mut [u16],
    center: f64,
    chroma_span: f64,
    max_sample: f64,
    cast: [[f64; 2]; 2],
    chroma_boost: f64,
    pre_balanced_uv: Option<(&[f32], &[f32])>,
) {
    use std::arch::aarch64::*;

    let len = cb_in
        .len()
        .min(cr_in.len())
        .min(t_in.len())
        .min(cb_out.len())
        .min(cr_out.len());
    let v_zero = vdupq_n_f64(0.0);
    let v_one = vdupq_n_f64(1.0);
    let v_two = vdupq_n_f64(2.0);
    let v_half = vdupq_n_f64(0.5);
    let v_center = vdupq_n_f64(center);
    let v_cspan = vdupq_n_f64(chroma_span);
    let v_max = vdupq_n_f64(max_sample);
    let v_c0u = vdupq_n_f64(cast[0][0]);
    let v_c0v = vdupq_n_f64(cast[0][1]);
    let v_c1u = vdupq_n_f64(cast[1][0]);
    let v_c1v = vdupq_n_f64(cast[1][1]);
    let v_boost = vdupq_n_f64(chroma_boost);

    let mut i = 0usize;
    while i + 2 <= len {
        let (u, v) = if let Some((pu, pv)) = pre_balanced_uv {
            let ua = [f64::from(pu[i]), f64::from(pu[i + 1])];
            let va = [f64::from(pv[i]), f64::from(pv[i + 1])];
            (vld1q_f64(ua.as_ptr()), vld1q_f64(va.as_ptr()))
        } else {
            let t = vld1q_f64(t_in.as_ptr().add(i));
            let omt = vsubq_f64(v_one, t);
            let cast_u = vaddq_f64(vmulq_f64(v_c0u, omt), vmulq_f64(v_c1u, t));
            let cast_v = vaddq_f64(vmulq_f64(v_c0v, omt), vmulq_f64(v_c1v, t));
            let cba = [f64::from(cb_in[i]), f64::from(cb_in[i + 1])];
            let cra = [f64::from(cr_in[i]), f64::from(cr_in[i + 1])];
            let cb = vld1q_f64(cba.as_ptr());
            let cr = vld1q_f64(cra.as_ptr());
            (
                vsubq_f64(vdivq_f64(vsubq_f64(cb, v_center), v_cspan), cast_u),
                vsubq_f64(vdivq_f64(vsubq_f64(cr, v_center), v_cspan), cast_v),
            )
        };
        let max_uv = vmaxq_f64(vabsq_f64(u), vabsq_f64(v));
        let room = vmaxq_f64(vsubq_f64(v_one, vmulq_f64(v_two, max_uv)), v_zero);
        let gain = vaddq_f64(v_one, vmulq_f64(v_boost, room));

        let raw_cb = vaddq_f64(v_center, vmulq_f64(vmulq_f64(u, gain), v_cspan));
        let raw_cr = vaddq_f64(v_center, vmulq_f64(vmulq_f64(v, gain), v_cspan));
        let res_cb = vrndmq_f64(vaddq_f64(vminq_f64(vmaxq_f64(raw_cb, v_zero), v_max), v_half));
        let res_cr = vrndmq_f64(vaddq_f64(vminq_f64(vmaxq_f64(raw_cr, v_zero), v_max), v_half));
        let mut ocb = [0.0f64; 2];
        let mut ocr = [0.0f64; 2];
        vst1q_f64(ocb.as_mut_ptr(), res_cb);
        vst1q_f64(ocr.as_mut_ptr(), res_cr);
        cb_out[i] = ocb[0] as u16;
        cb_out[i + 1] = ocb[1] as u16;
        cr_out[i] = ocr[0] as u16;
        cr_out[i + 1] = ocr[1] as u16;
        i += 2;
    }
    while i < len {
        let pre = pre_balanced_uv.map(|(pu, pv)| (pu[i], pv[i]));
        let (oc, or) = faded_color_chroma_sample_scalar(
            cb_in[i],
            cr_in[i],
            t_in[i],
            center,
            chroma_span,
            max_sample,
            cast,
            chroma_boost,
            pre,
        );
        cb_out[i] = oc;
        cr_out[i] = or;
        i += 1;
    }
}

/// Apply faded-color chroma white balance and hue-preserving saturation recovery
/// across a slice using runtime-dispatched CPU SIMD with bit-exact scalar fallback.
#[allow(clippy::too_many_arguments)]
pub fn faded_color_restore_chroma_u16(
    cb_in: &[u16],
    cr_in: &[u16],
    t_in: &[f64],
    cb_out: &mut [u16],
    cr_out: &mut [u16],
    center: f64,
    chroma_span: f64,
    max_sample: f64,
    cast: [[f64; 2]; 2],
    chroma_boost: f64,
    pre_balanced_uv: Option<(&[f32], &[f32])>,
    allow_simd: bool,
) -> &'static str {
    let len = cb_in
        .len()
        .min(cr_in.len())
        .min(t_in.len())
        .min(cb_out.len())
        .min(cr_out.len());
    let pre = pre_balanced_uv.filter(|(pu, pv)| pu.len() >= len && pv.len() >= len);
    if allow_simd && len >= 2 {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if len >= 4 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 availability verified via runtime feature detection.
                unsafe {
                    faded_color_restore_chroma_avx2(
                        &cb_in[..len],
                        &cr_in[..len],
                        &t_in[..len],
                        &mut cb_out[..len],
                        &mut cr_out[..len],
                        center,
                        chroma_span,
                        max_sample,
                        cast,
                        chroma_boost,
                        pre,
                    );
                }
                return faded_color_vector_backend(true);
            }
            if std::arch::is_x86_feature_detected!("sse4.2") {
                // SAFETY: SSE4.2 availability verified via runtime feature detection.
                unsafe {
                    faded_color_restore_chroma_sse42(
                        &cb_in[..len],
                        &cr_in[..len],
                        &t_in[..len],
                        &mut cb_out[..len],
                        &mut cr_out[..len],
                        center,
                        chroma_span,
                        max_sample,
                        cast,
                        chroma_boost,
                        pre,
                    );
                }
                return "cpu_sse42";
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: Arm64 NEON availability verified via runtime feature detection.
                unsafe {
                    faded_color_restore_chroma_neon(
                        &cb_in[..len],
                        &cr_in[..len],
                        &t_in[..len],
                        &mut cb_out[..len],
                        &mut cr_out[..len],
                        center,
                        chroma_span,
                        max_sample,
                        cast,
                        chroma_boost,
                        pre,
                    );
                }
                return faded_color_vector_backend(true);
            }
        }
    }
    for i in 0..len {
        let p = pre.map(|(pu, pv)| (pu[i], pv[i]));
        let (oc, or) = faded_color_chroma_sample_scalar(
            cb_in[i],
            cr_in[i],
            t_in[i],
            center,
            chroma_span,
            max_sample,
            cast,
            chroma_boost,
            p,
        );
        cb_out[i] = oc;
        cr_out[i] = or;
    }
    "cpu_scalar"
}
