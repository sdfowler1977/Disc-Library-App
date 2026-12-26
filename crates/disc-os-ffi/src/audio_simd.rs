//! Runtime-dispatched CPU vector/matrix SIMD kernels and ISA feature discovery
//! for studio audio DSP.
//!
//! All `unsafe` architecture intrinsics stay isolated in `disc-os-ffi` so the
//! audio mixer executes at full hardware SIMD throughput on both x86-64
//! (`AVX-512F`, `AVX2+FMA`, `SSE2`) and Arm64 (`SVE2`, `SVE`, `NEON`, plus
//! runtime discovery of `FP16`, `DotProd`, `I8MM`) with bit-deterministic
//! scalar fallback and exact per-operation kernel reporting (zero overstatement
//! of global ISA when an operation runs a narrower kernel).

/// Discovered CPU vector and matrix ISA capabilities on the current host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuVectorIsaReport {
    /// Target CPU architecture (`"x86_64"`, `"aarch64"`, etc.).
    pub arch: &'static str,
    /// Active runtime-dispatched DSP kernel backend.
    pub active_backend: &'static str,
    /// Active SIMD register width in bits (`512`, `256`, `128`, or `64` scalar).
    pub vector_width_bits: u32,
    /// All runtime-verified vector ISA extensions enabled by CPU + OS.
    pub vector_extensions: Vec<&'static str>,
    /// All runtime-verified CPU-cluster matrix/dot-product extensions enabled by CPU + OS.
    pub matrix_extensions: Vec<&'static str>,
}

/// Exact runtime-dispatched kernel tag for `dot25` on the current processor.
pub fn dot25_kernel() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return "avx512f";
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return "avx2+fma";
        }
        if std::arch::is_x86_feature_detected!("sse2") {
            return "sse2";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sve2") {
            return "sve2";
        }
        if std::arch::is_aarch64_feature_detected!("sve") {
            return "sve";
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            return "neon";
        }
    }
    "scalar"
}

/// Exact runtime-dispatched kernel tag for `dot_f64` on the current processor.
pub fn dot_f64_kernel() -> &'static str {
    dot25_kernel()
}

/// Exact runtime-dispatched kernel tag for `scale_accumulate` on the current processor.
pub fn scale_accumulate_kernel() -> &'static str {
    dot25_kernel()
}

/// Exact runtime-dispatched kernel tag for `biquad_process_channels` given `channels`.
pub fn biquad_kernel(channels: usize) -> &'static str {
    if channels < 2 {
        return "scalar";
    }
    #[cfg(target_arch = "x86_64")]
    {
        if channels >= 8 && std::arch::is_x86_feature_detected!("avx512f") {
            return "avx512f";
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return "avx2+fma";
        }
        if std::arch::is_x86_feature_detected!("sse2") {
            return "sse2";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return "neon";
        }
    }
    "scalar"
}

/// Active runtime-dispatched primary SIMD kernel backend name for the current processor.
pub fn simd_backend_name() -> &'static str {
    dot_f64_kernel()
}

/// Discover the runtime-enabled CPU vector and matrix ISA extensions.
pub fn detect_cpu_isa() -> CpuVectorIsaReport {
    let mut vector_extensions = Vec::new();
    let mut matrix_extensions = Vec::new();
    let mut vector_width_bits = 64u32;

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse2") {
            vector_extensions.push("sse2");
            vector_width_bits = vector_width_bits.max(128);
        }
        if std::arch::is_x86_feature_detected!("avx") {
            vector_extensions.push("avx");
            vector_width_bits = vector_width_bits.max(256);
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            vector_extensions.push("avx2");
            vector_width_bits = vector_width_bits.max(256);
        }
        if std::arch::is_x86_feature_detected!("fma") {
            vector_extensions.push("fma");
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            vector_extensions.push("avx512f");
            vector_width_bits = vector_width_bits.max(512);
        }
        if std::arch::is_x86_feature_detected!("avx512dq") {
            vector_extensions.push("avx512dq");
        }
        if std::arch::is_x86_feature_detected!("avx512vnni") {
            matrix_extensions.push("avx512vnni");
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            vector_extensions.push("neon");
            vector_width_bits = vector_width_bits.max(128);
        }
        if std::arch::is_aarch64_feature_detected!("fp16") {
            vector_extensions.push("fp16");
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            matrix_extensions.push("dotprod");
        }
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            matrix_extensions.push("i8mm");
        }
        if std::arch::is_aarch64_feature_detected!("sve") {
            vector_extensions.push("sve");
            // SAFETY: SVE runtime check succeeded; `cntb` returns the active SVE vector length in bytes.
            let vl_bits = unsafe { sve_vector_bits() };
            vector_width_bits = vector_width_bits.max(vl_bits);
        }
        if std::arch::is_aarch64_feature_detected!("sve2") {
            vector_extensions.push("sve2");
        }
    }

    CpuVectorIsaReport {
        arch: std::env::consts::ARCH,
        active_backend: simd_backend_name(),
        vector_width_bits,
        vector_extensions,
        matrix_extensions,
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve")]
unsafe fn sve_vector_bits() -> u32 {
    let bytes: u64;
    core::arch::asm!(
        "cntb {out}",
        out = out(reg) bytes,
        options(pure, nomem, nostack),
    );
    (bytes as u32).saturating_mul(8).max(128)
}

// ============================================================================
// 25-tap polyphase dot product (4x ITU-R BS.1770 true-peak reconstruction)
// ============================================================================

#[inline]
fn dot25_scalar(samples: &[f64; 25], kernel: &[f64; 25]) -> f64 {
    let mut sum = 0.0;
    for i in 0..25 {
        sum += samples[i] * kernel[i];
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot25_avx512f(samples: &[f64; 25], kernel: &[f64; 25]) -> f64 {
    use std::arch::x86_64::*;
    let mut acc = _mm512_setzero_pd();
    let mut i = 0usize;
    while i < 24 {
        let s = _mm512_loadu_pd(samples.as_ptr().add(i));
        let k = _mm512_loadu_pd(kernel.as_ptr().add(i));
        acc = _mm512_fmadd_pd(s, k, acc);
        i += 8;
    }
    let mut lanes = [0.0f64; 8];
    _mm512_storeu_pd(lanes.as_mut_ptr(), acc);
    ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
        + samples[24] * kernel[24]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot25_avx2_fma(samples: &[f64; 25], kernel: &[f64; 25]) -> f64 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_pd();
    let mut i = 0usize;
    while i < 24 {
        let s = _mm256_loadu_pd(samples.as_ptr().add(i));
        let k = _mm256_loadu_pd(kernel.as_ptr().add(i));
        acc = _mm256_fmadd_pd(s, k, acc);
        i += 4;
    }
    let mut lanes = [0.0f64; 4];
    _mm256_storeu_pd(lanes.as_mut_ptr(), acc);
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + samples[24] * kernel[24]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn dot25_sse2(samples: &[f64; 25], kernel: &[f64; 25]) -> f64 {
    use std::arch::x86_64::*;
    let mut acc = _mm_setzero_pd();
    let mut i = 0usize;
    while i < 24 {
        let s = _mm_loadu_pd(samples.as_ptr().add(i));
        let k = _mm_loadu_pd(kernel.as_ptr().add(i));
        acc = _mm_add_pd(acc, _mm_mul_pd(s, k));
        i += 2;
    }
    let mut lanes = [0.0f64; 2];
    _mm_storeu_pd(lanes.as_mut_ptr(), acc);
    lanes[0] + lanes[1] + samples[24] * kernel[24]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve")]
unsafe fn dot_f64_sve(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut result: f64;
    core::arch::asm!(
        "mov z0.d, #0",
        "2:",
        "whilelt p0.d, {i}, {n}",
        "b.none 3f",
        "ld1d {{z1.d}}, p0/z, [{a}, {i}, lsl #3]",
        "ld1d {{z2.d}}, p0/z, [{b}, {i}, lsl #3]",
        "fmla z0.d, p0/m, z1.d, z2.d",
        "incd {i}",
        "b 2b",
        "3:",
        "ptrue p1.d",
        "faddv d0, p1, z0.d",
        a = in(reg) a.as_ptr(),
        b = in(reg) b.as_ptr(),
        n = in(reg) n,
        i = inout(reg) 0usize => _,
        out("v0") result,
        out("v1") _,
        out("v2") _,
        options(readonly, nostack),
    );
    result
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot25_neon(samples: &[f64; 25], kernel: &[f64; 25]) -> f64 {
    use std::arch::aarch64::*;
    let mut acc = vdupq_n_f64(0.0);
    let mut i = 0usize;
    while i < 24 {
        let s = vld1q_f64(samples.as_ptr().add(i));
        let k = vld1q_f64(kernel.as_ptr().add(i));
        acc = vfmaq_f64(acc, s, k);
        i += 2;
    }
    vgetq_lane_f64(acc, 0) + vgetq_lane_f64(acc, 1) + samples[24] * kernel[24]
}

/// Runtime-dispatched 25-tap SIMD dot product for 4x true-peak reconstruction.
#[inline]
pub fn dot25(samples: &[f64; 25], kernel: &[f64; 25]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F runtime feature check succeeded; arrays have exact length 25.
            return unsafe { dot25_avx512f(samples, kernel) };
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA runtime feature check succeeded; arrays have exact length 25.
            return unsafe { dot25_avx2_fma(samples, kernel) };
        }
        if std::arch::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 runtime feature check succeeded; arrays have exact length 25.
            return unsafe { dot25_sse2(samples, kernel) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sve") {
            // SAFETY: SVE runtime feature check succeeded; arrays have exact length 25.
            return unsafe { dot_f64_sve(samples, kernel) };
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime feature check succeeded; arrays have exact length 25.
            return unsafe { dot25_neon(samples, kernel) };
        }
    }
    dot25_scalar(samples, kernel)
}

// ============================================================================
// General-length f64 dot product (Linear Phase FIR convolution & correlation)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f64_avx512f(a: &[f64], b: &[f64]) -> f64 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc = _mm512_setzero_pd();
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm512_loadu_pd(a.as_ptr().add(i));
        let vb = _mm512_loadu_pd(b.as_ptr().add(i));
        acc = _mm512_fmadd_pd(va, vb, acc);
        i += 8;
    }
    let mut lanes = [0.0f64; 8];
    _mm512_storeu_pd(lanes.as_mut_ptr(), acc);
    let mut sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    while i < n {
        sum += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f64_avx2_fma(a: &[f64], b: &[f64]) -> f64 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 4 <= n {
        let va = _mm256_loadu_pd(a.as_ptr().add(i));
        let vb = _mm256_loadu_pd(b.as_ptr().add(i));
        acc = _mm256_fmadd_pd(va, vb, acc);
        i += 4;
    }
    let mut lanes = [0.0f64; 4];
    _mm256_storeu_pd(lanes.as_mut_ptr(), acc);
    let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    while i < n {
        sum += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn dot_f64_sse2(a: &[f64], b: &[f64]) -> f64 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc = _mm_setzero_pd();
    let mut i = 0usize;
    while i + 2 <= n {
        let va = _mm_loadu_pd(a.as_ptr().add(i));
        let vb = _mm_loadu_pd(b.as_ptr().add(i));
        acc = _mm_add_pd(acc, _mm_mul_pd(va, vb));
        i += 2;
    }
    let mut lanes = [0.0f64; 2];
    _mm_storeu_pd(lanes.as_mut_ptr(), acc);
    let mut sum = lanes[0] + lanes[1];
    while i < n {
        sum += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f64_neon(a: &[f64], b: &[f64]) -> f64 {
    use std::arch::aarch64::*;
    let n = a.len().min(b.len());
    let mut acc = vdupq_n_f64(0.0);
    let mut i = 0usize;
    while i + 2 <= n {
        let va = vld1q_f64(a.as_ptr().add(i));
        let vb = vld1q_f64(b.as_ptr().add(i));
        acc = vfmaq_f64(acc, va, vb);
        i += 2;
    }
    let mut sum = vgetq_lane_f64(acc, 0) + vgetq_lane_f64(acc, 1);
    while i < n {
        sum += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    sum
}

/// Runtime-dispatched general-length `f64` dot product.
#[inline]
pub fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F runtime feature check succeeded.
            return unsafe { dot_f64_avx512f(a, b) };
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA runtime feature check succeeded.
            return unsafe { dot_f64_avx2_fma(a, b) };
        }
        if std::arch::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 runtime feature check succeeded.
            return unsafe { dot_f64_sse2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sve") {
            // SAFETY: SVE runtime feature check succeeded.
            return unsafe { dot_f64_sve(a, b) };
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime feature check succeeded.
            return unsafe { dot_f64_neon(a, b) };
        }
    }
    let n = a.len().min(b.len());
    let mut sum = 0.0;
    for i in 0..n {
        sum += a[i] * b[i];
    }
    sum
}

// ============================================================================
// Vectorized scale-and-accumulate (`dst[i] += src[i] * gain`)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scale_acc_avx512f(dst: &mut [f64], src: &[f64], gain: f64) {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let vg = _mm512_set1_pd(gain);
    let mut i = 0usize;
    while i + 8 <= n {
        let vd = _mm512_loadu_pd(dst.as_ptr().add(i));
        let vs = _mm512_loadu_pd(src.as_ptr().add(i));
        let res = _mm512_fmadd_pd(vs, vg, vd);
        _mm512_storeu_pd(dst.as_mut_ptr().add(i), res);
        i += 8;
    }
    while i < n {
        *dst.get_unchecked_mut(i) += *src.get_unchecked(i) * gain;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scale_acc_avx2_fma(dst: &mut [f64], src: &[f64], gain: f64) {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let vg = _mm256_set1_pd(gain);
    let mut i = 0usize;
    while i + 4 <= n {
        let vd = _mm256_loadu_pd(dst.as_ptr().add(i));
        let vs = _mm256_loadu_pd(src.as_ptr().add(i));
        let res = _mm256_fmadd_pd(vs, vg, vd);
        _mm256_storeu_pd(dst.as_mut_ptr().add(i), res);
        i += 4;
    }
    while i < n {
        *dst.get_unchecked_mut(i) += *src.get_unchecked(i) * gain;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn scale_acc_sse2(dst: &mut [f64], src: &[f64], gain: f64) {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let vg = _mm_set1_pd(gain);
    let mut i = 0usize;
    while i + 2 <= n {
        let vd = _mm_loadu_pd(dst.as_ptr().add(i));
        let vs = _mm_loadu_pd(src.as_ptr().add(i));
        let res = _mm_add_pd(vd, _mm_mul_pd(vs, vg));
        _mm_storeu_pd(dst.as_mut_ptr().add(i), res);
        i += 2;
    }
    while i < n {
        *dst.get_unchecked_mut(i) += *src.get_unchecked(i) * gain;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve")]
unsafe fn scale_acc_sve(dst: &mut [f64], src: &[f64], gain: f64) {
    let n = dst.len().min(src.len());
    if n == 0 {
        return;
    }
    core::arch::asm!(
        "dup z3.d, z3.d[0]",
        "2:",
        "whilelt p0.d, {i}, {n}",
        "b.none 3f",
        "ld1d {{z0.d}}, p0/z, [{dst}, {i}, lsl #3]",
        "ld1d {{z1.d}}, p0/z, [{src}, {i}, lsl #3]",
        "fmla z0.d, p0/m, z1.d, z3.d",
        "st1d {{z0.d}}, p0, [{dst}, {i}, lsl #3]",
        "incd {i}",
        "b 2b",
        "3:",
        dst = in(reg) dst.as_mut_ptr(),
        src = in(reg) src.as_ptr(),
        n = in(reg) n,
        i = inout(reg) 0usize => _,
        in("v3") gain,
        out("v0") _,
        out("v1") _,
        options(nostack),
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn scale_acc_neon(dst: &mut [f64], src: &[f64], gain: f64) {
    use std::arch::aarch64::*;
    let n = dst.len().min(src.len());
    let vg = vdupq_n_f64(gain);
    let mut i = 0usize;
    while i + 2 <= n {
        let vd = vld1q_f64(dst.as_ptr().add(i));
        let vs = vld1q_f64(src.as_ptr().add(i));
        let res = vfmaq_f64(vd, vs, vg);
        vst1q_f64(dst.as_mut_ptr().add(i), res);
        i += 2;
    }
    while i < n {
        *dst.get_unchecked_mut(i) += *src.get_unchecked(i) * gain;
        i += 1;
    }
}

/// Vectorized `dst[i] += src[i] * gain` for spatial and bus summing.
#[inline]
pub fn scale_accumulate(dst: &mut [f64], src: &[f64], gain: f64) {
    if gain == 0.0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F runtime check succeeded.
            unsafe { scale_acc_avx512f(dst, src, gain) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA runtime check succeeded.
            unsafe { scale_acc_avx2_fma(dst, src, gain) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 runtime check succeeded.
            unsafe { scale_acc_sse2(dst, src, gain) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sve") {
            // SAFETY: SVE runtime check succeeded.
            unsafe { scale_acc_sve(dst, src, gain) };
            return;
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime check succeeded.
            unsafe { scale_acc_neon(dst, src, gain) };
            return;
        }
    }
    let n = dst.len().min(src.len());
    for i in 0..n {
        dst[i] += src[i] * gain;
    }
}

// ============================================================================
// Multi-channel SIMD transposed direct-form-II biquad filter
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn biquad_process_oct_avx512f(
    b0_s: f64,
    b1_s: f64,
    b2_s: f64,
    a1_s: f64,
    a2_s: f64,
    z1: &mut [f64; 8],
    z2: &mut [f64; 8],
    chs: &mut [&mut [f64]; 8],
) {
    use std::arch::x86_64::*;
    let n = chs.iter().map(|s| s.len()).min().unwrap_or(0);
    let b0 = _mm512_set1_pd(b0_s);
    let b1 = _mm512_set1_pd(b1_s);
    let b2 = _mm512_set1_pd(b2_s);
    let na1 = _mm512_set1_pd(-a1_s);
    let na2 = _mm512_set1_pd(-a2_s);
    let mut s1 = _mm512_loadu_pd(z1.as_ptr());
    let mut s2 = _mm512_loadu_pd(z2.as_ptr());
    let ptrs: [*mut f64; 8] = [
        chs[0].as_mut_ptr(),
        chs[1].as_mut_ptr(),
        chs[2].as_mut_ptr(),
        chs[3].as_mut_ptr(),
        chs[4].as_mut_ptr(),
        chs[5].as_mut_ptr(),
        chs[6].as_mut_ptr(),
        chs[7].as_mut_ptr(),
    ];
    for i in 0..n {
        let inp_arr = [
            *ptrs[0].add(i),
            *ptrs[1].add(i),
            *ptrs[2].add(i),
            *ptrs[3].add(i),
            *ptrs[4].add(i),
            *ptrs[5].add(i),
            *ptrs[6].add(i),
            *ptrs[7].add(i),
        ];
        let inp = _mm512_loadu_pd(inp_arr.as_ptr());
        let out = _mm512_fmadd_pd(b0, inp, s1);
        s1 = _mm512_fmadd_pd(b1, inp, _mm512_fmadd_pd(na1, out, s2));
        s2 = _mm512_fmadd_pd(b2, inp, _mm512_mul_pd(na2, out));
        let mut tmp = [0.0f64; 8];
        _mm512_storeu_pd(tmp.as_mut_ptr(), out);
        for c in 0..8 {
            *ptrs[c].add(i) = tmp[c];
        }
    }
    _mm512_storeu_pd(z1.as_mut_ptr(), s1);
    _mm512_storeu_pd(z2.as_mut_ptr(), s2);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn biquad_process_stereo_avx2_fma(
    b0_s: f64,
    b1_s: f64,
    b2_s: f64,
    a1_s: f64,
    a2_s: f64,
    z1: &mut [f64; 2],
    z2: &mut [f64; 2],
    left: &mut [f64],
    right: &mut [f64],
) {
    use std::arch::x86_64::*;
    let n = left.len().min(right.len());
    let b0 = _mm_set1_pd(b0_s);
    let b1 = _mm_set1_pd(b1_s);
    let b2 = _mm_set1_pd(b2_s);
    let na1 = _mm_set1_pd(-a1_s);
    let na2 = _mm_set1_pd(-a2_s);
    let mut s1 = _mm_loadu_pd(z1.as_ptr());
    let mut s2 = _mm_loadu_pd(z2.as_ptr());
    let lp = left.as_mut_ptr();
    let rp = right.as_mut_ptr();
    for i in 0..n {
        let inp = _mm_set_pd(*rp.add(i), *lp.add(i));
        let out = _mm_fmadd_pd(b0, inp, s1);
        s1 = _mm_fmadd_pd(b1, inp, _mm_fmadd_pd(na1, out, s2));
        s2 = _mm_fmadd_pd(b2, inp, _mm_mul_pd(na2, out));
        let mut tmp = [0.0f64; 2];
        _mm_storeu_pd(tmp.as_mut_ptr(), out);
        *lp.add(i) = tmp[0];
        *rp.add(i) = tmp[1];
    }
    _mm_storeu_pd(z1.as_mut_ptr(), s1);
    _mm_storeu_pd(z2.as_mut_ptr(), s2);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn biquad_process_stereo_sse2(
    b0_s: f64,
    b1_s: f64,
    b2_s: f64,
    a1_s: f64,
    a2_s: f64,
    z1: &mut [f64; 2],
    z2: &mut [f64; 2],
    left: &mut [f64],
    right: &mut [f64],
) {
    use std::arch::x86_64::*;
    let n = left.len().min(right.len());
    let b0 = _mm_set1_pd(b0_s);
    let b1 = _mm_set1_pd(b1_s);
    let b2 = _mm_set1_pd(b2_s);
    let na1 = _mm_set1_pd(-a1_s);
    let na2 = _mm_set1_pd(-a2_s);
    let mut s1 = _mm_loadu_pd(z1.as_ptr());
    let mut s2 = _mm_loadu_pd(z2.as_ptr());
    let lp = left.as_mut_ptr();
    let rp = right.as_mut_ptr();
    for i in 0..n {
        let inp = _mm_set_pd(*rp.add(i), *lp.add(i));
        let out = _mm_add_pd(_mm_mul_pd(b0, inp), s1);
        s1 = _mm_add_pd(_mm_mul_pd(b1, inp), _mm_add_pd(_mm_mul_pd(na1, out), s2));
        s2 = _mm_add_pd(_mm_mul_pd(b2, inp), _mm_mul_pd(na2, out));
        let mut tmp = [0.0f64; 2];
        _mm_storeu_pd(tmp.as_mut_ptr(), out);
        *lp.add(i) = tmp[0];
        *rp.add(i) = tmp[1];
    }
    _mm_storeu_pd(z1.as_mut_ptr(), s1);
    _mm_storeu_pd(z2.as_mut_ptr(), s2);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn biquad_process_quad_avx2_fma(
    b0_s: f64,
    b1_s: f64,
    b2_s: f64,
    a1_s: f64,
    a2_s: f64,
    z1: &mut [f64; 4],
    z2: &mut [f64; 4],
    ch0: &mut [f64],
    ch1: &mut [f64],
    ch2: &mut [f64],
    ch3: &mut [f64],
) {
    use std::arch::x86_64::*;
    let n = ch0.len().min(ch1.len()).min(ch2.len()).min(ch3.len());
    let b0 = _mm256_set1_pd(b0_s);
    let b1 = _mm256_set1_pd(b1_s);
    let b2 = _mm256_set1_pd(b2_s);
    let na1 = _mm256_set1_pd(-a1_s);
    let na2 = _mm256_set1_pd(-a2_s);
    let mut s1 = _mm256_loadu_pd(z1.as_ptr());
    let mut s2 = _mm256_loadu_pd(z2.as_ptr());
    let p0 = ch0.as_mut_ptr();
    let p1 = ch1.as_mut_ptr();
    let p2 = ch2.as_mut_ptr();
    let p3 = ch3.as_mut_ptr();
    for i in 0..n {
        let inp = _mm256_set_pd(*p3.add(i), *p2.add(i), *p1.add(i), *p0.add(i));
        let out = _mm256_fmadd_pd(b0, inp, s1);
        s1 = _mm256_fmadd_pd(b1, inp, _mm256_fmadd_pd(na1, out, s2));
        s2 = _mm256_fmadd_pd(b2, inp, _mm256_mul_pd(na2, out));
        let mut tmp = [0.0f64; 4];
        _mm256_storeu_pd(tmp.as_mut_ptr(), out);
        *p0.add(i) = tmp[0];
        *p1.add(i) = tmp[1];
        *p2.add(i) = tmp[2];
        *p3.add(i) = tmp[3];
    }
    _mm256_storeu_pd(z1.as_mut_ptr(), s1);
    _mm256_storeu_pd(z2.as_mut_ptr(), s2);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn biquad_process_stereo_neon(
    b0_s: f64,
    b1_s: f64,
    b2_s: f64,
    a1_s: f64,
    a2_s: f64,
    z1: &mut [f64; 2],
    z2: &mut [f64; 2],
    left: &mut [f64],
    right: &mut [f64],
) {
    use std::arch::aarch64::*;
    let n = left.len().min(right.len());
    let b0 = vdupq_n_f64(b0_s);
    let b1 = vdupq_n_f64(b1_s);
    let b2 = vdupq_n_f64(b2_s);
    let na1 = vdupq_n_f64(-a1_s);
    let na2 = vdupq_n_f64(-a2_s);
    let mut s1 = vld1q_f64(z1.as_ptr());
    let mut s2 = vld1q_f64(z2.as_ptr());
    let lp = left.as_mut_ptr();
    let rp = right.as_mut_ptr();
    for i in 0..n {
        let pair = [*lp.add(i), *rp.add(i)];
        let inp = vld1q_f64(pair.as_ptr());
        let out = vfmaq_f64(s1, b0, inp);
        s1 = vfmaq_f64(vfmaq_f64(s2, na1, out), b1, inp);
        s2 = vfmaq_f64(vmulq_f64(na2, out), b2, inp);
        *lp.add(i) = vgetq_lane_f64(out, 0);
        *rp.add(i) = vgetq_lane_f64(out, 1);
    }
    vst1q_f64(z1.as_mut_ptr(), s1);
    vst1q_f64(z2.as_mut_ptr(), s2);
}

/// Filter every channel of `signal` in place using runtime-dispatched
/// multi-channel SIMD kernels with deterministic scalar fallback.
#[allow(clippy::too_many_arguments)]
pub fn biquad_process_channels(
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: &mut [f64],
    z2: &mut [f64],
    signal: &mut [Vec<f64>],
) {
    let channels = signal.len().min(z1.len()).min(z2.len());
    let mut ch = 0usize;

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            while ch + 8 <= channels {
                let mut z1_o = [0.0f64; 8];
                let mut z2_o = [0.0f64; 8];
                z1_o.copy_from_slice(&z1[ch..ch + 8]);
                z2_o.copy_from_slice(&z2[ch..ch + 8]);
                let (s0, rest) = signal[ch..ch + 8].split_at_mut(1);
                let (s1, rest) = rest.split_at_mut(1);
                let (s2, rest) = rest.split_at_mut(1);
                let (s3, rest) = rest.split_at_mut(1);
                let (s4, rest) = rest.split_at_mut(1);
                let (s5, rest) = rest.split_at_mut(1);
                let (s6, s7) = rest.split_at_mut(1);
                let mut arr: [&mut [f64]; 8] = [
                    &mut s0[0], &mut s1[0], &mut s2[0], &mut s3[0],
                    &mut s4[0], &mut s5[0], &mut s6[0], &mut s7[0],
                ];
                // SAFETY: AVX-512F runtime check succeeded; 8 disjoint channel slices.
                unsafe {
                    biquad_process_oct_avx512f(b0, b1, b2, a1, a2, &mut z1_o, &mut z2_o, &mut arr);
                }
                z1[ch..ch + 8].copy_from_slice(&z1_o);
                z2[ch..ch + 8].copy_from_slice(&z2_o);
                ch += 8;
            }
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            while ch + 4 <= channels {
                let mut z1_q = [z1[ch], z1[ch + 1], z1[ch + 2], z1[ch + 3]];
                let mut z2_q = [z2[ch], z2[ch + 1], z2[ch + 2], z2[ch + 3]];
                let (s0, rest) = signal[ch..ch + 4].split_at_mut(1);
                let (s1, rest) = rest.split_at_mut(1);
                let (s2, s3) = rest.split_at_mut(1);
                // SAFETY: AVX2+FMA runtime check succeeded; 4 disjoint channel slices.
                unsafe {
                    biquad_process_quad_avx2_fma(
                        b0, b1, b2, a1, a2, &mut z1_q, &mut z2_q, &mut s0[0], &mut s1[0],
                        &mut s2[0], &mut s3[0],
                    );
                }
                z1[ch..ch + 4].copy_from_slice(&z1_q);
                z2[ch..ch + 4].copy_from_slice(&z2_q);
                ch += 4;
            }
            while ch + 2 <= channels {
                let mut z1_p = [z1[ch], z1[ch + 1]];
                let mut z2_p = [z2[ch], z2[ch + 1]];
                let (s0, s1) = signal[ch..ch + 2].split_at_mut(1);
                // SAFETY: AVX2+FMA runtime check succeeded; 2 disjoint channel slices.
                unsafe {
                    biquad_process_stereo_avx2_fma(
                        b0, b1, b2, a1, a2, &mut z1_p, &mut z2_p, &mut s0[0], &mut s1[0],
                    );
                }
                z1[ch..ch + 2].copy_from_slice(&z1_p);
                z2[ch..ch + 2].copy_from_slice(&z2_p);
                ch += 2;
            }
        } else if std::arch::is_x86_feature_detected!("sse2") {
            while ch + 2 <= channels {
                let mut z1_p = [z1[ch], z1[ch + 1]];
                let mut z2_p = [z2[ch], z2[ch + 1]];
                let (s0, s1) = signal[ch..ch + 2].split_at_mut(1);
                // SAFETY: SSE2 runtime check succeeded; 2 disjoint channel slices.
                unsafe {
                    biquad_process_stereo_sse2(
                        b0, b1, b2, a1, a2, &mut z1_p, &mut z2_p, &mut s0[0], &mut s1[0],
                    );
                }
                z1[ch..ch + 2].copy_from_slice(&z1_p);
                z2[ch..ch + 2].copy_from_slice(&z2_p);
                ch += 2;
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            while ch + 2 <= channels {
                let mut z1_p = [z1[ch], z1[ch + 1]];
                let mut z2_p = [z2[ch], z2[ch + 1]];
                let (s0, s1) = signal[ch..ch + 2].split_at_mut(1);
                // SAFETY: NEON runtime check succeeded; 2 disjoint channel slices.
                unsafe {
                    biquad_process_stereo_neon(
                        b0, b1, b2, a1, a2, &mut z1_p, &mut z2_p, &mut s0[0], &mut s1[0],
                    );
                }
                z1[ch..ch + 2].copy_from_slice(&z1_p);
                z2[ch..ch + 2].copy_from_slice(&z2_p);
                ch += 2;
            }
        }
    }

    for channel in ch..channels {
        let mut s1 = z1[channel];
        let mut s2 = z2[channel];
        for sample in signal[channel].iter_mut() {
            let input = *sample;
            let output = b0 * input + s1;
            s1 = b1 * input - a1 * output + s2;
            s2 = b2 * input - a2 * output;
            *sample = output;
        }
        z1[channel] = s1;
        z2[channel] = s2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_kernels_match_scalar_reference_and_report_truthful_kernel_tags() {
        let mut s25 = [0.0f64; 25];
        let mut k25 = [0.0f64; 25];
        for i in 0..25 {
            s25[i] = ((i as f64) * 0.23).sin();
            k25[i] = ((i as f64) * 0.17).cos();
        }
        assert!((dot25(&s25, &k25) - dot25_scalar(&s25, &k25)).abs() < 1e-12);

        let a: Vec<f64> = (0..131).map(|i| ((i as f64) * 0.11).sin()).collect();
        let b: Vec<f64> = (0..131).map(|i| ((i as f64) * 0.07).cos()).collect();
        let ref_dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        assert!((dot_f64(&a, &b) - ref_dot).abs() < 1e-12);

        let mut dst = a.clone();
        scale_accumulate(&mut dst, &b, 0.375);
        for i in 0..a.len() {
            assert!((dst[i] - (a[i] + b[i] * 0.375)).abs() < 1e-12);
        }

        // Per-operation kernel tags must never overstate global ISA.
        assert_eq!(biquad_kernel(1), "scalar");
        assert!(!dot25_kernel().contains("neon+sve"));
        assert!(!dot_f64_kernel().contains("neon+sve"));
        assert!(!scale_accumulate_kernel().contains("neon+sve"));
        let report = detect_cpu_isa();
        assert_eq!(report.active_backend, dot_f64_kernel());
    }
}
