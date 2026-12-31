//! Runtime-dispatched vector kernels for the audio-declipping hot loops.
//!
//! The operation's three bulk data loops — headroom gain delivery, the
//! per-range peak reduction, and the reconstruction mapping — run through
//! kernels selected once per repair from the vector features the current
//! processor and operating system actually enable, with a portable scalar
//! baseline. No extension is a baseline requirement: an unavailable,
//! disabled, or failed accelerator falls back deterministically to scalar
//! multicore execution. The vector bodies mirror the scalar operation order
//! so dispatched and baseline results agree to within rounding.

/// Runtime-selected CPU vector/scalar ISA kernel used by the declipping loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    Scalar,
    Sse2,
    Avx2Fma,
    Avx512F,
    Neon,
}

impl Isa {
    /// Detect the widest vector ISA enabled by the current processor and
    /// operating system at runtime, with portable scalar fallback.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return Self::Avx512F;
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return Self::Avx2Fma;
            }
            if std::arch::is_x86_feature_detected!("sse2") {
                return Self::Sse2;
            }
            Self::Scalar
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return Self::Neon;
            }
            Self::Scalar
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self::Scalar
        }
    }

    /// Plain diagnostic label reported in execution telemetry.
    pub fn label(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Sse2 => "sse2",
            Self::Avx2Fma => "avx2+fma",
            Self::Avx512F => "avx512f",
            Self::Neon => "neon",
        }
    }
}

/// The ISA label actually used for this operation's execution telemetry.
pub fn isa_label() -> &'static str {
    Isa::detect().label()
}

const SIGN_MASK: f64 = f64::from_bits(u64::MAX >> 1);

/// Multiply every delivered sample by the headroom gain.
pub fn apply_gain(samples: &mut [f64], gain: f64, isa: Isa) {
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512F if std::arch::is_x86_feature_detected!("avx512f") => {
            // SAFETY: `avx512f` availability was verified at runtime above.
            unsafe { apply_gain_avx512f(samples, gain) }
        }
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma") =>
        {
            // SAFETY: `avx2` + `fma` availability was verified at runtime above.
            unsafe { apply_gain_avx2_fma(samples, gain) }
        }
        #[cfg(target_arch = "x86_64")]
        Isa::Sse2 if std::arch::is_x86_feature_detected!("sse2") => {
            // SAFETY: `sse2` availability was verified at runtime above.
            unsafe { apply_gain_sse2(samples, gain) }
        }
        #[cfg(target_arch = "aarch64")]
        Isa::Neon if std::arch::is_aarch64_feature_detected!("neon") => {
            // SAFETY: `neon` availability was verified at runtime above.
            unsafe { apply_gain_neon(samples, gain) }
        }
        _ => apply_gain_scalar(samples, gain),
    }
}

fn apply_gain_scalar(samples: &mut [f64], gain: f64) {
    for sample in samples {
        *sample *= gain;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn apply_gain_avx512f(samples: &mut [f64], gain: f64) {
    use std::arch::x86_64::*;
    let g = _mm512_set1_pd(gain);
    let mut chunks = samples.chunks_exact_mut(8);
    for chunk in chunks.by_ref() {
        let v = _mm512_loadu_pd(chunk.as_ptr());
        _mm512_storeu_pd(chunk.as_mut_ptr(), _mm512_mul_pd(v, g));
    }
    for sample in chunks.into_remainder() {
        *sample *= gain;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_gain_avx2_fma(samples: &mut [f64], gain: f64) {
    use std::arch::x86_64::*;
    let g = _mm256_set1_pd(gain);
    let mut chunks = samples.chunks_exact_mut(4);
    for chunk in chunks.by_ref() {
        let v = _mm256_loadu_pd(chunk.as_ptr());
        _mm256_storeu_pd(chunk.as_mut_ptr(), _mm256_mul_pd(v, g));
    }
    for sample in chunks.into_remainder() {
        *sample *= gain;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn apply_gain_sse2(samples: &mut [f64], gain: f64) {
    use std::arch::x86_64::*;
    let g = _mm_set1_pd(gain);
    let mut chunks = samples.chunks_exact_mut(2);
    for chunk in chunks.by_ref() {
        let v = _mm_loadu_pd(chunk.as_ptr());
        _mm_storeu_pd(chunk.as_mut_ptr(), _mm_mul_pd(v, g));
    }
    for sample in chunks.into_remainder() {
        *sample *= gain;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn apply_gain_neon(samples: &mut [f64], gain: f64) {
    use std::arch::aarch64::*;
    let g = vdupq_n_f64(gain);
    let mut chunks = samples.chunks_exact_mut(2);
    for chunk in chunks.by_ref() {
        let v = vld1q_f64(chunk.as_ptr());
        vst1q_f64(chunk.as_mut_ptr(), vmulq_f64(v, g));
    }
    for sample in chunks.into_remainder() {
        *sample *= gain;
    }
}

/// Largest magnitude over `src[lo..hi]`; a clean reduction starts from zero.
pub fn max_abs(src: &[f64], lo: usize, hi: usize, isa: Isa) -> f64 {
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512F if std::arch::is_x86_feature_detected!("avx512f") => {
            // SAFETY: `avx512f` availability was verified at runtime above.
            unsafe { max_abs_avx512f(src, lo, hi) }
        }
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma") =>
        {
            // SAFETY: `avx2` + `fma` availability was verified at runtime above.
            unsafe { max_abs_avx2_fma(src, lo, hi) }
        }
        #[cfg(target_arch = "x86_64")]
        Isa::Sse2 if std::arch::is_x86_feature_detected!("sse2") => {
            // SAFETY: `sse2` availability was verified at runtime above.
            unsafe { max_abs_sse2(src, lo, hi) }
        }
        #[cfg(target_arch = "aarch64")]
        Isa::Neon if std::arch::is_aarch64_feature_detected!("neon") => {
            // SAFETY: `neon` availability was verified at runtime above.
            unsafe { max_abs_neon(src, lo, hi) }
        }
        _ => max_abs_scalar(src, lo, hi),
    }
}

fn max_abs_scalar(src: &[f64], lo: usize, hi: usize) -> f64 {
    let mut best = 0.0f64;
    for sample in &src[lo..hi] {
        best = best.max(sample.abs());
    }
    best
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn horizontal_max_pd(v: std::arch::x86_64::__m128d) -> f64 {
    use std::arch::x86_64::*;
    let hi = _mm_unpackhi_pd(v, v);
    let mx = _mm_max_pd(v, hi);
    let mut lanes = [0.0f64; 2];
    _mm_storeu_pd(lanes.as_mut_ptr(), mx);
    lanes[0].max(lanes[1])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn max_abs_avx512f(src: &[f64], lo: usize, hi: usize) -> f64 {
    use std::arch::x86_64::*;
    let sign = _mm512_set1_pd(SIGN_MASK);
    let mut acc = _mm512_setzero_pd();
    let mut chunks = src[lo..hi].chunks_exact(8);
    for chunk in chunks.by_ref() {
        let v = _mm512_loadu_pd(chunk.as_ptr());
        acc = _mm512_max_pd(acc, _mm512_and_pd(v, sign));
    }
    // Reduce every accumulator lane: casting to 128 bits first would drop
    // lanes 2-7 and underreport the peak.
    let mut best = _mm512_reduce_max_pd(acc);
    for sample in chunks.remainder() {
        best = best.max(sample.abs());
    }
    best
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn max_abs_avx2_fma(src: &[f64], lo: usize, hi: usize) -> f64 {
    use std::arch::x86_64::*;
    let sign = _mm256_set1_pd(SIGN_MASK);
    let mut acc = _mm256_setzero_pd();
    let mut chunks = src[lo..hi].chunks_exact(4);
    for chunk in chunks.by_ref() {
        let v = _mm256_loadu_pd(chunk.as_ptr());
        acc = _mm256_max_pd(acc, _mm256_and_pd(v, sign));
    }
    let lo128 = _mm256_castpd256_pd128(acc);
    let hi128 = _mm256_extractf128_pd::<1>(acc);
    let mut best = horizontal_max_pd(_mm_max_pd(lo128, hi128));
    for sample in chunks.remainder() {
        best = best.max(sample.abs());
    }
    best
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn max_abs_sse2(src: &[f64], lo: usize, hi: usize) -> f64 {
    use std::arch::x86_64::*;
    let sign = _mm_set1_pd(SIGN_MASK);
    let mut acc = _mm_setzero_pd();
    let mut chunks = src[lo..hi].chunks_exact(2);
    for chunk in chunks.by_ref() {
        let v = _mm_loadu_pd(chunk.as_ptr());
        acc = _mm_max_pd(acc, _mm_and_pd(v, sign));
    }
    let mut best = horizontal_max_pd(acc);
    for sample in chunks.remainder() {
        best = best.max(sample.abs());
    }
    best
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn max_abs_neon(src: &[f64], lo: usize, hi: usize) -> f64 {
    use std::arch::aarch64::*;
    let mut acc = vdupq_n_f64(0.0);
    let mut chunks = src[lo..hi].chunks_exact(2);
    for chunk in chunks.by_ref() {
        let v = vld1q_f64(chunk.as_ptr());
        acc = vmaxq_f64(acc, vabsq_f64(v));
    }
    let mut lanes = [0.0f64; 2];
    vst1q_f64(lanes.as_mut_ptr(), acc);
    let mut best = lanes[0].max(lanes[1]);
    for sample in chunks.remainder() {
        best = best.max(sample.abs());
    }
    best
}

/// Evaluate the cubic Hermite bridge of one clipped run. `offset` shifts the
/// parameter origin for one-sided mirrors; `span` is the Hermite interval in
/// frames. Mirrors the scalar operation order of the reconstruction.
#[allow(clippy::too_many_arguments)]
pub fn curve_hermite(
    out: &mut [f64],
    offset: usize,
    span: f64,
    a0: f64,
    a1: f64,
    b0: f64,
    b1: f64,
    isa: Isa,
) {
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512F if std::arch::is_x86_feature_detected!("avx512f") => {
            // SAFETY: `avx512f` availability was verified at runtime above.
            unsafe { curve_hermite_avx512f(out, offset, span, a0, a1, b0, b1) }
        }
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma") =>
        {
            // SAFETY: `avx2` + `fma` availability was verified at runtime above.
            unsafe { curve_hermite_avx2_fma(out, offset, span, a0, a1, b0, b1) }
        }
        #[cfg(target_arch = "x86_64")]
        Isa::Sse2 if std::arch::is_x86_feature_detected!("sse2") => {
            // SAFETY: `sse2` availability was verified at runtime above.
            unsafe { curve_hermite_sse2(out, offset, span, a0, a1, b0, b1) }
        }
        #[cfg(target_arch = "aarch64")]
        Isa::Neon if std::arch::is_aarch64_feature_detected!("neon") => {
            // SAFETY: `neon` availability was verified at runtime above.
            unsafe { curve_hermite_neon(out, offset, span, a0, a1, b0, b1) }
        }
        _ => curve_hermite_scalar(out, offset, span, a0, a1, b0, b1),
    }
}

#[allow(clippy::too_many_arguments)]
fn curve_hermite_scalar(
    out: &mut [f64],
    offset: usize,
    span: f64,
    a0: f64,
    a1: f64,
    b0: f64,
    b1: f64,
) {
    for (j, slot) in out.iter_mut().enumerate() {
        let t = (offset + j + 1) as f64 / span;
        let u = 1.0 - t;
        *slot = u * u * ((1.0 + 2.0 * t) * a0 + t * span * a1)
            + t * t * ((1.0 + 2.0 * u) * b0 + u * span * b1);
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f")]
unsafe fn curve_hermite_avx512f(
    out: &mut [f64],
    offset: usize,
    span: f64,
    a0: f64,
    a1: f64,
    b0: f64,
    b1: f64,
) {
    use std::arch::x86_64::*;
    let span_v = _mm512_set1_pd(span);
    let one = _mm512_set1_pd(1.0);
    let two = _mm512_set1_pd(2.0);
    let a0_v = _mm512_set1_pd(a0);
    let a1_v = _mm512_set1_pd(a1);
    let b0_v = _mm512_set1_pd(b0);
    let b1_v = _mm512_set1_pd(b1);
    let base = _mm512_set1_pd((offset + 1) as f64);
    let step = _mm512_set1_pd(8.0);
    let lanes = _mm512_set_pd(7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0);
    let mut idx = _mm512_add_pd(base, lanes);
    let out_len = out.len();
    let mut chunks = out.chunks_exact_mut(8);
    for chunk in chunks.by_ref() {
        let t = _mm512_div_pd(idx, span_v);
        let u = _mm512_sub_pd(one, t);
        let uu = _mm512_mul_pd(u, u);
        let tt = _mm512_mul_pd(t, t);
        let left = _mm512_add_pd(
            _mm512_mul_pd(_mm512_add_pd(one, _mm512_mul_pd(two, t)), a0_v),
            _mm512_mul_pd(_mm512_mul_pd(t, span_v), a1_v),
        );
        let right = _mm512_add_pd(
            _mm512_mul_pd(_mm512_add_pd(one, _mm512_mul_pd(two, u)), b0_v),
            _mm512_mul_pd(_mm512_mul_pd(u, span_v), b1_v),
        );
        _mm512_storeu_pd(
            chunk.as_mut_ptr(),
            _mm512_add_pd(_mm512_mul_pd(uu, left), _mm512_mul_pd(tt, right)),
        );
        idx = _mm512_add_pd(idx, step);
    }
    let rem = chunks.into_remainder();
    let base_index = out_len - rem.len();
    for (j, slot) in rem.iter_mut().enumerate() {
        let t = (offset + base_index + j + 1) as f64 / span;
        let u = 1.0 - t;
        *slot = u * u * ((1.0 + 2.0 * t) * a0 + t * span * a1)
            + t * t * ((1.0 + 2.0 * u) * b0 + u * span * b1);
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn curve_hermite_avx2_fma(
    out: &mut [f64],
    offset: usize,
    span: f64,
    a0: f64,
    a1: f64,
    b0: f64,
    b1: f64,
) {
    use std::arch::x86_64::*;
    let span_v = _mm256_set1_pd(span);
    let one = _mm256_set1_pd(1.0);
    let two = _mm256_set1_pd(2.0);
    let a0_v = _mm256_set1_pd(a0);
    let a1_v = _mm256_set1_pd(a1);
    let b0_v = _mm256_set1_pd(b0);
    let b1_v = _mm256_set1_pd(b1);
    let base = _mm256_set1_pd((offset + 1) as f64);
    let step = _mm256_set1_pd(4.0);
    let lanes = _mm256_set_pd(3.0, 2.0, 1.0, 0.0);
    let mut idx = _mm256_add_pd(base, lanes);
    let out_len = out.len();
    let mut chunks = out.chunks_exact_mut(4);
    for chunk in chunks.by_ref() {
        let t = _mm256_div_pd(idx, span_v);
        let u = _mm256_sub_pd(one, t);
        let uu = _mm256_mul_pd(u, u);
        let tt = _mm256_mul_pd(t, t);
        let left = _mm256_add_pd(
            _mm256_mul_pd(_mm256_add_pd(one, _mm256_mul_pd(two, t)), a0_v),
            _mm256_mul_pd(_mm256_mul_pd(t, span_v), a1_v),
        );
        let right = _mm256_add_pd(
            _mm256_mul_pd(_mm256_add_pd(one, _mm256_mul_pd(two, u)), b0_v),
            _mm256_mul_pd(_mm256_mul_pd(u, span_v), b1_v),
        );
        _mm256_storeu_pd(
            chunk.as_mut_ptr(),
            _mm256_add_pd(_mm256_mul_pd(uu, left), _mm256_mul_pd(tt, right)),
        );
        idx = _mm256_add_pd(idx, step);
    }
    let rem = chunks.into_remainder();
    let base_index = out_len - rem.len();
    for (j, slot) in rem.iter_mut().enumerate() {
        let t = (offset + base_index + j + 1) as f64 / span;
        let u = 1.0 - t;
        *slot = u * u * ((1.0 + 2.0 * t) * a0 + t * span * a1)
            + t * t * ((1.0 + 2.0 * u) * b0 + u * span * b1);
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "sse2")]
unsafe fn curve_hermite_sse2(
    out: &mut [f64],
    offset: usize,
    span: f64,
    a0: f64,
    a1: f64,
    b0: f64,
    b1: f64,
) {
    use std::arch::x86_64::*;
    let span_v = _mm_set1_pd(span);
    let one = _mm_set1_pd(1.0);
    let two = _mm_set1_pd(2.0);
    let a0_v = _mm_set1_pd(a0);
    let a1_v = _mm_set1_pd(a1);
    let b0_v = _mm_set1_pd(b0);
    let b1_v = _mm_set1_pd(b1);
    let base = _mm_set1_pd((offset + 1) as f64);
    let step = _mm_set1_pd(2.0);
    let lanes = _mm_set_pd(1.0, 0.0);
    let mut idx = _mm_add_pd(base, lanes);
    let out_len = out.len();
    let mut chunks = out.chunks_exact_mut(2);
    for chunk in chunks.by_ref() {
        let t = _mm_div_pd(idx, span_v);
        let u = _mm_sub_pd(one, t);
        let uu = _mm_mul_pd(u, u);
        let tt = _mm_mul_pd(t, t);
        let left = _mm_add_pd(
            _mm_mul_pd(_mm_add_pd(one, _mm_mul_pd(two, t)), a0_v),
            _mm_mul_pd(_mm_mul_pd(t, span_v), a1_v),
        );
        let right = _mm_add_pd(
            _mm_mul_pd(_mm_add_pd(one, _mm_mul_pd(two, u)), b0_v),
            _mm_mul_pd(_mm_mul_pd(u, span_v), b1_v),
        );
        _mm_storeu_pd(
            chunk.as_mut_ptr(),
            _mm_add_pd(_mm_mul_pd(uu, left), _mm_mul_pd(tt, right)),
        );
        idx = _mm_add_pd(idx, step);
    }
    let rem = chunks.into_remainder();
    let base_index = out_len - rem.len();
    for (j, slot) in rem.iter_mut().enumerate() {
        let t = (offset + base_index + j + 1) as f64 / span;
        let u = 1.0 - t;
        *slot = u * u * ((1.0 + 2.0 * t) * a0 + t * span * a1)
            + t * t * ((1.0 + 2.0 * u) * b0 + u * span * b1);
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
unsafe fn curve_hermite_neon(
    out: &mut [f64],
    offset: usize,
    span: f64,
    a0: f64,
    a1: f64,
    b0: f64,
    b1: f64,
) {
    use std::arch::aarch64::*;
    let span_v = vdupq_n_f64(span);
    let one = vdupq_n_f64(1.0);
    let two = vdupq_n_f64(2.0);
    let a0_v = vdupq_n_f64(a0);
    let a1_v = vdupq_n_f64(a1);
    let b0_v = vdupq_n_f64(b0);
    let b1_v = vdupq_n_f64(b1);
    let base = vdupq_n_f64((offset + 1) as f64);
    let step = vdupq_n_f64(2.0);
    let lanes = vld1q_f64([0.0f64, 1.0].as_ptr());
    let mut idx = vaddq_f64(base, lanes);
    let out_len = out.len();
    let mut chunks = out.chunks_exact_mut(2);
    for chunk in chunks.by_ref() {
        let t = vdivq_f64(idx, span_v);
        let u = vsubq_f64(one, t);
        let uu = vmulq_f64(u, u);
        let tt = vmulq_f64(t, t);
        let left = vaddq_f64(
            vmulq_f64(vaddq_f64(one, vmulq_f64(two, t)), a0_v),
            vmulq_f64(vmulq_f64(t, span_v), a1_v),
        );
        let right = vaddq_f64(
            vmulq_f64(vaddq_f64(one, vmulq_f64(two, u)), b0_v),
            vmulq_f64(vmulq_f64(u, span_v), b1_v),
        );
        vst1q_f64(
            chunk.as_mut_ptr(),
            vaddq_f64(vmulq_f64(uu, left), vmulq_f64(tt, right)),
        );
        idx = vaddq_f64(idx, step);
    }
    let rem = chunks.into_remainder();
    let base_index = out_len - rem.len();
    for (j, slot) in rem.iter_mut().enumerate() {
        let t = (offset + base_index + j + 1) as f64 / span;
        let u = 1.0 - t;
        *slot = u * u * ((1.0 + 2.0 * t) * a0 + t * span * a1)
            + t * t * ((1.0 + 2.0 * u) * b0 + u * span * b1);
    }
}

/// Map one reconstructed run curve through the parabolic lower envelope and
/// the soft-saturation lift, mirroring the scalar operation order so every
/// dispatched kernel agrees with the baseline.
#[allow(clippy::too_many_arguments)]
pub fn excess_map(
    out: &mut [f64],
    curve: &[f64],
    offset: usize,
    span: f64,
    peak: f64,
    a0: f64,
    b0: f64,
    bound: f64,
    isa: Isa,
) {
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512F if std::arch::is_x86_feature_detected!("avx512f") => {
            // SAFETY: `avx512f` availability was verified at runtime above.
            unsafe { excess_map_avx512f(out, curve, offset, span, peak, a0, b0, bound) }
        }
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma") =>
        {
            // SAFETY: `avx2` + `fma` availability was verified at runtime above.
            unsafe { excess_map_avx2_fma(out, curve, offset, span, peak, a0, b0, bound) }
        }
        #[cfg(target_arch = "x86_64")]
        Isa::Sse2 if std::arch::is_x86_feature_detected!("sse2") => {
            // SAFETY: `sse2` availability was verified at runtime above.
            unsafe { excess_map_sse2(out, curve, offset, span, peak, a0, b0, bound) }
        }
        #[cfg(target_arch = "aarch64")]
        Isa::Neon if std::arch::is_aarch64_feature_detected!("neon") => {
            // SAFETY: `neon` availability was verified at runtime above.
            unsafe { excess_map_neon(out, curve, offset, span, peak, a0, b0, bound) }
        }
        _ => excess_map_scalar(out, curve, offset, span, peak, a0, b0, bound),
    }
}

#[allow(clippy::too_many_arguments)]
fn excess_map_scalar(
    out: &mut [f64],
    curve: &[f64],
    offset: usize,
    span: f64,
    peak: f64,
    a0: f64,
    b0: f64,
    bound: f64,
) {
    for (j, (slot, value)) in out.iter_mut().zip(curve).enumerate() {
        let t = (offset + j + 1) as f64 / span;
        let u = 1.0 - t;
        let floor = t * u * ((peak - a0) * u + (peak - b0) * t) / span;
        let excess = (value - peak).max(floor);
        let q = excess / bound;
        *slot = peak + excess / (q * q + 1.0).sqrt();
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f")]
unsafe fn excess_map_avx512f(
    out: &mut [f64],
    curve: &[f64],
    offset: usize,
    span: f64,
    peak: f64,
    a0: f64,
    b0: f64,
    bound: f64,
) {
    use std::arch::x86_64::*;
    let span_v = _mm512_set1_pd(span);
    let one = _mm512_set1_pd(1.0);
    let peak_v = _mm512_set1_pd(peak);
    let da0 = _mm512_set1_pd(peak - a0);
    let db0 = _mm512_set1_pd(peak - b0);
    let bound_v = _mm512_set1_pd(bound);
    let base = _mm512_set1_pd((offset + 1) as f64);
    let step = _mm512_set1_pd(8.0);
    let lanes = _mm512_set_pd(7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0);
    let mut idx = _mm512_add_pd(base, lanes);
    let mut start = 0usize;
    while start + 8 <= out.len() {
        let t = _mm512_div_pd(idx, span_v);
        let u = _mm512_sub_pd(one, t);
        let floor = _mm512_div_pd(
            _mm512_mul_pd(
                _mm512_mul_pd(t, u),
                _mm512_add_pd(_mm512_mul_pd(da0, u), _mm512_mul_pd(db0, t)),
            ),
            span_v,
        );
        let excess = _mm512_max_pd(
            _mm512_sub_pd(_mm512_loadu_pd(curve.as_ptr().add(start)), peak_v),
            floor,
        );
        let q = _mm512_div_pd(excess, bound_v);
        let value = _mm512_add_pd(
            peak_v,
            _mm512_div_pd(
                excess,
                _mm512_sqrt_pd(_mm512_add_pd(_mm512_mul_pd(q, q), one)),
            ),
        );
        _mm512_storeu_pd(out.as_mut_ptr().add(start), value);
        idx = _mm512_add_pd(idx, step);
        start += 8;
    }
    for (j, (slot, value)) in out[start..]
        .iter_mut()
        .zip(curve[start..].iter())
        .enumerate()
    {
        let t = (offset + start + j + 1) as f64 / span;
        let u = 1.0 - t;
        let floor = t * u * ((peak - a0) * u + (peak - b0) * t) / span;
        let excess = (value - peak).max(floor);
        let q = excess / bound;
        *slot = peak + excess / (q * q + 1.0).sqrt();
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn excess_map_avx2_fma(
    out: &mut [f64],
    curve: &[f64],
    offset: usize,
    span: f64,
    peak: f64,
    a0: f64,
    b0: f64,
    bound: f64,
) {
    use std::arch::x86_64::*;
    let span_v = _mm256_set1_pd(span);
    let one = _mm256_set1_pd(1.0);
    let peak_v = _mm256_set1_pd(peak);
    let da0 = _mm256_set1_pd(peak - a0);
    let db0 = _mm256_set1_pd(peak - b0);
    let bound_v = _mm256_set1_pd(bound);
    let base = _mm256_set1_pd((offset + 1) as f64);
    let step = _mm256_set1_pd(4.0);
    let lanes = _mm256_set_pd(3.0, 2.0, 1.0, 0.0);
    let mut idx = _mm256_add_pd(base, lanes);
    let mut start = 0usize;
    while start + 4 <= out.len() {
        let t = _mm256_div_pd(idx, span_v);
        let u = _mm256_sub_pd(one, t);
        let floor = _mm256_div_pd(
            _mm256_mul_pd(
                _mm256_mul_pd(t, u),
                _mm256_add_pd(_mm256_mul_pd(da0, u), _mm256_mul_pd(db0, t)),
            ),
            span_v,
        );
        let excess = _mm256_max_pd(
            _mm256_sub_pd(_mm256_loadu_pd(curve.as_ptr().add(start)), peak_v),
            floor,
        );
        let q = _mm256_div_pd(excess, bound_v);
        let value = _mm256_add_pd(
            peak_v,
            _mm256_div_pd(
                excess,
                _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(q, q), one)),
            ),
        );
        _mm256_storeu_pd(out.as_mut_ptr().add(start), value);
        idx = _mm256_add_pd(idx, step);
        start += 4;
    }
    for (j, (slot, value)) in out[start..]
        .iter_mut()
        .zip(curve[start..].iter())
        .enumerate()
    {
        let t = (offset + start + j + 1) as f64 / span;
        let u = 1.0 - t;
        let floor = t * u * ((peak - a0) * u + (peak - b0) * t) / span;
        let excess = (value - peak).max(floor);
        let q = excess / bound;
        *slot = peak + excess / (q * q + 1.0).sqrt();
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "sse2")]
unsafe fn excess_map_sse2(
    out: &mut [f64],
    curve: &[f64],
    offset: usize,
    span: f64,
    peak: f64,
    a0: f64,
    b0: f64,
    bound: f64,
) {
    use std::arch::x86_64::*;
    let span_v = _mm_set1_pd(span);
    let one = _mm_set1_pd(1.0);
    let peak_v = _mm_set1_pd(peak);
    let da0 = _mm_set1_pd(peak - a0);
    let db0 = _mm_set1_pd(peak - b0);
    let bound_v = _mm_set1_pd(bound);
    let base = _mm_set1_pd((offset + 1) as f64);
    let step = _mm_set1_pd(2.0);
    let lanes = _mm_set_pd(1.0, 0.0);
    let mut idx = _mm_add_pd(base, lanes);
    let mut start = 0usize;
    while start + 2 <= out.len() {
        let t = _mm_div_pd(idx, span_v);
        let u = _mm_sub_pd(one, t);
        let floor = _mm_div_pd(
            _mm_mul_pd(
                _mm_mul_pd(t, u),
                _mm_add_pd(_mm_mul_pd(da0, u), _mm_mul_pd(db0, t)),
            ),
            span_v,
        );
        let excess = _mm_max_pd(
            _mm_sub_pd(_mm_loadu_pd(curve.as_ptr().add(start)), peak_v),
            floor,
        );
        let q = _mm_div_pd(excess, bound_v);
        let value = _mm_add_pd(
            peak_v,
            _mm_div_pd(excess, _mm_sqrt_pd(_mm_add_pd(_mm_mul_pd(q, q), one))),
        );
        _mm_storeu_pd(out.as_mut_ptr().add(start), value);
        idx = _mm_add_pd(idx, step);
        start += 2;
    }
    for (j, (slot, value)) in out[start..]
        .iter_mut()
        .zip(curve[start..].iter())
        .enumerate()
    {
        let t = (offset + start + j + 1) as f64 / span;
        let u = 1.0 - t;
        let floor = t * u * ((peak - a0) * u + (peak - b0) * t) / span;
        let excess = (value - peak).max(floor);
        let q = excess / bound;
        *slot = peak + excess / (q * q + 1.0).sqrt();
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
unsafe fn excess_map_neon(
    out: &mut [f64],
    curve: &[f64],
    offset: usize,
    span: f64,
    peak: f64,
    a0: f64,
    b0: f64,
    bound: f64,
) {
    use std::arch::aarch64::*;
    let span_v = vdupq_n_f64(span);
    let one = vdupq_n_f64(1.0);
    let peak_v = vdupq_n_f64(peak);
    let da0 = vdupq_n_f64(peak - a0);
    let db0 = vdupq_n_f64(peak - b0);
    let bound_v = vdupq_n_f64(bound);
    let base = vdupq_n_f64((offset + 1) as f64);
    let step = vdupq_n_f64(2.0);
    let lanes = vld1q_f64([0.0f64, 1.0].as_ptr());
    let mut idx = vaddq_f64(base, lanes);
    let mut start = 0usize;
    while start + 2 <= out.len() {
        let t = vdivq_f64(idx, span_v);
        let u = vsubq_f64(one, t);
        let floor = vdivq_f64(
            vmulq_f64(
                vmulq_f64(t, u),
                vaddq_f64(vmulq_f64(da0, u), vmulq_f64(db0, t)),
            ),
            span_v,
        );
        let excess = vmaxq_f64(
            vsubq_f64(vld1q_f64(curve.as_ptr().add(start)), peak_v),
            floor,
        );
        let q = vdivq_f64(excess, bound_v);
        let value = vaddq_f64(
            peak_v,
            vdivq_f64(excess, vsqrtq_f64(vaddq_f64(vmulq_f64(q, q), one))),
        );
        vst1q_f64(out.as_mut_ptr().add(start), value);
        idx = vaddq_f64(idx, step);
        start += 2;
    }
    for (j, (slot, value)) in out[start..]
        .iter_mut()
        .zip(curve[start..].iter())
        .enumerate()
    {
        let t = (offset + start + j + 1) as f64 / span;
        let u = 1.0 - t;
        let floor = t * u * ((peak - a0) * u + (peak - b0) * t) / span;
        let excess = (value - peak).max(floor);
        let q = excess / bound;
        *slot = peak + excess / (q * q + 1.0).sqrt();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The AVX-512 peak reduction must see every one of the eight accumulator
    /// lanes. The original code cast the 512-bit accumulator to 128 bits
    /// before reducing, which silently dropped lanes 2-7 and could underreport
    /// a track peak parked in an upper lane. Each case below parks the single
    /// largest magnitude in one lane and requires the kernel to return it.
    ///
    /// The body only executes where the processor enables AVX-512F; elsewhere
    /// the dispatcher falls back to scalar, so the test passes without
    /// exercising the vector body rather than failing on missing hardware.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn max_abs_avx512f_reduces_every_vector_lane() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            return;
        }
        // One vector: a distinct peak in each of the eight lanes.
        for peak_lane in 0..8 {
            let mut src = vec![0.25f64; 8];
            src[peak_lane] = 1.5 + 0.125 * peak_lane as f64;
            let got = unsafe { max_abs_avx512f(&src, 0, src.len()) };
            assert!(
                (got - src[peak_lane]).abs() < 1e-12,
                "single-vector peak in lane {peak_lane}: got {got}, want {}",
                src[peak_lane]
            );
        }
        // Negative peaks exercise the sign mask in every lane too.
        for peak_lane in 0..8 {
            let mut src = vec![0.25f64; 8];
            src[peak_lane] = -(1.5 + 0.125 * peak_lane as f64);
            let got = unsafe { max_abs_avx512f(&src, 0, src.len()) };
            assert!(
                (got - src[peak_lane].abs()).abs() < 1e-12,
                "negative peak in lane {peak_lane}: got {got}, want {}",
                src[peak_lane].abs()
            );
        }
        // Peaks spread across two vectors must accumulate to the global max,
        // including one in an upper lane of the second vector.
        let mut two = vec![0.25f64; 16];
        two[2] = 0.75;
        two[11] = 2.5;
        let got = unsafe { max_abs_avx512f(&two, 0, two.len()) };
        assert!((got - 2.5).abs() < 1e-12, "cross-vector peak: got {got}");
        // The remainder tail is still scanned, and a clean range starts at 0.
        let mut tail = vec![0.5f64; 11];
        tail[10] = 1.875;
        let got = unsafe { max_abs_avx512f(&tail, 0, tail.len()) };
        assert!((got - 1.875).abs() < 1e-12, "remainder peak: got {got}");
        let clean = vec![0.5f64; 8];
        let got = unsafe { max_abs_avx512f(&clean, 0, 0) };
        assert_eq!(got, 0.0, "empty range must reduce from zero");
    }
}
