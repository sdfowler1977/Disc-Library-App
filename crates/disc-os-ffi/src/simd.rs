//! Runtime-dispatched CPU SIMD, vector, and matrix acceleration kernels plus
//! CPU/NUMA topology discovery.
//!
//! All `unsafe` CPUID, XGETBV, SIMD intrinsics, and OS-gated matrix tile
//! instructions live in this module behind safe, deterministic APIs. Every
//! kernel has a bit-verified or numerically equivalent scalar fallback and
//! never assumes any optional ISA extension is present at baseline.

use std::sync::OnceLock;

/// Discovered CPU vector, matrix, cache-coherency, and NUMA topology facts.
#[derive(Clone, Debug)]
pub struct CpuVectorMatrixCaps {
    pub arch: &'static str,
    pub tier: &'static str,
    pub vector_bits: u16,
    pub matrix_unit: &'static str,
    pub matrix_hw_present: bool,
    pub matrix_os_enabled: bool,
    pub matrix_tile_bytes: u32,
    pub sve_vl_bytes: u32,
    pub sme_svl_bytes: u32,
    pub cache_line_bytes: u32,
    pub numa_nodes: u32,
    pub features: Vec<&'static str>,
}

/// Cached runtime CPU vector and matrix capability discovery.
pub fn cpu_vector_matrix_caps() -> &'static CpuVectorMatrixCaps {
    static CAPS: OnceLock<CpuVectorMatrixCaps> = OnceLock::new();
    CAPS.get_or_init(detect_cpu_vector_matrix_caps)
}

/// Highest active runtime-detected CPU SIMD/vector/matrix tier name.
pub fn detected_cpu_isa() -> &'static str {
    cpu_vector_matrix_caps().tier
}

#[cfg(windows)]
fn detect_numa_nodes() -> u32 {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetNumaHighestNodeNumber(highest_node_number: *mut u32) -> i32;
    }
    let mut highest = 0u32;
    // SAFETY: highest is a valid writable u32 out-pointer.
    let ok = unsafe { GetNumaHighestNodeNumber(&mut highest) };
    if ok != 0 {
        highest.saturating_add(1).max(1)
    } else {
        1
    }
}

#[cfg(target_os = "linux")]
fn detect_numa_nodes() -> u32 {
    let Ok(entries) = std::fs::read_dir("/sys/devices/system/node") else {
        return 1;
    };
    let count = entries
        .flatten()
        .filter(|e| {
            let name = e.file_name();
            let s = name.to_string_lossy();
            s.strip_prefix("node")
                .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
        })
        .count();
    (count as u32).max(1)
}

#[cfg(not(any(windows, target_os = "linux")))]
fn detect_numa_nodes() -> u32 {
    1
}

#[cfg(target_arch = "x86_64")]
fn detect_cpu_vector_matrix_caps() -> CpuVectorMatrixCaps {
    use core::arch::x86_64::{__cpuid_count, _xgetbv};

    let mut features: Vec<&'static str> = Vec::new();
    let sse2 = std::arch::is_x86_feature_detected!("sse2");
    let sse41 = std::arch::is_x86_feature_detected!("sse4.1");
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    let fma = std::arch::is_x86_feature_detected!("fma");
    let avx512f = std::arch::is_x86_feature_detected!("avx512f");
    let avx512bw = std::arch::is_x86_feature_detected!("avx512bw");
    let avx512vl = std::arch::is_x86_feature_detected!("avx512vl");
    let avx512vnni = std::arch::is_x86_feature_detected!("avx512vnni");
    let avx512bf16 = std::arch::is_x86_feature_detected!("avx512bf16");

    if sse2 {
        features.push("sse2");
    }
    if sse41 {
        features.push("sse4.1");
    }
    if avx2 {
        features.push("avx2");
    }
    if fma {
        features.push("fma");
    }
    if avx512f {
        features.push("avx512f");
    }
    if avx512bw {
        features.push("avx512bw");
    }
    if avx512vl {
        features.push("avx512vl");
    }
    if avx512vnni {
        features.push("avx512vnni");
    }
    if avx512bf16 {
        features.push("avx512bf16");
    }

    let max_leaf = __cpuid_count(0, 0).eax;
    let leaf1 = __cpuid_count(1, 0);
    let clflush_chunks = (leaf1.ebx >> 8) & 0xFF;
    let cache_line_bytes = if clflush_chunks > 0 {
        clflush_chunks * 8
    } else {
        64
    };
    let osxsave = (leaf1.ecx & (1 << 27)) != 0;
    let xcr0 = if osxsave {
        // SAFETY: OSXSAVE (CPUID.1:ECX[27]) confirms XGETBV is enabled by the OS.
        unsafe { _xgetbv(0) }
    } else {
        0
    };

    let mut amx_tile = false;
    let mut amx_bf16 = false;
    let mut amx_int8 = false;
    let mut amx_fp16 = false;
    let mut matrix_tile_bytes = 0u32;

    if max_leaf >= 7 {
        let leaf7_0 = __cpuid_count(7, 0);
        amx_tile = (leaf7_0.edx & (1 << 24)) != 0;
        amx_int8 = (leaf7_0.edx & (1 << 25)) != 0;
        amx_bf16 = (leaf7_0.edx & (1 << 22)) != 0;
        if leaf7_0.eax >= 1 {
            let leaf7_1 = __cpuid_count(7, 1);
            amx_fp16 = (leaf7_1.eax & (1 << 21)) != 0;
        }
    }

    // Per Intel SDM Vol. 1 18.2, AMX is OS-enabled iff XCR0[17] (XTILECFG) and
    // XCR0[18] (XTILEDATA) are both 1.
    const XCR0_AMX_MASK: u64 = (1 << 17) | (1 << 18);
    let amx_hw_present = amx_tile && (amx_bf16 || amx_int8 || amx_fp16);
    let mut amx_os_enabled = amx_hw_present && ((xcr0 & XCR0_AMX_MASK) == XCR0_AMX_MASK);

    if amx_tile && max_leaf >= 0x1D {
        let leaf1d_0 = __cpuid_count(0x1D, 0);
        if leaf1d_0.eax >= 1 {
            let leaf1d_1 = __cpuid_count(0x1D, 1);
            let bytes_per_tile = (leaf1d_1.eax >> 16) & 0xFFFF;
            matrix_tile_bytes = bytes_per_tile;
            if bytes_per_tile < 1024 {
                amx_os_enabled = false;
            }
        } else {
            amx_os_enabled = false;
        }
    } else if amx_os_enabled {
        matrix_tile_bytes = 1024;
    }

    if amx_os_enabled {
        if amx_tile {
            features.push("amx-tile");
        }
        if amx_bf16 {
            features.push("amx-bf16");
        }
        if amx_int8 {
            features.push("amx-int8");
        }
        if amx_fp16 {
            features.push("amx-fp16");
        }
    }

    let matrix_unit = if amx_os_enabled && amx_bf16 {
        "amx-bf16"
    } else if amx_os_enabled && amx_int8 {
        "amx-int8"
    } else if amx_os_enabled && amx_fp16 {
        "amx-fp16"
    } else if amx_hw_present {
        "amx-os-disabled"
    } else {
        "none"
    };

    let vector_bits = if avx512f {
        512
    } else if avx2 {
        256
    } else if sse2 {
        128
    } else {
        64
    };

    let tier = if amx_os_enabled && amx_bf16 {
        "amx-bf16+avx512f"
    } else if amx_os_enabled && amx_int8 {
        "amx-int8+avx512f"
    } else if avx512f {
        "avx512f"
    } else if avx2 && fma {
        "avx2+fma"
    } else if avx2 {
        "avx2"
    } else if sse41 {
        "sse4.1"
    } else if sse2 {
        "sse2"
    } else {
        "scalar"
    };

    CpuVectorMatrixCaps {
        arch: "x86_64",
        tier,
        vector_bits,
        matrix_unit,
        matrix_hw_present: amx_hw_present,
        matrix_os_enabled: amx_os_enabled,
        matrix_tile_bytes,
        sve_vl_bytes: 0,
        sme_svl_bytes: 0,
        cache_line_bytes,
        numa_nodes: detect_numa_nodes(),
        features,
    }
}

#[cfg(target_arch = "aarch64")]
fn detect_cpu_vector_matrix_caps() -> CpuVectorMatrixCaps {
    let mut features: Vec<&'static str> = Vec::new();
    let neon = std::arch::is_aarch64_feature_detected!("neon");
    let fp16 = std::arch::is_aarch64_feature_detected!("fp16");
    let dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
    let i8mm = std::arch::is_aarch64_feature_detected!("i8mm");
    let bf16 = std::arch::is_aarch64_feature_detected!("bf16");
    let sve = std::arch::is_aarch64_feature_detected!("sve");
    let sve2 = std::arch::is_aarch64_feature_detected!("sve2");

    if neon {
        features.push("neon");
    }
    if fp16 {
        features.push("fp16");
    }
    if dotprod {
        features.push("dotprod");
    }
    if i8mm {
        features.push("i8mm");
    }
    if bf16 {
        features.push("bf16");
    }
    if sve {
        features.push("sve");
    }
    if sve2 {
        features.push("sve2");
    }

    let (sme, sme2, sve_vl_bytes, sme_svl_bytes) = detect_arm_sve_sme();
    if sme {
        features.push("sme");
    }
    if sme2 {
        features.push("sme2");
    }

    let matrix_hw_present = sme2 || sme || i8mm || bf16;
    let matrix_os_enabled = (sme2 || sme) && sme_svl_bytes >= 16 || i8mm || bf16;
    let matrix_unit = if sme2 && sme_svl_bytes >= 16 {
        "sme2"
    } else if sme && sme_svl_bytes >= 16 {
        "sme"
    } else if i8mm {
        "i8mm"
    } else if bf16 {
        "bf16-mmla"
    } else {
        "none"
    };

    let matrix_tile_bytes = if sme_svl_bytes >= 16 {
        sme_svl_bytes.saturating_mul(sme_svl_bytes)
    } else {
        0
    };

    let vector_bits = if sme_svl_bytes > 0 {
        (sme_svl_bytes * 8).min(u32::from(u16::MAX)) as u16
    } else if sve_vl_bytes > 0 {
        (sve_vl_bytes * 8).min(u32::from(u16::MAX)) as u16
    } else if neon {
        128
    } else {
        64
    };

    let tier = if sme2 && sme_svl_bytes >= 16 {
        "sme2"
    } else if sme && sme_svl_bytes >= 16 {
        "sme"
    } else if sve2 {
        "sve2"
    } else if sve {
        "sve"
    } else if neon {
        "neon"
    } else {
        "scalar"
    };

    CpuVectorMatrixCaps {
        arch: "aarch64",
        tier,
        vector_bits,
        matrix_unit,
        matrix_hw_present,
        matrix_os_enabled,
        matrix_tile_bytes,
        sve_vl_bytes,
        sme_svl_bytes,
        cache_line_bytes: 64,
        numa_nodes: detect_numa_nodes(),
        features,
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
fn detect_arm_sve_sme() -> (bool, bool, u32, u32) {
    extern "C" {
        fn getauxval(kind: usize) -> usize;
        fn prctl(option: i32, arg2: usize, arg3: usize, arg4: usize, arg5: usize) -> i32;
    }
    const AT_HWCAP2: usize = 26;
    const HWCAP2_SME: usize = 1 << 23;
    const HWCAP2_SME2: usize = 1 << 37;
    const PR_SVE_GET_VL: i32 = 51;
    const PR_SME_GET_VL: i32 = 64;
    const VL_LEN_MASK: i32 = 0xFFFF;

    // SAFETY: getauxval(AT_HWCAP2) reads the kernel-provided auxiliary vector.
    let hwcap2 = unsafe { getauxval(AT_HWCAP2) };
    let sme = (hwcap2 & HWCAP2_SME) != 0;
    let sme2 = (hwcap2 & HWCAP2_SME2) != 0;
    // SAFETY: prctl(PR_SVE_GET_VL / PR_SME_GET_VL) queries OS-enabled vector lengths.
    let sve_raw = unsafe { prctl(PR_SVE_GET_VL, 0, 0, 0, 0) };
    let sve_vl = if sve_raw > 0 {
        (sve_raw & VL_LEN_MASK) as u32
    } else {
        0
    };
    let sme_raw = if sme || sme2 {
        unsafe { prctl(PR_SME_GET_VL, 0, 0, 0, 0) }
    } else {
        -1
    };
    let sme_svl = if sme_raw > 0 {
        (sme_raw & VL_LEN_MASK) as u32
    } else {
        0
    };
    (sme, sme2, sve_vl, sme_svl)
}

#[cfg(all(target_arch = "aarch64", not(target_os = "linux")))]
fn detect_arm_sve_sme() -> (bool, bool, u32, u32) {
    (false, false, 0, 0)
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn detect_cpu_vector_matrix_caps() -> CpuVectorMatrixCaps {
    CpuVectorMatrixCaps {
        arch: std::env::consts::ARCH,
        tier: "scalar",
        vector_bits: 64,
        matrix_unit: "none",
        matrix_hw_present: false,
        matrix_os_enabled: false,
        matrix_tile_bytes: 0,
        sve_vl_bytes: 0,
        sme_svl_bytes: 0,
        cache_line_bytes: 64,
        numa_nodes: detect_numa_nodes(),
        features: Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Quantization kernels: f32 RGBA -> u8 RGBA/BGRA and u16 RGBA
// ---------------------------------------------------------------------------

/// Quantize a normalized `f32` RGBA span to 8-bit RGBA or BGRA bytes using
/// runtime-dispatched AVX-512F / AVX2 / SSE2 / NEON with bit-exact scalar
/// equivalence.
pub fn quantize_rgba_f32_to_u8_span(
    src: &[[f32; 4]],
    dst: &mut [[u8; 4]],
    bgra: bool,
) -> &'static str {
    debug_assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return "scalar";
    }
    #[cfg(target_arch = "x86_64")]
    {
        if src.len() >= 4 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F availability verified at runtime above.
            unsafe { quantize_f32_to_u8_avx512f(src, dst, bgra) };
            return "avx512f";
        }
        if src.len() >= 2 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime above.
            unsafe { quantize_f32_to_u8_avx2(src, dst, bgra) };
            return "avx2";
        }
        if std::arch::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 availability verified at runtime above.
            unsafe { quantize_f32_to_u8_sse2(src, dst, bgra) };
            return "sse2";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON availability verified at runtime above.
            unsafe { quantize_f32_to_u8_neon(src, dst, bgra) };
            return "neon";
        }
    }
    quantize_f32_to_u8_scalar(src, dst, bgra);
    "scalar"
}

pub fn quantize_f32_to_u8_scalar(src: &[[f32; 4]], dst: &mut [[u8; 4]], bgra: bool) {
    for (p, out) in src.iter().zip(dst.iter_mut()) {
        *out = p.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        if bgra {
            out.swap(0, 2);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn quantize_f32_to_u8_avx512f(src: &[[f32; 4]], dst: &mut [[u8; 4]], bgra: bool) {
    use core::arch::x86_64::*;
    let zero = _mm512_setzero_ps();
    let one = _mm512_set1_ps(1.0);
    let scale = _mm512_set1_ps(255.0);
    let half = _mm512_set1_ps(0.5);
    let mut i = 0usize;
    let len = src.len();
    while i + 4 <= len {
        let ptr = src.as_ptr().add(i) as *const f32;
        let v = _mm512_loadu_ps(ptr);
        let clamped = _mm512_min_ps(_mm512_max_ps(v, zero), one);
        let rounded = _mm512_add_ps(_mm512_mul_ps(clamped, scale), half);
        let ints = _mm512_cvttps_epi32(rounded);
        let mut tmp = [0i32; 16];
        _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, ints);
        for k in 0..4 {
            let b = k * 4;
            if bgra {
                dst[i + k] = [tmp[b + 2] as u8, tmp[b + 1] as u8, tmp[b] as u8, tmp[b + 3] as u8];
            } else {
                dst[i + k] = [tmp[b] as u8, tmp[b + 1] as u8, tmp[b + 2] as u8, tmp[b + 3] as u8];
            }
        }
        i += 4;
    }
    if i < len {
        quantize_f32_to_u8_scalar(&src[i..], &mut dst[i..], bgra);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_f32_to_u8_avx2(src: &[[f32; 4]], dst: &mut [[u8; 4]], bgra: bool) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let scale = _mm256_set1_ps(255.0);
    let half = _mm256_set1_ps(0.5);
    let mut i = 0usize;
    let len = src.len();
    while i + 2 <= len {
        let ptr = src.as_ptr().add(i) as *const f32;
        let v = _mm256_loadu_ps(ptr);
        let clamped = _mm256_min_ps(_mm256_max_ps(v, zero), one);
        let rounded = _mm256_add_ps(_mm256_mul_ps(clamped, scale), half);
        let ints = _mm256_cvttps_epi32(rounded);
        let mut tmp = [0i32; 8];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, ints);
        if bgra {
            dst[i] = [tmp[2] as u8, tmp[1] as u8, tmp[0] as u8, tmp[3] as u8];
            dst[i + 1] = [tmp[6] as u8, tmp[5] as u8, tmp[4] as u8, tmp[7] as u8];
        } else {
            dst[i] = [tmp[0] as u8, tmp[1] as u8, tmp[2] as u8, tmp[3] as u8];
            dst[i + 1] = [tmp[4] as u8, tmp[5] as u8, tmp[6] as u8, tmp[7] as u8];
        }
        i += 2;
    }
    if i < len {
        quantize_f32_to_u8_scalar(&src[i..], &mut dst[i..], bgra);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn quantize_f32_to_u8_sse2(src: &[[f32; 4]], dst: &mut [[u8; 4]], bgra: bool) {
    use core::arch::x86_64::*;
    let zero = _mm_setzero_ps();
    let one = _mm_set1_ps(1.0);
    let scale = _mm_set1_ps(255.0);
    let half = _mm_set1_ps(0.5);
    for (p, out) in src.iter().zip(dst.iter_mut()) {
        let v = _mm_loadu_ps(p.as_ptr());
        let clamped = _mm_min_ps(_mm_max_ps(v, zero), one);
        let rounded = _mm_add_ps(_mm_mul_ps(clamped, scale), half);
        let ints = _mm_cvttps_epi32(rounded);
        let mut tmp = [0i32; 4];
        _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, ints);
        if bgra {
            *out = [tmp[2] as u8, tmp[1] as u8, tmp[0] as u8, tmp[3] as u8];
        } else {
            *out = [tmp[0] as u8, tmp[1] as u8, tmp[2] as u8, tmp[3] as u8];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quantize_f32_to_u8_neon(src: &[[f32; 4]], dst: &mut [[u8; 4]], bgra: bool) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let scale = vdupq_n_f32(255.0);
    let half = vdupq_n_f32(0.5);
    for (p, out) in src.iter().zip(dst.iter_mut()) {
        let v = vld1q_f32(p.as_ptr());
        let clamped = vminq_f32(vmaxq_f32(v, zero), one);
        let rounded = vaddq_f32(vmulq_f32(clamped, scale), half);
        let ints = vcvtq_u32_f32(rounded);
        let mut tmp = [0u32; 4];
        vst1q_u32(tmp.as_mut_ptr(), ints);
        if bgra {
            *out = [tmp[2] as u8, tmp[1] as u8, tmp[0] as u8, tmp[3] as u8];
        } else {
            *out = [tmp[0] as u8, tmp[1] as u8, tmp[2] as u8, tmp[3] as u8];
        }
    }
}

/// Quantize a normalized `f32` RGBA span to 16-bit RGBA `[0..=65535]` samples
/// using runtime-dispatched AVX-512F / AVX2 / SSE2 / NEON.
pub fn quantize_rgba_f32_to_u16_span(src: &[[f32; 4]], dst: &mut [[u16; 4]]) -> &'static str {
    debug_assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return "scalar";
    }
    #[cfg(target_arch = "x86_64")]
    {
        if src.len() >= 4 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F availability verified at runtime above.
            unsafe { quantize_f32_to_u16_avx512f(src, dst) };
            return "avx512f";
        }
        if src.len() >= 2 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime above.
            unsafe { quantize_f32_to_u16_avx2(src, dst) };
            return "avx2";
        }
        if std::arch::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 availability verified at runtime above.
            unsafe { quantize_f32_to_u16_sse2(src, dst) };
            return "sse2";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON availability verified at runtime above.
            unsafe { quantize_f32_to_u16_neon(src, dst) };
            return "neon";
        }
    }
    quantize_f32_to_u16_scalar(src, dst);
    "scalar"
}

pub fn quantize_f32_to_u16_scalar(src: &[[f32; 4]], dst: &mut [[u16; 4]]) {
    for (p, out) in src.iter().zip(dst.iter_mut()) {
        *out = p.map(|v| (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn quantize_f32_to_u16_avx512f(src: &[[f32; 4]], dst: &mut [[u16; 4]]) {
    use core::arch::x86_64::*;
    let zero = _mm512_setzero_ps();
    let one = _mm512_set1_ps(1.0);
    let scale = _mm512_set1_ps(65535.0);
    let half = _mm512_set1_ps(0.5);
    let mut i = 0usize;
    let len = src.len();
    while i + 4 <= len {
        let v = _mm512_loadu_ps(src.as_ptr().add(i) as *const f32);
        let clamped = _mm512_min_ps(_mm512_max_ps(v, zero), one);
        let rounded = _mm512_add_ps(_mm512_mul_ps(clamped, scale), half);
        let ints = _mm512_cvttps_epi32(rounded);
        let mut tmp = [0i32; 16];
        _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, ints);
        for k in 0..4 {
            let b = k * 4;
            dst[i + k] = [tmp[b] as u16, tmp[b + 1] as u16, tmp[b + 2] as u16, tmp[b + 3] as u16];
        }
        i += 4;
    }
    if i < len {
        quantize_f32_to_u16_scalar(&src[i..], &mut dst[i..]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_f32_to_u16_avx2(src: &[[f32; 4]], dst: &mut [[u16; 4]]) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let scale = _mm256_set1_ps(65535.0);
    let half = _mm256_set1_ps(0.5);
    let mut i = 0usize;
    let len = src.len();
    while i + 2 <= len {
        let v = _mm256_loadu_ps(src.as_ptr().add(i) as *const f32);
        let clamped = _mm256_min_ps(_mm256_max_ps(v, zero), one);
        let rounded = _mm256_add_ps(_mm256_mul_ps(clamped, scale), half);
        let ints = _mm256_cvttps_epi32(rounded);
        let mut tmp = [0i32; 8];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, ints);
        dst[i] = [tmp[0] as u16, tmp[1] as u16, tmp[2] as u16, tmp[3] as u16];
        dst[i + 1] = [tmp[4] as u16, tmp[5] as u16, tmp[6] as u16, tmp[7] as u16];
        i += 2;
    }
    if i < len {
        quantize_f32_to_u16_scalar(&src[i..], &mut dst[i..]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn quantize_f32_to_u16_sse2(src: &[[f32; 4]], dst: &mut [[u16; 4]]) {
    use core::arch::x86_64::*;
    let zero = _mm_setzero_ps();
    let one = _mm_set1_ps(1.0);
    let scale = _mm_set1_ps(65535.0);
    let half = _mm_set1_ps(0.5);
    for (p, out) in src.iter().zip(dst.iter_mut()) {
        let v = _mm_loadu_ps(p.as_ptr());
        let clamped = _mm_min_ps(_mm_max_ps(v, zero), one);
        let rounded = _mm_add_ps(_mm_mul_ps(clamped, scale), half);
        let ints = _mm_cvttps_epi32(rounded);
        let mut tmp = [0i32; 4];
        _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, ints);
        *out = [tmp[0] as u16, tmp[1] as u16, tmp[2] as u16, tmp[3] as u16];
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quantize_f32_to_u16_neon(src: &[[f32; 4]], dst: &mut [[u16; 4]]) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let scale = vdupq_n_f32(65535.0);
    let half = vdupq_n_f32(0.5);
    for (p, out) in src.iter().zip(dst.iter_mut()) {
        let v = vld1q_f32(p.as_ptr());
        let clamped = vminq_f32(vmaxq_f32(v, zero), one);
        let rounded = vaddq_f32(vmulq_f32(clamped, scale), half);
        let ints = vcvtq_u32_f32(rounded);
        let mut tmp = [0u32; 4];
        vst1q_u32(tmp.as_mut_ptr(), ints);
        *out = [tmp[0] as u16, tmp[1] as u16, tmp[2] as u16, tmp[3] as u16];
    }
}

// ---------------------------------------------------------------------------
// Porter-Duff Source-Over pixel blend kernel
// ---------------------------------------------------------------------------

#[inline]
pub fn blend_normal_pixel(dst: &mut [f32; 4], src: [f32; 4], opacity: f32) {
    let _ = blend_normal_pixel_tier(dst, src, opacity);
}

/// Porter-Duff Source-Over pixel blend returning the actual kernel tier
/// executed (`"sse2"`, `"neon"`, or `"scalar"`).
#[inline]
pub fn blend_normal_pixel_tier(dst: &mut [f32; 4], src: [f32; 4], opacity: f32) -> &'static str {
    let a = src[3] * opacity;
    if a == 0.0 {
        return "scalar";
    }
    if a == 1.0 {
        *dst = src;
        return "scalar";
    }
    let b = dst[3];
    let alpha = a + b * (1.0 - a);
    if alpha <= 0.0 {
        *dst = [0.0; 4];
        return "scalar";
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 availability verified at runtime above.
            unsafe { blend_normal_pixel_sse2(dst, src, a, b, alpha) };
            return "sse2";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON availability verified at runtime above.
            unsafe { blend_normal_pixel_neon(dst, src, a, b, alpha) };
            return "neon";
        }
    }
    let wa = a / alpha;
    let wb = b * (1.0 - a) / alpha;
    for c in 0..3 {
        dst[c] = src[c] * wa + dst[c] * wb;
    }
    dst[3] = alpha;
    "scalar"
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn blend_normal_pixel_sse2(dst: &mut [f32; 4], src: [f32; 4], a: f32, b: f32, alpha: f32) {
    use core::arch::x86_64::*;
    let p = _mm_loadu_ps(src.as_ptr());
    let d = _mm_loadu_ps(dst.as_ptr());
    let wa = _mm_set1_ps(a / alpha);
    let wb = _mm_set1_ps(b * (1.0 - a) / alpha);
    let blended = _mm_add_ps(_mm_mul_ps(p, wa), _mm_mul_ps(d, wb));
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), blended);
    out[3] = alpha;
    *dst = out;
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn blend_normal_pixel_neon(dst: &mut [f32; 4], src: [f32; 4], a: f32, b: f32, alpha: f32) {
    use core::arch::aarch64::*;
    let p = vld1q_f32(src.as_ptr());
    let d = vld1q_f32(dst.as_ptr());
    let wa = vdupq_n_f32(a / alpha);
    let wb = vdupq_n_f32(b * (1.0 - a) / alpha);
    let blended = vaddq_f32(vmulq_f32(p, wa), vmulq_f32(d, wb));
    let mut out = [0.0f32; 4];
    vst1q_f32(out.as_mut_ptr(), blended);
    out[3] = alpha;
    *dst = out;
}

// ---------------------------------------------------------------------------
// R20 Matrix-unit & SIMD affine 4x4 RGBA color/channel matrix kernel
// ---------------------------------------------------------------------------

/// Apply an affine 4x4 RGB color matrix (`out[c] = sum_k matrix[c][k] * in[k] + bias[c]`,
/// clamped to `[0, 1]`, preserving alpha) across `pixels`.
///
/// Runtime dispatches to x86 AMX-BF16 tiles (when hardware + OS XCR0 enablement
/// are verified and precision allows BF16), Arm SME/SME2 streaming matrix
/// outer-product tiles (when hardware + OS SVL enablement are verified),
/// x86 AVX-512F / AVX2+FMA / SSE2, Arm NEON, or deterministic scalar fallback.
/// Returns the exact kernel tier executed.
pub fn apply_color_matrix_4x4_span(
    pixels: &mut [[f32; 4]],
    matrix: &[[f32; 4]; 4],
    bias: [f32; 4],
    require_exact_f32: bool,
) -> &'static str {
    if pixels.is_empty() {
        return "scalar";
    }
    let caps = cpu_vector_matrix_caps();

    #[cfg(target_arch = "x86_64")]
    {
        if !require_exact_f32
            && caps.matrix_os_enabled
            && caps.matrix_unit == "amx-bf16"
            && pixels.len() >= 16
        {
            // SAFETY: CPUID leaf 7 (amx-tile + amx-bf16), leaf 0x1D palette, and
            // XCR0[17..=18] OS-enablement were all verified at runtime above.
            unsafe { apply_color_matrix_amx_bf16(pixels, matrix, bias) };
            return "amx-bf16";
        }
        if pixels.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F availability verified at runtime above.
            unsafe { apply_color_matrix_avx512f(pixels, matrix, bias) };
            return "avx512f";
        }
        if pixels.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA availability verified at runtime above.
            unsafe { apply_color_matrix_avx2_fma(pixels, matrix, bias) };
            return "avx2+fma";
        }
        if std::arch::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 availability verified at runtime above.
            unsafe { apply_color_matrix_sse2(pixels, matrix, bias) };
            return "sse2";
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if caps.matrix_os_enabled
            && matches!(caps.matrix_unit, "sme2" | "sme")
            && caps.sme_svl_bytes >= 16
            && pixels.len() >= 16
        {
            // SAFETY: HWCAP2_SME/SME2 and OS PR_SME_GET_VL >= 16 verified above.
            unsafe { apply_color_matrix_sme_f32(pixels, matrix, bias) };
            return caps.matrix_unit;
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON availability verified at runtime above.
            unsafe { apply_color_matrix_neon(pixels, matrix, bias) };
            return "neon";
        }
    }

    let _ = (caps, require_exact_f32);
    apply_color_matrix_scalar(pixels, matrix, bias);
    "scalar"
}

pub fn apply_color_matrix_scalar(
    pixels: &mut [[f32; 4]],
    matrix: &[[f32; 4]; 4],
    bias: [f32; 4],
) {
    for p in pixels.iter_mut() {
        let r = p[0];
        let g = p[1];
        let b = p[2];
        let a = p[3];
        let nr = matrix[0][0] * r + matrix[0][1] * g + matrix[0][2] * b + matrix[0][3] * a + bias[0];
        let ng = matrix[1][0] * r + matrix[1][1] * g + matrix[1][2] * b + matrix[1][3] * a + bias[1];
        let nb = matrix[2][0] * r + matrix[2][1] * g + matrix[2][2] * b + matrix[2][3] * a + bias[2];
        p[0] = nr.clamp(0.0, 1.0);
        p[1] = ng.clamp(0.0, 1.0);
        p[2] = nb.clamp(0.0, 1.0);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Hardware Intel AMX-BF16 matrix-tile color transform (`LDTILECFG`, `TILELOADD`,
/// `TDPBF16PS`, `TILESTORED`, `TILERELEASE`). Processes 16 RGBA pixels per tile
/// operation: `C[16x4 f32] = A[16x4 bf16] * B_vnni[2x8 bf16]`, then adds bias
/// and clamps. Always invokes `TILERELEASE` before returning so thread migration
/// and XSAVE state stay clean.
#[cfg(target_arch = "x86_64")]
unsafe fn apply_color_matrix_amx_bf16(
    pixels: &mut [[f32; 4]],
    matrix: &[[f32; 4]; 4],
    bias: [f32; 4],
) {
    #[repr(C, align(64))]
    struct TileConfig {
        palette_id: u8,
        start_row: u8,
        reserved0: [u8; 14],
        colsb: [u16; 16],
        rows: [u8; 16],
    }

    // tmm0: 16 rows x 8 bytes (4 bf16 = 2 dwords per pixel row)
    // tmm1: 2 rows x 16 bytes (VNNI-packed 4x4 bf16 matrix -> 4 output columns)
    // tmm2: 16 rows x 16 bytes (16x4 f32 accumulator)
    let mut cfg = TileConfig {
        palette_id: 1,
        start_row: 0,
        reserved0: [0; 14],
        colsb: [0; 16],
        rows: [0; 16],
    };
    cfg.rows[0] = 16;
    cfg.colsb[0] = 8;
    cfg.rows[1] = 2;
    cfg.colsb[1] = 16;
    cfg.rows[2] = 16;
    cfg.colsb[2] = 16;

    // Pack B in AMX VNNI pair layout: row p (0..2) holds k-pairs (2p, 2p+1) for
    // each output column j (0..4).
    let mut b_tile = [[0u16; 8]; 2];
    for p in 0..2 {
        for j in 0..4 {
            b_tile[p][j * 2] = f32_to_bf16_rne(matrix[j][p * 2]);
            b_tile[p][j * 2 + 1] = f32_to_bf16_rne(matrix[j][p * 2 + 1]);
        }
    }

    let mut a_tile = [[0u16; 4]; 16];
    let mut c_tile = [[0.0f32; 4]; 16];
    let mut idx = 0usize;

    // SAFETY: Caller verified CPUID AMX-TILE + AMX-BF16 and OS XCR0[17..=18].
    core::arch::asm!(
        "ldtilecfg [{cfg}]",
        "tileloadd tmm1, [{b_ptr} + {b_stride}]",
        cfg = in(reg) &cfg,
        b_ptr = in(reg) b_tile.as_ptr(),
        b_stride = in(reg) 16usize,
        options(nostack)
    );

    while idx + 16 <= pixels.len() {
        for r in 0..16 {
            let px = pixels[idx + r];
            a_tile[r] = [
                f32_to_bf16_rne(px[0]),
                f32_to_bf16_rne(px[1]),
                f32_to_bf16_rne(px[2]),
                f32_to_bf16_rne(px[3]),
            ];
        }
        core::arch::asm!(
            "tilezero tmm2",
            "tileloadd tmm0, [{a_ptr} + {a_stride}]",
            "tdpbf16ps tmm2, tmm0, tmm1",
            "tilestored [{c_ptr} + {c_stride}], tmm2",
            a_ptr = in(reg) a_tile.as_ptr(),
            a_stride = in(reg) 8usize,
            c_ptr = in(reg) c_tile.as_mut_ptr(),
            c_stride = in(reg) 16usize,
            options(nostack)
        );
        for r in 0..16 {
            let orig_a = pixels[idx + r][3];
            pixels[idx + r] = [
                (c_tile[r][0] + bias[0]).clamp(0.0, 1.0),
                (c_tile[r][1] + bias[1]).clamp(0.0, 1.0),
                (c_tile[r][2] + bias[2]).clamp(0.0, 1.0),
                orig_a,
            ];
        }
        idx += 16;
    }

    core::arch::asm!("tilerelease", options(nomem, nostack));

    if idx < pixels.len() {
        apply_color_matrix_scalar(&mut pixels[idx..], matrix, bias);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn apply_color_matrix_avx512f(
    pixels: &mut [[f32; 4]],
    matrix: &[[f32; 4]; 4],
    bias: [f32; 4],
) {
    use core::arch::x86_64::*;
    let zero = _mm512_setzero_ps();
    let one = _mm512_set1_ps(1.0);
    let m00 = _mm512_set1_ps(matrix[0][0]);
    let m01 = _mm512_set1_ps(matrix[0][1]);
    let m02 = _mm512_set1_ps(matrix[0][2]);
    let m03 = _mm512_set1_ps(matrix[0][3]);
    let b0 = _mm512_set1_ps(bias[0]);
    let m10 = _mm512_set1_ps(matrix[1][0]);
    let m11 = _mm512_set1_ps(matrix[1][1]);
    let m12 = _mm512_set1_ps(matrix[1][2]);
    let m13 = _mm512_set1_ps(matrix[1][3]);
    let b1 = _mm512_set1_ps(bias[1]);
    let m20 = _mm512_set1_ps(matrix[2][0]);
    let m21 = _mm512_set1_ps(matrix[2][1]);
    let m22 = _mm512_set1_ps(matrix[2][2]);
    let m23 = _mm512_set1_ps(matrix[2][3]);
    let b2 = _mm512_set1_ps(bias[2]);

    let mut i = 0usize;
    let len = pixels.len();
    while i + 16 <= len {
        let mut r_arr = [0.0f32; 16];
        let mut g_arr = [0.0f32; 16];
        let mut b_arr = [0.0f32; 16];
        let mut a_arr = [0.0f32; 16];
        for k in 0..16 {
            let p = pixels[i + k];
            r_arr[k] = p[0];
            g_arr[k] = p[1];
            b_arr[k] = p[2];
            a_arr[k] = p[3];
        }
        let vr = _mm512_loadu_ps(r_arr.as_ptr());
        let vg = _mm512_loadu_ps(g_arr.as_ptr());
        let vb = _mm512_loadu_ps(b_arr.as_ptr());
        let va = _mm512_loadu_ps(a_arr.as_ptr());

        let nr = _mm512_min_ps(
            _mm512_max_ps(
                _mm512_fmadd_ps(m00, vr, _mm512_fmadd_ps(m01, vg, _mm512_fmadd_ps(m02, vb, _mm512_fmadd_ps(m03, va, b0)))),
                zero,
            ),
            one,
        );
        let ng = _mm512_min_ps(
            _mm512_max_ps(
                _mm512_fmadd_ps(m10, vr, _mm512_fmadd_ps(m11, vg, _mm512_fmadd_ps(m12, vb, _mm512_fmadd_ps(m13, va, b1)))),
                zero,
            ),
            one,
        );
        let nb = _mm512_min_ps(
            _mm512_max_ps(
                _mm512_fmadd_ps(m20, vr, _mm512_fmadd_ps(m21, vg, _mm512_fmadd_ps(m22, vb, _mm512_fmadd_ps(m23, va, b2)))),
                zero,
            ),
            one,
        );
        _mm512_storeu_ps(r_arr.as_mut_ptr(), nr);
        _mm512_storeu_ps(g_arr.as_mut_ptr(), ng);
        _mm512_storeu_ps(b_arr.as_mut_ptr(), nb);
        for k in 0..16 {
            pixels[i + k][0] = r_arr[k];
            pixels[i + k][1] = g_arr[k];
            pixels[i + k][2] = b_arr[k];
        }
        i += 16;
    }
    if i < len {
        apply_color_matrix_scalar(&mut pixels[i..], matrix, bias);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn apply_color_matrix_avx2_fma(
    pixels: &mut [[f32; 4]],
    matrix: &[[f32; 4]; 4],
    bias: [f32; 4],
) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let m00 = _mm256_set1_ps(matrix[0][0]);
    let m01 = _mm256_set1_ps(matrix[0][1]);
    let m02 = _mm256_set1_ps(matrix[0][2]);
    let m03 = _mm256_set1_ps(matrix[0][3]);
    let b0 = _mm256_set1_ps(bias[0]);
    let m10 = _mm256_set1_ps(matrix[1][0]);
    let m11 = _mm256_set1_ps(matrix[1][1]);
    let m12 = _mm256_set1_ps(matrix[1][2]);
    let m13 = _mm256_set1_ps(matrix[1][3]);
    let b1 = _mm256_set1_ps(bias[1]);
    let m20 = _mm256_set1_ps(matrix[2][0]);
    let m21 = _mm256_set1_ps(matrix[2][1]);
    let m22 = _mm256_set1_ps(matrix[2][2]);
    let m23 = _mm256_set1_ps(matrix[2][3]);
    let b2 = _mm256_set1_ps(bias[2]);

    let mut i = 0usize;
    let len = pixels.len();
    while i + 8 <= len {
        let mut r_arr = [0.0f32; 8];
        let mut g_arr = [0.0f32; 8];
        let mut b_arr = [0.0f32; 8];
        let mut a_arr = [0.0f32; 8];
        for k in 0..8 {
            let p = pixels[i + k];
            r_arr[k] = p[0];
            g_arr[k] = p[1];
            b_arr[k] = p[2];
            a_arr[k] = p[3];
        }
        let vr = _mm256_loadu_ps(r_arr.as_ptr());
        let vg = _mm256_loadu_ps(g_arr.as_ptr());
        let vb = _mm256_loadu_ps(b_arr.as_ptr());
        let va = _mm256_loadu_ps(a_arr.as_ptr());

        let nr = _mm256_min_ps(
            _mm256_max_ps(
                _mm256_fmadd_ps(m00, vr, _mm256_fmadd_ps(m01, vg, _mm256_fmadd_ps(m02, vb, _mm256_fmadd_ps(m03, va, b0)))),
                zero,
            ),
            one,
        );
        let ng = _mm256_min_ps(
            _mm256_max_ps(
                _mm256_fmadd_ps(m10, vr, _mm256_fmadd_ps(m11, vg, _mm256_fmadd_ps(m12, vb, _mm256_fmadd_ps(m13, va, b1)))),
                zero,
            ),
            one,
        );
        let nb = _mm256_min_ps(
            _mm256_max_ps(
                _mm256_fmadd_ps(m20, vr, _mm256_fmadd_ps(m21, vg, _mm256_fmadd_ps(m22, vb, _mm256_fmadd_ps(m23, va, b2)))),
                zero,
            ),
            one,
        );
        _mm256_storeu_ps(r_arr.as_mut_ptr(), nr);
        _mm256_storeu_ps(g_arr.as_mut_ptr(), ng);
        _mm256_storeu_ps(b_arr.as_mut_ptr(), nb);
        for k in 0..8 {
            pixels[i + k][0] = r_arr[k];
            pixels[i + k][1] = g_arr[k];
            pixels[i + k][2] = b_arr[k];
        }
        i += 8;
    }
    if i < len {
        apply_color_matrix_scalar(&mut pixels[i..], matrix, bias);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn apply_color_matrix_sse2(
    pixels: &mut [[f32; 4]],
    matrix: &[[f32; 4]; 4],
    bias: [f32; 4],
) {
    use core::arch::x86_64::*;
    let zero = _mm_setzero_ps();
    let one = _mm_set1_ps(1.0);
    let col0 = _mm_set_ps(matrix[3][0], matrix[2][0], matrix[1][0], matrix[0][0]);
    let col1 = _mm_set_ps(matrix[3][1], matrix[2][1], matrix[1][1], matrix[0][1]);
    let col2 = _mm_set_ps(matrix[3][2], matrix[2][2], matrix[1][2], matrix[0][2]);
    let col3 = _mm_set_ps(matrix[3][3], matrix[2][3], matrix[1][3], matrix[0][3]);
    let vb = _mm_loadu_ps(bias.as_ptr());
    for p in pixels.iter_mut() {
        let orig_a = p[3];
        let r = _mm_set1_ps(p[0]);
        let g = _mm_set1_ps(p[1]);
        let b = _mm_set1_ps(p[2]);
        let a = _mm_set1_ps(orig_a);
        let acc = _mm_add_ps(
            _mm_add_ps(_mm_mul_ps(col0, r), _mm_mul_ps(col1, g)),
            _mm_add_ps(_mm_add_ps(_mm_mul_ps(col2, b), _mm_mul_ps(col3, a)), vb),
        );
        let clamped = _mm_min_ps(_mm_max_ps(acc, zero), one);
        let mut out = [0.0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), clamped);
        out[3] = orig_a;
        *p = out;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn apply_color_matrix_neon(
    pixels: &mut [[f32; 4]],
    matrix: &[[f32; 4]; 4],
    bias: [f32; 4],
) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let c0_arr = [matrix[0][0], matrix[1][0], matrix[2][0], matrix[3][0]];
    let c1_arr = [matrix[0][1], matrix[1][1], matrix[2][1], matrix[3][1]];
    let c2_arr = [matrix[0][2], matrix[1][2], matrix[2][2], matrix[3][2]];
    let c3_arr = [matrix[0][3], matrix[1][3], matrix[2][3], matrix[3][3]];
    let col0 = vld1q_f32(c0_arr.as_ptr());
    let col1 = vld1q_f32(c1_arr.as_ptr());
    let col2 = vld1q_f32(c2_arr.as_ptr());
    let col3 = vld1q_f32(c3_arr.as_ptr());
    let vb = vld1q_f32(bias.as_ptr());
    for p in pixels.iter_mut() {
        let orig_a = p[3];
        let acc = vmlaq_n_f32(
            vmlaq_n_f32(
                vmlaq_n_f32(vmlaq_n_f32(vb, col0, p[0]), col1, p[1]),
                col2,
                p[2],
            ),
            col3,
            orig_a,
        );
        let clamped = vminq_f32(vmaxq_f32(acc, zero), one);
        let mut out = [0.0f32; 4];
        vst1q_f32(out.as_mut_ptr(), clamped);
        out[3] = orig_a;
        *p = out;
    }
}

/// Arm SME / SME2 streaming matrix outer-product path (`smstart`, `zero {za}`,
/// `fmopa za0.s`, `smstop`), handling variable SVL >= 16 bytes cleanly and
/// always restoring non-streaming state before returning.
#[cfg(target_arch = "aarch64")]
unsafe fn apply_color_matrix_sme_f32(
    pixels: &mut [[f32; 4]],
    matrix: &[[f32; 4]; 4],
    bias: [f32; 4],
) {
    // Pack the 4x4 matrix columns for 4-lane outer products inside streaming
    // mode. Uses a 4-pixel-per-tile pass matching SVL >= 16 bytes (4 x f32).
    let mut col_buf = [[0.0f32; 4]; 4];
    for k in 0..4 {
        for out_c in 0..4 {
            col_buf[k][out_c] = matrix[out_c][k];
        }
    }
    let mut a_cols = [[0.0f32; 4]; 4];
    let mut out_tile = [[0.0f32; 4]; 4];
    let mut idx = 0usize;
    while idx + 4 <= pixels.len() {
        for r in 0..4 {
            let p = pixels[idx + r];
            for k in 0..4 {
                a_cols[k][r] = p[k];
            }
        }
        // SAFETY: Caller verified HWCAP2_SME/SME2 and OS PR_SME_GET_VL >= 16.
        // We enter streaming mode with ZA enabled, accumulate 4 rank-1 outer
        // products into za0.s[0..4, 0..4], read the 4 rows back, and leave
        // streaming mode via smstop before returning.
        core::arch::asm!(
            ".arch_extension sme",
            "smstart",
            "ptrue p0.s, vl4",
            "zero {{za}}",
            "ld1w {{z0.s}}, p0/z, [{a0}]",
            "ld1w {{z1.s}}, p0/z, [{b0}]",
            "fmopa za0.s, p0/m, p0/m, z0.s, z1.s",
            "ld1w {{z0.s}}, p0/z, [{a1}]",
            "ld1w {{z1.s}}, p0/z, [{b1}]",
            "fmopa za0.s, p0/m, p0/m, z0.s, z1.s",
            "ld1w {{z0.s}}, p0/z, [{a2}]",
            "ld1w {{z1.s}}, p0/z, [{b2}]",
            "fmopa za0.s, p0/m, p0/m, z0.s, z1.s",
            "ld1w {{z0.s}}, p0/z, [{a3}]",
            "ld1w {{z1.s}}, p0/z, [{b3}]",
            "fmopa za0.s, p0/m, p0/m, z0.s, z1.s",
            "mov w12, #0",
            "st1w {{za0h.s[w12, 0]}}, p0, [{o0}]",
            "st1w {{za0h.s[w12, 1]}}, p0, [{o1}]",
            "st1w {{za0h.s[w12, 2]}}, p0, [{o2}]",
            "st1w {{za0h.s[w12, 3]}}, p0, [{o3}]",
            "smstop",
            a0 = in(reg) a_cols[0].as_ptr(),
            a1 = in(reg) a_cols[1].as_ptr(),
            a2 = in(reg) a_cols[2].as_ptr(),
            a3 = in(reg) a_cols[3].as_ptr(),
            b0 = in(reg) col_buf[0].as_ptr(),
            b1 = in(reg) col_buf[1].as_ptr(),
            b2 = in(reg) col_buf[2].as_ptr(),
            b3 = in(reg) col_buf[3].as_ptr(),
            o0 = in(reg) out_tile[0].as_mut_ptr(),
            o1 = in(reg) out_tile[1].as_mut_ptr(),
            o2 = in(reg) out_tile[2].as_mut_ptr(),
            o3 = in(reg) out_tile[3].as_mut_ptr(),
            out("x12") _,
            out("p0") _,
            out("z0") _,
            out("z1") _,
            options(nostack)
        );
        for r in 0..4 {
            let orig_a = pixels[idx + r][3];
            pixels[idx + r] = [
                (out_tile[r][0] + bias[0]).clamp(0.0, 1.0),
                (out_tile[r][1] + bias[1]).clamp(0.0, 1.0),
                (out_tile[r][2] + bias[2]).clamp(0.0, 1.0),
                orig_a,
            ];
        }
        idx += 4;
    }
    if idx < pixels.len() {
        apply_color_matrix_scalar(&mut pixels[idx..], matrix, bias);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_and_matrix_caps_are_consistent_and_nonempty() {
        let caps = cpu_vector_matrix_caps();
        assert!(!caps.arch.is_empty());
        assert!(!caps.tier.is_empty());
        assert!(caps.vector_bits >= 64);
        assert!(caps.cache_line_bytes >= 32);
        assert!(caps.numa_nodes >= 1);
        assert_eq!(detected_cpu_isa(), caps.tier);
    }

    #[test]
    fn color_matrix_simd_matches_scalar_reference() {
        let matrix = [
            [1.15, -0.10, -0.05, 0.0],
            [-0.08, 1.12, -0.04, 0.0],
            [-0.06, -0.09, 1.15, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let bias = [0.02, -0.01, 0.03, 0.0];
        let mut pixels: Vec<[f32; 4]> = (0..71)
            .map(|i| {
                [
                    (i as f32) / 70.0,
                    ((i * 11 % 71) as f32) / 70.0,
                    ((i * 23 % 71) as f32) / 70.0,
                    ((i * 3 + 7) % 100) as f32 / 100.0,
                ]
            })
            .collect();
        let mut expected = pixels.clone();
        apply_color_matrix_scalar(&mut expected, &matrix, bias);
        let tier = apply_color_matrix_4x4_span(&mut pixels, &matrix, bias, true);
        assert!(!tier.is_empty());
        for (i, (got, want)) in pixels.iter().zip(expected.iter()).enumerate() {
            for c in 0..4 {
                assert!(
                    (got[c] - want[c]).abs() <= 1e-5,
                    "pixel {i} ch {c} mismatch under {tier}: got={} want={}",
                    got[c],
                    want[c]
                );
            }
        }
    }

    #[test]
    fn quantizer_reports_executed_kernel_tier_not_unused_host_extensions() {
        let caps = cpu_vector_matrix_caps();
        assert_eq!(detected_cpu_isa(), caps.tier);

        // Empty span always executes scalar.
        let mut empty8: [[u8; 4]; 0] = [];
        let mut empty16: [[u16; 4]; 0] = [];
        assert_eq!(quantize_rgba_f32_to_u8_span(&[], &mut empty8, false), "scalar");
        assert_eq!(quantize_rgba_f32_to_u16_span(&[], &mut empty16), "scalar");

        // Test lengths covering every dispatch threshold:
        // len = 1 (< 2: SSE2 fallback on x86_64), len = 2..3 (AVX2 on x86_64),
        // len = 7 (>= 4: AVX-512F or AVX2 on x86_64).
        for len in [1usize, 2, 3, 7] {
            let src: Vec<[f32; 4]> = (0..len)
                .map(|i| {
                    let t = (i as f32 + 0.25) / (len as f32 + 1.0);
                    [t, (1.0 - t).clamp(0.0, 1.0), (t * 0.5), 1.0]
                })
                .collect();

            #[cfg(target_arch = "x86_64")]
            let expected_tier = if len >= 4 && std::arch::is_x86_feature_detected!("avx512f") {
                "avx512f"
            } else if len >= 2 && std::arch::is_x86_feature_detected!("avx2") {
                "avx2"
            } else if std::arch::is_x86_feature_detected!("sse2") {
                "sse2"
            } else {
                "scalar"
            };
            #[cfg(target_arch = "aarch64")]
            let expected_tier = if std::arch::is_aarch64_feature_detected!("neon") {
                "neon"
            } else {
                "scalar"
            };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let expected_tier = "scalar";

            for bgra in [false, true] {
                let mut got8 = vec![[0u8; 4]; len];
                let mut want8 = vec![[0u8; 4]; len];
                let tier8 = quantize_rgba_f32_to_u8_span(&src, &mut got8, bgra);
                quantize_f32_to_u8_scalar(&src, &mut want8, bgra);
                assert_eq!(got8, want8, "u8 mismatch len={len} bgra={bgra}");
                assert_eq!(
                    tier8, expected_tier,
                    "u8 quantizer must report executed tier (len={len}, bgra={bgra}, host={})",
                    caps.tier
                );
                assert_ne!(tier8, "avx2+fma", "quantizer AVX2 kernel does not execute FMA");
                assert_ne!(tier8, "sse4.1", "quantizer SSE2 kernel does not execute SSE4.1");
            }

            let mut got16 = vec![[0u16; 4]; len];
            let mut want16 = vec![[0u16; 4]; len];
            let tier16 = quantize_rgba_f32_to_u16_span(&src, &mut got16);
            quantize_f32_to_u16_scalar(&src, &mut want16);
            assert_eq!(got16, want16, "u16 mismatch len={len}");
            assert_eq!(
                tier16, expected_tier,
                "u16 quantizer must report executed tier (len={len}, host={})",
                caps.tier
            );
            assert_ne!(tier16, "avx2+fma", "quantizer AVX2 kernel does not execute FMA");
            assert_ne!(tier16, "sse4.1", "quantizer SSE2 kernel does not execute SSE4.1");
        }
    }
}
