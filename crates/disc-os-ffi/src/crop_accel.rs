//! Runtime-dispatched SIMD (x86-64 AVX2/SSE2, Arm64 NEON) and measured
//! hardware GPU compute kernels for frame-crop luma extraction (R4 / R20).
//!
//! All `unsafe` SIMD intrinsics live inside `disc-os-ffi` with explicit
//! runtime feature detection (`is_x86_feature_detected!` /
//! `is_aarch64_feature_detected!`), bit-exact numerical equivalence against
//! the scalar BT.601 reference, and truthful per-operation fallback receipts.

use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Minimum frame pixel area before dispatching RGB->luma conversion to a
/// hardware GPU compute queue (avoids transfer/setup overhead on tiny tiles
/// while still running runtime-dispatched CPU SIMD on small frames).
const GPU_LUMA_MIN_PIXELS: usize = 4_096;

/// Measured execution receipt returned by [`rgb24_to_luma_dispatched`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CropComputeReceipt {
    pub device_id: String,
    pub device_name: String,
    pub engine: &'static str,
    pub simd_isa: &'static str,
    pub gpu_attempted: bool,
    pub gpu_executed: bool,
    pub fallback_reason: Option<String>,
    pub residency_bytes: u64,
    pub transfer_bytes: u64,
    pub elapsed_us: u64,
}

impl Default for CropComputeReceipt {
    fn default() -> Self {
        Self {
            device_id: "cpu:0".to_owned(),
            device_name: "CPU".to_owned(),
            engine: "cpu-scalar",
            simd_isa: "scalar",
            gpu_attempted: false,
            gpu_executed: false,
            fallback_reason: None,
            residency_bytes: 0,
            transfer_bytes: 0,
            elapsed_us: 0,
        }
    }
}

/// Deterministic scalar BT.601 integer luma reference:
/// `((77 * R + 150 * G + 29 * B + 128) >> 8)`.
pub fn rgb24_to_luma_scalar(rgb: &[u8], out: &mut [u8]) {
    for (s, d) in rgb.chunks_exact(3).zip(out.iter_mut()) {
        let y = (77 * u32::from(s[0]) + 150 * u32::from(s[1]) + 29 * u32::from(s[2]) + 128) >> 8;
        *d = y.min(255) as u8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rgb24_to_luma_avx2(rgb: &[u8], out: &mut [u8]) {
    use std::arch::x86_64::*;

    let wr = _mm256_set1_epi16(77);
    let wg = _mm256_set1_epi16(150);
    let wb = _mm256_set1_epi16(29);
    let bias = _mm256_set1_epi16(128);

    let mut r_buf = [0u16; 16];
    let mut g_buf = [0u16; 16];
    let mut b_buf = [0u16; 16];

    let chunks = out.len() / 16;
    for chunk in 0..chunks {
        let px_base = chunk * 16;
        let s_base = px_base * 3;
        for i in 0..16 {
            let p = s_base + i * 3;
            r_buf[i] = u16::from(rgb[p]);
            g_buf[i] = u16::from(rgb[p + 1]);
            b_buf[i] = u16::from(rgb[p + 2]);
        }
        // SAFETY: `r_buf`, `g_buf`, `b_buf` are 16-element `[u16; 16]` (32 bytes) live arrays.
        let vr = _mm256_loadu_si256(r_buf.as_ptr() as *const __m256i);
        let vg = _mm256_loadu_si256(g_buf.as_ptr() as *const __m256i);
        let vb = _mm256_loadu_si256(b_buf.as_ptr() as *const __m256i);

        let sum = _mm256_add_epi16(
            _mm256_add_epi16(_mm256_mullo_epi16(vr, wr), _mm256_mullo_epi16(vg, wg)),
            _mm256_add_epi16(_mm256_mullo_epi16(vb, wb), bias),
        );
        let shifted = _mm256_srli_epi16::<8>(sum);
        // Pack 16 unsigned u16 lanes (two 128-bit lanes of 8) into 16 contiguous u8 bytes.
        let packed = _mm256_packus_epi16(shifted, shifted);
        let ordered = _mm256_permute4x64_epi64::<0b11_01_10_00>(packed);
        let lo128 = _mm256_castsi256_si128(ordered);
        // SAFETY: `px_base + 16 <= out.len()`.
        _mm_storeu_si128(out.as_mut_ptr().add(px_base) as *mut __m128i, lo128);
    }

    let done = chunks * 16;
    if done < out.len() {
        rgb24_to_luma_scalar(&rgb[done * 3..], &mut out[done..]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn rgb24_to_luma_sse2(rgb: &[u8], out: &mut [u8]) {
    use std::arch::x86_64::*;

    let wr = _mm_set1_epi16(77);
    let wg = _mm_set1_epi16(150);
    let wb = _mm_set1_epi16(29);
    let bias = _mm_set1_epi16(128);

    let mut r_buf = [0u16; 8];
    let mut g_buf = [0u16; 8];
    let mut b_buf = [0u16; 8];

    let chunks = out.len() / 8;
    for chunk in 0..chunks {
        let px_base = chunk * 8;
        let s_base = px_base * 3;
        for i in 0..8 {
            let p = s_base + i * 3;
            r_buf[i] = u16::from(rgb[p]);
            g_buf[i] = u16::from(rgb[p + 1]);
            b_buf[i] = u16::from(rgb[p + 2]);
        }
        // SAFETY: `r_buf`, `g_buf`, `b_buf` are 8-element `[u16; 8]` (16 bytes) live arrays.
        let vr = _mm_loadu_si128(r_buf.as_ptr() as *const __m128i);
        let vg = _mm_loadu_si128(g_buf.as_ptr() as *const __m128i);
        let vb = _mm_loadu_si128(b_buf.as_ptr() as *const __m128i);

        let sum = _mm_add_epi16(
            _mm_add_epi16(_mm_mullo_epi16(vr, wr), _mm_mullo_epi16(vg, wg)),
            _mm_add_epi16(_mm_mullo_epi16(vb, wb), bias),
        );
        let shifted = _mm_srli_epi16::<8>(sum);
        let packed = _mm_packus_epi16(shifted, shifted);
        let lo64 = _mm_cvtsi128_si64(packed) as u64;
        out[px_base..px_base + 8].copy_from_slice(&lo64.to_le_bytes());
    }

    let done = chunks * 8;
    if done < out.len() {
        rgb24_to_luma_scalar(&rgb[done * 3..], &mut out[done..]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn rgb24_to_luma_neon(rgb: &[u8], out: &mut [u8]) {
    use std::arch::aarch64::*;

    let wr = vdup_n_u8(77);
    let wg = vdup_n_u8(150);
    let wb = vdup_n_u8(29);

    let chunks = out.len() / 16;
    for chunk in 0..chunks {
        let px_base = chunk * 16;
        let s_base = px_base * 3;
        // SAFETY: `s_base + 48 <= rgb.len()` and `px_base + 16 <= out.len()`.
        let triples = vld3q_u8(rgb.as_ptr().add(s_base));
        let lo = vmlal_u8(
            vmlal_u8(vmull_u8(vget_low_u8(triples.0), wr), vget_low_u8(triples.1), wg),
            vget_low_u8(triples.2),
            wb,
        );
        let hi = vmlal_u8(
            vmlal_u8(vmull_u8(vget_high_u8(triples.0), wr), vget_high_u8(triples.1), wg),
            vget_high_u8(triples.2),
            wb,
        );
        let y_lo = vrshrn_n_u16::<8>(lo);
        let y_hi = vrshrn_n_u16::<8>(hi);
        let y16 = vcombine_u8(y_lo, y_hi);
        vst1q_u8(out.as_mut_ptr().add(px_base), y16);
    }

    let done = chunks * 16;
    if done < out.len() {
        rgb24_to_luma_scalar(&rgb[done * 3..], &mut out[done..]);
    }
}

/// Execute runtime-selected CPU SIMD kernel (never assuming one ISA extension
/// at compile time) with deterministic scalar fallback.
pub fn rgb24_to_luma_cpu_simd(rgb: &[u8], out: &mut [u8]) -> (&'static str, &'static str) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime check confirmed AVX2 support on this CPU and OS.
            unsafe { rgb24_to_luma_avx2(rgb, out) };
            return ("cpu-simd-avx2", "avx2");
        }
        if std::arch::is_x86_feature_detected!("sse2") {
            // SAFETY: runtime check confirmed SSE2 support on this CPU and OS.
            unsafe { rgb24_to_luma_sse2(rgb, out) };
            return ("cpu-simd-sse2", "sse2");
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: runtime check confirmed NEON support on this CPU and OS.
            unsafe { rgb24_to_luma_neon(rgb, out) };
            return ("cpu-simd-neon", "neon");
        }
    }
    rgb24_to_luma_scalar(rgb, out);
    ("cpu-scalar", "scalar")
}

static GPU_LUMA_PROBE: OnceLock<Result<(String, String), String>> = OnceLock::new();
static GPU_LUMA_LOCK: Mutex<()> = Mutex::new(());

/// Attempt real measured GPU compute RGB24 -> BT.601 luma execution using the
/// native DirectML / OS compute convolution operator (`3 -> 1` center tap).
fn try_gpu_rgb24_to_luma(
    rgb: &[u8],
    width: usize,
    height: usize,
) -> Result<(Vec<u8>, CropComputeReceipt), String> {
    let (device_id, gpu_name) = GPU_LUMA_PROBE
        .get_or_init(|| {
            let report = crate::compute::probe_gpu_only();
            let gpu_name = report.gpu.map_err(|e| format!("GPU unavailable: {e}"))?;
            let device_id = report
                .devices
                .iter()
                .find(|d| d.backend == "gpu")
                .map(|d| format!("gpu:{}", d.id))
                .unwrap_or_else(|| "gpu:0".to_owned());
            Ok((device_id, gpu_name))
        })
        .clone()?;

    let started = Instant::now();
    let pixels = width * height;
    let mut chw = vec![0.0f32; pixels * 3];
    for (idx, px) in rgb.chunks_exact(3).enumerate() {
        chw[idx] = f32::from(px[0]);
        chw[pixels + idx] = f32::from(px[1]);
        chw[pixels * 2 + idx] = f32::from(px[2]);
    }
    // 1 output channel x 3 input channels x 3x3 filter with BT.601 weights at center tap.
    const WEIGHTS: [f32; 27] = [
        0.0, 0.0, 0.0, 0.0, 77.0 / 256.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 150.0 / 256.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 29.0 / 256.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let y_f32 = {
        let _guard = GPU_LUMA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::compute::convolve(false, &chw, width, height, 3, 1, &WEIGHTS)?
    };
    if y_f32.len() != pixels {
        return Err(format!(
            "GPU luma readback length mismatch: got {}, expected {pixels}",
            y_f32.len()
        ));
    }
    let out: Vec<u8> = y_f32
        .into_iter()
        .map(|v| v.round().clamp(0.0, 255.0) as u8)
        .collect();
    let elapsed_us = started.elapsed().as_micros() as u64;
    let transfer_bytes = ((chw.len() + out.len()) * std::mem::size_of::<f32>()) as u64;
    let residency_bytes = ((pixels * 4) * std::mem::size_of::<f32>()) as u64;
    Ok((
        out,
        CropComputeReceipt {
            device_id,
            device_name: gpu_name,
            engine: "gpu-directml",
            simd_isa: "gpu-compute",
            gpu_attempted: true,
            gpu_executed: true,
            fallback_reason: None,
            residency_bytes,
            transfer_bytes,
            elapsed_us,
        },
    ))
}

/// Convert packed RGB24 into an 8-bit BT.601 luma plane honoring R4/R20
/// accelerator selection:
///
/// - `accelerators_enabled == false`: executes the deterministic scalar CPU
///   kernel without probing hardware accelerators.
/// - `accelerators_enabled == true`: attempts real measured GPU compute on
///   eligible frames (`>= 4096` pixels), falling back truthfully on absence,
///   small tile size, or error to runtime-dispatched CPU SIMD (`AVX2` / `SSE2`
///   / `NEON`) with scalar tail/fallback.
pub fn rgb24_to_luma_dispatched(
    rgb: &[u8],
    width: u32,
    height: u32,
    accelerators_enabled: bool,
) -> (Vec<u8>, CropComputeReceipt) {
    let w = width as usize;
    let h = height as usize;
    let pixels = w.saturating_mul(h);
    let valid_rgb = rgb.len() >= pixels.saturating_mul(3);
    if pixels == 0 || !valid_rgb {
        return (vec![0u8; pixels], CropComputeReceipt::default());
    }

    if !accelerators_enabled {
        let started = Instant::now();
        let mut out = vec![0u8; pixels];
        rgb24_to_luma_scalar(&rgb[..pixels * 3], &mut out);
        let receipt = CropComputeReceipt {
            device_id: "cpu:0".to_owned(),
            device_name: "CPU scalar".to_owned(),
            engine: "cpu-scalar",
            simd_isa: "scalar",
            gpu_attempted: false,
            gpu_executed: false,
            fallback_reason: Some("accelerators disabled by policy".to_owned()),
            residency_bytes: (pixels * 4) as u64,
            transfer_bytes: 0,
            elapsed_us: started.elapsed().as_micros() as u64,
        };
        return (out, receipt);
    }

    let mut gpu_attempted = false;
    let fallback_reason = if w >= 16 && h >= 16 && pixels >= GPU_LUMA_MIN_PIXELS {
        gpu_attempted = true;
        match try_gpu_rgb24_to_luma(&rgb[..pixels * 3], w, h) {
            Ok(done) => return done,
            Err(err) => Some(err),
        }
    } else {
        Some("frame below GPU tile threshold; dispatched CPU SIMD".to_owned())
    };

    let started = Instant::now();
    let mut out = vec![0u8; pixels];
    let (engine, simd_isa) = rgb24_to_luma_cpu_simd(&rgb[..pixels * 3], &mut out);
    let receipt = CropComputeReceipt {
        device_id: "cpu:0".to_owned(),
        device_name: format!("CPU {simd_isa}"),
        engine,
        simd_isa,
        gpu_attempted,
        gpu_executed: false,
        fallback_reason,
        residency_bytes: (pixels * 4) as u64,
        transfer_bytes: 0,
        elapsed_us: started.elapsed().as_micros() as u64,
    };
    (out, receipt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_luma_matches_scalar_bit_for_bit_across_odd_and_even_lengths() {
        for pixels in [1usize, 7, 8, 9, 15, 16, 17, 31, 32, 33, 257, 513] {
            let mut rgb = Vec::with_capacity(pixels * 3);
            for i in 0..pixels {
                rgb.push(((i * 37 + 11) % 256) as u8);
                rgb.push(((i * 73 + 53) % 256) as u8);
                rgb.push(((i * 113 + 199) % 256) as u8);
            }
            let mut scalar = vec![0u8; pixels];
            let mut simd = vec![0u8; pixels];
            rgb24_to_luma_scalar(&rgb, &mut scalar);
            let (_engine, _isa) = rgb24_to_luma_cpu_simd(&rgb, &mut simd);
            assert_eq!(
                simd, scalar,
                "CPU SIMD luma must match scalar reference bit-for-bit for {pixels} pixels"
            );
        }
    }

    #[test]
    fn dispatched_luma_honors_accelerator_toggle_and_produces_accurate_receipt() {
        let (w, h) = (64u32, 64u32);
        let pixels = (w * h) as usize;
        let mut rgb = Vec::with_capacity(pixels * 3);
        for i in 0..pixels {
            rgb.push(((i * 17) % 256) as u8);
            rgb.push(((i * 41 + 29) % 256) as u8);
            rgb.push(((i * 83 + 97) % 256) as u8);
        }

        let (off_luma, off_receipt) = rgb24_to_luma_dispatched(&rgb, w, h, false);
        assert_eq!(off_receipt.engine, "cpu-scalar");
        assert_eq!(off_receipt.simd_isa, "scalar");
        assert!(!off_receipt.gpu_attempted);
        assert!(!off_receipt.gpu_executed);

        let (on_luma, on_receipt) = rgb24_to_luma_dispatched(&rgb, w, h, true);
        assert!(on_receipt.gpu_attempted, "64x64 frame must attempt GPU dispatch");
        assert_eq!(on_luma.len(), off_luma.len());
        let max_diff = on_luma
            .iter()
            .zip(off_luma.iter())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 1,
            "accelerated luma must match BT.601 scalar within 1 level, got max_diff={max_diff} (receipt={on_receipt:?})"
        );
        if on_receipt.gpu_executed {
            assert_eq!(on_receipt.engine, "gpu-directml");
            assert!(on_receipt.transfer_bytes > 0);
            assert!(on_receipt.residency_bytes > 0);
        } else {
            assert!(on_receipt.fallback_reason.is_some());
            #[cfg(target_arch = "x86_64")]
            assert!(matches!(on_receipt.simd_isa, "avx2" | "sse2" | "scalar"));
        }
    }
}
