//! Hardware-accelerated 16-bit scene transition execution with DirectML/CUDA
//! GPU dispatch, runtime-dispatched Arm NEON / x86_64 AVX2 / SSE2 CPU vector
//! kernels, and deterministic multicore CPU fallback (R4 + R20).

use std::time::Instant;

use crate::media_pipeline::{
    compute::{parallel_for, ComputeTopology},
    types::ExecReceipt,
};
use crate::scene_transitions::{BlendStage, BlendStages, BlendWeights, Picture, SceneChange};

/// Execution summary for a rendered scene transition frame or batch.
#[derive(Clone, Debug)]
pub struct TransitionExecSummary {
    pub receipt: ExecReceipt,
    pub gpu_frames: usize,
    pub simd_frames: usize,
    pub scalar_frames: usize,
}

/// Active CPU vector accelerator class on this host.
pub fn cpu_vector_engine() -> (&'static str, &'static str) {
    #[cfg(target_arch = "aarch64")]
    {
        return ("cpu:0/neon", "cpu-neon-multicore");
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return ("cpu:0/avx2", "cpu-avx2-multicore");
        }
        return ("cpu:0/sse2", "cpu-sse2-multicore");
    }
    #[allow(unreachable_code)]
    ("cpu:0", "cpu-multicore")
}

/// Blend `a` and `b` (16-bit RGBA) with `weights` using runtime-dispatched
/// CPU vector intrinsics (Arm NEON / x86_64 AVX2 / SSE2) across multicore workers.
pub fn blend_rgba16_cpu_simd(
    a: &[u16],
    b: &[u16],
    weights: &BlendWeights,
    workers: usize,
) -> (Vec<u16>, &'static str, &'static str) {
    let len = a.len();
    let pixels = len / 4;
    let mut out = vec![0u16; len];
    let (dev_id, engine) = cpu_vector_engine();
    let active_workers = workers.max(1).min(pixels.max(1));
    let chunk_pixels = pixels.div_ceil(active_workers).max(1);

    let out_ptr = crate::media_pipeline::compute::SyncPtr(out.as_mut_ptr());
    let run_range = |p_start: usize, p_end: usize| {
        let s_start = p_start * 4;
        let s_end = p_end * 4;
        // SAFETY: pixel ranges [p_start..p_end) are strictly disjoint across workers.
        let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.offset(s_start), s_end - s_start) };
        let src_a = &a[s_start..s_end];
        let src_b = &b[s_start..s_end];
        match weights {
            BlendWeights::Uniform(w) => blend_uniform_slice(src_a, src_b, *w, dst),
            BlendWeights::PerPixel(w) => blend_per_pixel_slice(src_a, src_b, &w[p_start..p_end], dst),
        }
    };

    if active_workers <= 1 || pixels < 256 {
        run_range(0, pixels);
    } else {
        let tasks = pixels.div_ceil(chunk_pixels);
        parallel_for(tasks, |t| {
            let p_start = t * chunk_pixels;
            let p_end = (p_start + chunk_pixels).min(pixels);
            if p_start < p_end {
                run_range(p_start, p_end);
            }
        });
    }
    (out, dev_id, engine)
}

#[inline]
fn quantize_f32_u16(v: f32) -> u16 {
    v.round().clamp(0.0, 65535.0) as u16
}

fn blend_uniform_slice(a: &[u16], b: &[u16], w: f32, dst: &mut [u16]) {
    let w = w.clamp(0.0, 1.0);
    if w <= 0.0 {
        dst.copy_from_slice(a);
        return;
    }
    if w >= 1.0 {
        dst.copy_from_slice(b);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all AArch64 targets.
        unsafe {
            blend_uniform_neon(a, b, w, dst);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime immediately above.
            unsafe {
                blend_uniform_avx2(a, b, w, dst);
            }
            return;
        }
        // SAFETY: SSE2 is mandatory on all x86_64 targets.
        unsafe {
            blend_uniform_sse2(a, b, w, dst);
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..a.len() {
        let av = f32::from(a[i]);
        let bv = f32::from(b[i]);
        dst[i] = quantize_f32_u16(av + (bv - av) * w);
    }
}

fn blend_per_pixel_slice(a: &[u16], b: &[u16], weights: &[f32], dst: &mut [u16]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all AArch64 targets.
        unsafe {
            blend_per_pixel_neon(a, b, weights, dst);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime immediately above.
            unsafe {
                blend_per_pixel_avx2(a, b, weights, dst);
            }
            return;
        }
        // SAFETY: SSE2 is mandatory on all x86_64 targets.
        unsafe {
            blend_per_pixel_sse2(a, b, weights, dst);
        }
        return;
    }
    #[allow(unreachable_code)]
    for (p, &raw_w) in weights.iter().enumerate() {
        let w = raw_w.clamp(0.0, 1.0);
        let at = p * 4;
        if w <= 0.0 {
            dst[at..at + 4].copy_from_slice(&a[at..at + 4]);
        } else if w >= 1.0 {
            dst[at..at + 4].copy_from_slice(&b[at..at + 4]);
        } else {
            for c in 0..4 {
                let av = f32::from(a[at + c]);
                let bv = f32::from(b[at + c]);
                dst[at + c] = quantize_f32_u16(av + (bv - av) * w);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn blend_uniform_neon(a: &[u16], b: &[u16], w: f32, dst: &mut [u16]) {
    use std::arch::aarch64::*;
    let vw = vdupq_n_f32(w);
    let vmin = vdupq_n_f32(0.0);
    let vmax = vdupq_n_f32(65535.0);
    let mut i = 0usize;
    while i + 8 <= a.len() {
        let va = vld1q_u16(a.as_ptr().add(i));
        let vb = vld1q_u16(b.as_ptr().add(i));
        let a_lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(va)));
        let a_hi = vcvtq_f32_u32(vmovl_high_u16(va));
        let b_lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(vb)));
        let b_hi = vcvtq_f32_u32(vmovl_high_u16(vb));
        let r_lo = vminq_f32(vmaxq_f32(vfmaq_f32(a_lo, vsubq_f32(b_lo, a_lo), vw), vmin), vmax);
        let r_hi = vminq_f32(vmaxq_f32(vfmaq_f32(a_hi, vsubq_f32(b_hi, a_hi), vw), vmin), vmax);
        let u_lo = vqmovn_u32(vcvtnq_u32_f32(r_lo));
        let u_hi = vqmovn_u32(vcvtnq_u32_f32(r_hi));
        vst1q_u16(dst.as_mut_ptr().add(i), vcombine_u16(u_lo, u_hi));
        i += 8;
    }
    while i < a.len() {
        let av = f32::from(a[i]);
        let bv = f32::from(b[i]);
        dst[i] = quantize_f32_u16(av + (bv - av) * w);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn blend_per_pixel_neon(a: &[u16], b: &[u16], weights: &[f32], dst: &mut [u16]) {
    use std::arch::aarch64::*;
    let vmin = vdupq_n_f32(0.0);
    let vmax = vdupq_n_f32(65535.0);
    let pixels = weights.len();
    let mut p = 0usize;
    while p + 2 <= pixels {
        let at = p * 4;
        let w0 = weights[p].clamp(0.0, 1.0);
        let w1 = weights[p + 1].clamp(0.0, 1.0);
        let va = vld1q_u16(a.as_ptr().add(at));
        let vb = vld1q_u16(b.as_ptr().add(at));
        let a_lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(va)));
        let a_hi = vcvtq_f32_u32(vmovl_high_u16(va));
        let b_lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(vb)));
        let b_hi = vcvtq_f32_u32(vmovl_high_u16(vb));
        let vw0 = vdupq_n_f32(w0);
        let vw1 = vdupq_n_f32(w1);
        let r_lo = vminq_f32(vmaxq_f32(vfmaq_f32(a_lo, vsubq_f32(b_lo, a_lo), vw0), vmin), vmax);
        let r_hi = vminq_f32(vmaxq_f32(vfmaq_f32(a_hi, vsubq_f32(b_hi, a_hi), vw1), vmin), vmax);
        let u_lo = vqmovn_u32(vcvtnq_u32_f32(r_lo));
        let u_hi = vqmovn_u32(vcvtnq_u32_f32(r_hi));
        vst1q_u16(dst.as_mut_ptr().add(at), vcombine_u16(u_lo, u_hi));
        p += 2;
    }
    while p < pixels {
        let w = weights[p].clamp(0.0, 1.0);
        let at = p * 4;
        for c in 0..4 {
            let av = f32::from(a[at + c]);
            let bv = f32::from(b[at + c]);
            dst[at + c] = quantize_f32_u16(av + (bv - av) * w);
        }
        p += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn blend_uniform_avx2(a: &[u16], b: &[u16], w: f32, dst: &mut [u16]) {
    use std::arch::x86_64::*;
    let vw = _mm256_set1_ps(w);
    let vmin = _mm256_set1_ps(0.0);
    let vmax = _mm256_set1_ps(65535.0);
    let mut i = 0usize;
    while i + 8 <= a.len() {
        let va16 = _mm_loadu_si128(a.as_ptr().add(i) as *const __m128i);
        let vb16 = _mm_loadu_si128(b.as_ptr().add(i) as *const __m128i);
        let fa = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(va16));
        let fb = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(vb16));
        let diff = _mm256_sub_ps(fb, fa);
        let res = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(fa, _mm256_mul_ps(diff, vw)), vmin), vmax);
        let ri = _mm256_cvtps_epi32(res);
        let mut tmp = [0i32; 8];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, ri);
        for k in 0..8 {
            dst[i + k] = tmp[k].clamp(0, 65535) as u16;
        }
        i += 8;
    }
    while i < a.len() {
        let av = f32::from(a[i]);
        let bv = f32::from(b[i]);
        dst[i] = quantize_f32_u16(av + (bv - av) * w);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn blend_per_pixel_avx2(a: &[u16], b: &[u16], weights: &[f32], dst: &mut [u16]) {
    use std::arch::x86_64::*;
    let vmin = _mm256_set1_ps(0.0);
    let vmax = _mm256_set1_ps(65535.0);
    let pixels = weights.len();
    let mut p = 0usize;
    while p + 2 <= pixels {
        let at = p * 4;
        let w0 = weights[p].clamp(0.0, 1.0);
        let w1 = weights[p + 1].clamp(0.0, 1.0);
        let vw = _mm256_setr_ps(w0, w0, w0, w0, w1, w1, w1, w1);
        let va16 = _mm_loadu_si128(a.as_ptr().add(at) as *const __m128i);
        let vb16 = _mm_loadu_si128(b.as_ptr().add(at) as *const __m128i);
        let fa = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(va16));
        let fb = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(vb16));
        let res = _mm256_min_ps(
            _mm256_max_ps(_mm256_add_ps(fa, _mm256_mul_ps(_mm256_sub_ps(fb, fa), vw)), vmin),
            vmax,
        );
        let ri = _mm256_cvtps_epi32(res);
        let mut tmp = [0i32; 8];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, ri);
        for k in 0..8 {
            dst[at + k] = tmp[k].clamp(0, 65535) as u16;
        }
        p += 2;
    }
    while p < pixels {
        let w = weights[p].clamp(0.0, 1.0);
        let at = p * 4;
        for c in 0..4 {
            let av = f32::from(a[at + c]);
            let bv = f32::from(b[at + c]);
            dst[at + c] = quantize_f32_u16(av + (bv - av) * w);
        }
        p += 1;
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn blend_uniform_sse2(a: &[u16], b: &[u16], w: f32, dst: &mut [u16]) {
    use std::arch::x86_64::*;
    let vw = _mm_set1_ps(w);
    let vmin = _mm_set1_ps(0.0);
    let vmax = _mm_set1_ps(65535.0);
    let zero = _mm_setzero_si128();
    let mut i = 0usize;
    while i + 4 <= a.len() {
        let va16 = _mm_loadl_epi64(a.as_ptr().add(i) as *const __m128i);
        let vb16 = _mm_loadl_epi64(b.as_ptr().add(i) as *const __m128i);
        let fa = _mm_cvtepi32_ps(_mm_unpacklo_epi16(va16, zero));
        let fb = _mm_cvtepi32_ps(_mm_unpacklo_epi16(vb16, zero));
        let res = _mm_min_ps(
            _mm_max_ps(_mm_add_ps(fa, _mm_mul_ps(_mm_sub_ps(fb, fa), vw)), vmin),
            vmax,
        );
        let ri = _mm_cvtps_epi32(res);
        let mut tmp = [0i32; 4];
        _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, ri);
        for k in 0..4 {
            dst[i + k] = tmp[k].clamp(0, 65535) as u16;
        }
        i += 4;
    }
    while i < a.len() {
        let av = f32::from(a[i]);
        let bv = f32::from(b[i]);
        dst[i] = quantize_f32_u16(av + (bv - av) * w);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn blend_per_pixel_sse2(a: &[u16], b: &[u16], weights: &[f32], dst: &mut [u16]) {
    use std::arch::x86_64::*;
    let vmin = _mm_set1_ps(0.0);
    let vmax = _mm_set1_ps(65535.0);
    let zero = _mm_setzero_si128();
    for (p, &raw_w) in weights.iter().enumerate() {
        let at = p * 4;
        let vw = _mm_set1_ps(raw_w.clamp(0.0, 1.0));
        let va16 = _mm_loadl_epi64(a.as_ptr().add(at) as *const __m128i);
        let vb16 = _mm_loadl_epi64(b.as_ptr().add(at) as *const __m128i);
        let fa = _mm_cvtepi32_ps(_mm_unpacklo_epi16(va16, zero));
        let fb = _mm_cvtepi32_ps(_mm_unpacklo_epi16(vb16, zero));
        let res = _mm_min_ps(
            _mm_max_ps(_mm_add_ps(fa, _mm_mul_ps(_mm_sub_ps(fb, fa), vw)), vmin),
            vmax,
        );
        let ri = _mm_cvtps_epi32(res);
        let mut tmp = [0i32; 4];
        _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, ri);
        for k in 0..4 {
            dst[at + k] = tmp[k].clamp(0, 65535) as u16;
        }
    }
}

fn gpu_engine_name() -> &'static str {
    #[cfg(windows)]
    {
        "directml-gpu"
    }
    #[cfg(target_os = "linux")]
    {
        "cuda-gpu"
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        "gpu-compute"
    }
}

/// Execute one 16-bit RGBA blend stage on the best available accelerator
/// (DirectML/CUDA GPU when `use_gpu` is true and the device succeeds within the
/// active memory budget; otherwise runtime-dispatched NEON/AVX2/SSE2 multicore CPU).
fn execute_stage(
    stage: &BlendStage,
    use_gpu: bool,
    workers: usize,
) -> (Picture, String, String, bool, Option<String>, u64) {
    let w = stage.base.width();
    let h = stage.base.height();
    let a = stage.base.samples();
    let b = stage.overlay.samples();
    let pixels = (w as usize) * (h as usize);

    if use_gpu && pixels > 0 {
        let expanded_weights: std::borrow::Cow<'_, [f32]> = match &stage.weights {
            BlendWeights::Uniform(val) => std::borrow::Cow::Owned(vec![*val; pixels]),
            BlendWeights::PerPixel(slice) => std::borrow::Cow::Borrowed(slice.as_slice()),
        };
        match disc_os_ffi::compute::blend_rgba16_gpu(a, b, &expanded_weights) {
            Ok((samples, device_id)) => {
                if let Ok(pic) = Picture::new(w, h, samples) {
                    return (
                        pic,
                        device_id,
                        gpu_engine_name().to_string(),
                        false,
                        None,
                        2,
                    );
                }
            }
            Err(err) => {
                let (samples, dev_id, engine) = blend_rgba16_cpu_simd(a, b, &stage.weights, workers);
                let pic = Picture::new(w, h, samples).unwrap_or_else(|_| stage.base.clone());
                return (
                    pic,
                    dev_id.to_string(),
                    engine.to_string(),
                    true,
                    Some(err),
                    0,
                );
            }
        }
    }

    let (samples, dev_id, engine) = blend_rgba16_cpu_simd(a, b, &stage.weights, workers);
    let pic = Picture::new(w, h, samples).unwrap_or_else(|_| stage.base.clone());
    (
        pic,
        dev_id.to_string(),
        engine.to_string(),
        !use_gpu,
        if use_gpu {
            None
        } else {
            Some("accelerators disabled by policy".to_string())
        },
        0,
    )
}

/// Render one `SceneChange` moment through the heterogeneous compute path:
/// DirectML / CUDA GPU by default when `topology.accelerators_enabled` is true
/// and a compatible GPU is available within R16 memory budgets, with truthful
/// deterministic Arm NEON / x86_64 AVX2/SSE2 multicore CPU fallback.
pub fn render_transition_frame(
    topology: &ComputeTopology,
    change: &SceneChange,
    elapsed_ms: u64,
) -> (Picture, TransitionExecSummary) {
    let start = Instant::now();
    let workers = topology.active_workers(usize::MAX);
    let use_gpu = topology.accelerators_enabled;

    match change.blend_stages(elapsed_ms) {
        None => {
            let pic = change.render(elapsed_ms);
            let bytes = (pic.samples().len() * 2) as u64;
            let (dev_id, engine) = cpu_vector_engine();
            let receipt = ExecReceipt {
                operation: "scene_transitions".to_string(),
                device_id: dev_id.to_string(),
                engine: engine.to_string(),
                threads: 1,
                bytes_processed: bytes,
                host_device_transfers: 0,
                fallback_used: false,
                fallback_reason: None,
                elapsed_us: start.elapsed().as_micros() as u64,
            };
            (
                pic,
                TransitionExecSummary {
                    receipt,
                    gpu_frames: 0,
                    simd_frames: 0,
                    scalar_frames: 1,
                },
            )
        }
        Some(BlendStages::Single(stage)) => {
            let bytes = (stage.base.samples().len() * 4) as u64;
            let (pic, dev_id, engine, fallback_used, fallback_reason, transfers) =
                execute_stage(&stage, use_gpu, workers);
            let is_gpu = engine == gpu_engine_name();
            let receipt = ExecReceipt {
                operation: "scene_transitions".to_string(),
                device_id: dev_id,
                engine,
                threads: if is_gpu { 1 } else { workers },
                bytes_processed: bytes,
                host_device_transfers: transfers,
                fallback_used,
                fallback_reason,
                elapsed_us: start.elapsed().as_micros() as u64,
            };
            (
                pic,
                TransitionExecSummary {
                    receipt,
                    gpu_frames: usize::from(is_gpu),
                    simd_frames: usize::from(!is_gpu),
                    scalar_frames: 0,
                },
            )
        }
        Some(BlendStages::TwoStage {
            scene_blend,
            overlay,
            overlay_weights,
        }) => {
            let bytes = (scene_blend.base.samples().len() * 6) as u64;
            let (blended_scene, dev1, eng1, fb1, reason1, xfer1) =
                execute_stage(&scene_blend, use_gpu, workers);
            let stage2 = BlendStage {
                base: blended_scene,
                overlay,
                weights: overlay_weights,
            };
            let use_gpu_stage2 = use_gpu && eng1 == gpu_engine_name();
            let (pic, dev2, eng2, fb2, reason2, xfer2) =
                execute_stage(&stage2, use_gpu_stage2, workers);
            let is_gpu = eng1 == gpu_engine_name() && eng2 == gpu_engine_name();
            let receipt = ExecReceipt {
                operation: "scene_transitions".to_string(),
                device_id: if is_gpu { dev2 } else { dev1 },
                engine: if is_gpu { eng2 } else { eng1 },
                threads: if is_gpu { 1 } else { workers },
                bytes_processed: bytes,
                host_device_transfers: xfer1 + xfer2,
                fallback_used: fb1 || fb2,
                fallback_reason: reason1.or(reason2),
                elapsed_us: start.elapsed().as_micros() as u64,
            };
            (
                pic,
                TransitionExecSummary {
                    receipt,
                    gpu_frames: usize::from(is_gpu),
                    simd_frames: usize::from(!is_gpu),
                    scalar_frames: 0,
                },
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::types::MemoryPolicy;
    use crate::scene_transitions::{Color, Direction, Transition, TransitionKind, FULL_SCALE};

    #[test]
    fn gpu_and_simd_transition_execution_matches_scalar_reference() {
        let from = Picture::solid(32, 16, Color::new(10000, 20000, 30000, FULL_SCALE));
        let to = Picture::solid(32, 16, Color::new(50000, 40000, 10000, FULL_SCALE));
        let change = SceneChange::new(
            from,
            to,
            Transition::new(
                TransitionKind::Swipe {
                    direction: Direction::Right,
                    softness_px: 4,
                },
                1000,
            ),
        )
        .unwrap();
        let reference = change.render(500);

        // CPU SIMD baseline (accelerators disabled -> truthful CPU SIMD fallback).
        let cpu_topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (cpu_pic, cpu_summary) = render_transition_frame(&cpu_topo, &change, 500);
        assert_eq!(cpu_pic.width(), reference.width());
        assert_eq!(cpu_pic.height(), reference.height());
        for (got, want) in cpu_pic.samples().iter().zip(reference.samples().iter()) {
            assert!(
                got.abs_diff(*want) <= 1,
                "CPU SIMD sample {got} diverged from scalar reference {want}"
            );
        }
        assert!(cpu_summary.receipt.fallback_used);
        assert_eq!(cpu_summary.simd_frames, 1);

        // Default heterogeneous topology (uses GPU if available on this host, else CPU SIMD).
        let auto_topo = ComputeTopology::discover(MemoryPolicy::Standard, true);
        let (auto_pic, auto_summary) = render_transition_frame(&auto_topo, &change, 500);
        for (got, want) in auto_pic.samples().iter().zip(reference.samples().iter()) {
            assert!(
                got.abs_diff(*want) <= 1,
                "GPU/Auto sample {got} diverged from scalar reference {want} (engine={})",
                auto_summary.receipt.engine
            );
        }
        assert_eq!(auto_summary.gpu_frames + auto_summary.simd_frames, 1);
    }
}
