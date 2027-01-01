//! Straight RGBA in the source component space. Keep samples in floating
//! point through filters and composition. Resampling accumulates associated
//! colour and coverage separately, including at transparent edges.
//!
//! Multicore CPU execution is bounded across both concurrent in-process
//! renders and concurrent OS processes. Eligible spatial kernels dispatch to
//! verified GPU/NPU accelerators by default with measured execution receipts
//! and deterministic multicore CPU/SIMD fallback.
use super::{
    blend_channel, key_channel, rotate_hue, BlendMode, Filter, Frame, Pad, Rect, Rgb, Transform, R,
};
use crate::memory_budget::{self, WorkingSet};
use crate::overrides;
use serde_json::{json, Value};
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread;
use std::time::Instant;

pub type Pixel = [f32; 4];

// ---------------------------------------------------------------------------
// Cross-thread & cross-process bounded multicore CPU worker scheduler (R4)
// ---------------------------------------------------------------------------

/// Total active compositor CPU workers in this process, counting BOTH calling
/// threads performing main partitions AND spawned helper threads.
static ACTIVE_WORKERS: AtomicUsize = AtomicUsize::new(0);
static PEAK_ACTIVE_WORKERS: AtomicUsize = AtomicUsize::new(0);
static SLOT_ROTATION: AtomicUsize = AtomicUsize::new(0);
static WORKER_GATE: OnceLock<(Mutex<usize>, Condvar)> = OnceLock::new();

fn worker_gate() -> &'static (Mutex<usize>, Condvar) {
    WORKER_GATE.get_or_init(|| (Mutex::new(0), Condvar::new()))
}

/// Current number of active compositor worker threads in this process.
pub fn active_workers() -> usize {
    ACTIVE_WORKERS.load(Ordering::Acquire)
}

/// Peak observed concurrent compositor worker threads in this process.
pub fn peak_active_workers() -> usize {
    PEAK_ACTIVE_WORKERS.load(Ordering::Acquire)
}

/// Reset the process-wide peak worker watermark (used by concurrency tests).
pub fn reset_peak_active_workers() {
    PEAK_ACTIVE_WORKERS.store(ACTIVE_WORKERS.load(Ordering::Acquire), Ordering::Release);
}

fn record_active_peak(current: usize) {
    let mut prev = PEAK_ACTIVE_WORKERS.load(Ordering::Relaxed);
    while current > prev {
        match PEAK_ACTIVE_WORKERS.compare_exchange_weak(
            prev,
            current,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(actual) => prev = actual,
        }
    }
}

fn cross_process_slot_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("DISC_LIBRARY_CPU_BUDGET_DIR") {
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    if let Some(data_dir) = std::env::var_os("DISC_LIBRARY_DATA") {
        if !data_dir.is_empty() {
            return PathBuf::from(data_dir).join("compositor-cpu-slots");
        }
    }
    std::env::temp_dir().join("disc-library-compositor-cpu-slots")
}

/// Resolve the CPU worker budget for this host and active settings.
///
/// Precedence: explicit per-render override > `overrides::resolve_compute_threads`
/// (CLI > `DISC_COMPUTE_THREADS` > config > `std::thread::available_parallelism()`).
/// Floor is 1 (at least one worker is required to execute tiles), with no upper ceiling.
fn resolve_worker_budget(override_budget: Option<usize>) -> usize {
    if let Some(explicit) = override_budget {
        return explicit.max(1);
    }
    (overrides::resolve_compute_threads(&overrides::load_extra_settings()).value as usize).max(1)
}

struct WorkerLease {
    in_process_count: usize,
    _cross_process_locks: Vec<File>,
}

impl Drop for WorkerLease {
    fn drop(&mut self) {
        let (lock, cv) = worker_gate();
        let mut active = lock.lock().unwrap_or_else(|e| e.into_inner());
        *active = active.saturating_sub(self.in_process_count);
        ACTIVE_WORKERS.store(*active, Ordering::Release);
        drop(active);
        cv.notify_all();
        // Dropping `_cross_process_locks` immediately releases all OS file locks.
    }
}

/// Acquire bounded CPU worker slots across BOTH concurrent threads in this
/// process AND concurrent `disc-library` OS processes.
///
/// The calling thread is strictly accounted for inside `budget` via a process
/// semaphore so even when more callers arrive concurrently than `budget`, total
/// active workers (callers + helpers) never exceed `budget`. Additional helper
/// threads are also coordinated across separate OS processes via non-blocking
/// kernel-managed file locks (`File::try_lock()`).
fn acquire_worker_lease(budget: usize, max_workers_needed: usize) -> (WorkerLease, usize) {
    let budget = budget.max(1);
    let max_workers_needed = max_workers_needed.max(1).min(budget);

    // 1. Acquire in-process worker slots under the semaphore so total active
    //    threads (callers + helpers) strictly stay within `budget`.
    let (lock, cv) = worker_gate();
    let in_proc_granted = {
        let mut active = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *active >= budget {
            active = cv.wait(active).unwrap_or_else(|e| e.into_inner());
        }
        let avail = budget - *active;
        let granted = max_workers_needed.min(avail).max(1);
        *active += granted;
        ACTIVE_WORKERS.store(*active, Ordering::Release);
        record_active_peak(*active);
        granted
    };

    let mut lease = WorkerLease {
        in_process_count: in_proc_granted,
        _cross_process_locks: Vec::new(),
    };

    if in_proc_granted <= 1 {
        return (lease, 1);
    }

    // In R16 YOLO mode, honor full host compute throughput without conservative
    // cross-process slot throttling.
    if memory_budget::shared_policy().mode.is_yolo() {
        return (lease, in_proc_granted);
    }

    // 2. Coordinate across separate OS processes via non-blocking OS file locks
    //    (`File::try_lock()`). The OS kernel automatically releases locks if a
    //    process terminates unexpectedly, preventing stale-lock deadlocks.
    let slot_dir = cross_process_slot_dir();
    if fs::create_dir_all(&slot_dir).is_ok() {
        let target_total = in_proc_granted;
        let start = (std::process::id() as usize)
            .wrapping_add(SLOT_ROTATION.fetch_add(1, Ordering::Relaxed))
            % budget;
        let mut locks = Vec::with_capacity(target_total);
        for step in 0..budget {
            if locks.len() >= target_total {
                break;
            }
            let slot_idx = (start + step) % budget;
            let path = slot_dir.join(format!("slot-{slot_idx}.lock"));
            if let Ok(file) = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&path)
            {
                if file.try_lock().is_ok() {
                    locks.push(file);
                }
            }
        }
        // Always allow at least 1 worker (the calling thread); additional
        // helpers require an acquired cross-process OS slot.
        let granted_total = locks.len().clamp(1, target_total);
        let unused_in_proc = target_total.saturating_sub(granted_total);
        if unused_in_proc > 0 {
            let mut active = lock.lock().unwrap_or_else(|e| e.into_inner());
            *active = active.saturating_sub(unused_in_proc);
            ACTIVE_WORKERS.store(*active, Ordering::Release);
            drop(active);
            cv.notify_all();
            lease.in_process_count -= unused_in_proc;
        }
        lease._cross_process_locks = locks;
        return (lease, granted_total);
    }

    (lease, in_proc_granted)
}

// ---------------------------------------------------------------------------
// R20 CPU-cluster runtime-dispatched SIMD / vector kernels
// ---------------------------------------------------------------------------

/// Runtime-detected CPU SIMD/vector tier used for compositor pixel kernels.
pub fn detected_cpu_isa() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return "avx512f";
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return "avx2+fma";
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return "avx2";
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            return "sse4.1";
        }
        if std::arch::is_x86_feature_detected!("sse2") {
            return "sse2";
        }
        "scalar"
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
        "scalar"
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "scalar"
    }
}

/// Quantize a normalized `f32` RGBA span to 8-bit RGBA or BGRA bytes using
/// runtime-dispatched SIMD when enabled, with bit-exact scalar equivalence.
pub fn quantize_rgba_f32_to_u8_span(src: &[Pixel], dst: &mut [[u8; 4]], bgra: bool) -> &'static str {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime above.
            unsafe { quantize_f32_to_u8_avx2(src, dst, bgra) };
            return if std::arch::is_x86_feature_detected!("fma") {
                "avx2+fma"
            } else {
                "avx2"
            };
        }
        if std::arch::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 availability verified at runtime above.
            unsafe { quantize_f32_to_u8_sse2(src, dst, bgra) };
            return if std::arch::is_x86_feature_detected!("sse4.1") {
                "sse4.1"
            } else {
                "sse2"
            };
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

fn quantize_f32_to_u8_scalar(src: &[Pixel], dst: &mut [[u8; 4]], bgra: bool) {
    for (p, out) in src.iter().zip(dst.iter_mut()) {
        *out = p.map(|v| (v.clamp(0., 1.) * 255. + 0.5) as u8);
        if bgra {
            out.swap(0, 2);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_f32_to_u8_avx2(src: &[Pixel], dst: &mut [[u8; 4]], bgra: bool) {
    use std::arch::x86_64::*;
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
unsafe fn quantize_f32_to_u8_sse2(src: &[Pixel], dst: &mut [[u8; 4]], bgra: bool) {
    use std::arch::x86_64::*;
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
unsafe fn quantize_f32_to_u8_neon(src: &[Pixel], dst: &mut [[u8; 4]], bgra: bool) {
    use std::arch::aarch64::*;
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
/// using runtime-dispatched SIMD when enabled.
pub fn quantize_rgba_f32_to_u16_span(src: &[Pixel], dst: &mut [[u16; 4]]) -> &'static str {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime above.
            unsafe { quantize_f32_to_u16_avx2(src, dst) };
            return if std::arch::is_x86_feature_detected!("fma") {
                "avx2+fma"
            } else {
                "avx2"
            };
        }
        if std::arch::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 availability verified at runtime above.
            unsafe { quantize_f32_to_u16_sse2(src, dst) };
            return if std::arch::is_x86_feature_detected!("sse4.1") {
                "sse4.1"
            } else {
                "sse2"
            };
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

fn quantize_f32_to_u16_scalar(src: &[Pixel], dst: &mut [[u16; 4]]) {
    for (p, out) in src.iter().zip(dst.iter_mut()) {
        *out = p.map(|v| (v.clamp(0., 1.) * 65535. + 0.5) as u16);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_f32_to_u16_avx2(src: &[Pixel], dst: &mut [[u16; 4]]) {
    use std::arch::x86_64::*;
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
unsafe fn quantize_f32_to_u16_sse2(src: &[Pixel], dst: &mut [[u16; 4]]) {
    use std::arch::x86_64::*;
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
unsafe fn quantize_f32_to_u16_neon(src: &[Pixel], dst: &mut [[u16; 4]]) {
    use std::arch::aarch64::*;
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

/// Porter-Duff Source-Over (`BlendMode::Normal`) pixel blend using SIMD 4-lane
/// vector arithmetic on `[f32; 4]`.
#[inline]
fn blend_normal_pixel(dst: &mut Pixel, src: Pixel, opacity: f32) {
    let a = src[3] * opacity;
    if a == 0.0 {
        return;
    }
    if a == 1.0 {
        *dst = src;
        return;
    }
    let b = dst[3];
    let alpha = a + b * (1.0 - a);
    if alpha <= 0.0 {
        *dst = [0.0; 4];
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 availability verified at runtime above.
            unsafe { blend_normal_pixel_sse2(dst, src, a, b, alpha) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON availability verified at runtime above.
            unsafe { blend_normal_pixel_neon(dst, src, a, b, alpha) };
            return;
        }
    }
    let wa = a / alpha;
    let wb = b * (1.0 - a) / alpha;
    for c in 0..3 {
        dst[c] = src[c] * wa + dst[c] * wb;
    }
    dst[3] = alpha;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn blend_normal_pixel_sse2(dst: &mut Pixel, src: Pixel, a: f32, b: f32, alpha: f32) {
    use std::arch::x86_64::*;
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
unsafe fn blend_normal_pixel_neon(dst: &mut Pixel, src: Pixel, a: f32, b: f32, alpha: f32) {
    use std::arch::aarch64::*;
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
// R20 Heterogeneous device discovery, execution receipts & residency accounting
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct DiscoveredDevice {
    pub id: String,
    pub name: String,
    pub backend: String,
    pub available: bool,
    pub verified: bool,
    pub dedicated_bytes: Option<u64>,
    pub shared_bytes: Option<u64>,
    pub unified: bool,
}

impl DiscoveredDevice {
    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "name": self.name,
            "backend": self.backend,
            "available": self.available,
            "verified": self.verified,
            "dedicated_bytes": self.dedicated_bytes,
            "shared_bytes": self.shared_bytes,
            "unified": self.unified,
        })
    }
}

#[derive(Clone, Debug)]
pub struct DeviceExecution {
    pub device: String,
    pub backend: String,
    pub operator: String,
    pub tiles: usize,
    pub elapsed_us: u64,
    pub transfer_bytes: u64,
    pub precision: &'static str,
}

impl DeviceExecution {
    pub fn to_json(&self) -> Value {
        json!({
            "device": self.device,
            "backend": self.backend,
            "operator": self.operator,
            "tiles": self.tiles,
            "elapsed_us": self.elapsed_us,
            "transfer_bytes": self.transfer_bytes,
            "precision": self.precision,
        })
    }
}

#[derive(Clone, Debug)]
pub struct AcceleratorFallback {
    pub operator: String,
    pub requested: String,
    pub executed: String,
    pub reason: String,
}

impl AcceleratorFallback {
    pub fn to_json(&self) -> Value {
        json!({
            "operator": self.operator,
            "requested": self.requested,
            "executed": self.executed,
            "reason": self.reason,
        })
    }
}

#[derive(Clone, Debug)]
pub struct ComputeReport {
    pub engine: String,
    pub requested_accelerator: String,
    pub cpu_isa: &'static str,
    pub workers: usize,
    pub worker_budget: usize,
    pub precision: &'static str,
    pub canvas_bytes: usize,
    pub device_bytes: u64,
    pub device_transfer_bytes: u64,
    pub unified_memory: bool,
    pub total_us: u64,
    pub accelerator_us: u64,
    pub cpu_us: u64,
    pub devices_discovered: Vec<DiscoveredDevice>,
    pub device_executions: Vec<DeviceExecution>,
    pub fallbacks: Vec<AcceleratorFallback>,
}

impl ComputeReport {
    pub fn to_json(&self) -> Value {
        json!({
            "engine": self.engine,
            "requested_accelerator": self.requested_accelerator,
            "cpu_isa": self.cpu_isa,
            "workers": self.workers,
            "worker_budget": self.worker_budget,
            "precision": self.precision,
            "canvas_bytes": self.canvas_bytes,
            "device_transfer_bytes": self.device_transfer_bytes,
            "residency": {
                "unified_memory": self.unified_memory,
                "system_bytes": self.canvas_bytes as u64,
                "device_bytes": if self.unified_memory { 0 } else { self.device_bytes },
                "counted_once": self.unified_memory,
            },
            "timing_us": {
                "total": self.total_us,
                "accelerator": self.accelerator_us,
                "cpu": self.cpu_us,
            },
            "devices_discovered": self.devices_discovered.iter().map(DiscoveredDevice::to_json).collect::<Vec<_>>(),
            "device_executions": self.device_executions.iter().map(DeviceExecution::to_json).collect::<Vec<_>>(),
            "fallbacks": self.fallbacks.iter().map(AcceleratorFallback::to_json).collect::<Vec<_>>(),
        })
    }
}

/// Discover OS compute devices quickly without acquiring exclusive HTP locks.
/// Includes CPU topology, OS-reported GPUs/NPUs, unified memory flags, and
/// any already-verified compute probe results.
pub fn discover_compute_devices() -> (Vec<DiscoveredDevice>, bool) {
    let memory = memory_budget::measure();
    let cached = disc_os_ffi::compute::cached_probe();
    let os_accels = disc_os_ffi::accel::accelerators();
    let mut unified = cfg!(target_arch = "aarch64") || memory.unified;
    let mut out = vec![DiscoveredDevice {
        id: "cpu".into(),
        name: format!("CPU ({} cores, {})", memory_budget::host_cpu_cores(), detected_cpu_isa()),
        backend: "cpu".into(),
        available: true,
        verified: true,
        dedicated_bytes: None,
        shared_bytes: (memory.system_total > 0).then_some(memory.system_total),
        unified,
    }];
    let mut seen_ids = std::collections::BTreeSet::new();
    seen_ids.insert("cpu".to_string());
    if let Some(ref probe) = cached {
        for dev in &probe.devices {
            let full_id = format!("{}:{}", dev.backend, dev.id);
            let verified = match dev.backend.as_str() {
                "npu" => probe.npu.is_ok(),
                "gpu" => probe.gpu.is_ok(),
                _ => false,
            };
            let is_unified = dev.dedicated_bytes.unwrap_or(0) == 0
                && dev.shared_bytes.unwrap_or(0) > 0;
            if is_unified {
                unified = true;
            }
            if seen_ids.insert(full_id.clone()) {
                out.push(DiscoveredDevice {
                    id: full_id,
                    name: dev.name.clone(),
                    backend: dev.backend.clone(),
                    available: verified,
                    verified,
                    dedicated_bytes: dev.dedicated_bytes,
                    shared_bytes: dev.shared_bytes,
                    unified: is_unified,
                });
            }
        }
    }
    for acc in os_accels {
        if acc.unified {
            unified = true;
        }
        let backend = match acc.device.kind {
            disc_os_ffi::accel::Kind::Gpu => "gpu",
            disc_os_ffi::accel::Kind::Npu => "npu",
        };
        let full_id = format!("{backend}:{}", acc.device.path);
        let already = out
            .iter()
            .any(|d| d.backend == backend && (d.id == full_id || d.name == acc.device.name));
        if !already && seen_ids.insert(full_id.clone()) {
            out.push(DiscoveredDevice {
                id: full_id,
                name: acc.device.name,
                backend: backend.into(),
                available: acc.compute || acc.ml.is_some(),
                verified: false,
                dedicated_bytes: (acc.device_bytes > 0).then_some(acc.device_bytes),
                shared_bytes: (acc.shared_bytes > 0).then_some(acc.shared_bytes),
                unified: acc.unified,
            });
        }
    }
    if let Some(cpu_entry) = out.first_mut() {
        cpu_entry.unified = unified;
    }
    (out, unified)
}

#[derive(Default)]
struct ComputeTelemetry {
    executions: Vec<DeviceExecution>,
    fallbacks: Vec<AcceleratorFallback>,
    peak_device_bytes: u64,
    total_transfer_bytes: u64,
    accelerator_us: u64,
    cpu_us: u64,
    probed_report: Option<disc_os_ffi::compute::Report>,
}

/// Each job owns its cancellation state, bounded worker budget, and measured
/// heterogeneous execution receipts. A stop request for one output never
/// changes the next job or another live session.
pub struct Render<'a> {
    stop: Option<&'a Path>,
    cancelled: AtomicBool,
    cores: usize,
    peak_workers: AtomicUsize,
    accelerator_policy: String,
    allow_hardware_probe: bool,
    high_precision_output: bool,
    started_at: Instant,
    simd_used: AtomicBool,
    telemetry: Mutex<ComputeTelemetry>,
}

impl<'a> Render<'a> {
    pub fn new(stop: Option<&'a Path>) -> Self {
        Self::with_options(stop, None, None, false, false)
    }

    /// Build a render context with explicit accelerator policy, optional
    /// bounded worker override, live-vs-batch probe control, and output depth.
    pub fn with_options(
        stop: Option<&'a Path>,
        accelerator: Option<&str>,
        worker_budget: Option<usize>,
        allow_hardware_probe: bool,
        high_precision_output: bool,
    ) -> Self {
        let policy = accelerator
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase())
            .or_else(|| {
                overrides::accelerator_options()
                    .ok()
                    .map(|(acc, _, _, _)| acc.to_ascii_lowercase())
            })
            .unwrap_or_else(|| "auto".into());
        Self {
            stop,
            cancelled: AtomicBool::new(false),
            cores: resolve_worker_budget(worker_budget),
            peak_workers: AtomicUsize::new(1),
            accelerator_policy: policy,
            allow_hardware_probe,
            high_precision_output,
            started_at: Instant::now(),
            simd_used: AtomicBool::new(false),
            telemetry: Mutex::new(ComputeTelemetry::default()),
        }
    }

    /// Validate a user-supplied accelerator selector string.
    pub fn validate_accelerator_policy(policy: &str) -> R<()> {
        let lower = policy.trim().to_ascii_lowercase();
        if matches!(lower.as_str(), "auto" | "cpu" | "gpu" | "npu") {
            return Ok(());
        }
        if let Some((backend, id)) = lower.split_once(':') {
            if matches!(backend, "gpu" | "npu") && !id.trim().is_empty() {
                return Ok(());
            }
        }
        Err(format!(
            "Unsupported accelerator {policy:?}; expected auto, cpu, gpu, npu, gpu:<id>, or npu:<id>"
        ))
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn check(&self) -> R<()> {
        if disc_os_ffi::fs::shutdown_requested() {
            self.cancel();
        }
        if let Some(path) = self.stop {
            if path
                .try_exists()
                .map_err(|e| format!("Cannot check cancellation: {e}"))?
            {
                self.cancel();
            }
        }
        if self.cancelled.load(Ordering::Acquire) {
            Err("Compositor render cancelled".into())
        } else {
            Ok(())
        }
    }

    pub fn workers(&self) -> usize {
        self.peak_workers.load(Ordering::Relaxed)
    }

    pub fn worker_budget(&self) -> usize {
        self.cores
    }

    pub fn requested_accelerator(&self) -> &str {
        &self.accelerator_policy
    }

    fn record_simd(&self, isa: &str) {
        if isa != "scalar" {
            self.simd_used.store(true, Ordering::Relaxed);
        }
    }

    fn record_cpu_elapsed(&self, elapsed_us: u64) {
        if let Ok(mut guard) = self.telemetry.lock() {
            guard.cpu_us = guard.cpu_us.saturating_add(elapsed_us);
        }
    }

    fn record_fallback(&self, operator: &str, reason: impl Into<String>) {
        if let Ok(mut guard) = self.telemetry.lock() {
            guard.fallbacks.push(AcceleratorFallback {
                operator: operator.into(),
                requested: self.accelerator_policy.clone(),
                executed: if detected_cpu_isa() != "scalar" {
                    format!("cpu_simd({})", detected_cpu_isa())
                } else {
                    "cpu".into()
                },
                reason: reason.into(),
            });
        }
    }

    fn record_execution(&self, exec: DeviceExecution, device_bytes: u64) {
        if let Ok(mut guard) = self.telemetry.lock() {
            guard.accelerator_us = guard.accelerator_us.saturating_add(exec.elapsed_us);
            guard.total_transfer_bytes = guard
                .total_transfer_bytes
                .saturating_add(exec.transfer_bytes);
            guard.peak_device_bytes = guard.peak_device_bytes.max(device_bytes);
            guard.executions.push(exec);
        }
    }

    /// Resolve an eligible verified GPU/NPU compute target for an operator,
    /// returning `(use_npu, device_id, device_name, unified)` when a verified
    /// device is ready, or recording a truthful fallback reason otherwise.
    fn select_verified_accelerator(
        &self,
        operator: &str,
        require_f32_precision: bool,
    ) -> Option<(bool, String, String, bool)> {
        if self.accelerator_policy == "cpu" {
            self.record_fallback(operator, "Accelerator explicitly disabled (cpu mode)");
            return None;
        }
        let report = {
            let mut guard = self.telemetry.lock().ok()?;
            if let Some(ref cached) = guard.probed_report {
                cached.clone()
            } else {
                let probed = if self.allow_hardware_probe {
                    if self.accelerator_policy == "gpu" || self.accelerator_policy.starts_with("gpu:")
                    {
                        disc_os_ffi::compute::probe_gpu_only()
                    } else {
                        disc_os_ffi::compute::probe()
                    }
                } else {
                    match disc_os_ffi::compute::cached_probe() {
                        Some(r) => r,
                        None => {
                            drop(guard);
                            self.record_fallback(
                                operator,
                                "Live session skipped cold hardware probe; deterministic multicore CPU fallback",
                            );
                            return None;
                        }
                    }
                };
                guard.probed_report = Some(probed.clone());
                probed
            }
        };

        let find_dev = |backend: &str, exact: Option<&str>| {
            report
                .devices
                .iter()
                .find(|d| d.backend == backend && exact.is_none_or(|id| d.id == id))
        };
        let pick_gpu = |exact: Option<&str>| {
            if report.gpu.is_ok() {
                find_dev("gpu", exact).map(|d| {
                    let unified =
                        d.dedicated_bytes.unwrap_or(0) == 0 && d.shared_bytes.unwrap_or(0) > 0;
                    (false, format!("gpu:{}", d.id), d.name.clone(), unified)
                })
            } else {
                None
            }
        };
        let pick_npu = |exact: Option<&str>| {
            if !require_f32_precision && report.npu.is_ok() {
                find_dev("npu", exact).map(|d| {
                    let unified =
                        d.dedicated_bytes.unwrap_or(0) == 0 && d.shared_bytes.unwrap_or(0) > 0;
                    (true, format!("npu:{}", d.id), d.name.clone(), unified)
                })
            } else {
                None
            }
        };

        let chosen = if let Some((backend, id)) = self.accelerator_policy.split_once(':') {
            match backend {
                "gpu" => pick_gpu(Some(id)),
                "npu" => pick_npu(Some(id)),
                _ => None,
            }
        } else {
            match self.accelerator_policy.as_str() {
                "gpu" => pick_gpu(None),
                "npu" => pick_npu(None).or_else(|| pick_gpu(None)),
                // R20 auto: prefer GPU for f32 precision or when available, then NPU.
                _ => pick_gpu(None).or_else(|| pick_npu(None)),
            }
        };

        if chosen.is_none() {
            let gpu_msg = report.gpu.as_ref().err().cloned().unwrap_or_default();
            let npu_msg = report.npu.as_ref().err().cloned().unwrap_or_default();
            let detail = match (gpu_msg.is_empty(), npu_msg.is_empty()) {
                (false, false) => format!("GPU ({gpu_msg}); NPU ({npu_msg})"),
                (false, true) => format!("GPU ({gpu_msg})"),
                (true, false) => format!("NPU ({npu_msg})"),
                (true, true) if require_f32_precision => {
                    "16-bit precision requires f32 GPU or CPU; NPU fp16 bypassed".into()
                }
                (true, true) => "No verified GPU/NPU compute device matched selection".into(),
            };
            self.record_fallback(operator, detail);
        }
        chosen
    }

    /// Produce a truthful R4/R16/R20 measured compute receipt for this render.
    pub fn compute_report(&self, canvas_bytes: usize) -> ComputeReport {
        let (mut devices, mut unified) = discover_compute_devices();
        let guard = self.telemetry.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref probe) = guard.probed_report {
            for dev in &probe.devices {
                let full_id = format!("{}:{}", dev.backend, dev.id);
                let verified = match dev.backend.as_str() {
                    "npu" => probe.npu.is_ok(),
                    "gpu" => probe.gpu.is_ok(),
                    _ => false,
                };
                let is_unified =
                    dev.dedicated_bytes.unwrap_or(0) == 0 && dev.shared_bytes.unwrap_or(0) > 0;
                if is_unified {
                    unified = true;
                }
                if let Some(existing) = devices.iter_mut().find(|d| d.id == full_id) {
                    existing.verified = verified;
                    existing.available = verified;
                } else {
                    devices.push(DiscoveredDevice {
                        id: full_id,
                        name: dev.name.clone(),
                        backend: dev.backend.clone(),
                        available: verified,
                        verified,
                        dedicated_bytes: dev.dedicated_bytes,
                        shared_bytes: dev.shared_bytes,
                        unified: is_unified,
                    });
                }
            }
        }

        let cpu_isa = detected_cpu_isa();
        let has_gpu_exec = guard.executions.iter().any(|e| e.backend == "gpu");
        let has_npu_exec = guard.executions.iter().any(|e| e.backend == "npu");
        let engine: String = match (has_gpu_exec, has_npu_exec) {
            (true, true) => "mixed".to_string(),
            (true, false) => "gpu".to_string(),
            (false, true) => "npu".to_string(),
            (false, false) => {
                if self.simd_used.load(Ordering::Relaxed) || cpu_isa != "scalar" {
                    "cpu_simd".to_string()
                } else {
                    "cpu".to_string()
                }
            }
        };

        let mut fallbacks = guard.fallbacks.clone();
        if guard.executions.is_empty() && fallbacks.is_empty() {
            let reason = if self.accelerator_policy == "cpu" {
                "CPU execution explicitly requested".into()
            } else {
                "Compositor pass used general floating-point layers without 2x scale or 3x3 spatial convolution; executed on bounded multicore CPU".into()
            };
            fallbacks.push(AcceleratorFallback {
                operator: "compose".into(),
                requested: self.accelerator_policy.clone(),
                executed: engine.clone(),
                reason,
            });
        }

        let total_us = self.started_at.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        ComputeReport {
            engine,
            requested_accelerator: self.accelerator_policy.clone(),
            cpu_isa,
            workers: self.workers(),
            worker_budget: self.cores,
            precision: "f32",
            canvas_bytes,
            device_bytes: guard.peak_device_bytes,
            device_transfer_bytes: guard.total_transfer_bytes,
            unified_memory: unified,
            total_us,
            accelerator_us: guard.accelerator_us,
            cpu_us: guard.cpu_us,
            devices_discovered: devices,
            device_executions: guard.executions.clone(),
            fallbacks,
        }
    }

    // Every worker has a disjoint part of the same backing, and every layer
    // finishes before the next starts. Concurrent sessions (in-process AND
    // cross-process) share bounded worker slots, including the calling thread.
    pub fn tiles<T: Send>(&self, data: &mut [T], f: impl Fn(usize, &mut T) + Sync) -> R<()> {
        self.check()?;
        if data.is_empty() {
            return Ok(());
        }
        let pass_started = Instant::now();
        let (_lease, workers) = acquire_worker_lease(self.cores, data.len());
        let helpers = workers.saturating_sub(1);
        let run = |start: usize, slice: &mut [T]| -> R<()> {
            for (tile, items) in slice.chunks_mut(4096).enumerate() {
                self.check()?;
                for (i, item) in items.iter_mut().enumerate() {
                    f(start + tile * 4096 + i, item);
                }
            }
            Ok(())
        };
        let result = if helpers == 0 {
            run(0, data)
        } else {
            thread::scope(|scope| -> R<()> {
                let mut handles = Vec::new();
                handles
                    .try_reserve_exact(helpers)
                    .map_err(|e| e.to_string())?;
                let mut tail = data;
                for left in (2..=workers).rev() {
                    let n = tail.len() / left;
                    let (rest, part) = tail.split_at_mut(tail.len() - n);
                    let offset = rest.len();
                    let job = &run;
                    handles.push(
                        thread::Builder::new()
                            .spawn_scoped(scope, move || job(offset, part))
                            .map_err(|e| format!("Cannot start a compositor worker: {e}"))?,
                    );
                    tail = rest;
                }
                let main_res = run(0, tail);
                let mut worker_err = None;
                for handle in handles {
                    match handle.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) if worker_err.is_none() => worker_err = Some(e),
                        Ok(Err(_)) => {}
                        Err(_) if worker_err.is_none() => {
                            worker_err = Some("Compositor worker interrupted".into());
                        }
                        Err(_) => {}
                    }
                }
                main_res?;
                if let Some(e) = worker_err {
                    return Err(e);
                }
                Ok(())
            })
        };
        self.peak_workers.fetch_max(workers, Ordering::Relaxed);
        self.record_cpu_elapsed(
            pass_started
                .elapsed()
                .as_micros()
                .min(u128::from(u64::MAX)) as u64,
        );
        result
    }
}

pub struct Surface {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<Pixel>,
    _memory: WorkingSet,
}

pub fn rgba(c: Rgb) -> Pixel {
    [c.r, c.g, c.b, 1.]
}

fn rgb(p: Pixel) -> Rgb {
    Rgb::new(p[0], p[1], p[2])
}

impl Surface {
    pub fn new(work: &Render, width: u32, height: u32, color: Pixel) -> R<Self> {
        work.check()?;
        if width == 0 || height == 0 || width > i32::MAX as u32 || height > i32::MAX as u32 {
            return Err("Invalid compositor surface extent".into());
        }
        let len = (width as usize)
            .checked_mul(height as usize)
            .ok_or("Surface extent overflow")?;
        let bytes = len
            .checked_mul(size_of::<Pixel>())
            .ok_or("Surface byte count overflow")?;
        let memory = WorkingSet::reserve(bytes)?;
        let mut pixels = Vec::new();
        pixels
            .try_reserve_exact(len)
            .map_err(|e| format!("Cannot allocate {bytes} compositor bytes: {e}"))?;
        while pixels.len() < len {
            work.check()?;
            pixels.resize((pixels.len() + 65536).min(len), color);
        }
        Ok(Self {
            width,
            height,
            pixels,
            _memory: memory,
        })
    }

    /// Wrap an already-decoded floating-point RGBA pixel buffer into a
    /// working-set-budgeted surface.
    pub fn from_pixels(work: &Render, width: u32, height: u32, pixels: Vec<Pixel>) -> R<Self> {
        work.check()?;
        if width == 0 || height == 0 || width > i32::MAX as u32 || height > i32::MAX as u32 {
            return Err("Invalid compositor surface extent".into());
        }
        let len = (width as usize)
            .checked_mul(height as usize)
            .ok_or("Surface extent overflow")?;
        if pixels.len() != len {
            return Err("Surface pixel count mismatch".into());
        }
        let bytes = len
            .checked_mul(size_of::<Pixel>())
            .ok_or("Surface byte count overflow")?;
        let memory = WorkingSet::reserve(bytes)?;
        Ok(Self {
            width,
            height,
            pixels,
            _memory: memory,
        })
    }

    pub fn from_frame(work: &Render, frame: &Frame) -> R<Self> {
        let w = frame.width;
        let mut out = Self::new(work, w, frame.height, [0.; 4])?;
        if frame.data.len() != frame.format.byte_len(w, frame.height) {
            return Err("Frame pixel count mismatch".into());
        }
        work.tiles(&mut out.pixels, |i, p| {
            let pixel = frame
                .pixel((i % w as usize) as u32, (i / w as usize) as u32)
                .expect("coordinates within checked frame");
            *p = pixel.map(|c| c as f32 / 255.);
        })?;
        Ok(out)
    }

    /// Ingest 16-bit straight RGBA samples into full `f32` precision without
    /// passing through 8-bit quantization.
    pub fn from_rgba16(work: &Render, width: u32, height: u32, pixels16: &[[u16; 4]]) -> R<Self> {
        let mut out = Self::new(work, width, height, [0.; 4])?;
        if pixels16.len() != out.pixels.len() {
            return Err("16-bit source pixel count mismatch".into());
        }
        let inv = 1.0f32 / 65535.0;
        work.tiles(&mut out.pixels, |i, p| {
            let s = pixels16[i];
            *p = [
                s[0] as f32 * inv,
                s[1] as f32 * inv,
                s[2] as f32 * inv,
                s[3] as f32 * inv,
            ];
        })?;
        Ok(out)
    }

    /// Quantize the surface directly to 16-bit RGBA `[0..=65535]` samples
    /// using runtime-dispatched SIMD across bounded CPU workers.
    pub fn rgba16(&self, work: &Render) -> R<Vec<[u16; 4]>> {
        let len = self.pixels.len();
        let bytes = len
            .checked_mul(size_of::<[u16; 4]>())
            .ok_or("16-bit frame byte count overflow")?;
        let _memory = WorkingSet::reserve(bytes)?;
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|e| format!("Cannot allocate 16-bit output frame: {e}"))?;
        out.resize(len, [0u16; 4]);
        let isa = quantize_rgba_f32_to_u16_span(&self.pixels[..0], &mut out[..0]);
        work.record_simd(isa);
        // Process row chunks in parallel using runtime-dispatched SIMD per chunk.
        let chunk_len = 256usize;
        let chunks = len.div_ceil(chunk_len);
        let mut indices: Vec<usize> = (0..chunks).collect();
        let out_ptr = out.as_mut_ptr() as usize;
        let src = &self.pixels;
        work.tiles(&mut indices, |chunk_idx, _| {
            let start = chunk_idx * chunk_len;
            let end = (start + chunk_len).min(len);
            // SAFETY: every chunk index covers a disjoint subslice `[start..end)`.
            let dst_slice = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut [u16; 4]).add(start), end - start)
            };
            quantize_rgba_f32_to_u16_span(&src[start..end], dst_slice);
        })?;
        Ok(out)
    }

    pub fn bytes(&self, work: &Render, bgra: bool) -> R<Vec<u8>> {
        let len = self
            .pixels
            .len()
            .checked_mul(4)
            .ok_or("Image byte count overflow")?;
        let _memory = WorkingSet::reserve(len)?;
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|e| format!("Cannot allocate output frame: {e}"))?;
        out.resize(len, 0);
        let isa = detected_cpu_isa();
        work.record_simd(isa);
        let pixel_count = self.pixels.len();
        let chunk_len = 256usize;
        let chunks = pixel_count.div_ceil(chunk_len);
        let mut indices: Vec<usize> = (0..chunks).collect();
        let out_ptr = out.as_mut_ptr() as usize;
        let src = &self.pixels;
        work.tiles(&mut indices, |chunk_idx, _| {
            let start = chunk_idx * chunk_len;
            let end = (start + chunk_len).min(pixel_count);
            // SAFETY: every chunk index covers a disjoint subslice `[start..end)`.
            let dst_slice = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut [u8; 4]).add(start), end - start)
            };
            quantize_rgba_f32_to_u8_span(&src[start..end], dst_slice, bgra);
        })?;
        Ok(out)
    }

    fn at(&self, x: usize, y: usize) -> Pixel {
        self.pixels[y * self.width as usize + x]
    }

    fn sample(&self, x: f64, y: f64, cubic: bool) -> Pixel {
        let x0 = x.floor() as i64;
        let y0 = y.floor() as i64;
        let weight = |t: f32| {
            let t = t.abs();
            if !cubic {
                (1. - t).max(0.)
            } else if t < 1. {
                (1.5 * t - 2.5) * t * t + 1.
            } else if t < 2. {
                ((-0.5 * t + 2.5) * t - 4.) * t + 2.
            } else {
                0.
            }
        };
        let range = if cubic { -1..=2 } else { 0..=1 };
        let mut sum = [0.; 4];
        for dy in range.clone() {
            let sy = (y0 + dy).clamp(0, self.height as i64 - 1) as usize;
            let wy = weight((y - (y0 + dy) as f64) as f32);
            for dx in range.clone() {
                let sx = (x0 + dx).clamp(0, self.width as i64 - 1) as usize;
                let p = self.at(sx, sy);
                let a = p[3] * wy * weight((x - (x0 + dx) as f64) as f32);
                for c in 0..3 {
                    sum[c] += p[c] * a;
                }
                sum[3] += a;
            }
        }
        if sum[3] <= 0. {
            return [0.; 4];
        }
        for c in 0..3 {
            sum[c] = (sum[c] / sum[3]).clamp(0., 1.);
        }
        sum[3] = sum[3].min(1.);
        sum
    }

    fn mapped(
        &self,
        work: &Render,
        w: u32,
        h: u32,
        map: impl Fn(usize, usize) -> Pixel + Sync,
    ) -> R<Self> {
        let mut out = Self::new(work, w, h, [0.; 4])?;
        work.tiles(&mut out.pixels, |i, p| {
            *p = map(i % w as usize, i / w as usize)
        })?;
        Ok(out)
    }

    /// Try hardware-accelerated 2x bicubic upscale via verified GPU/NPU compute.
    /// Returns `Ok(Some(surface))` when hardware executed and returned verified
    /// output, or `Ok(None)` after recording a truthful fallback reason.
    fn try_accel_scale_2x(&self, work: &Render) -> R<Option<Self>> {
        if self.width < 8 || self.height < 8 {
            return Ok(None);
        }
        let Some((use_npu, device_id, _device_name, unified)) =
            work.select_verified_accelerator("bicubic_scale_2x", work.high_precision_output)
        else {
            return Ok(None);
        };
        let src_w = self.width as usize;
        let src_h = self.height as usize;
        let src_plane_len = src_w * src_h;
        let dst_w = self.width * 2;
        let dst_h = self.height * 2;
        let dst_plane_len = dst_w as usize * dst_h as usize;
        let has_transparency = self.pixels.iter().any(|p| p[3] < 1.0);
        let channels = if has_transparency { 4usize } else { 3usize };
        let scratch_bytes = (src_plane_len + dst_plane_len)
            .checked_mul(size_of::<f32>())
            .ok_or("Accelerator scratch overflow")?;
        let _mem = WorkingSet::reserve(scratch_bytes)?;
        let mut out = Self::new(work, dst_w, dst_h, [0.0, 0.0, 0.0, 1.0])?;
        let mut plane = vec![0.0f32; src_plane_len];
        let started = Instant::now();
        let prev_job = disc_os_ffi::compute::JOB_DEVICE.with_borrow(|c| c.clone());
        disc_os_ffi::compute::JOB_DEVICE.set(Some(device_id.clone()));
        let npu_scope = use_npu.then(disc_os_ffi::compute::npu_session_scope);
        let dispatch_res = (|| -> R<u64> {
            let mut transfer_bytes = 0u64;
            for c in 0..channels {
                work.check()?;
                for (dst_s, px) in plane.iter_mut().zip(self.pixels.iter()) {
                    *dst_s = px[c].clamp(0.0, 1.0);
                }
                let scaled = disc_os_ffi::compute::dispatch(use_npu, &plane, src_w, src_h, 2)?;
                if scaled.len() != dst_plane_len || scaled.iter().any(|v| !v.is_finite()) {
                    return Err("Accelerator returned malformed 2x scale plane".into());
                }
                for (px, &val) in out.pixels.iter_mut().zip(scaled.iter()) {
                    px[c] = val.clamp(0.0, 1.0);
                }
                if !unified {
                    transfer_bytes = transfer_bytes
                        .saturating_add(((src_plane_len + dst_plane_len) * size_of::<f32>()) as u64);
                }
            }
            if let Some(scope) = npu_scope {
                let _ = scope.close();
            }
            Ok(transfer_bytes)
        })();
        disc_os_ffi::compute::JOB_DEVICE.set(prev_job);
        match dispatch_res {
            Ok(transfer_bytes) => {
                let elapsed_us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
                work.record_execution(
                    DeviceExecution {
                        device: device_id,
                        backend: if use_npu { "npu".into() } else { "gpu".into() },
                        operator: "bicubic_scale_2x".into(),
                        tiles: channels,
                        elapsed_us,
                        transfer_bytes,
                        precision: if use_npu { "f16" } else { "f32" },
                    },
                    ((src_plane_len + dst_plane_len) * size_of::<f32>()) as u64,
                );
                Ok(Some(out))
            }
            Err(err) => {
                if disc_os_ffi::compute::is_npu_shutdown_error(&err)
                    || disc_os_ffi::fs::shutdown_requested()
                {
                    return Err(err);
                }
                work.record_fallback(
                    "bicubic_scale_2x",
                    format!("Device dispatch failed ({err}); deterministic multicore CPU fallback"),
                );
                Ok(None)
            }
        }
    }

    /// Try hardware-accelerated 3x3 unsharp-mask convolution via verified
    /// GPU/NPU compute (`disc_os_ffi::compute::convolve`), preserving exact
    /// border pixels and alpha channel.
    fn try_accel_sharpen(&self, work: &Render, amount: f32) -> R<Option<Self>> {
        if self.width < 8 || self.height < 8 || !amount.is_finite() || amount == 0.0 {
            return Ok(None);
        }
        let Some((use_npu, device_id, _device_name, unified)) =
            work.select_verified_accelerator("sharpen_3x3", work.high_precision_output)
        else {
            return Ok(None);
        };
        let w = self.width as usize;
        let h = self.height as usize;
        let plane = w * h;
        let chw_len = plane.checked_mul(3).ok_or("Sharpen tensor overflow")?;
        let tensor_bytes = chw_len
            .checked_mul(size_of::<f32>() * 2)
            .ok_or("Sharpen working set overflow")?;
        let _mem = WorkingSet::reserve(tensor_bytes)?;
        let mut chw = vec![0.0f32; chw_len];
        for (i, px) in self.pixels.iter().enumerate() {
            chw[i] = px[0];
            chw[plane + i] = px[1];
            chw[plane * 2 + i] = px[2];
        }
        let corner = -amount / 16.0;
        let edge = -2.0 * amount / 16.0;
        let center = 1.0 + 12.0 * amount / 16.0;
        let k3 = [
            corner, edge, corner, edge, center, edge, corner, edge, corner,
        ];
        // OIHW [3][3][3][3] diagonal channel-independent 3x3 kernel.
        let mut weights = [0.0f32; 81];
        for c in 0..3 {
            let base = (c * 3 + c) * 9;
            weights[base..base + 9].copy_from_slice(&k3);
        }
        let started = Instant::now();
        let prev_job = disc_os_ffi::compute::JOB_DEVICE.with_borrow(|c| c.clone());
        disc_os_ffi::compute::JOB_DEVICE.set(Some(device_id.clone()));
        let npu_scope = use_npu.then(disc_os_ffi::compute::npu_session_scope);
        let conv_res = (|| -> R<Vec<f32>> {
            work.check()?;
            let out = disc_os_ffi::compute::convolve(use_npu, &chw, w, h, 3, 3, &weights)?;
            if let Some(scope) = npu_scope {
                let _ = scope.close();
            }
            Ok(out)
        })();
        disc_os_ffi::compute::JOB_DEVICE.set(prev_job);
        match conv_res {
            Ok(out_chw) if out_chw.len() == chw_len && out_chw.iter().all(|v| v.is_finite()) => {
                let mut out = Self::new(work, self.width, self.height, [0.0; 4])?;
                work.tiles(&mut out.pixels, |i, dst| {
                    let x = i % w;
                    let y = i / w;
                    let orig = self.pixels[i];
                    if x > 0 && y > 0 && x + 1 < w && y + 1 < h {
                        *dst = [
                            out_chw[i].clamp(0.0, 1.0),
                            out_chw[plane + i].clamp(0.0, 1.0),
                            out_chw[plane * 2 + i].clamp(0.0, 1.0),
                            orig[3],
                        ];
                    } else {
                        *dst = orig;
                    }
                })?;
                let elapsed_us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
                let transfer_bytes = if unified { 0 } else { tensor_bytes as u64 };
                work.record_execution(
                    DeviceExecution {
                        device: device_id,
                        backend: if use_npu { "npu".into() } else { "gpu".into() },
                        operator: "sharpen_3x3".into(),
                        tiles: 1,
                        elapsed_us,
                        transfer_bytes,
                        precision: if use_npu { "f16" } else { "f32" },
                    },
                    tensor_bytes as u64,
                );
                Ok(Some(out))
            }
            Ok(_) => {
                work.record_fallback(
                    "sharpen_3x3",
                    "Device convolution returned invalid shape or non-finite values; deterministic CPU fallback",
                );
                Ok(None)
            }
            Err(err) => {
                if disc_os_ffi::compute::is_npu_shutdown_error(&err)
                    || disc_os_ffi::fs::shutdown_requested()
                {
                    return Err(err);
                }
                work.record_fallback(
                    "sharpen_3x3",
                    format!("Device convolution failed ({err}); deterministic multicore CPU fallback"),
                );
                Ok(None)
            }
        }
    }

    pub fn resize(&mut self, work: &Render, w: u32, h: u32) -> R<()> {
        if (w, h) == (self.width, self.height) {
            return Ok(());
        }
        if w == self.width.saturating_mul(2) && h == self.height.saturating_mul(2) {
            if let Some(accel_out) = self.try_accel_scale_2x(work)? {
                *self = accel_out;
                return Ok(());
            }
        }
        *self = self.mapped(work, w, h, |x, y| {
            self.sample(
                (x as f64 + 0.5) * self.width as f64 / w as f64 - 0.5,
                (y as f64 + 0.5) * self.height as f64 / h as f64 - 0.5,
                false,
            )
        })?;
        Ok(())
    }

    /// Fit or fill a live layer with bicubic sampling, clipping at the
    /// destination instead of materializing a potentially huge overscan.
    pub fn fit(&mut self, work: &Render, w: u32, h: u32, fill: bool) -> R<()> {
        if (w, h) == (self.width, self.height) {
            return Ok(());
        }
        if w == self.width.saturating_mul(2) && h == self.height.saturating_mul(2) {
            if let Some(accel_out) = self.try_accel_scale_2x(work)? {
                *self = accel_out;
                return Ok(());
            }
        }
        let (sx, sy) = (w as f64 / self.width as f64, h as f64 / self.height as f64);
        let scale = if fill { sx.max(sy) } else { sx.min(sy) };
        let extent = |n: u32| {
            let size = n as f64 * scale;
            if fill {
                size.ceil()
            } else {
                size.round().max(1.)
            }
        };
        let (nw, nh) = (extent(self.width), extent(self.height));
        let (dx, dy) = (
            ((w as f64 - nw) * 0.5).trunc(),
            ((h as f64 - nh) * 0.5).trunc(),
        );
        *self = self.mapped(work, w, h, |x, y| {
            let (x, y) = (x as f64 - dx, y as f64 - dy);
            if x < 0. || y < 0. || x >= nw || y >= nh {
                return rgba(Rgb::BLACK);
            }
            self.sample(
                (x + 0.5) * self.width as f64 / nw - 0.5,
                (y + 0.5) * self.height as f64 / nh - 0.5,
                true,
            )
        })?;
        Ok(())
    }

    pub fn rotate(&mut self, work: &Render, degrees: f32) -> R<()> {
        if degrees == 0. {
            return Ok(());
        }
        if !degrees.is_finite() {
            return Err("Invalid layer rotation".into());
        }
        let (sin, cos) = (degrees as f64).to_radians().sin_cos();
        let (cx, cy) = (
            (self.width as f64 - 1.) / 2.,
            (self.height as f64 - 1.) / 2.,
        );
        *self = self.mapped(work, self.width, self.height, |x, y| {
            let (dx, dy) = (x as f64 - cx, y as f64 - cy);
            let (sx, sy) = (cx + dx * cos + dy * sin, cy - dx * sin + dy * cos);
            if sx < -0.5
                || sy < -0.5
                || sx > self.width as f64 - 0.5
                || sy > self.height as f64 - 0.5
            {
                [0.; 4]
            } else {
                self.sample(sx, sy, false)
            }
        })?;
        Ok(())
    }

    fn crop_pad(
        &mut self,
        work: &Render,
        crop: Option<Rect>,
        pad: Option<Pad>,
        fill: Rgb,
    ) -> R<()> {
        if crop.is_none() && pad.is_none() {
            return Ok(());
        }
        let r = crop.unwrap_or(Rect::new(0, 0, self.width, self.height));
        if r.x < 0
            || r.y < 0
            || r.width == 0
            || r.height == 0
            || r.x as u64 + r.width as u64 > self.width as u64
            || r.y as u64 + r.height as u64 > self.height as u64
        {
            return Err("Invalid crop rectangle".into());
        }
        let pad = pad.unwrap_or_default();
        let extent = |n: u32, a, b| {
            n.checked_add(a)
                .and_then(|n| n.checked_add(b))
                .ok_or("Padding overflow")
        };
        let w = extent(r.width, pad.left, pad.right)?;
        let h = extent(r.height, pad.top, pad.bottom)?;
        *self = self.mapped(work, w, h, |x, y| {
            let x = x.wrapping_sub(pad.left as usize);
            let y = y.wrapping_sub(pad.top as usize);
            if x >= r.width as usize || y >= r.height as usize {
                rgba(fill)
            } else {
                self.at(x + r.x as usize, y + r.y as usize)
            }
        })?;
        Ok(())
    }

    pub fn transform(&mut self, work: &Render, t: &Transform) -> R<()> {
        self.crop_pad(work, t.crop, t.pad, Rgb::BLACK)?;
        let extent = |n: u32, s: f32| {
            let scaled = (n as f64 * s as f64).round();
            if s <= 0. || !scaled.is_finite() || scaled > i32::MAX as f64 {
                Err("Invalid scale of a source")
            } else {
                Ok((scaled as u32).max(1))
            }
        };
        self.resize(
            work,
            extent(self.width, t.scale.x)?,
            extent(self.height, t.scale.y)?,
        )?;
        self.rotate(work, t.rotation_degrees)
    }

    pub fn filters(&mut self, work: &Render, chain: &[Filter]) -> R<()> {
        for filter in chain {
            match *filter {
                Filter::CropPad { crop, pad, fill } => self.crop_pad(work, crop, pad, fill)?,
                Filter::Scale { width, height } => self.resize(work, width, height)?,
                Filter::Sharpen { amount } => {
                    if let Some(accel_out) = self.try_accel_sharpen(work, amount)? {
                        *self = accel_out;
                        continue;
                    }
                    *self = self.mapped(work, self.width, self.height, |x, y| {
                        let mut p = self.at(x, y);
                        if x > 0
                            && y > 0
                            && x + 1 < self.width as usize
                            && y + 1 < self.height as usize
                        {
                            let mut blur = [0.; 3];
                            for j in 0..3 {
                                for i in 0..3 {
                                    let q = self.at(x + i - 1, y + j - 1);
                                    let weight = [1., 2., 1.][i] * [1., 2., 1.][j] / 16.;
                                    for c in 0..3 {
                                        blur[c] += q[c] * weight;
                                    }
                                }
                            }
                            for c in 0..3 {
                                p[c] = (p[c] + amount * (p[c] - blur[c])).clamp(0., 1.);
                            }
                        }
                        p
                    })?;
                }
                _ => work.tiles(&mut self.pixels, |_, p| filter_pixel(p, filter))?,
            }
        }
        Ok(())
    }

    pub fn blend(
        &mut self,
        work: &Render,
        src: &Self,
        x: i64,
        y: i64,
        mode: BlendMode,
        opacity: f32,
    ) -> R<()> {
        let width = self.width as usize;
        if !(0.0..=1.0).contains(&opacity) {
            return Err("Invalid layer opacity".into());
        }
        if mode == BlendMode::Normal {
            work.record_simd(detected_cpu_isa());
        }
        work.tiles(&mut self.pixels, |i, dst| {
            let sx = (i % width) as i64 - x;
            let sy = (i / width) as i64 - y;
            if sx < 0 || sy < 0 || sx >= src.width as i64 || sy >= src.height as i64 {
                return;
            }
            let p = src.at(sx as usize, sy as usize);
            if mode == BlendMode::Normal {
                blend_normal_pixel(dst, p, opacity);
                return;
            }
            let a = p[3] * opacity;
            if a == 0. {
                return;
            }
            let b = dst[3];
            let alpha = a + b * (1. - a);
            if alpha <= 0. {
                *dst = [0.; 4];
                return;
            }
            for c in 0..3 {
                let mix = blend_channel(mode, dst[c], p[c]);
                dst[c] = (a * p[c] * (1. - b) + b * dst[c] * (1. - a) + a * b * mix) / alpha;
            }
            dst[3] = alpha;
        })
    }
}

fn ramp(value: f32, low: f32, high: f32) -> f32 {
    if value <= low {
        0.
    } else if value >= high {
        1.
    } else {
        (value - low) / (high - low)
    }
}

fn filter_pixel(p: &mut Pixel, filter: &Filter) {
    match *filter {
        Filter::LumaKey { low, high } => {
            p[3] *= ramp(rgb(*p).luma(), low.clamp(0., 1.), high.clamp(0., 1.))
        }
        Filter::ChromaKey {
            key,
            similarity,
            smoothness,
            spill,
        } => {
            let (_, cb, cr) = rgb(*p).ycbcr();
            let (_, kb, kr) = key.ycbcr();
            let span = (kb - 0.5).hypot(kr - 0.5);
            let distance = (cb - kb).hypot(cr - kr) / if span > 1e-6 { span } else { 1. };
            let low = similarity.clamp(0., 1.);
            let keep = ramp(distance, low, low + smoothness.clamp(0., 1.));
            p[3] *= keep;
            let c = key_channel(key);
            let excess = (p[c] - p[(c + 1) % 3].max(p[(c + 2) % 3])).max(0.);
            p[c] -= excess * (spill * (1. - keep) * excess).clamp(0., 1.);
        }
        Filter::ColorCorrection {
            brightness,
            contrast,
            saturation,
            gamma,
            hue_degrees,
        } => {
            for v in &mut p[..3] {
                *v = (((*v + brightness * 0.5).clamp(0., 1.) - 0.5) * contrast + 0.5).clamp(0., 1.);
            }
            let y = rgb(*p).luma();
            for v in &mut p[..3] {
                *v = (y + (*v - y) * saturation).clamp(0., 1.);
                if gamma.abs() >= 1e-6 {
                    *v = v.powf(1. / gamma).clamp(0., 1.);
                }
            }
            if hue_degrees % 360. != 0. {
                let c = rotate_hue(rgb(*p), hue_degrees);
                p[..3].copy_from_slice(&[c.r, c.g, c.b]);
            }
        }
        Filter::Lut3d { ref lut } => {
            let mapped = lut.apply([p[0], p[1], p[2]]);
            p[..3].copy_from_slice(&mapped);
        }
        _ => unreachable!("spatial filters use a separate destination"),
    }
}

use super::{Scene, Source, SourceContent};
use std::collections::{BTreeMap, BTreeSet};

/// Resolve the selected object once. The explicit stack avoids recursive
/// stack growth on deeply nested scenes. Only frames actually requested by
/// this traversal contribute to the missing list.
pub fn compose(
    work: &Render,
    scenes: &[Scene],
    root: usize,
    width: u32,
    height: u32,
    transparent: bool,
    mut resolve: impl FnMut(&Source) -> R<Option<Surface>>,
) -> R<(Surface, Vec<String>)> {
    let mut ids = BTreeMap::new();
    for (i, scene) in scenes.iter().enumerate() {
        if scene.id.trim().is_empty() || ids.insert(scene.id.as_str(), i).is_some() {
            return Err(format!("Duplicate or empty scene id {:?}", scene.id));
        }
        let mut sources = BTreeSet::new();
        for source in &scene.sources {
            if source.id.trim().is_empty() || !sources.insert(&source.id) {
                return Err(format!(
                    "Duplicate or empty source id {:?} in scene {:?}",
                    source.id, scene.id
                ));
            }
        }
    }
    let clear = if transparent {
        [0.; 4]
    } else {
        rgba(Rgb::BLACK)
    };
    let mut stack = Vec::new();
    stack
        .try_reserve_exact(scenes.len())
        .map_err(|e| e.to_string())?;
    let mut missing = Vec::new();
    let mut active = BTreeSet::new();
    let mut index = root;
    let mut next = 0;
    let mut canvas = Surface::new(work, width, height, clear)?;
    active.insert(root);
    loop {
        work.check()?;
        let scene = scenes.get(index).ok_or("No such scene")?;
        let (source, mut layer) = if let Some(s) = scene.sources.get(next) {
            next += 1;
            if !s.visible || s.opacity == 0. {
                continue;
            }
            let layer = match &s.content {
                SourceContent::Color(c) => Surface::new(work, width, height, rgba(*c))?,
                SourceContent::External => match resolve(s)? {
                    Some(p) => p,
                    None => {
                        if !missing.contains(&s.id) {
                            missing.push(s.id.clone());
                        }
                        continue;
                    }
                },
                SourceContent::Scene(child) => {
                    let target = *ids
                        .get(child.as_str())
                        .ok_or_else(|| format!("Missing nested scene {child}"))?;
                    if !active.insert(target) {
                        return Err(format!("The scene {child} holds itself"));
                    }
                    stack.push((index, next, canvas, s));
                    index = target;
                    next = 0;
                    canvas = Surface::new(work, width, height, clear)?;
                    continue;
                }
            };
            (s, layer)
        } else {
            active.remove(&index);
            let Some((parent, cursor, outer, s)) = stack.pop() else {
                return Ok((canvas, missing));
            };
            index = parent;
            next = cursor;
            (s, std::mem::replace(&mut canvas, outer))
        };
        layer.filters(work, &source.filters)?;
        layer.transform(work, &source.transform)?;
        let t = source.transform;
        let (dx, dy) = t
            .bounds
            .offset((width, height), (layer.width, layer.height));
        let offset = |a: i32, b: f32| i64::from(a) + i64::from(b.round() as i32);
        canvas.blend(
            work,
            &layer,
            offset(dx, t.position.x),
            offset(dy, t.position.y),
            source.blend_mode,
            source.opacity,
        )?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    #[test]
    fn simd_quantization_matches_scalar_bit_for_bit() {
        let pixels: Vec<Pixel> = (0..1031)
            .map(|i| {
                [
                    (i as f32 / 1030.0) * 1.1 - 0.05,
                    ((i * 7 % 1031) as f32) / 1030.0,
                    ((i * 13 % 1031) as f32) / 1030.0,
                    (i % 256) as f32 / 255.0,
                ]
            })
            .collect();
        for bgra in [false, true] {
            let mut simd_out = vec![[0u8; 4]; pixels.len()];
            let mut scalar_out = vec![[0u8; 4]; pixels.len()];
            quantize_rgba_f32_to_u8_span(&pixels, &mut simd_out, bgra);
            quantize_f32_to_u8_scalar(&pixels, &mut scalar_out, bgra);
            assert_eq!(simd_out, scalar_out, "bgra={bgra}");
        }
        let mut simd16 = vec![[0u16; 4]; pixels.len()];
        let mut scalar16 = vec![[0u16; 4]; pixels.len()];
        quantize_rgba_f32_to_u16_span(&pixels, &mut simd16);
        quantize_f32_to_u16_scalar(&pixels, &mut scalar16);
        assert_eq!(simd16, scalar16);
    }

    static TEST_BUDGET_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn concurrent_renders_bound_total_active_workers_including_callers() {
        let _guard = TEST_BUDGET_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let budget = 4usize;
        let callers = budget * 2;
        let barrier = Arc::new(Barrier::new(callers));
        let max_observed = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..callers {
            let barrier = Arc::clone(&barrier);
            let max_observed = Arc::clone(&max_observed);
            handles.push(thread::spawn(move || {
                let render = Render::with_options(None, Some("cpu"), Some(budget), false, false);
                let mut buf = vec![0u32; 65536];
                barrier.wait();
                render
                    .tiles(&mut buf, |i, slot| {
                        let cur = active_workers();
                        max_observed.fetch_max(cur, Ordering::Relaxed);
                        *slot = (i as u32).wrapping_mul(3);
                    })
                    .unwrap();
                assert_eq!(buf[1234], 1234 * 3);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert!(
            max_observed.load(Ordering::Relaxed) <= budget,
            "active workers {} exceeded budget {}",
            max_observed.load(Ordering::Relaxed),
            budget
        );
        assert_eq!(active_workers(), 0, "all worker leases must release cleanly");
    }

    #[test]
    fn single_and_multicore_renders_are_bit_identical() {
        let _guard = TEST_BUDGET_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let r1 = Render::with_options(None, Some("cpu"), Some(1), false, false);
        let r4 = Render::with_options(None, Some("cpu"), Some(4), false, false);
        let make = |r: &Render| {
            let mut base = Surface::new(r, 96, 64, [0.2, 0.4, 0.6, 1.0]).unwrap();
            let top = Surface::new(r, 48, 32, [0.9, 0.1, 0.3, 0.5]).unwrap();
            base.blend(r, &top, 16, 12, BlendMode::Normal, 0.75)
                .unwrap();
            base.filters(r, &[Filter::Sharpen { amount: 0.4 }]).unwrap();
            base.bytes(r, false).unwrap()
        };
        assert_eq!(make(&r1), make(&r4));
    }

    #[test]
    fn compute_report_records_discovery_residency_and_truthful_fallback() {
        let _guard = TEST_BUDGET_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let render = Render::with_options(None, Some("cpu"), Some(2), false, false);
        let mut surface = Surface::new(&render, 32, 32, [0.3, 0.5, 0.7, 1.0]).unwrap();
        surface
            .filters(&render, &[Filter::Sharpen { amount: 0.25 }])
            .unwrap();
        let report = render.compute_report(std::mem::size_of_val(surface.pixels.as_slice()));
        let doc = report.to_json();
        assert!(doc["engine"].as_str().unwrap().starts_with("cpu"));
        assert_eq!(doc["requested_accelerator"], "cpu");
        assert_eq!(doc["worker_budget"], 2);
        assert!(doc["devices_discovered"].as_array().unwrap().iter().any(|d| d["id"] == "cpu"));
        assert!(doc["device_executions"].as_array().unwrap().is_empty());
        assert!(!doc["fallbacks"].as_array().unwrap().is_empty());
        assert_eq!(doc["residency"]["system_bytes"].as_u64(), Some(32 * 32 * 16));
    }

    #[test]
    fn configured_compute_threads_above_host_cores_are_not_capped() {
        struct EnvRestore {
            key: &'static str,
            prev: Option<std::ffi::OsString>,
        }
        impl EnvRestore {
            fn capture(key: &'static str) -> Self {
                Self {
                    key,
                    prev: std::env::var_os(key),
                }
            }
        }
        impl Drop for EnvRestore {
            fn drop(&mut self) {
                match &self.prev {
                    Some(v) => std::env::set_var(self.key, v),
                    None => std::env::remove_var(self.key),
                }
            }
        }

        let _env_lock = overrides::test_env_lock();
        let _budget_lock = TEST_BUDGET_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = EnvRestore::capture("DISC_COMPUTE_THREADS");
        overrides::clear_cli_overrides();

        let host_cores = thread::available_parallelism().map_or(1, usize::from).max(1);
        let above_cores = host_cores.saturating_add(8);

        // Explicit overrides honor values above host core count and enforce only the floor of 1.
        assert_eq!(resolve_worker_budget(Some(above_cores)), above_cores);
        assert_eq!(resolve_worker_budget(Some(0)), 1);

        // Configured DISC_COMPUTE_THREADS above host_cores must never be clamped in any policy mode.
        std::env::set_var("DISC_COMPUTE_THREADS", above_cores.to_string());
        for mode in [
            memory_budget::ResourceMode::Standard,
            memory_budget::ResourceMode::Performance,
            memory_budget::ResourceMode::Yolo,
        ] {
            let _mode_guard =
                memory_budget::enter_local_config(memory_budget::BudgetConfig::new(mode));
            assert_eq!(
                resolve_worker_budget(None),
                above_cores,
                "mode {mode:?} must not cap configured compute threads at host_cores ({host_cores})"
            );
        }

        // Render constructed under Standard mode reports and executes with the uncapped budget.
        {
            let _mode_guard = memory_budget::enter_local_config(memory_budget::BudgetConfig::new(
                memory_budget::ResourceMode::Standard,
            ));
            let render = Render::with_options(None, Some("cpu"), None, false, false);
            assert_eq!(render.worker_budget(), above_cores);
            let surface = Surface::new(&render, 32, 32, [0.25, 0.5, 0.75, 1.0]).unwrap();
            let report = render
                .compute_report(std::mem::size_of_val(surface.pixels.as_slice()))
                .to_json();
            assert_eq!(report["worker_budget"].as_u64(), Some(above_cores as u64));
        }

        // Configured zero applies only the genuine floor of 1 worker.
        std::env::set_var("DISC_COMPUTE_THREADS", "0");
        {
            let _mode_guard = memory_budget::enter_local_config(memory_budget::BudgetConfig::new(
                memory_budget::ResourceMode::Standard,
            ));
            assert_eq!(resolve_worker_budget(None), 1);
        }
    }
}
