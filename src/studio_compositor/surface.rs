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
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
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

/// Resolve the default CPU worker budget for this host and active settings.
fn resolve_worker_budget(override_budget: Option<usize>) -> usize {
    if let Some(explicit) = override_budget {
        return explicit.max(1);
    }
    let host_cores = thread::available_parallelism().map_or(1, usize::from).max(1);
    let configured = overrides::resolve_compute_threads(&overrides::load_extra_settings()).value
        as usize;
    let mode = memory_budget::shared_policy().mode;
    if mode.is_yolo() {
        configured.max(host_cores).max(1)
    } else {
        configured.clamp(1, host_cores)
    }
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
// R20 CPU-cluster runtime-dispatched SIMD / vector / matrix kernels
// (All unsafe intrinsics and CPUID/XGETBV/AMX/SME probes live in disc-os-ffi.)
// ---------------------------------------------------------------------------

/// Runtime-detected CPU SIMD/vector/matrix tier used for compositor kernels.
pub fn detected_cpu_isa() -> &'static str {
    disc_os_ffi::simd::detected_cpu_isa()
}

/// Complete runtime-discovered CPU vector, matrix, cache, and NUMA topology.
pub fn cpu_vector_matrix_caps() -> &'static disc_os_ffi::simd::CpuVectorMatrixCaps {
    disc_os_ffi::simd::cpu_vector_matrix_caps()
}

/// Quantize a normalized `f32` RGBA span to 8-bit RGBA or BGRA bytes using
/// runtime-dispatched SIMD when enabled, with bit-exact scalar equivalence.
pub fn quantize_rgba_f32_to_u8_span(src: &[Pixel], dst: &mut [[u8; 4]], bgra: bool) -> &'static str {
    disc_os_ffi::simd::quantize_rgba_f32_to_u8_span(src, dst, bgra)
}

#[cfg(test)]
fn quantize_f32_to_u8_scalar(src: &[Pixel], dst: &mut [[u8; 4]], bgra: bool) {
    disc_os_ffi::simd::quantize_f32_to_u8_scalar(src, dst, bgra)
}

/// Quantize a normalized `f32` RGBA span to 16-bit RGBA `[0..=65535]` samples
/// using runtime-dispatched SIMD when enabled.
pub fn quantize_rgba_f32_to_u16_span(src: &[Pixel], dst: &mut [[u16; 4]]) -> &'static str {
    disc_os_ffi::simd::quantize_rgba_f32_to_u16_span(src, dst)
}

#[cfg(test)]
fn quantize_f32_to_u16_scalar(src: &[Pixel], dst: &mut [[u16; 4]]) {
    disc_os_ffi::simd::quantize_f32_to_u16_scalar(src, dst)
}

/// Porter-Duff Source-Over (`BlendMode::Normal`) pixel blend using SIMD 4-lane
/// vector arithmetic on `[f32; 4]`, returning the kernel tier actually executed.
#[inline]
fn blend_normal_pixel(dst: &mut Pixel, src: Pixel, opacity: f32) -> &'static str {
    disc_os_ffi::simd::blend_normal_pixel_tier(dst, src, opacity)
}

fn simd_tier_rank(tier: &str) -> u8 {
    match tier {
        "scalar" => 0,
        "sse2" => 1,
        "sse4.1" | "neon" => 2,
        "avx2" => 3,
        "avx2+fma" | "sve" => 4,
        "sve2" => 5,
        "avx512f" => 6,
        "sme" => 7,
        "sme2" => 8,
        "amx-bf16" => 9,
        _ => 1,
    }
}

/// Apply an affine 4x4 RGBA color matrix using runtime-dispatched matrix/SIMD
/// kernels (AMX-BF16 / SME / SME2 / AVX-512F / AVX2+FMA / SSE2 / NEON / scalar).
pub fn apply_color_matrix_4x4_span(
    pixels: &mut [Pixel],
    matrix: &[[f32; 4]; 4],
    bias: [f32; 4],
    require_exact_f32: bool,
) -> &'static str {
    disc_os_ffi::simd::apply_color_matrix_4x4_span(pixels, matrix, bias, require_exact_f32)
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
    pub coherency_domain: &'static str,
    pub numeric_formats: Vec<&'static str>,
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
            "coherency_domain": self.coherency_domain,
            "numeric_formats": self.numeric_formats,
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
    pub simd_used: bool,
    pub cpu_isa: &'static str,
    pub available_cpu_isa: &'static str,
    pub simd_kernel_used: Option<&'static str>,
    pub matrix_kernel_used: Option<&'static str>,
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
        let caps = cpu_vector_matrix_caps();
        json!({
            "engine": self.engine,
            "requested_accelerator": self.requested_accelerator,
            "simd_used": self.simd_used,
            "cpu_isa": self.cpu_isa,
            "available_cpu_isa": self.available_cpu_isa,
            "simd_kernel_used": self.simd_kernel_used,
            "matrix_kernel_used": self.matrix_kernel_used,
            "cpu_topology": {
                "arch": caps.arch,
                "tier": caps.tier,
                "vector_bits": caps.vector_bits,
                "matrix_unit": caps.matrix_unit,
                "matrix_hw_present": caps.matrix_hw_present,
                "matrix_os_enabled": caps.matrix_os_enabled,
                "matrix_tile_bytes": caps.matrix_tile_bytes,
                "sve_vl_bytes": caps.sve_vl_bytes,
                "sme_svl_bytes": caps.sme_svl_bytes,
                "cache_line_bytes": caps.cache_line_bytes,
                "numa_nodes": caps.numa_nodes,
                "features": caps.features,
            },
            "workers": self.workers,
            "worker_budget": self.worker_budget,
            "precision": self.precision,
            "canvas_bytes": self.canvas_bytes,
            "device_transfer_bytes": self.device_transfer_bytes,
            "residency": {
                "unified_memory": self.unified_memory,
                "coherency_domain": if self.unified_memory { "coherent_unified" } else { "host_discrete" },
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
    let mut memory = memory_budget::measure_system();
    let caps = cpu_vector_matrix_caps();
    let cached = disc_os_ffi::compute::cached_probe();
    let os_accels = disc_os_ffi::accel::accelerators();
    memory_budget::measure_accelerators_from(&mut memory, &os_accels);
    let unified = memory.unified && cached.as_ref().is_none_or(|probe| {
        probe.devices.iter().all(|device| device.unified)
    });
    let mut cpu_formats = vec!["f32", "u16", "u8"];
    if caps.matrix_os_enabled {
        cpu_formats.push("bf16");
        cpu_formats.push("i8");
    }
    let mut out = vec![DiscoveredDevice {
        id: "cpu".into(),
        name: format!(
            "CPU ({} cores, {} NUMA, {}, matrix={})",
            memory_budget::host_cpu_cores(),
            caps.numa_nodes,
            caps.tier,
            caps.matrix_unit
        ),
        backend: "cpu".into(),
        available: true,
        verified: true,
        dedicated_bytes: None,
        shared_bytes: (memory.system_total > 0).then_some(memory.system_total),
        unified,
        coherency_domain: if unified { "coherent_unified" } else { "cpu_cache_coherent" },
        numeric_formats: cpu_formats,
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
            let is_unified = dev.unified;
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
                    coherency_domain: if is_unified { "coherent_unified" } else { "unconfirmed_or_discrete" },
                    numeric_formats: if dev.backend == "npu" {
                        vec!["f16", "i8"]
                    } else {
                        vec!["f32", "f16", "u8"]
                    },
                });
            }
        }
    }
    for acc in os_accels {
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
                coherency_domain: if acc.unified { "coherent_unified" } else { "unconfirmed_or_discrete" },
                numeric_formats: if backend == "npu" {
                    vec!["f16", "i8"]
                } else {
                    vec!["f32", "f16", "u8"]
                },
            });
        }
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
    simd_kernel_used: Option<&'static str>,
    matrix_kernel_used: Option<&'static str>,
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

    fn record_simd(&self, isa: &'static str) {
        if isa != "scalar" {
            self.simd_used.store(true, Ordering::Relaxed);
            if let Ok(mut guard) = self.telemetry.lock() {
                let replace = guard
                    .simd_kernel_used
                    .is_none_or(|prev| simd_tier_rank(isa) > simd_tier_rank(prev));
                if replace {
                    guard.simd_kernel_used = Some(isa);
                }
            }
        }
    }

    fn record_matrix_kernel(&self, tier: &'static str) {
        self.record_simd(tier);
        if let Ok(mut guard) = self.telemetry.lock() {
            let replace = guard
                .matrix_kernel_used
                .is_none_or(|prev| simd_tier_rank(tier) > simd_tier_rank(prev));
            if replace {
                guard.matrix_kernel_used = Some(tier);
            }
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
                executed: "cpu".into(),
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
                    let unified = d.unified;
                    (false, format!("gpu:{}", d.id), d.name.clone(), unified)
                })
            } else {
                None
            }
        };
        let pick_npu = |exact: Option<&str>| {
            if !require_f32_precision && report.npu.is_ok() {
                find_dev("npu", exact).map(|d| {
                    let unified = d.unified;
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
        let (mut devices, host_unified) = discover_compute_devices();
        let guard = self.telemetry.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref probe) = guard.probed_report {
            for dev in &probe.devices {
                let full_id = format!("{}:{}", dev.backend, dev.id);
                let verified = match dev.backend.as_str() {
                    "npu" => probe.npu.is_ok(),
                    "gpu" => probe.gpu.is_ok(),
                    _ => false,
                };
                let is_unified = dev.unified;
                if let Some(existing) = devices.iter_mut().find(|d| d.id == full_id) {
                    existing.unified = is_unified;
                    existing.coherency_domain = if is_unified { "coherent_unified" } else { "unconfirmed_or_discrete" };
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
                        coherency_domain: if is_unified {
                            "coherent_unified"
                        } else {
                            "unconfirmed_or_discrete"
                        },
                        numeric_formats: if dev.backend == "npu" {
                            vec!["f16", "i8"]
                        } else {
                            vec!["f32", "f16", "u8"]
                        },
                    });
                }
            }
        }

        let available_cpu_isa = detected_cpu_isa();
        let simd_used = self.simd_used.load(Ordering::Relaxed);
        let simd_kernel_used = if simd_used {
            guard.simd_kernel_used
        } else {
            None
        };
        let cpu_isa = simd_kernel_used.unwrap_or("scalar");
        // A shared adapter does not make a separate discrete execution free.
        let unified = if guard.executions.is_empty() {
            host_unified && devices.iter().all(|device| device.unified)
        } else {
            guard.executions.iter().all(|exec| {
                devices.iter().any(|d| d.id == exec.device && d.unified)
            })
        };
        let has_gpu_exec = guard.executions.iter().any(|e| e.backend == "gpu");
        let has_npu_exec = guard.executions.iter().any(|e| e.backend == "npu");
        let engine: String = match (has_gpu_exec, has_npu_exec) {
            (true, true) => "mixed".to_string(),
            (true, false) => "gpu".to_string(),
            (false, true) => "npu".to_string(),
            (false, false) => {
                if simd_used {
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
            simd_used,
            cpu_isa,
            available_cpu_isa,
            simd_kernel_used,
            matrix_kernel_used: guard.matrix_kernel_used,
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

    /// Partition `data` into disjoint slices across bounded multicore workers
    /// using safe `split_at_mut`, calling `f(start_index, slice)` in parallel.
    pub fn tiles_slices<T: Send>(
        &self,
        data: &mut [T],
        chunk_len: usize,
        f: impl Fn(usize, &mut [T]) + Sync,
    ) -> R<()> {
        self.check()?;
        if data.is_empty() {
            return Ok(());
        }
        let chunk_len = chunk_len.max(1);
        let pass_started = Instant::now();
        let (_lease, workers) = acquire_worker_lease(self.cores, data.len().div_ceil(chunk_len));
        let helpers = workers.saturating_sub(1);
        let run = |start: usize, slice: &mut [T]| -> R<()> {
            for (c_idx, chunk) in slice.chunks_mut(chunk_len).enumerate() {
                self.check()?;
                f(start + c_idx * chunk_len, chunk);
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

/// A pixel buffer paired with its live `WorkingSet` reservation so resident
/// memory remains accounted for in the shared ledger for the entire lifetime
/// of the returned buffer or owning frame.
#[derive(Debug)]
pub struct ReservedBuffer<T> {
    data: Vec<T>,
    memory: WorkingSet,
}

impl<T> ReservedBuffer<T> {
    pub fn new(data: Vec<T>, memory: WorkingSet) -> Self {
        Self { data, memory }
    }

    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn reserved_bytes(&self) -> u64 {
        self.memory.bytes()
    }

    /// Transfer ownership of the pixel buffer together with its live
    /// `WorkingSet` reservation to an owning container such as `Frame` or
    /// `Surface` without releasing the reservation.
    pub fn into_parts(self) -> (Vec<T>, WorkingSet) {
        (self.data, self.memory)
    }
}

impl<T> std::ops::Deref for ReservedBuffer<T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<T> std::ops::DerefMut for ReservedBuffer<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

impl<T> AsRef<[T]> for ReservedBuffer<T> {
    fn as_ref(&self) -> &[T] {
        &self.data
    }
}

impl<T: PartialEq> PartialEq for ReservedBuffer<T> {
    fn eq(&self, other: &Self) -> bool {
        self.data == other.data
    }
}

impl<T: Eq> Eq for ReservedBuffer<T> {}

impl<T: PartialEq> PartialEq<[T]> for ReservedBuffer<T> {
    fn eq(&self, other: &[T]) -> bool {
        self.data.as_slice() == other
    }
}

impl<T: PartialEq> PartialEq<Vec<T>> for ReservedBuffer<T> {
    fn eq(&self, other: &Vec<T>) -> bool {
        &self.data == other
    }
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
        let mut memory = WorkingSet::reserve(bytes)?;
        let mut pixels = Vec::new();
        pixels
            .try_reserve_exact(len)
            .map_err(|e| format!("Cannot allocate {bytes} compositor bytes: {e}"))?;
        let actual_bytes = pixels
            .capacity()
            .checked_mul(size_of::<Pixel>())
            .ok_or("Surface byte count overflow")?;
        if actual_bytes > usize::try_from(memory.bytes()).unwrap_or(usize::MAX) {
            memory.grow(actual_bytes - memory.bytes() as usize)?;
        }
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
        let actual_bytes = pixels
            .capacity()
            .checked_mul(size_of::<Pixel>())
            .ok_or("Surface byte count overflow")?;
        let memory = WorkingSet::reserve(actual_bytes)?;
        Ok(Self {
            width,
            height,
            pixels,
            _memory: memory,
        })
    }

    /// Wrap an already-reserved floating-point RGBA pixel buffer into a
    /// `Surface` by transferring its live `WorkingSet` lease directly without
    /// releasing or double-reserving the budget.
    pub fn from_reserved_pixels(
        work: &Render,
        width: u32,
        height: u32,
        pixels: ReservedBuffer<Pixel>,
    ) -> R<Self> {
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
        let (data, mut memory) = pixels.into_parts();
        let actual_bytes = data
            .capacity()
            .checked_mul(size_of::<Pixel>())
            .ok_or("Surface byte count overflow")?;
        let target_bytes = bytes.max(actual_bytes);
        if (memory.bytes() as usize) < target_bytes {
            memory.grow(target_bytes - memory.bytes() as usize)?;
        } else {
            memory.shrink_to(target_bytes);
        }
        Ok(Self {
            width,
            height,
            pixels: data,
            _memory: memory,
        })
    }

    /// Clone this surface after reserving its working-set memory up front.
    pub fn try_clone(&self, work: &Render) -> R<Self> {
        work.check()?;
        let len = self.pixels.len();
        let bytes = len
            .checked_mul(size_of::<Pixel>())
            .ok_or("Surface byte count overflow")?;
        let memory = WorkingSet::reserve(bytes)?;
        let mut pixels = Vec::new();
        pixels
            .try_reserve_exact(len)
            .map_err(|e| format!("Cannot allocate {bytes} compositor bytes: {e}"))?;
        for chunk in self.pixels.chunks(65536) {
            work.check()?;
            pixels.extend_from_slice(chunk);
        }
        Ok(Self {
            width: self.width,
            height: self.height,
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
    /// using runtime-dispatched SIMD across bounded CPU workers. The returned
    /// buffer keeps its `WorkingSet` reservation alive until dropped or
    /// transferred into an owning frame.
    pub fn rgba16(&self, work: &Render) -> R<ReservedBuffer<[u16; 4]>> {
        let len = self.pixels.len();
        let bytes = len
            .checked_mul(size_of::<[u16; 4]>())
            .ok_or("16-bit frame byte count overflow")?;
        let mut memory = WorkingSet::reserve(bytes)?;
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|e| format!("Cannot allocate 16-bit output frame: {e}"))?;
        let actual_bytes = out
            .capacity()
            .checked_mul(size_of::<[u16; 4]>())
            .ok_or("16-bit frame byte count overflow")?;
        if actual_bytes > usize::try_from(memory.bytes()).unwrap_or(usize::MAX) {
            memory.grow(actual_bytes - memory.bytes() as usize)?;
        }
        out.resize(len, [0u16; 4]);
        let used = Mutex::new("scalar");
        let src = &self.pixels;
        work.tiles_slices(&mut out, 256, |start, dst_slice| {
            let end = start + dst_slice.len();
            let tier = quantize_rgba_f32_to_u16_span(&src[start..end], dst_slice);
            if tier != "scalar" {
                if let Ok(mut g) = used.lock() {
                    if simd_tier_rank(tier) > simd_tier_rank(*g) {
                        *g = tier;
                    }
                }
            }
        })?;
        work.record_simd(*used.lock().unwrap_or_else(|e| e.into_inner()));
        Ok(ReservedBuffer::new(out, memory))
    }

    pub fn bytes(&self, work: &Render, bgra: bool) -> R<ReservedBuffer<u8>> {
        let len = self
            .pixels
            .len()
            .checked_mul(4)
            .ok_or("Image byte count overflow")?;
        let mut memory = WorkingSet::reserve(len)?;
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|e| format!("Cannot allocate output frame: {e}"))?;
        let actual_bytes = out.capacity();
        if actual_bytes > usize::try_from(memory.bytes()).unwrap_or(usize::MAX) {
            memory.grow(actual_bytes - memory.bytes() as usize)?;
        }
        out.resize(len, 0);
        let used = Mutex::new("scalar");
        let src = &self.pixels;
        let (dst_pixels, remainder) = out.as_chunks_mut::<4>();
        debug_assert!(remainder.is_empty());
        work.tiles_slices(dst_pixels, 256, |px_start, dst_slice| {
            let tier = quantize_rgba_f32_to_u8_span(
                &src[px_start..px_start + dst_slice.len()],
                dst_slice,
                bgra,
            );
            if tier != "scalar" {
                if let Ok(mut g) = used.lock() {
                    if simd_tier_rank(tier) > simd_tier_rank(*g) {
                        *g = tier;
                    }
                }
            }
        })?;
        work.record_simd(*used.lock().unwrap_or_else(|e| e.into_inner()));
        Ok(ReservedBuffer::new(out, memory))
    }

    /// Apply a 4x4 affine RGB color matrix across bounded multicore CPU workers
    /// using runtime-dispatched matrix/vector units (AMX / SME / AVX-512 / AVX2 / NEON).
    pub fn apply_color_matrix(
        &mut self,
        work: &Render,
        matrix: &[[f32; 4]; 4],
        bias: [f32; 4],
    ) -> R<&'static str> {
        let exact = work.high_precision_output;
        let used = Mutex::new("scalar");
        work.tiles_slices(&mut self.pixels, 256, |_, slice| {
            let tier = apply_color_matrix_4x4_span(slice, matrix, bias, exact);
            if let Ok(mut g) = used.lock() {
                if simd_tier_rank(tier) > simd_tier_rank(*g) {
                    *g = tier;
                }
            }
        })?;
        let tier = *used.lock().unwrap_or_else(|e| e.into_inner());
        work.record_matrix_kernel(tier);
        Ok(tier)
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
                    if unified { 0 } else { ((src_plane_len + dst_plane_len) * size_of::<f32>()) as u64 },
                );
                Ok(Some(out))
            }
            Err(err) => {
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
                    transfer_bytes,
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
                Filter::ColorCorrection {
                    brightness,
                    contrast,
                    saturation,
                    gamma,
                    hue_degrees,
                } if brightness == 0.0
                    && contrast == 1.0
                    && (gamma - 1.0).abs() < 1e-6
                    && hue_degrees % 360.0 == 0.0 =>
                {
                    // Pure Rec.709 saturation matrix: executes directly on R20
                    // matrix/vector kernels (AMX / SME / AVX-512 / AVX2 / NEON).
                    let inv = 1.0 - saturation;
                    let (lr, lg, lb) = (0.2126 * inv, 0.7152 * inv, 0.0722 * inv);
                    let matrix = [
                        [lr + saturation, lg, lb, 0.0],
                        [lr, lg + saturation, lb, 0.0],
                        [lr, lg, lb + saturation, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ];
                    self.apply_color_matrix(work, &matrix, [0.0; 4])?;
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
        // Track whether a SIMD blend kernel actually ran on at least one pixel:
        // 0 = none/scalar, 1 = sse2, 2 = neon.
        let blend_simd = AtomicU8::new(0);
        work.tiles(&mut self.pixels, |i, dst| {
            let sx = (i % width) as i64 - x;
            let sy = (i / width) as i64 - y;
            if sx < 0 || sy < 0 || sx >= src.width as i64 || sy >= src.height as i64 {
                return;
            }
            let p = src.at(sx as usize, sy as usize);
            if mode == BlendMode::Normal {
                match blend_normal_pixel(dst, p, opacity) {
                    "sse2" => {
                        blend_simd.store(1, Ordering::Relaxed);
                    }
                    "neon" => {
                        blend_simd.store(2, Ordering::Relaxed);
                    }
                    _ => {}
                }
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
        })?;
        match blend_simd.load(Ordering::Relaxed) {
            1 => work.record_simd("sse2"),
            2 => work.record_simd("neon"),
            _ => {}
        }
        Ok(())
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
        let _shared_lock = crate::memory_budget::TEST_SHARED_BUDGET_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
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
        let _shared_lock = crate::memory_budget::TEST_SHARED_BUDGET_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _guard = TEST_BUDGET_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let render = Render::with_options(None, Some("cpu"), Some(2), false, false);
        let mut surface = Surface::new(&render, 32, 32, [0.3, 0.5, 0.7, 1.0]).unwrap();
        surface
            .filters(&render, &[Filter::Sharpen { amount: 0.25 }])
            .unwrap();
        let report = render.compute_report(std::mem::size_of_val(surface.pixels.as_slice()));
        let doc = report.to_json();
        assert_eq!(
            doc["engine"], "cpu",
            "scalar sharpen with no SIMD kernel must report engine=cpu, got: {doc}"
        );
        assert_eq!(doc["simd_used"], false);
        assert_eq!(doc["cpu_isa"], "scalar");
        assert_eq!(doc["available_cpu_isa"], detected_cpu_isa());
        assert!(doc["simd_kernel_used"].is_null());
        let (devices, unified) = discover_compute_devices();
        assert_eq!(unified, memory_budget::measure().unified && devices.iter().skip(1).all(|d| d.unified));
        assert_eq!(devices[0].unified, unified);
        assert_eq!(doc["residency"]["unified_memory"], unified);
        assert_eq!(doc["residency"]["counted_once"], unified);
        assert_eq!(doc["requested_accelerator"], "cpu");
        assert_eq!(doc["worker_budget"], 2);
        assert!(doc["devices_discovered"].as_array().unwrap().iter().any(|d| d["id"] == "cpu"));
        assert!(doc["device_executions"].as_array().unwrap().is_empty());
        let fallbacks = doc["fallbacks"].as_array().unwrap();
        assert!(!fallbacks.is_empty());
        assert_eq!(fallbacks[0]["executed"], "cpu");
        assert_eq!(doc["residency"]["system_bytes"].as_u64(), Some(32 * 32 * 16));
    }

    #[test]
    fn compute_report_distinguishes_recorded_simd_execution_from_available_isa() {
        let _shared_lock = crate::memory_budget::TEST_SHARED_BUDGET_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _guard = TEST_BUDGET_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let host_isa = detected_cpu_isa();

        // 1. Scalar-only render (no SIMD kernel executes):
        //    opaque Normal blend copies directly, Multiply uses scalar channel math,
        //    and Sharpen runs the scalar 3x3 filter. Even on SIMD-capable CPUs,
        //    engine must be "cpu", simd_used must be false, executed cpu_isa must be
        //    "scalar", and available_cpu_isa must report the host ISA separately.
        let scalar_render = Render::with_options(None, Some("cpu"), Some(2), false, false);
        let mut base = Surface::new(&scalar_render, 32, 32, [0.2, 0.4, 0.6, 1.0]).unwrap();
        let opaque_top = Surface::new(&scalar_render, 16, 16, [0.8, 0.2, 0.1, 1.0]).unwrap();
        base.blend(&scalar_render, &opaque_top, 0, 0, BlendMode::Normal, 1.0)
            .unwrap();
        base.blend(&scalar_render, &opaque_top, 8, 8, BlendMode::Multiply, 0.5)
            .unwrap();
        base.filters(&scalar_render, &[Filter::Sharpen { amount: 0.3 }])
            .unwrap();
        let scalar_report =
            scalar_render.compute_report(std::mem::size_of_val(base.pixels.as_slice()));
        let scalar_doc = scalar_report.to_json();
        assert_eq!(scalar_report.engine, "cpu");
        assert!(!scalar_report.simd_used);
        assert_eq!(scalar_report.cpu_isa, "scalar");
        assert_eq!(scalar_report.available_cpu_isa, host_isa);
        assert_eq!(scalar_report.simd_kernel_used, None);
        assert_eq!(scalar_doc["engine"], "cpu");
        assert_eq!(scalar_doc["simd_used"], false);
        assert_eq!(scalar_doc["cpu_isa"], "scalar");
        assert_eq!(scalar_doc["available_cpu_isa"], host_isa);
        assert!(scalar_doc["simd_kernel_used"].is_null());
        for fb in scalar_doc["fallbacks"].as_array().unwrap() {
            assert_eq!(fb["executed"], "cpu", "scalar fallback must report cpu: {fb}");
        }

        // 2. Semi-transparent Normal blend actually executes the SIMD blend kernel
        //    (SSE2 on x86_64, NEON on aarch64) when supported by the host CPU.
        let blend_render = Render::with_options(None, Some("cpu"), Some(2), false, false);
        let mut blend_base = Surface::new(&blend_render, 32, 32, [0.2, 0.4, 0.6, 1.0]).unwrap();
        let trans_top = Surface::new(&blend_render, 16, 16, [0.9, 0.1, 0.3, 0.5]).unwrap();
        blend_base
            .blend(&blend_render, &trans_top, 4, 4, BlendMode::Normal, 0.5)
            .unwrap();
        let blend_report =
            blend_render.compute_report(std::mem::size_of_val(blend_base.pixels.as_slice()));
        assert_eq!(blend_report.available_cpu_isa, host_isa);
        if host_isa != "scalar" {
            assert_eq!(blend_report.engine, "cpu_simd");
            assert!(blend_report.simd_used);
            assert_ne!(blend_report.cpu_isa, "scalar");
            assert_eq!(blend_report.simd_kernel_used, Some(blend_report.cpu_isa));
        } else {
            assert_eq!(blend_report.engine, "cpu");
            assert!(!blend_report.simd_used);
            assert_eq!(blend_report.cpu_isa, "scalar");
            assert_eq!(blend_report.simd_kernel_used, None);
        }

        // 3. Quantization-only (bytes/rgba16) reports the tier the quantizer kernel
        //    actually executed (never claiming unused host extensions like avx2+fma or
        //    sse4.1), while keeping available_cpu_isa separate.
        for (w, h) in [(1u32, 1u32), (2u32, 1u32), (32u32, 32u32)] {
            let len = (w * h) as usize;
            #[cfg(target_arch = "x86_64")]
            let expected_quant_tier = if len >= 4 && std::arch::is_x86_feature_detected!("avx512f") {
                "avx512f"
            } else if len >= 2 && std::arch::is_x86_feature_detected!("avx2") {
                "avx2"
            } else if std::arch::is_x86_feature_detected!("sse2") {
                "sse2"
            } else {
                "scalar"
            };
            #[cfg(target_arch = "aarch64")]
            let expected_quant_tier = if std::arch::is_aarch64_feature_detected!("neon") {
                "neon"
            } else {
                "scalar"
            };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let expected_quant_tier = "scalar";

            let q_only_render = Render::with_options(None, Some("cpu"), Some(2), false, false);
            let q_only_surface =
                Surface::new(&q_only_render, w, h, [0.4, 0.6, 0.8, 1.0]).unwrap();
            let _u8_buf = q_only_surface.bytes(&q_only_render, false).unwrap();
            let _u16_buf = q_only_surface.rgba16(&q_only_render).unwrap();
            let q_only_report =
                q_only_render.compute_report(std::mem::size_of_val(q_only_surface.pixels.as_slice()));
            let q_only_doc = q_only_report.to_json();
            assert_eq!(q_only_report.available_cpu_isa, host_isa);
            assert_eq!(q_only_report.cpu_isa, expected_quant_tier, "size={w}x{h}");
            assert_eq!(q_only_doc["available_cpu_isa"], host_isa);
            assert_eq!(q_only_doc["cpu_isa"], expected_quant_tier, "size={w}x{h}");
            assert_ne!(q_only_report.cpu_isa, "avx2+fma", "quantizer does not execute FMA");
            assert_ne!(q_only_report.cpu_isa, "sse4.1", "quantizer does not execute SSE4.1");
            if expected_quant_tier != "scalar" {
                assert_eq!(q_only_report.engine, "cpu_simd");
                assert!(q_only_report.simd_used);
                assert_eq!(q_only_report.simd_kernel_used, Some(expected_quant_tier));
            } else {
                assert_eq!(q_only_report.engine, "cpu");
                assert!(!q_only_report.simd_used);
                assert_eq!(q_only_report.simd_kernel_used, None);
            }
        }

        // 4. Quantization + color matrix records the highest actually executed tier
        //    (e.g. avx2+fma when apply_color_matrix_avx2_fma executes) while still
        //    reporting available_cpu_isa.
        let quant_render = Render::with_options(None, Some("cpu"), Some(2), false, false);
        let mut quant_surface =
            Surface::new(&quant_render, 32, 32, [0.4, 0.6, 0.8, 1.0]).unwrap();
        let _u8_buf = quant_surface.bytes(&quant_render, false).unwrap();
        let _u16_buf = quant_surface.rgba16(&quant_render).unwrap();
        let matrix = [
            [1.1, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.9, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let matrix_tier = quant_surface
            .apply_color_matrix(&quant_render, &matrix, [0.0; 4])
            .unwrap();
        let quant_report =
            quant_render.compute_report(std::mem::size_of_val(quant_surface.pixels.as_slice()));
        let quant_doc = quant_report.to_json();
        assert_eq!(quant_report.available_cpu_isa, host_isa);
        assert_eq!(quant_report.matrix_kernel_used, Some(matrix_tier));
        if host_isa != "scalar" {
            assert_eq!(quant_report.engine, "cpu_simd");
            assert!(quant_report.simd_used);
            assert_ne!(quant_report.cpu_isa, "scalar");
            assert_eq!(quant_doc["engine"], "cpu_simd");
            assert_eq!(quant_doc["simd_used"], true);
            assert_eq!(quant_doc["simd_kernel_used"], quant_report.cpu_isa);
            assert_eq!(quant_doc["available_cpu_isa"], host_isa);
        } else {
            assert_eq!(quant_report.engine, "cpu");
            assert!(!quant_report.simd_used);
            assert_eq!(quant_report.cpu_isa, "scalar");
        }
    }

    #[test]
    fn rgba16_and_bytes_keep_working_set_reserved_until_dropped() {
        use crate::memory_budget::{BudgetConfig, Ceiling, ResourceMode, TEST_SHARED_BUDGET_LOCK};

        let _shared_lock = TEST_SHARED_BUDGET_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _guard = TEST_BUDGET_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = memory_budget::shared_config();
        struct Restore(BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = Restore(prev);

        let baseline = memory_budget::shared_status().resident_system;
        // 32x32 surface: pixels = 16384 B, rgba16 = 8192 B, bytes = 4096 B (total = 28672 B).
        let ceiling = baseline + 30_000;
        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(ceiling),
            reserve: Some(0),
        });

        let render = Render::with_options(None, Some("cpu"), Some(2), false, true);
        let surface = Surface::new(&render, 32, 32, [0.25, 0.5, 0.75, 1.0]).unwrap();
        let rgba16 = surface.rgba16(&render).unwrap();
        let bgra = surface.bytes(&render, true).unwrap();
        assert_eq!(rgba16.reserved_bytes(), 8192);
        assert_eq!(bgra.reserved_bytes(), 4096);
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 16_384 + 8_192 + 4_096
        );

        // Dropping the Surface releases only its f32 canvas; both returned pixel
        // buffers must remain accounted in the shared ledger while alive.
        drop(surface);
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 8_192 + 4_096
        );

        // Remaining headroom is ceiling - (baseline + 12288) = 17712 bytes.
        assert!(
            WorkingSet::reserve(20_000).is_err(),
            "live rgba16 + bytes reservations must constrain subsequent WorkingSet requests"
        );

        drop(rgba16);
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 4_096
        );

        drop(bgra);
        assert_eq!(memory_budget::shared_status().resident_system, baseline);
        assert!(
            WorkingSet::reserve(20_000).is_ok(),
            "dropping returned pixel buffers must restore full headroom"
        );

        // Compositor::render_scene needs canvas (16384) + color layer (16384) = 32768 B peak,
        // and transfers the 4096 B WorkingSet lease into studio_compositor::Frame.
        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(baseline + 40_000),
            reserve: Some(0),
        });
        let mut compositor = crate::studio_compositor::Compositor::new(32, 32);
        let mut sc = crate::studio_compositor::Scene::new("main", "Main");
        sc.add_source(crate::studio_compositor::Source::new(
            "bg",
            "Backdrop",
            crate::studio_compositor::SourceKind::Color,
            crate::studio_compositor::SourceContent::Color(Rgb::new(0.2, 0.4, 0.6)),
        ));
        compositor.add_scene(sc);
        let mut provider = crate::studio_compositor::StaticFrames::new();
        let frame = compositor.render_scene("main", &mut provider).unwrap();
        assert_eq!(frame.reserved_bytes(), 4_096);
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 4_096
        );
        drop(frame);
        assert_eq!(memory_budget::shared_status().resident_system, baseline);

        // YOLO mode remains uncapped even with a 1-byte configured ceiling.
        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(1),
            reserve: Some(0),
        });
        let yolo_surface = Surface::new(&render, 32, 32, [0.5, 0.5, 0.5, 1.0]).unwrap();
        let yolo_16 = yolo_surface.rgba16(&render).unwrap();
        let yolo_8 = yolo_surface.bytes(&render, true).unwrap();
        assert_eq!(yolo_16.len(), 1024);
        assert_eq!(yolo_8.len(), 4096);
    }

    #[test]
    fn cloning_leased_compositor_frame_shares_storage_and_reserves_before_duplicating() {
        use crate::memory_budget::{BudgetConfig, Ceiling, ResourceMode, TEST_SHARED_BUDGET_LOCK};

        let _shared_lock = TEST_SHARED_BUDGET_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _guard = TEST_BUDGET_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = memory_budget::shared_config();
        struct Restore(BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = Restore(prev);

        let baseline = memory_budget::shared_status().resident_system;
        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(baseline + 64 * 1024),
            reserve: Some(0),
        });

        let mut compositor = crate::studio_compositor::Compositor::new(32, 32);
        let mut sc = crate::studio_compositor::Scene::new("main", "Main");
        sc.add_source(crate::studio_compositor::Source::new(
            "bg",
            "Backdrop",
            crate::studio_compositor::SourceKind::Color,
            crate::studio_compositor::SourceContent::Color(Rgb::new(0.2, 0.4, 0.6)),
        ));
        compositor.add_scene(sc);
        let mut provider = crate::studio_compositor::StaticFrames::new();
        let frame = compositor.render_scene("main", &mut provider).unwrap();
        assert_eq!(frame.reserved_bytes(), 4_096);
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 4_096
        );

        // Tighten budget so a second 4096-byte pixel buffer cannot be reserved.
        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(baseline + 5_000),
            reserve: Some(0),
        });

        // Cloning shares immutable backing storage without duplicating pixels.
        let mut shared = frame.clone();
        assert_eq!(shared.data.as_ptr(), frame.data.as_ptr());
        assert!(shared.data.is_shared());
        assert_eq!(shared.reserved_bytes(), 4_096);
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 4_096
        );

        // Explicit duplication and copy-on-write mutation must refuse without
        // creating an unaccounted copy when the second buffer cannot reserve.
        assert!(frame.try_clone_unique().is_err());
        assert!(shared.try_data_mut().is_err());
        assert_eq!(shared.data.as_ptr(), frame.data.as_ptr());
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 4_096
        );

        // Raise budget so independent copies and copy-on-write reserve cleanly.
        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(baseline + 24 * 1024),
            reserve: Some(0),
        });
        let independent = frame.try_clone_unique().unwrap();
        assert_ne!(independent.data.as_ptr(), frame.data.as_ptr());
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 8_192
        );

        let before0 = frame.data[0];
        let dst = shared.try_data_mut().unwrap();
        dst[0] = before0.wrapping_add(1);
        assert_ne!(shared.data.as_ptr(), frame.data.as_ptr());
        assert_eq!(frame.data[0], before0);
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 12_288
        );

        // YOLO mode keeps independent duplication uncapped even with a 1-byte ceiling.
        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(1),
            reserve: Some(0),
        });
        let yolo_copy = frame.try_clone_unique().unwrap();
        assert_ne!(yolo_copy.data.as_ptr(), frame.data.as_ptr());
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 16_384
        );

        drop(yolo_copy);
        drop(frame);
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 8_192
        );
        drop(independent);
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 4_096
        );
        drop(shared);
        assert_eq!(memory_budget::shared_status().resident_system, baseline);
    }
}
