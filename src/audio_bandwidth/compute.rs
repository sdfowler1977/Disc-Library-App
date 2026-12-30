//! Heterogeneous compute discovery, eligibility measurement, GPU batched
//! STFT/ISTFT dispatch, and deterministic multicore CPU SIMD fallback (R20).

use crate::{
    accelerator,
    memory_budget::BudgetPolicy,
    npu_scheduler::{
        ComputeRequest, ComputeRouter, Engine, QuantizationDescriptor, TensorShape, TensorSpec,
    },
};
use disc_os_ffi::accel::{Accelerator as OsAccelerator, Kind as OsKind};
use serde_json::{json, Value};
use std::{
    f64::consts::TAU,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Mutex,
    },
    time::Instant,
};

/// Discovered OS accelerator fact recorded without inventing unmeasured data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct DiscoveredAccelerator {
    pub id: String,
    pub kind: &'static str,
    pub name: String,
    pub unified: bool,
    pub dedicated_bytes: u64,
    pub shared_bytes: u64,
    pub available: bool,
}

/// Measured eligibility and routing plan for one audio bandwidth operation.
#[derive(Clone, Debug)]
pub(super) struct ComputePlan {
    pub policy: String,
    pub discovered: Vec<DiscoveredAccelerator>,
    pub eligible: bool,
    pub use_gpu: bool,
    pub planned_backend: &'static str,
    pub planned_device: String,
    pub precision: &'static str,
    pub working_set_bytes: u64,
    pub max_batch: usize,
    pub fallback_reason: Option<String>,
}

/// Precomputed real-to-complex DFT and complex-to-real IDFT basis matrices
/// dispatched via `disc_os_ffi::compute::matmul_gpu` on verified GPUs.
pub(super) struct GpuDftBasis {
    n: usize,
    half: usize,
    /// `[2 * half, n]` row-major: rows `0..half` are cosine, `half..2*half` are `-sine`.
    w_fwd: Vec<f32>,
    /// `[n, 2 * half]` row-major: inverse Hermitian-symmetric real DFT matrix.
    w_inv: Vec<f32>,
}

impl GpuDftBasis {
    pub(super) fn new(n: usize) -> Self {
        let half = n / 2 + 1;
        let mut w_fwd = vec![0.0f32; 2 * half * n];
        let mut w_inv = vec![0.0f32; n * 2 * half];
        let inv_n = 1.0 / n as f64;
        for k in 0..half {
            let scale = if k == 0 || k == n / 2 {
                inv_n
            } else {
                2.0 * inv_n
            };
            for j in 0..n {
                let angle = TAU * (k as f64) * (j as f64) * inv_n;
                let (s, c) = angle.sin_cos();
                w_fwd[k * n + j] = c as f32;
                w_fwd[(half + k) * n + j] = (-s) as f32;
                w_inv[j * (2 * half) + k] = (scale * c) as f32;
                w_inv[j * (2 * half) + (half + k)] = (-scale * s) as f32;
            }
        }
        Self {
            n,
            half,
            w_fwd,
            w_inv,
        }
    }

    pub(super) fn basis_bytes(&self) -> u64 {
        ((self.w_fwd.len() + self.w_inv.len()) * std::mem::size_of::<f32>()) as u64
    }

    #[cfg(test)]
    pub(super) fn forward_cpu_reference(&self, frames_col_major: &[f32], batch: usize) -> Vec<f32> {
        matmul_f32_reference(&self.w_fwd, frames_col_major, 2 * self.half, self.n, batch)
    }

    #[cfg(test)]
    pub(super) fn inverse_cpu_reference(&self, spec_col_major: &[f32], batch: usize) -> Vec<f32> {
        matmul_f32_reference(&self.w_inv, spec_col_major, self.n, 2 * self.half, batch)
    }
}

#[cfg(test)]
fn matmul_f32_reference(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut sum = 0.0f64;
            for idx in 0..k {
                sum += f64::from(a[row * k + idx]) * f64::from(b[idx * n + col]);
            }
            out[row * n + col] = sum as f32;
        }
    }
    out
}

/// Live per-operation compute session tracking actual measured execution,
/// device transfers, residency, and runtime fallbacks.
pub(super) struct ComputeSession {
    plan: ComputePlan,
    basis: Option<GpuDftBasis>,
    gpu_active: AtomicBool,
    gpu_batches: AtomicUsize,
    cpu_batches: AtomicUsize,
    transfer_bytes: AtomicU64,
    peak_residency_bytes: AtomicU64,
    runtime_fallback: Mutex<Option<String>>,
    started: Instant,
}

impl ComputeSession {
    /// Discover OS accelerators, measure workload eligibility against the R16
    /// budget policy and precision requirement, and prepare optional GPU STFT
    /// basis matrices when an eligible verified GPU is admitted.
    pub(super) fn discover(
        fft_size: usize,
        gpu_fft_threshold: usize,
        gpu_batch_frames: usize,
        requires_f64: bool,
        budget_policy: BudgetPolicy,
    ) -> Self {
        let policy = accelerator::options().accelerator;
        let os_accels = disc_os_ffi::accel::accelerators();
        let probe_result = if policy == "cpu" || requires_f64 {
            None
        } else {
            // Respects CUDA_VISIBLE_DEVICES="" / -1 before opening any driver.
            Some(disc_os_ffi::compute::probe())
        };
        let gpu_driver_status = match &probe_result {
            Some(report) => report.gpu.clone(),
            None => Err("accelerator probe skipped".into()),
        };
        // Windows reaches GPU matrix dispatch through the same CUDA driver
        // API as Linux; nvcuda.dll exports the identical driver symbols.
        let gpu_matmul_supported = cfg!(any(target_os = "linux", windows));
        let plan = plan_compute_from_inventory(
            &policy,
            &os_accels,
            &gpu_driver_status,
            gpu_matmul_supported,
            fft_size,
            gpu_fft_threshold,
            gpu_batch_frames,
            requires_f64,
            budget_policy,
        );
        let basis = plan.use_gpu.then(|| GpuDftBasis::new(fft_size));
        Self {
            gpu_active: AtomicBool::new(basis.is_some()),
            plan,
            basis,
            gpu_batches: AtomicUsize::new(0),
            cpu_batches: AtomicUsize::new(0),
            transfer_bytes: AtomicU64::new(0),
            peak_residency_bytes: AtomicU64::new(0),
            runtime_fallback: Mutex::new(None),
            started: Instant::now(),
        }
    }

    pub(super) fn gpu_enabled(&self) -> bool {
        self.basis.is_some() && self.gpu_active.load(Ordering::Acquire)
    }

    pub(super) fn max_batch(&self) -> usize {
        self.plan.max_batch
    }

    pub(super) fn record_cpu_batch(&self) {
        self.cpu_batches.fetch_add(1, Ordering::Relaxed);
    }

    /// Execute a batched forward real-to-complex DFT on the verified GPU.
    /// On any device error or non-finite readback, retires the GPU for this
    /// operation, records the exact fallback reason, and returns `None` so the
    /// caller runs the deterministic multicore CPU SIMD FFT instead.
    pub(super) fn try_gpu_forward(
        &self,
        frames_col_major: &[f32],
        batch: usize,
    ) -> Option<Vec<f32>> {
        if !self.gpu_enabled() || batch == 0 {
            return None;
        }
        let basis = self.basis.as_ref()?;
        let expected_len = 2 * basis.half * batch;
        let transfer = ((basis.w_fwd.len() + frames_col_major.len() + expected_len)
            * std::mem::size_of::<f32>()) as u64;
        let residency = basis.basis_bytes().saturating_add(
            ((frames_col_major.len() + expected_len) * std::mem::size_of::<f32>()) as u64,
        );
        match disc_os_ffi::compute::matmul_gpu(
            &basis.w_fwd,
            frames_col_major,
            2 * basis.half,
            basis.n,
            batch,
        ) {
            Ok(out) if out.len() == expected_len && out.iter().all(|v| v.is_finite()) => {
                self.gpu_batches.fetch_add(1, Ordering::Relaxed);
                self.transfer_bytes.fetch_add(transfer, Ordering::Relaxed);
                self.peak_residency_bytes
                    .fetch_max(residency, Ordering::Relaxed);
                Some(out)
            }
            Ok(_) => {
                self.retire_gpu("GPU forward STFT returned invalid or non-finite output; deterministic CPU fallback");
                None
            }
            Err(err) => {
                self.retire_gpu(&format!(
                    "GPU forward STFT failed ({err}); deterministic CPU fallback"
                ));
                None
            }
        }
    }

    /// Execute a batched inverse Hermitian-symmetric DFT on the verified GPU,
    /// falling back deterministically to CPU on any device error.
    pub(super) fn try_gpu_inverse(&self, spec_col_major: &[f32], batch: usize) -> Option<Vec<f32>> {
        if !self.gpu_enabled() || batch == 0 {
            return None;
        }
        let basis = self.basis.as_ref()?;
        let expected_len = basis.n * batch;
        let transfer = ((basis.w_inv.len() + spec_col_major.len() + expected_len)
            * std::mem::size_of::<f32>()) as u64;
        let residency = basis.basis_bytes().saturating_add(
            ((spec_col_major.len() + expected_len) * std::mem::size_of::<f32>()) as u64,
        );
        match disc_os_ffi::compute::matmul_gpu(
            &basis.w_inv,
            spec_col_major,
            basis.n,
            2 * basis.half,
            batch,
        ) {
            Ok(out) if out.len() == expected_len && out.iter().all(|v| v.is_finite()) => {
                self.gpu_batches.fetch_add(1, Ordering::Relaxed);
                self.transfer_bytes.fetch_add(transfer, Ordering::Relaxed);
                self.peak_residency_bytes
                    .fetch_max(residency, Ordering::Relaxed);
                Some(out)
            }
            Ok(_) => {
                self.retire_gpu("GPU inverse STFT returned invalid or non-finite output; deterministic CPU fallback");
                None
            }
            Err(err) => {
                self.retire_gpu(&format!(
                    "GPU inverse STFT failed ({err}); deterministic CPU fallback"
                ));
                None
            }
        }
    }

    fn retire_gpu(&self, reason: &str) {
        self.gpu_active.store(false, Ordering::Release);
        let mut guard = self
            .runtime_fallback
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.is_none() {
            *guard = Some(reason.to_owned());
        }
    }

    /// Build the truthful execution receipt distinguishing advertised
    /// capability from actual measured execution.
    pub(super) fn receipt(&self, fft_isa: &'static str) -> Value {
        let gpu_batches = self.gpu_batches.load(Ordering::Relaxed);
        let cpu_batches = self.cpu_batches.load(Ordering::Relaxed);
        let transfer_bytes = self.transfer_bytes.load(Ordering::Relaxed);
        let residency_bytes = self.peak_residency_bytes.load(Ordering::Relaxed);
        let runtime_fallback = self
            .runtime_fallback
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        let actual_backend = if gpu_batches > 0 && cpu_batches == 0 {
            "gpu"
        } else if gpu_batches > 0 {
            "hybrid_gpu_cpu"
        } else {
            "multicore_cpu"
        };
        let actual_device = if gpu_batches > 0 {
            self.plan.planned_device.clone()
        } else {
            "CPU".to_owned()
        };
        let actual_precision = if gpu_batches > 0 && cpu_batches == 0 {
            "f32"
        } else {
            self.plan.precision
        };
        let fallback_reason = runtime_fallback.or_else(|| self.plan.fallback_reason.clone());
        let discovered: Vec<Value> = self
            .plan
            .discovered
            .iter()
            .map(|d| {
                json!({
                    "id": d.id,
                    "kind": d.kind,
                    "name": d.name,
                    "unified": d.unified,
                    "dedicated_bytes": d.dedicated_bytes,
                    "shared_bytes": d.shared_bytes,
                    "available": d.available,
                })
            })
            .collect();
        json!({
            "backend": actual_backend,
            "device": actual_device,
            "planned_backend": self.plan.planned_backend,
            "fft_isa": fft_isa,
            "policy": self.plan.policy,
            "discovered_accelerators": discovered,
            "eligible": self.plan.eligible,
            "gpu_batches_executed": gpu_batches,
            "cpu_batches_executed": cpu_batches,
            "transfer_bytes": transfer_bytes,
            "residency_bytes": residency_bytes,
            "working_set_bytes": self.plan.working_set_bytes,
            "max_batch": self.plan.max_batch,
            "precision": actual_precision,
            "elapsed_ms": self.started.elapsed().as_secs_f64() * 1000.0,
            "fallback_reason": fallback_reason,
        })
    }
}

/// Pure eligibility and routing planner over OS accelerator inventory,
/// driver verification status, R16 budget policy, and precision requirement.
pub(super) fn plan_compute_from_inventory(
    policy: &str,
    os_accels: &[OsAccelerator],
    gpu_driver_status: &Result<String, String>,
    gpu_matmul_supported: bool,
    fft_size: usize,
    gpu_fft_threshold: usize,
    gpu_batch_frames: usize,
    requires_f64: bool,
    budget_policy: BudgetPolicy,
) -> ComputePlan {
    let half = fft_size / 2 + 1;
    let matrix_bytes = (4u64)
        .saturating_mul(2)
        .saturating_mul(half as u64)
        .saturating_mul(fft_size as u64)
        .saturating_mul(2);
    let per_frame_bytes = (fft_size + 2 * half) as u64 * 4;
    // The planned working set follows the requested batch. Automatic sizing
    // (0) leaves the batch to the measured budget below, so the pre-routing
    // estimate covers the basis plus a single frame of staging.
    let requested_batch = gpu_batch_frames.max(1);
    let working_set_bytes =
        matrix_bytes.saturating_add(per_frame_bytes.saturating_mul(requested_batch as u64));

    let gpu_verified = gpu_driver_status.is_ok() && gpu_matmul_supported;
    let discovered: Vec<DiscoveredAccelerator> = os_accels
        .iter()
        .map(|accel| DiscoveredAccelerator {
            id: accel
                .dispatch_id()
                .unwrap_or_else(|| accel.device.path.clone()),
            kind: accel.device.kind.label(),
            name: accel.device.name.clone(),
            unified: accel.unified,
            dedicated_bytes: accel.device_bytes,
            shared_bytes: accel.shared_bytes,
            available: accel.device.kind == OsKind::Gpu && gpu_verified,
        })
        .collect();

    let cpu_fallback = |reason: String, working_set_bytes: u64| ComputePlan {
        policy: policy.to_owned(),
        discovered: discovered.clone(),
        eligible: false,
        use_gpu: false,
        planned_backend: "multicore_cpu",
        planned_device: "CPU".to_owned(),
        precision: "f64",
        working_set_bytes,
        max_batch: requested_batch,
        fallback_reason: Some(reason),
    };

    if policy == "cpu" {
        return cpu_fallback("accelerator disabled by policy".into(), working_set_bytes);
    }
    if requires_f64 {
        return cpu_fallback(
            "double-precision f64 audio requires CPU f64 FFT".into(),
            working_set_bytes,
        );
    }
    if fft_size > gpu_fft_threshold {
        return cpu_fallback(
            format!(
                "FFT size {fft_size} exceeds GPU matrix-DFT threshold ({gpu_fft_threshold}); using CPU SIMD FFT"
            ),
            working_set_bytes,
        );
    }
    if policy == "npu" || policy.starts_with("npu:") {
        return cpu_fallback(
            "NPU lacks complex STFT matrix operator; deterministic multicore CPU fallback".into(),
            working_set_bytes,
        );
    }

    let router = ComputeRouter::from_os_report(os_accels, budget_policy);
    let preferred = if policy == "gpu" || policy.starts_with("gpu:") {
        Some(Engine::Gpu)
    } else {
        None
    };
    let request = ComputeRequest {
        id: 1,
        // Express the per-frame working set in FP16 tensor elements (2 bytes/element)
        // matching `f32` frame + spectrum staging plus amortized basis share.
        input: TensorSpec::new(
            TensorShape::new(vec![fft_size as u32, 2]),
            QuantizationDescriptor::float16(),
        ),
        output: TensorSpec::new(
            TensorShape::new(vec![(2 * half) as u32, 2]),
            QuantizationDescriptor::float16(),
        ),
        // Zero requests no user ceiling: the router sizes the batch against
        // the measured R16 budget alone. A positive value is honoured up to
        // that budget.
        max_batch: if gpu_batch_frames == 0 {
            u32::MAX
        } else {
            u32::try_from(gpu_batch_frames).unwrap_or(u32::MAX)
        },
        preferred,
    };

    let pin = policy
        .split_once(':')
        .filter(|(backend, _)| *backend == "gpu")
        .map(|_| policy);

    let routed = if let Some(device_pin) = pin {
        router.route_for_device(&request, device_pin)
    } else {
        let mut gpu_route = None;
        for profile in router.devices() {
            if !matches!(
                profile.engine,
                Engine::Gpu | Engine::Graphics | Engine::Vulkan
            ) {
                continue;
            }
            if let Some(id) = profile.device_id.as_deref() {
                if let Ok(decision) = router.route_for_device(&request, id) {
                    if decision.engine != Engine::Cpu {
                        gpu_route = Some(decision);
                        break;
                    }
                }
            }
        }
        match gpu_route {
            Some(decision) => Ok(decision),
            None => router.route(&request),
        }
    };

    let decision = match routed {
        Ok(decision) => decision,
        Err(err) => {
            return cpu_fallback(
                format!(
                    "accelerator budget routing unavailable ({err}); deterministic multicore CPU fallback"
                ),
                working_set_bytes,
            );
        }
    };

    if decision.engine == Engine::Cpu {
        let reason = match gpu_driver_status {
            Err(err) => err.clone(),
            Ok(_) => "no eligible GPU within active R16 resource budget; deterministic multicore CPU fallback".into(),
        };
        return cpu_fallback(reason, working_set_bytes);
    }

    if decision.engine == Engine::Npu {
        return cpu_fallback(
            "NPU lacks complex STFT matrix operator; deterministic multicore CPU fallback".into(),
            working_set_bytes,
        );
    }

    // Size the GPU batch. A user-requested batch is honoured up to the
    // router's measured decision; automatic batches (0) are sized against
    // the device budget the DFT basis matrices leave, with no fixed ceiling.
    let max_batch = usize::try_from(decision.batch).unwrap_or(usize::MAX);
    let max_batch = if decision.budget_bytes > 0 {
        let affordable = decision
            .budget_bytes
            .saturating_sub(matrix_bytes)
            / per_frame_bytes;
        max_batch.min(usize::try_from(affordable).unwrap_or(usize::MAX))
    } else {
        max_batch
    };
    let max_batch = max_batch.max(1);
    let working_set_bytes =
        matrix_bytes.saturating_add(per_frame_bytes.saturating_mul(max_batch as u64));

    // Verify basis + batch working set fits inside the router's measured budget.
    if decision.budget_bytes > 0 && working_set_bytes > decision.budget_bytes {
        return cpu_fallback(
            format!(
                "GPU STFT working set ({working_set_bytes} bytes) exceeds active R16 device budget ({} bytes); deterministic multicore CPU fallback",
                decision.budget_bytes
            ),
            working_set_bytes,
        );
    }

    if !gpu_matmul_supported {
        return cpu_fallback(
            "GPU matmul compute kernel unavailable on this platform; deterministic multicore CPU fallback".into(),
            working_set_bytes,
        );
    }

    match gpu_driver_status {
        Ok(device_name) => ComputePlan {
            policy: policy.to_owned(),
            discovered,
            eligible: true,
            use_gpu: true,
            planned_backend: "gpu",
            planned_device: device_name.clone(),
            precision: "f32",
            working_set_bytes,
            max_batch,
            fallback_reason: None,
        },
        Err(err) => cpu_fallback(err.clone(), working_set_bytes),
    }
}
