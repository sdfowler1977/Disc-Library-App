//! Default accelerator discovery, capability negotiation, and per-stage
//! dispatch for space-time restoration motion estimation and reconstruction,
//! with truthful per-operator receipts and deterministic CPU fallback.

use crate::memory_budget::BudgetLease;
use disc_os_ffi::compute::{self, ResampleKernel};
use std::collections::BTreeMap;
use std::mem::size_of;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// User-selectable compute routing preference for space-time restoration.
/// `Auto` (the default) discovers and schedules all compatible accelerators
/// when policy permits, falling back truthfully to multicore CPU per operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcceleratorMode {
    Auto,
    Gpu,
    Npu,
    Cpu,
}

impl AcceleratorMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "gpu" => Ok(Self::Gpu),
            "npu" => Ok(Self::Npu),
            "cpu" => Ok(Self::Cpu),
            other => Err(format!(
                "Invalid space_time_restoration.accelerator '{other}', expected auto, gpu, npu or cpu"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gpu => "gpu",
            Self::Npu => "npu",
            Self::Cpu => "cpu",
        }
    }
}

/// Compute stage within the space-time restoration pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Motion,
    Reconstruction,
}

impl Stage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Motion => "motion",
            Self::Reconstruction => "reconstruction",
        }
    }
}

/// Measured execution telemetry for one accelerator device on one stage.
#[derive(Clone, Debug, Default)]
pub struct DeviceReceipt {
    pub id: String,
    pub name: String,
    pub backend: String,
    pub engine: String,
    pub unified_memory: bool,
    pub dispatches: u64,
    pub bytes_computed: u64,
    pub elapsed_us: u64,
    pub peak_residency_bytes: u64,
    pub host_device_transfers: u64,
    pub transfer_bytes: u64,
}

/// Measured execution telemetry for one restoration stage (motion or reconstruction).
#[derive(Clone, Debug, Default)]
pub struct StageReceipt {
    pub stage: String,
    pub requested: String,
    pub selected_backend: String,
    pub device_id: String,
    pub discovered_devices: Vec<String>,
    pub executed_devices: Vec<DeviceReceipt>,
    pub accelerator_dispatches: u64,
    pub cpu_dispatches: u64,
    pub cpu_workers_used: usize,
    pub fallback_dispatches: u64,
    pub fallback_used: bool,
    pub fallback_reason: Option<String>,
    pub bytes_computed: u64,
    pub host_device_transfers: u64,
    pub transfer_bytes: u64,
    pub elapsed_us: u64,
}

impl StageReceipt {
    /// Derive the truthful execution mode label strictly from measured
    /// accelerator dispatches and measured CPU worker concurrency.
    pub fn execution_engine(&self, executed: bool) -> String {
        let cpu = if self.cpu_workers_used > 1 {
            "cpu-multicore"
        } else {
            "cpu-single"
        };
        if self.accelerator_dispatches == 0 {
            return if executed || self.cpu_workers_used > 0 {
                cpu.to_owned()
            } else {
                "not-executed".to_owned()
            };
        }
        let has_gpu = self
            .executed_devices
            .iter()
            .any(|d| d.backend == "gpu" && d.dispatches > 0);
        let has_npu = self
            .executed_devices
            .iter()
            .any(|d| d.backend == "npu" && d.dispatches > 0);
        let accel = match (has_gpu, has_npu) {
            (true, true) => "gpu+npu-compute",
            (true, false) => "gpu-compute",
            (false, true) => "npu-compute",
            (false, false) => return cpu.to_owned(),
        };
        if self.cpu_workers_used > 0 {
            format!("{accel}+{cpu}")
        } else {
            accel.to_owned()
        }
    }

    pub fn hardware_accelerated(&self) -> bool {
        self.accelerator_dispatches > 0
    }
}

/// Pluggable compute dispatch interface for restoration motion and reconstruction.
/// Returning `None` triggers deterministic multicore CPU fallback for that operator.
pub trait ComputeBackend: Sync {
    /// Execute signed CHW 3x3 convolution (`[in_c][h][w]` -> `[out_c][h][w]`,
    /// OIHW weights `[out_c][in_c][3][3]`, zero-padded unit stride).
    #[allow(clippy::too_many_arguments)]
    fn convolve(
        &self,
        stage: Stage,
        pixels: &[f32],
        width: usize,
        height: usize,
        in_channels: usize,
        out_channels: usize,
        weights: &[f32],
    ) -> Option<Vec<f32>>;

    /// Execute a planar single-channel 2x bicubic spatial resampling pass.
    fn resample_2x(
        &self,
        stage: Stage,
        pixels: &[f32],
        width: usize,
        height: usize,
    ) -> Option<Vec<f32>>;

    /// Snapshot the measured receipt for `stage`.
    fn stage_receipt(
        &self,
        stage: Stage,
        cpu_workers_used: usize,
        cpu_dispatches: u64,
        executed: bool,
    ) -> StageReceipt;

    /// Return the discovered compatible accelerator device identifiers.
    fn discovered_devices(&self) -> Vec<String>;
}

#[derive(Clone, Debug)]
struct DiscoveredDevice {
    route_id: String,
    name: String,
    backend: String,
    unified_memory: bool,
    dedicated_bytes: Option<u64>,
    shared_bytes: Option<u64>,
    available_bytes: Option<u64>,
    use_signal_cdsp: bool,
}

#[derive(Default)]
struct StageCounters {
    accelerator_dispatches: AtomicU64,
    fallback_dispatches: AtomicU64,
    bytes_computed: AtomicU64,
    host_device_transfers: AtomicU64,
    transfer_bytes: AtomicU64,
    elapsed_us: AtomicU64,
    per_device: Mutex<BTreeMap<String, DeviceReceipt>>,
    fallback_reason: Mutex<Option<String>>,
}

impl StageCounters {
    fn record_device(
        &self,
        dev: &DiscoveredDevice,
        input_bytes: u64,
        kernel_bytes: u64,
        output_bytes: u64,
        elapsed_us: u64,
    ) {
        let compute_bytes = input_bytes
            .saturating_add(kernel_bytes)
            .saturating_add(output_bytes);
        let (transfers, xfer_bytes) = if dev.unified_memory {
            (0u64, 0u64)
        } else {
            (
                u64::from(input_bytes > 0) + u64::from(output_bytes > 0),
                input_bytes.saturating_add(output_bytes),
            )
        };
        let residency_bytes = input_bytes.saturating_add(output_bytes);
        let engine = if dev.backend == "npu" {
            if dev.use_signal_cdsp {
                "owned-cdsp-rust-kernel"
            } else {
                "os-npu-compute"
            }
        } else {
            "os-gpu-compute"
        };
        self.accelerator_dispatches.fetch_add(1, Ordering::Relaxed);
        self.bytes_computed
            .fetch_add(compute_bytes, Ordering::Relaxed);
        self.host_device_transfers
            .fetch_add(transfers, Ordering::Relaxed);
        self.transfer_bytes.fetch_add(xfer_bytes, Ordering::Relaxed);
        self.elapsed_us.fetch_add(elapsed_us, Ordering::Relaxed);
        let mut map = self.per_device.lock().unwrap_or_else(|e| e.into_inner());
        let entry = map
            .entry(dev.route_id.clone())
            .or_insert_with(|| DeviceReceipt {
                id: dev.route_id.clone(),
                name: dev.name.clone(),
                backend: dev.backend.clone(),
                engine: engine.to_owned(),
                unified_memory: dev.unified_memory,
                ..DeviceReceipt::default()
            });
        entry.dispatches = entry.dispatches.saturating_add(1);
        entry.bytes_computed = entry.bytes_computed.saturating_add(compute_bytes);
        entry.elapsed_us = entry.elapsed_us.saturating_add(elapsed_us);
        entry.peak_residency_bytes = entry.peak_residency_bytes.max(residency_bytes);
        entry.host_device_transfers = entry.host_device_transfers.saturating_add(transfers);
        entry.transfer_bytes = entry.transfer_bytes.saturating_add(xfer_bytes);
    }

    fn record_fallback(&self, reason: String) {
        self.fallback_dispatches.fetch_add(1, Ordering::Relaxed);
        let mut slot = self
            .fallback_reason
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(reason);
        }
    }
}

/// Default OS-native compute backend for space-time restoration.
/// Discovers compatible GPU/NPU devices via `disc_os_ffi::compute` and
/// `disc_os_ffi::signal`, negotiates operator capabilities and R16 memory
/// budgets, schedules work across verified accelerators, and falls back
/// deterministically to multicore CPU on any unavailability or failure.
pub struct NativeComputeBackend {
    mode: AcceleratorMode,
    policy_enabled: bool,
    yolo: bool,
    scheduled_devices: Vec<DiscoveredDevice>,
    discovered_ids: Vec<String>,
    plan_fallback_reason: Option<String>,
    rr_cursor: AtomicUsize,
    motion: StageCounters,
    reconstruction: StageCounters,
}

impl NativeComputeBackend {
    pub fn new(mode: AcceleratorMode, policy_enabled: bool, yolo: bool) -> Self {
        let should_probe = match mode {
            AcceleratorMode::Cpu => false,
            AcceleratorMode::Auto => policy_enabled && !compute::accelerators_masked(),
            AcceleratorMode::Gpu | AcceleratorMode::Npu => !compute::accelerators_masked(),
        };
        if !should_probe {
            let plan_fallback_reason = match mode {
                AcceleratorMode::Cpu => None,
                AcceleratorMode::Auto if !policy_enabled => None,
                AcceleratorMode::Auto => Some(
                    "compute accelerators are masked by the host environment; executed on CPU"
                        .to_owned(),
                ),
                AcceleratorMode::Gpu => {
                    Some("requested GPU is masked by the host environment; executed on CPU".into())
                }
                AcceleratorMode::Npu => {
                    Some("requested NPU is masked by the host environment; executed on CPU".into())
                }
            };
            return Self {
                mode,
                policy_enabled,
                yolo,
                scheduled_devices: Vec::new(),
                discovered_ids: Vec::new(),
                plan_fallback_reason,
                rr_cursor: AtomicUsize::new(0),
                motion: StageCounters::default(),
                reconstruction: StageCounters::default(),
            };
        }

        let report = match mode {
            AcceleratorMode::Gpu => compute::probe_gpu_only(),
            _ => compute::probe(),
        };
        let mut gpus = Vec::new();
        let mut npus = Vec::new();
        for dev in &report.devices {
            if dev.id.is_empty() {
                continue;
            }
            let route_id = if dev.id.contains(':') {
                dev.id.clone()
            } else {
                format!("{}:{}", dev.backend, dev.id)
            };
            let entry = DiscoveredDevice {
                route_id,
                name: dev.name.clone(),
                backend: dev.backend.clone(),
                unified_memory: dev.unified,
                dedicated_bytes: dev.dedicated_bytes,
                shared_bytes: dev.shared_bytes,
                available_bytes: dev.available_bytes,
                use_signal_cdsp: false,
            };
            if dev.backend == "gpu" {
                gpus.push(entry);
            } else if dev.backend == "npu" {
                npus.push(entry);
            }
        }
        // Also check the self-owned Hexagon CDSP transport when NPU is eligible.
        if matches!(mode, AcceleratorMode::Auto | AcceleratorMode::Npu) {
            let signal = disc_os_ffi::signal::probe();
            if signal.transport.is_ok()
                && !npus
                    .iter()
                    .any(|d| d.use_signal_cdsp || d.route_id == "npu:cdsp0")
            {
                npus.push(DiscoveredDevice {
                    route_id: "npu:cdsp0".into(),
                    name: "Hexagon CDSP NPU".into(),
                    backend: "npu".into(),
                    unified_memory: true,
                    dedicated_bytes: None,
                    shared_bytes: None,
                    available_bytes: None,
                    use_signal_cdsp: true,
                });
            }
        }

        let discovered_ids: Vec<String> = gpus
            .iter()
            .chain(npus.iter())
            .map(|d| d.route_id.clone())
            .collect();

        let (scheduled_devices, plan_fallback_reason) = match mode {
            AcceleratorMode::Cpu => (Vec::new(), None),
            AcceleratorMode::Gpu => {
                if gpus.is_empty() {
                    let detail = report
                        .gpu
                        .err()
                        .unwrap_or_else(|| "no compatible GPU discovered".into());
                    (
                        Vec::new(),
                        Some(format!("requested GPU unavailable ({detail}); executed on CPU")),
                    )
                } else {
                    (gpus, None)
                }
            }
            AcceleratorMode::Npu => {
                if npus.is_empty() {
                    let detail = report
                        .npu
                        .err()
                        .unwrap_or_else(|| "no compatible NPU discovered".into());
                    (
                        Vec::new(),
                        Some(format!("requested NPU unavailable ({detail}); executed on CPU")),
                    )
                } else {
                    (npus, None)
                }
            }
            AcceleratorMode::Auto => {
                let mut scheduled = Vec::with_capacity(gpus.len() + npus.len());
                let max_len = gpus.len().max(npus.len());
                for i in 0..max_len {
                    if let Some(g) = gpus.get(i) {
                        scheduled.push(g.clone());
                    }
                    if let Some(n) = npus.get(i) {
                        scheduled.push(n.clone());
                    }
                }
                let reason = scheduled.is_empty().then(|| {
                    "no compatible compute accelerator discovered; executed on CPU".to_owned()
                });
                (scheduled, reason)
            }
        };

        Self {
            mode,
            policy_enabled,
            yolo,
            scheduled_devices,
            discovered_ids,
            plan_fallback_reason,
            rr_cursor: AtomicUsize::new(0),
            motion: StageCounters::default(),
            reconstruction: StageCounters::default(),
        }
    }

    fn counters(&self, stage: Stage) -> &StageCounters {
        match stage {
            Stage::Motion => &self.motion,
            Stage::Reconstruction => &self.reconstruction,
        }
    }

    /// Per-device capability and R16 memory-budget admission check.
    fn device_admits(&self, dev: &DiscoveredDevice, working_bytes: u64) -> Result<(), String> {
        if self.yolo {
            return Ok(());
        }
        if let Some(avail) = dev.available_bytes {
            // Standard/Performance mode respects measured free device memory.
            let limit = avail / 2;
            if limit > 0 && working_bytes > limit {
                return Err(format!(
                    "{} free memory budget exceeded ({working_bytes} > {limit})",
                    dev.route_id
                ));
            }
        } else if let Some(total) = dev.dedicated_bytes.or(dev.shared_bytes) {
            let limit = total / 2;
            if limit > 0 && working_bytes > limit {
                return Err(format!(
                    "{} capacity budget exceeded ({working_bytes} > {limit})",
                    dev.route_id
                ));
            }
        }
        Ok(())
    }
}

impl ComputeBackend for NativeComputeBackend {
    fn convolve(
        &self,
        stage: Stage,
        pixels: &[f32],
        width: usize,
        height: usize,
        in_channels: usize,
        out_channels: usize,
        weights: &[f32],
    ) -> Option<Vec<f32>> {
        if self.scheduled_devices.is_empty() {
            return None;
        }
        let counters = self.counters(stage);
        let plane = width.checked_mul(height).filter(|&n| n > 0)?;
        let expected_in = plane.checked_mul(in_channels)?;
        let expected_out = plane.checked_mul(out_channels)?;
        let expected_w = out_channels
            .checked_mul(in_channels)
            .and_then(|n| n.checked_mul(9))?;
        if pixels.len() != expected_in
            || weights.len() != expected_w
            || pixels.iter().chain(weights).any(|v| !v.is_finite())
        {
            counters.record_fallback("invalid convolution tensor dimensions or values".into());
            return None;
        }
        let input_bytes = (expected_in * size_of::<f32>()) as u64;
        let kernel_bytes = (expected_w * size_of::<f32>()) as u64;
        let output_bytes = (expected_out * size_of::<f32>()) as u64;
        let working_bytes = input_bytes
            .saturating_add(kernel_bytes)
            .saturating_add(output_bytes);
        let _lease = match BudgetLease::reserve(
            "space_time_restoration_accel_convolve",
            output_bytes,
            self.yolo,
        ) {
            Ok(lease) => lease,
            Err(err) => {
                counters.record_fallback(format!("R16 memory budget refused dispatch: {err}"));
                return None;
            }
        };

        let n = self.scheduled_devices.len();
        let start = self.rr_cursor.fetch_add(1, Ordering::Relaxed) % n;
        let mut failures = Vec::new();
        for offset in 0..n {
            let dev = &self.scheduled_devices[(start + offset) % n];
            if let Err(err) = self.device_admits(dev, working_bytes) {
                failures.push(err);
                continue;
            }
            let started = Instant::now();
            let result = if dev.backend == "npu" {
                if dev.use_signal_cdsp {
                    disc_os_ffi::signal::convolve(
                        pixels,
                        width,
                        height,
                        in_channels,
                        out_channels,
                        weights,
                    )
                } else {
                    compute::with_job_device(&dev.route_id, || {
                        compute::convolve(
                            true,
                            pixels,
                            width,
                            height,
                            in_channels,
                            out_channels,
                            weights,
                        )
                    })
                }
            } else {
                compute::with_job_device(&dev.route_id, || {
                    compute::convolve(
                        false,
                        pixels,
                        width,
                        height,
                        in_channels,
                        out_channels,
                        weights,
                    )
                })
            };
            match result {
                Ok(out) if out.len() == expected_out && out.iter().all(|v| v.is_finite()) => {
                    counters.record_device(
                        dev,
                        input_bytes,
                        kernel_bytes,
                        output_bytes,
                        started.elapsed().as_micros() as u64,
                    );
                    return Some(out);
                }
                Ok(_) => failures.push(format!(
                    "{} returned invalid convolution output",
                    dev.route_id
                )),
                Err(err) => failures.push(format!("{}: {err}", dev.route_id)),
            }
        }
        counters.record_fallback(format!(
            "all compatible accelerators fell back on {} convolution: {}",
            stage.as_str(),
            failures.join("; ")
        ));
        None
    }

    fn resample_2x(
        &self,
        stage: Stage,
        pixels: &[f32],
        width: usize,
        height: usize,
    ) -> Option<Vec<f32>> {
        if self.scheduled_devices.is_empty() {
            return None;
        }
        let counters = self.counters(stage);
        let plane = width.checked_mul(height).filter(|&n| n > 0)?;
        let out_plane = width.checked_mul(2)?.checked_mul(height.checked_mul(2)?)?;
        if pixels.len() != plane || pixels.iter().any(|v| !v.is_finite()) {
            counters.record_fallback("invalid 2x resample input".into());
            return None;
        }
        let input_bytes = (plane * size_of::<f32>()) as u64;
        let output_bytes = (out_plane * size_of::<f32>()) as u64;
        let working_bytes = input_bytes.saturating_add(output_bytes);
        let _lease = match BudgetLease::reserve(
            "space_time_restoration_accel_resample",
            output_bytes,
            self.yolo,
        ) {
            Ok(lease) => lease,
            Err(err) => {
                counters.record_fallback(format!("R16 memory budget refused 2x resample: {err}"));
                return None;
            }
        };

        let n = self.scheduled_devices.len();
        let start = self.rr_cursor.fetch_add(1, Ordering::Relaxed) % n;
        let mut failures = Vec::new();
        for offset in 0..n {
            let dev = &self.scheduled_devices[(start + offset) % n];
            if dev.use_signal_cdsp {
                continue;
            }
            if let Err(err) = self.device_admits(dev, working_bytes) {
                failures.push(err);
                continue;
            }
            let started = Instant::now();
            let npu = dev.backend == "npu";
            let result = compute::with_job_device(&dev.route_id, || {
                compute::dispatch_kernel(npu, ResampleKernel::Bicubic, pixels, width, height, 2)
            });
            match result {
                Ok((out, _label))
                    if out.len() == out_plane && out.iter().all(|v| v.is_finite()) =>
                {
                    counters.record_device(
                        dev,
                        input_bytes,
                        0,
                        output_bytes,
                        started.elapsed().as_micros() as u64,
                    );
                    return Some(out);
                }
                Ok(_) => failures.push(format!("{} returned invalid resample output", dev.route_id)),
                Err(err) => failures.push(format!("{}: {err}", dev.route_id)),
            }
        }
        if !failures.is_empty() {
            counters.record_fallback(format!(
                "all compatible accelerators fell back on {} 2x resample: {}",
                stage.as_str(),
                failures.join("; ")
            ));
        }
        None
    }

    fn stage_receipt(
        &self,
        stage: Stage,
        cpu_workers_used: usize,
        cpu_dispatches: u64,
        executed: bool,
    ) -> StageReceipt {
        let c = self.counters(stage);
        let map = c.per_device.lock().unwrap_or_else(|e| e.into_inner());
        let mut primary: Option<(u64, String, String)> = None;
        let mut executed_devices = Vec::with_capacity(map.len());
        for (id, rec) in map.iter() {
            if primary.as_ref().is_none_or(|p| rec.dispatches > p.0) {
                primary = Some((rec.dispatches, id.clone(), rec.backend.clone()));
            }
            executed_devices.push(rec.clone());
        }
        drop(map);
        let accel_dispatches = c.accelerator_dispatches.load(Ordering::Relaxed);
        let fallback_dispatches = c.fallback_dispatches.load(Ordering::Relaxed);
        let (device_id, selected_backend) = primary.map_or_else(
            || ("cpu:0".to_owned(), "cpu".to_owned()),
            |(_, id, backend)| (id, backend),
        );
        let accel_wanted = match self.mode {
            AcceleratorMode::Cpu => false,
            AcceleratorMode::Auto => self.policy_enabled,
            AcceleratorMode::Gpu | AcceleratorMode::Npu => true,
        };
        let fallback_reason = c
            .fallback_reason
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .or_else(|| {
                (executed && accel_wanted && accel_dispatches == 0)
                    .then(|| self.plan_fallback_reason.clone())
                    .flatten()
            });
        let fallback_used =
            fallback_dispatches > 0 || (executed && accel_wanted && accel_dispatches == 0);
        StageReceipt {
            stage: stage.as_str().to_owned(),
            requested: self.mode.as_str().to_owned(),
            selected_backend,
            device_id,
            discovered_devices: self.discovered_ids.clone(),
            executed_devices,
            accelerator_dispatches: accel_dispatches,
            cpu_dispatches,
            cpu_workers_used,
            fallback_dispatches,
            fallback_used,
            fallback_reason,
            bytes_computed: c.bytes_computed.load(Ordering::Relaxed),
            host_device_transfers: c.host_device_transfers.load(Ordering::Relaxed),
            transfer_bytes: c.transfer_bytes.load(Ordering::Relaxed),
            elapsed_us: c.elapsed_us.load(Ordering::Relaxed),
        }
    }

    fn discovered_devices(&self) -> Vec<String> {
        self.discovered_ids.clone()
    }
}
