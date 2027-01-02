//! Instance-segmented, prompt-guided, occlusion-aware video colorization with
//! heterogeneous compute dispatch (GPU/CPU-SIMD/CPU-scalar). All correspondence
//! is measured on source lightness; a painted guide may have completely
//! different lighting.
use crate::color_scopes::{reserve_budget, BudgetLease, Frame};
use crate::memory_budget::{reserve_dispatch, BudgetPolicy, DispatchLease};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

type R<T> = Result<T, String>;

/// Supported compute accelerator preferences for colorization.
pub const ACCELERATOR_MODES: &[&str] = &["auto", "gpu", "npu", "simd", "cpu"];

/// Compute accelerator preference for colorization execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AcceleratorMode {
    /// Discover and use any eligible GPU or CPU vector/matrix SIMD unit by
    /// default, with truthful deterministic multicore CPU fallback.
    #[default]
    Auto,
    /// Prefer an eligible GPU with deterministic multicore CPU SIMD fallback.
    Gpu,
    /// Prefer an eligible NPU with deterministic multicore CPU SIMD fallback.
    Npu,
    /// Run directly on runtime-dispatched multicore CPU SIMD vector kernels.
    Simd,
    /// Disable GPU/NPU and SIMD vector kernels and run deterministic multicore
    /// scalar CPU code.
    Cpu,
}

impl AcceleratorMode {
    pub fn key(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gpu => "gpu",
            Self::Npu => "npu",
            Self::Simd => "simd",
            Self::Cpu => "cpu",
        }
    }

    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "gpu" => Ok(Self::Gpu),
            "npu" => Ok(Self::Npu),
            "simd" => Ok(Self::Simd),
            "cpu" => Ok(Self::Cpu),
            other => Err(format!(
                "Unknown accelerator '{other}' (expected auto, gpu, npu, simd, or cpu)"
            )),
        }
    }
}

/// Optional localized semantic color anchor placed at normalized frame
/// coordinates `(x, y)` in `[0, 1]`. Color diffuses across homogeneous regions
/// with similar luminance, resolving ambiguous objects without bleeding across
/// sharp edges.
#[derive(Clone, Debug, PartialEq)]
pub struct SemanticAnchor {
    pub x: f64,
    pub y: f64,
    pub radius: f64,
    pub red: f64,
    pub green: f64,
    pub blue: f64,
    pub weight: f64,
    pub label: String,
}

impl SemanticAnchor {
    pub fn validate(&self) -> R<()> {
        for (name, v) in [("x", self.x), ("y", self.y), ("weight", self.weight)] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(format!("semantic anchor {name} must be between 0 and 1"));
            }
        }
        if !self.radius.is_finite() || self.radius <= 0.0 || self.radius > 2.0 {
            return Err("semantic anchor radius must be in (0, 2]".into());
        }
        for (name, v) in [("red", self.red), ("green", self.green), ("blue", self.blue)] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(format!("semantic anchor {name} must be between 0 and 1"));
            }
        }
        Ok(())
    }

    pub fn from_json(value: &Value) -> R<Self> {
        let obj = value
            .as_object()
            .ok_or("Each semantic anchor must be a JSON object")?;
        let num = |k: &str| {
            obj.get(k)
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("semantic anchor requires finite number '{k}'"))
        };
        let channel = |k: &str| -> R<f64> {
            let v = num(k)?;
            if v > 1.0 && v <= 255.0 {
                Ok(v / 255.0)
            } else {
                Ok(v)
            }
        };
        let anchor = Self {
            x: num("x")?,
            y: num("y")?,
            radius: obj.get("radius").and_then(Value::as_f64).unwrap_or(0.18),
            red: channel("red").or_else(|_| channel("r"))?,
            green: channel("green").or_else(|_| channel("g"))?,
            blue: channel("blue").or_else(|_| channel("b"))?,
            weight: obj.get("weight").and_then(Value::as_f64).unwrap_or(0.85),
            label: obj
                .get("label")
                .and_then(Value::as_str)
                .unwrap_or("region")
                .chars()
                .take(64)
                .collect(),
        };
        anchor.validate()?;
        Ok(anchor)
    }

    pub fn to_json(&self) -> Value {
        json!({
            "x": self.x,
            "y": self.y,
            "radius": self.radius,
            "red": self.red,
            "green": self.green,
            "blue": self.blue,
            "weight": self.weight,
            "label": self.label,
        })
    }

    fn chroma(&self, weights: [f64; 3]) -> Chroma {
        let y = weights[0] * self.red + weights[1] * self.green + weights[2] * self.blue;
        Chroma {
            red: (self.red - y) as f32,
            blue: (self.blue - y) as f32,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub saturation: f64,
    pub reference_strength: f64,
    pub propagation: f64,
    pub scene_threshold: f64,
    pub tolerance: f64,
    pub search_radius: usize,
    pub patch_radius: usize,
    pub workers: usize,
    pub accelerator: AcceleratorMode,
    pub semantic_strength: f64,
    pub color_temperature: f64,
    pub refinement_passes: usize,
    pub semantic_anchors: Vec<SemanticAnchor>,
    pub prompt: Option<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            saturation: 1.0,
            reference_strength: 1.0,
            propagation: 0.75,
            scene_threshold: 0.26,
            tolerance: 0.08,
            search_radius: 12,
            patch_radius: 2,
            workers: 0,
            accelerator: AcceleratorMode::Auto,
            semantic_strength: 1.0,
            color_temperature: 0.0,
            refinement_passes: 2,
            semantic_anchors: Vec::new(),
            prompt: None,
        }
    }
}

impl Settings {
    pub fn validate(&self) -> R<()> {
        for (key, value) in [
            ("propagation", self.propagation),
            ("reference_strength", self.reference_strength),
            ("scene_threshold", self.scene_threshold),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!("{key} must be between 0 and 1"));
            }
        }
        if !self.saturation.is_finite() || self.saturation < 0.0 {
            return Err("saturation must be finite and nonnegative".into());
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err("tolerance must be positive and finite".into());
        }
        if !self.semantic_strength.is_finite() || !(0.0..=2.0).contains(&self.semantic_strength) {
            return Err("semantic_strength must be between 0 and 2".into());
        }
        if !self.color_temperature.is_finite() || !(-1.0..=1.0).contains(&self.color_temperature) {
            return Err("color_temperature must be between -1 and 1".into());
        }
        for anchor in &self.semantic_anchors {
            anchor.validate()?;
        }
        Ok(())
    }

    pub fn worker_count(&self) -> usize {
        if self.workers == 0 {
            crate::memory_budget::host_cpu_cores()
        } else {
            self.workers
        }
    }
}

/// Measured compute execution receipt distinguishing advertised hardware
/// capability from actual executed device, residency, transfers, timing,
/// precision, and truthful fallback.
#[derive(Clone, Debug, Default)]
pub struct ExecutionReceipt {
    pub requested: String,
    pub selected: String,
    pub device_name: String,
    pub device_class: String,
    pub cpu_isa: Vec<String>,
    pub workers: usize,
    pub unified_memory: bool,
    pub resident_bytes: u64,
    pub transfer_bytes: u64,
    pub memory_mode: String,
    pub precision: String,
    pub elapsed_us: u64,
    pub fallback: Option<(String, String)>,
    pub discovered_accelerators: Vec<Value>,
}

impl ExecutionReceipt {
    pub fn merge(&mut self, other: &Self) {
        if self.selected.is_empty() {
            *self = other.clone();
            return;
        }
        self.resident_bytes = self.resident_bytes.max(other.resident_bytes);
        self.transfer_bytes = self.transfer_bytes.saturating_add(other.transfer_bytes);
        self.elapsed_us = self.elapsed_us.saturating_add(other.elapsed_us);
        if self.fallback.is_none() {
            self.fallback = other.fallback.clone();
        }
        if self.selected != other.selected && !other.selected.is_empty() {
            if other.device_class == "gpu" || other.device_class == "npu" {
                self.selected = other.selected.clone();
                self.device_name = other.device_name.clone();
                self.device_class = other.device_class.clone();
            }
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "requested": self.requested,
            "selected": self.selected,
            "device_name": self.device_name,
            "device_class": self.device_class,
            "cpu_isa": self.cpu_isa,
            "workers": self.workers,
            "unified_memory": self.unified_memory,
            "resident_bytes": self.resident_bytes,
            "transfer_bytes": self.transfer_bytes,
            "memory_mode": self.memory_mode,
            "precision": self.precision,
            "elapsed_us": self.elapsed_us,
            "fallback": self.fallback.as_ref().map(|(from, reason)| json!({
                "from": from,
                "reason": reason,
            })),
            "discovered_accelerators": self.discovered_accelerators,
        })
    }
}

// ---------------------------------------------------------------------------
// Process-Wide Bounded Accelerator Probe & Measurement Cache
// ---------------------------------------------------------------------------

/// True when the environment explicitly masks GPU devices (`CUDA_VISIBLE_DEVICES=""` or `"-1"`).
fn gpu_masked_by_env() -> bool {
    std::env::var_os("CUDA_VISIBLE_DEVICES")
        .is_some_and(|value| value.is_empty() || value == "-1")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PixelBucket {
    Tiny,
    Small,
    Large,
}

impl PixelBucket {
    fn of(width: usize, height: usize) -> Self {
        let pixels = width.saturating_mul(height);
        if width < 16 || height < 16 || pixels < 4_096 {
            Self::Tiny
        } else if pixels < 262_144 {
            Self::Small
        } else {
            Self::Large
        }
    }
}

#[derive(Clone, Debug)]
struct CachedDeviceVerdict {
    measured_at: Instant,
    use_device: bool,
    reason: String,
}

#[derive(Default)]
struct AccelDecisionCache {
    inventory_mask: Option<bool>,
    inventory_at: Option<Instant>,
    inventory: Vec<disc_os_ffi::accel::Accelerator>,
    inventory_json: Vec<Value>,
    gpu_probe_at: Option<Instant>,
    gpu_probe_mask: Option<bool>,
    gpu_probe: Option<disc_os_ffi::compute::Report>,
    verdicts: HashMap<(String, PixelBucket), CachedDeviceVerdict>,
}

const ACCEL_INVENTORY_TTL: Duration = Duration::from_secs(15);
const GPU_PROBE_TTL: Duration = Duration::from_secs(30);
const VERDICT_TTL: Duration = Duration::from_secs(60);

fn accel_cache() -> &'static Mutex<AccelDecisionCache> {
    static CACHE: OnceLock<Mutex<AccelDecisionCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(AccelDecisionCache::default()))
}

fn discover_accelerators_snapshot() -> (Vec<disc_os_ffi::accel::Accelerator>, Vec<Value>) {
    let masked = gpu_masked_by_env();
    if masked {
        return (Vec::new(), Vec::new());
    }
    if let Ok(guard) = accel_cache().lock() {
        if guard.inventory_mask == Some(masked)
            && guard
                .inventory_at
                .is_some_and(|at| at.elapsed() < ACCEL_INVENTORY_TTL)
        {
            return (guard.inventory.clone(), guard.inventory_json.clone());
        }
    }
    let mut found = disc_os_ffi::accel::accelerators();
    found.sort_by(|a, b| {
        (a.device.kind.label(), &a.device.name, &a.device.path)
            .cmp(&(b.device.kind.label(), &b.device.name, &b.device.path))
    });
    let json_list: Vec<Value> = found
        .iter()
        .map(|a| {
            json!({
                "kind": a.device.kind.label().to_ascii_lowercase(),
                "name": a.device.name,
                "path": a.device.path,
                "unified": a.unified,
                "compute": a.compute,
                "device_bytes": a.device_bytes,
                "shared_bytes": a.shared_bytes,
            })
        })
        .collect();
    if let Ok(mut guard) = accel_cache().lock() {
        guard.inventory_mask = Some(masked);
        guard.inventory_at = Some(Instant::now());
        guard.inventory = found.clone();
        guard.inventory_json = json_list.clone();
    }
    (found, json_list)
}

fn cached_gpu_probe() -> disc_os_ffi::compute::Report {
    let masked = gpu_masked_by_env();
    if let Ok(guard) = accel_cache().lock() {
        if guard.gpu_probe_mask == Some(masked)
            && guard
                .gpu_probe_at
                .is_some_and(|at| at.elapsed() < GPU_PROBE_TTL)
        {
            if let Some(report) = &guard.gpu_probe {
                return report.clone();
            }
        }
    }
    // Use `probe_gpu_only()` so colorization never blocks on cross-process NPU
    // DSP mutexes (NPU binary16 convolution cannot satisfy 16-bit luma tolerance).
    let report = disc_os_ffi::compute::probe_gpu_only();
    if let Ok(mut guard) = accel_cache().lock() {
        guard.gpu_probe_mask = Some(masked);
        guard.gpu_probe_at = Some(Instant::now());
        guard.gpu_probe = Some(report.clone());
    }
    report
}

fn cached_verdict(device_id: &str, bucket: PixelBucket) -> Option<CachedDeviceVerdict> {
    let guard = accel_cache().lock().ok()?;
    guard
        .verdicts
        .get(&(device_id.to_owned(), bucket))
        .filter(|v| v.measured_at.elapsed() < VERDICT_TTL)
        .cloned()
}

fn store_verdict(device_id: &str, bucket: PixelBucket, use_device: bool, reason: String) {
    if let Ok(mut guard) = accel_cache().lock() {
        guard.verdicts.insert(
            (device_id.to_owned(), bucket),
            CachedDeviceVerdict {
                measured_at: Instant::now(),
                use_device,
                reason,
            },
        );
    }
}

fn memory_mode_label(policy: &BudgetPolicy) -> String {
    match policy.mode {
        crate::memory_budget::ResourceMode::Yolo => "yolo".to_owned(),
        crate::memory_budget::ResourceMode::Performance => "performance".to_owned(),
        crate::memory_budget::ResourceMode::Standard => "standard".to_owned(),
    }
}

struct DeviceLumaResult {
    luma: Vec<f32>,
    _lease: DispatchLease,
    backend: String,
    device_name: String,
    unified: bool,
    resident_bytes: u64,
    transfer_bytes: u64,
}

/// Attempt GPU luminance plane extraction via native OS compute interface.
/// Validates numerical equivalence against deterministic reference samples and
/// compares device vs CPU SIMD wall time once per `(device, pixel_bucket)`,
/// caching both wins and fallbacks process-wide so repeated frames and small
/// pictures never stall on driver re-probes or slow/divergent readbacks.
fn try_gpu_npu_luma(
    frame: &Frame,
    settings: &Settings,
    policy: &BudgetPolicy,
    stop: &AtomicBool,
) -> Result<DeviceLumaResult, String> {
    checkpoint(stop)?;
    if matches!(settings.accelerator, AcceleratorMode::Cpu | AcceleratorMode::Simd) {
        return Err("CPU/SIMD accelerator selected".into());
    }
    if settings.accelerator == AcceleratorMode::Npu {
        // NPU convolution packs weights & activations into IEEE-754 binary16
        // (1 ULP = 4.88e-4 at [0.5, 1.0]), which cannot preserve the required
        // 1e-4 luma fidelity for 16-bit colorization.
        return Err(
            "NPU binary16 convolution precision (~5e-4) cannot preserve 16-bit luma tolerance (1e-4); using multicore CPU SIMD"
                .into(),
        );
    }
    if gpu_masked_by_env() {
        return Err("GPU/NPU dispatch disabled by CUDA_VISIBLE_DEVICES".into());
    }
    let plane = frame
        .width
        .checked_mul(frame.height)
        .ok_or_else(|| "picture dimensions overflow".to_owned())?;
    let input_len = plane
        .checked_mul(3)
        .ok_or_else(|| "accelerator input tensor overflows".to_owned())?;
    let transfer_bytes = (input_len.saturating_add(plane))
        .saturating_mul(std::mem::size_of::<f32>()) as u64;
    let resident_bytes = transfer_bytes.saturating_add(27 * 4);

    let report = cached_gpu_probe();
    checkpoint(stop)?;
    let Some(device) = report.devices.iter().find(|d| {
        if d.backend != "gpu" || report.gpu.is_err() {
            return false;
        }
        let mut dev_policy = policy.clone();
        dev_policy.capacity.accelerator_total = d
            .dedicated_bytes
            .filter(|v| *v != 0)
            .or(d.shared_bytes)
            .unwrap_or(0);
        dev_policy.mode.is_yolo() || dev_policy.accelerator_ceiling() >= resident_bytes
    }) else {
        return Err("no verified compatible GPU device within memory budget".into());
    };
    let id = format!("{}:{}", device.backend, device.id);
    let bucket = PixelBucket::of(frame.width, frame.height);
    let mut should_measure = false;
    if let Some(verdict) = cached_verdict(&id, bucket) {
        if !verdict.use_device {
            return Err(verdict.reason);
        }
    } else {
        should_measure = true;
    }

    let input_bytes = (input_len * std::mem::size_of::<f32>()) as u64;
    let _in_lease = reserve_dispatch(policy, input_bytes, None)
        .map_err(|err| format!("accelerator input staging ({input_bytes} bytes): {err}"))?;
    let mut input = buffer::<f32>(input_len)?;
    let inv = 1.0f32 / 65535.0f32;
    for i in 0..plane {
        input[i] = f32::from(frame.red[i]) * inv;
        input[plane + i] = f32::from(frame.green[i]) * inv;
        input[2 * plane + i] = f32::from(frame.blue[i]) * inv;
    }
    let w = frame.weights();
    let mut weights = [0.0f32; 27];
    weights[4] = w[0] as f32;
    weights[9 + 4] = w[1] as f32;
    weights[18 + 4] = w[2] as f32;

    struct RestoreDevice(Option<String>);
    impl Drop for RestoreDevice {
        fn drop(&mut self) {
            disc_os_ffi::compute::JOB_DEVICE.set(self.0.take());
        }
    }
    let _restore = RestoreDevice(disc_os_ffi::compute::JOB_DEVICE.replace(Some(id.clone())));
    let device_started = Instant::now();
    let output = match disc_os_ffi::compute::convolve(
        false,
        &input,
        frame.width,
        frame.height,
        3,
        1,
        &weights,
    ) {
        Ok(out) => out,
        Err(err) => {
            store_verdict(&id, bucket, false, err.clone());
            return Err(err);
        }
    };
    let device_elapsed = device_started.elapsed();
    drop(input);
    checkpoint(stop)?;
    if output.len() != plane || output.iter().any(|v| !v.is_finite()) {
        let reason = "accelerator returned non-finite or short luma readback".to_owned();
        store_verdict(&id, bucket, false, reason.clone());
        return Err(reason);
    }
    let step = (plane / 64).max(1);
    for idx in (0..plane).step_by(step) {
        let reference = light(frame, idx, w) as f32;
        if (output[idx] - reference).abs() > 1e-4 {
            let reason = "accelerator readback diverged from deterministic reference".to_owned();
            store_verdict(&id, bucket, false, reason.clone());
            return Err(reason);
        }
    }
    if should_measure {
        let mut cpu_luma = buffer::<f32>(plane)?;
        let cpu_weights = [w[0] as f32, w[1] as f32, w[2] as f32];
        let cpu_started = Instant::now();
        disc_os_ffi::simd_kernels::colorize_luma_plane_f32(
            &frame.red,
            &frame.green,
            &frame.blue,
            cpu_weights,
            &mut cpu_luma,
            true,
        );
        let cpu_elapsed = cpu_started.elapsed();
        let use_device = device_elapsed < cpu_elapsed;
        let reason = format!(
            "measured CPU SIMD faster than {} device for {}×{} picture ({} ns vs {} ns)",
            device.backend,
            frame.width,
            frame.height,
            cpu_elapsed.as_nanos(),
            device_elapsed.as_nanos()
        );
        store_verdict(&id, bucket, use_device, reason.clone());
        if !use_device {
            return Err(reason);
        }
    }
    let out_bytes = (plane * std::mem::size_of::<f32>()) as u64;
    let lease = reserve_dispatch(policy, out_bytes, None)
        .map_err(|err| format!("accelerator luma readback ({out_bytes} bytes): {err}"))?;
    let unified = device.dedicated_bytes.unwrap_or(0) == 0;
    Ok(DeviceLumaResult {
        luma: output,
        _lease: lease,
        backend: device.backend.clone(),
        device_name: format!("{} ({})", device.name, id),
        unified,
        resident_bytes,
        transfer_bytes: if unified { 0 } else { transfer_bytes },
    })
}

pub fn checkpoint(stop: &AtomicBool) -> R<()> {
    if stop.load(Ordering::Acquire) || disc_os_ffi::fs::shutdown_requested() {
        Err("Colorization cancelled".into())
    } else {
        Ok(())
    }
}

fn buffer<T: Default + Clone>(len: usize) -> R<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|e| format!("Colorization buffer: {e}"))?;
    data.resize(len, T::default());
    Ok(data)
}

/// Partition samples, including single-row panoramas, in a fixed order.
/// Explicit counts are independent of the system's automatic concurrency.
fn parallel<T: Send>(
    data: &mut [T],
    workers: usize,
    stop: &AtomicBool,
    compute: impl Fn(usize) -> T + Sync,
) -> R<()> {
    checkpoint(stop)?;
    let len = data.len();
    let work = |start: usize, band: &mut [T]| -> R<()> {
        for (j, out) in band.iter_mut().enumerate() {
            checkpoint(stop)?;
            *out = compute(start + j);
        }
        Ok(())
    };
    if workers == 1 {
        return work(0, data);
    }
    thread::scope(|scope| {
        let mut handles = Vec::new();
        handles
            .try_reserve_exact(workers)
            .map_err(|e| format!("Worker allocation: {e}"))?;
        let mut tail = data;
        let mut start = 0;
        for i in 0..workers {
            checkpoint(stop)?;
            let n = len / workers + usize::from(i < len % workers);
            let (band, rest) = tail.split_at_mut(n);
            tail = rest;
            let run = &work;
            handles.push(
                thread::Builder::new()
                    .spawn_scoped(scope, move || run(start, band))
                    .map_err(|e| format!("Cannot start colorization worker: {e}"))?,
            );
            start += n;
        }
        for handle in handles {
            handle.join().map_err(|_| "Colorization worker stopped")??;
        }
        Ok(())
    })
}

fn geometry(frame: &Frame) -> R<usize> {
    let n = frame
        .width
        .checked_mul(frame.height)
        .ok_or("Picture dimensions overflow")?;
    if n == 0
        || [frame.red.len(), frame.green.len(), frame.blue.len()]
            .iter()
            .any(|&v| v != n)
        || frame.alpha.as_ref().is_some_and(|a| a.len() != n)
    {
        return Err("Colorization needs complete picture planes".into());
    }
    Ok(n)
}

fn light(frame: &Frame, i: usize, w: [f64; 3]) -> f64 {
    (w[0] * f64::from(frame.red[i])
        + w[1] * f64::from(frame.green[i])
        + w[2] * f64::from(frame.blue[i]))
        / 65535.0
}

// R' - Y' and B' - Y'. Store unscaled differences so saturation is applied
// exactly once, regardless of how many frames inherit a color.
#[derive(Clone, Copy, Default, Debug)]
struct Chroma {
    red: f32,
    blue: f32,
}

impl Chroma {
    fn mix(self, other: Self, share: f64) -> Self {
        let t = share.clamp(0.0, 1.0) as f32;
        Self {
            red: self.red + (other.red - self.red) * t,
            blue: self.blue + (other.blue - self.blue) * t,
        }
    }

    fn scale(self, gain: f32) -> Self {
        Self {
            red: self.red * gain,
            blue: self.blue * gain,
        }
    }

    fn from_rgb(r: f64, g: f64, b: f64, weights: [f64; 3]) -> Self {
        let y = weights[0] * r + weights[1] * g + weights[2] * b;
        Self {
            red: (r - y) as f32,
            blue: (b - y) as f32,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Point {
    y: f32,
    coverage: f32,
    color: Chroma,
}

// ---------------------------------------------------------------------------
// Prompt-Guided Instance Color Directive Engine (Native deterministic parser)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PromptTarget {
    Sky,
    Water,
    Foliage,
    Skin,
    EarthWood,
    Architecture,
    Shadow,
    Highlight,
    Foreground,
    Background,
    Global,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpatialZone {
    Any,
    Top,
    Bottom,
    Left,
    Right,
    Center,
}

#[derive(Clone, Debug)]
struct PromptDirective {
    target: PromptTarget,
    zone: SpatialZone,
    rgb: [f64; 3],
    strength: f64,
}

fn lookup_color_token(token: &str) -> Option<[f64; 3]> {
    match token {
        "red" | "scarlet" | "vermilion" => Some([0.86, 0.16, 0.16]),
        "crimson" | "ruby" | "cherry" => Some([0.78, 0.10, 0.18]),
        "burgundy" | "maroon" | "wine" => Some([0.52, 0.11, 0.18]),
        "orange" | "tangerine" | "rust" | "terracotta" => Some([0.88, 0.44, 0.14]),
        "amber" | "gold" | "golden" | "honey" | "sunset" | "sunrise" => Some([0.90, 0.64, 0.22]),
        "yellow" | "lemon" | "canary" | "mustard" => Some([0.92, 0.82, 0.20]),
        "ochre" | "sand" | "sandy" | "khaki" => Some([0.76, 0.62, 0.36]),
        "green" | "emerald" | "jade" | "leafy" => Some([0.20, 0.66, 0.26]),
        "forest" | "pine" | "moss" => Some([0.16, 0.46, 0.20]),
        "olive" | "sage" => Some([0.44, 0.52, 0.24]),
        "lime" | "chartreuse" => Some([0.56, 0.82, 0.22]),
        "teal" | "turquoise" | "aqua" | "aquamarine" => Some([0.16, 0.64, 0.66]),
        "cyan" | "cerulean" => Some([0.22, 0.72, 0.86]),
        "blue" | "azure" | "sapphire" | "cobalt" => Some([0.20, 0.48, 0.88]),
        "navy" | "midnight" | "twilight" => Some([0.14, 0.24, 0.58]),
        "indigo" => Some([0.28, 0.22, 0.72]),
        "purple" | "violet" | "lavender" | "plum" => Some([0.56, 0.28, 0.76]),
        "magenta" | "fuchsia" => Some([0.82, 0.22, 0.66]),
        "pink" | "rose" | "coral" | "salmon" => Some([0.88, 0.46, 0.54]),
        "brown" | "chestnut" | "mahogany" | "wooden" | "wood" => Some([0.56, 0.34, 0.20]),
        "tan" | "beige" | "cream" | "ivory" => Some([0.78, 0.68, 0.54]),
        "sepia" | "warm" | "tungsten" => Some([0.76, 0.58, 0.40]),
        "cool" | "cold" | "moonlight" | "icy" | "ice" => Some([0.38, 0.56, 0.82]),
        "skin" | "peach" | "natural" => Some([0.82, 0.62, 0.50]),
        "silver" | "gray" | "grey" | "neutral" | "slate" | "concrete" | "pillar" => Some([0.50, 0.51, 0.53]),
        "white" | "snow" | "snowy" => Some([0.86, 0.89, 0.94]),
        _ => None,
    }
}

fn lookup_target_token(token: &str) -> Option<PromptTarget> {
    match token {
        "sky" | "skies" | "cloud" | "clouds" | "heaven" | "atmosphere" | "horizon" => {
            Some(PromptTarget::Sky)
        }
        "water" | "ocean" | "sea" | "lake" | "river" | "pond" | "stream" | "wave" | "waves" => {
            Some(PromptTarget::Water)
        }
        "tree" | "trees" | "foliage" | "grass" | "lawn" | "leaf" | "leaves" | "forest"
        | "bush" | "bushes" | "plant" | "plants" | "hill" | "hills" | "meadow" | "park"
        | "garden" => Some(PromptTarget::Foliage),
        "skin" | "face" | "faces" | "portrait" | "hand" | "hands" | "person" | "people" => {
            Some(PromptTarget::Skin)
        }
        "ground" | "earth" | "soil" | "dirt" | "wood" | "wooden" | "floor" | "table"
        | "beach" | "sand" | "desert" | "field" | "path" | "trail" => Some(PromptTarget::EarthWood),
        "building" | "buildings" | "wall" | "walls" | "brick" | "bricks" | "stone"
        | "facade" | "house" | "roof" | "street" | "road" | "bridge" | "architecture"
        | "tower" | "window" | "pillar" | "column" => Some(PromptTarget::Architecture),
        "shadow" | "shadows" | "dark" | "night" => Some(PromptTarget::Shadow),
        "highlight" | "highlights" | "sun" | "sunlight" | "light" | "lamp" => {
            Some(PromptTarget::Highlight)
        }
        "foreground" | "subject" | "object" | "car" | "vehicle" | "truck" | "bus" | "train"
        | "boat" | "ship" | "dress" | "shirt" | "coat" | "jacket" | "hat" | "suit" | "garment"
        | "flower" | "flowers" | "sign" | "apple" | "ball" | "box" | "chair" | "dog" | "cat"
        | "bird" => Some(PromptTarget::Foreground),
        "background" | "backdrop" | "scene" => Some(PromptTarget::Background),
        _ => None,
    }
}

fn parse_color_prompt(prompt: Option<&str>) -> Vec<PromptDirective> {
    let Some(raw) = prompt.map(str::trim).filter(|s| !s.is_empty()) else {
        return Vec::new();
    };
    let mut directives = Vec::new();
    // Split on clauses: commas, semicolons, periods, "and", "with".
    let normalized = raw
        .to_ascii_lowercase()
        .replace([';', '.', '\n'], ",")
        .replace(" and ", ",")
        .replace(" with ", ",");
    for clause in normalized.split(',') {
        let tokens: Vec<&str> = clause
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
            .filter(|t| !t.is_empty())
            .collect();
        if tokens.is_empty() {
            continue;
        }
        let mut color_rgb: Option<[f64; 3]> = None;
        let mut target: Option<PromptTarget> = None;
        let mut zone = SpatialZone::Any;
        let mut strength = 0.85f64;
        for &tok in &tokens {
            match tok {
                "top" | "upper" | "above" => zone = SpatialZone::Top,
                "bottom" | "lower" | "below" => zone = SpatialZone::Bottom,
                "left" => zone = SpatialZone::Left,
                "right" => zone = SpatialZone::Right,
                "center" | "centre" | "middle" | "central" => zone = SpatialZone::Center,
                "vivid" | "vibrant" | "bright" | "rich" | "strong" | "deep" => {
                    strength = (strength * 1.12).min(0.98);
                }
                "pale" | "soft" | "subtle" | "muted" | "pastel" | "light" => {
                    strength = (strength * 0.68).max(0.35);
                }
                _ => {}
            }
            if color_rgb.is_none() {
                if let Some(rgb) = lookup_color_token(tok) {
                    color_rgb = Some(rgb);
                    continue;
                }
            }
            if target.is_none() {
                if let Some(t) = lookup_target_token(tok) {
                    target = Some(t);
                }
            }
        }
        if let Some(rgb) = color_rgb {
            directives.push(PromptDirective {
                target: target.unwrap_or(PromptTarget::Global),
                zone,
                rgb,
                strength,
            });
        }
    }
    directives
}

// ---------------------------------------------------------------------------
// SLIC-Inspired Luminance-Spatial Instance Segmentation & Descriptors
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
struct InstanceDescriptor {
    cx: f32,
    cy: f32,
    mean_luma: f32,
    std_luma: f32,
    mean_texture: f32,
    orientation_coherence: f32,
    area_frac: f32,
    chroma: Chroma,
    confidence: f32,
}

#[derive(Clone, Debug)]
struct InstanceMemory {
    mean_luma: f32,
    std_luma: f32,
    mean_texture: f32,
    orientation_coherence: f32,
    cx: f32,
    cy: f32,
    chroma: Chroma,
    confidence: f32,
}

struct InstanceMap {
    labels: Vec<u32>,
    descriptors: Vec<InstanceDescriptor>,
}

/// Global semantic scene context extracted from source luminance distribution,
/// structure-tensor orientation, vertical brightness profile, and segmented
/// region statistics.
#[derive(Clone, Debug)]
pub struct SceneAnalysis {
    pub width: usize,
    pub height: usize,
    pub mean_luma: f64,
    pub std_luma: f64,
    pub p05: f64,
    pub p25: f64,
    pub p50: f64,
    pub p75: f64,
    pub p95: f64,
    pub dynamic_range: f64,
    pub estimated_horizon: f64,
    pub horizontal_energy: f64,
    pub vertical_energy: f64,
    pub isotropic_texture: f64,
    pub scene_class: String,
    pub daylight_weight: f64,
    pub interior_weight: f64,
    pub night_weight: f64,
    pub architectural_weight: f64,
    pub orbital_weight: f64,
    pub sky_share: f64,
    pub foliage_share: f64,
    pub skin_share: f64,
    pub earth_share: f64,
    pub water_share: f64,
    pub architecture_share: f64,
    pub shadow_share: f64,
    pub highlight_share: f64,
    pub ambiguity_score: f64,
    pub instance_count: usize,
}

impl SceneAnalysis {
    pub fn to_json(&self) -> Value {
        json!({
            "width": self.width,
            "height": self.height,
            "mean_luma": self.mean_luma,
            "std_luma": self.std_luma,
            "percentiles": {
                "p05": self.p05,
                "p25": self.p25,
                "p50": self.p50,
                "p75": self.p75,
                "p95": self.p95,
            },
            "dynamic_range": self.dynamic_range,
            "estimated_horizon": self.estimated_horizon,
            "structure": {
                "horizontal_energy": self.horizontal_energy,
                "vertical_energy": self.vertical_energy,
                "isotropic_texture": self.isotropic_texture,
            },
            "scene_class": self.scene_class,
            "scene_posteriors": {
                "exterior_daylight": self.daylight_weight,
                "interior_portrait": self.interior_weight,
                "low_key_night": self.night_weight,
                "architectural": self.architectural_weight,
                "earth_horizon": self.orbital_weight,
            },
            "material_shares": {
                "sky": self.sky_share,
                "foliage": self.foliage_share,
                "skin": self.skin_share,
                "earth_wood": self.earth_share,
                "water": self.water_share,
                "architecture": self.architecture_share,
                "shadow": self.shadow_share,
                "highlight": self.highlight_share,
            },
            "ambiguity_score": self.ambiguity_score,
            "instance_count": self.instance_count,
        })
    }
}

/// Deterministic quality assessment of a colorized frame against its source,
/// including Hasler-Suesstrunk colorfulness index, luma fidelity, gamut clip
/// ratio, hue diversity, and edge-bleed index.
#[derive(Clone, Debug)]
pub struct ColorizationCritique {
    pub max_luma_error: f64,
    pub mean_luma_error: f64,
    pub gamut_clip_ratio: f64,
    pub mean_chroma: f64,
    pub chroma_std: f64,
    pub hue_diversity: f64,
    pub colorfulness_index: f64,
    pub edge_bleed_index: f64,
    pub ambiguity_score: f64,
    pub quality_score: f64,
    pub findings: Vec<Value>,
}

impl ColorizationCritique {
    pub fn to_json(&self) -> Value {
        json!({
            "max_luma_error": self.max_luma_error,
            "mean_luma_error": self.mean_luma_error,
            "gamut_clip_ratio": self.gamut_clip_ratio,
            "mean_chroma": self.mean_chroma,
            "chroma_std": self.chroma_std,
            "hue_diversity": self.hue_diversity,
            "colorfulness_index": self.colorfulness_index,
            "edge_bleed_index": self.edge_bleed_index,
            "ambiguity_score": self.ambiguity_score,
            "quality_score": self.quality_score,
            "findings": self.findings,
        })
    }
}

/// Hasler & Suesstrunk (2003) Colorfulness Index (`M3`) on 0..255 sRGB scale.
/// Standard perceptual colorfulness metric used in video colorization benchmarks.
pub fn compute_colorfulness_index(frame: &Frame) -> f64 {
    let n = frame.red.len().min(frame.green.len()).min(frame.blue.len());
    if n == 0 {
        return 0.0;
    }
    let scale = 255.0 / 65535.0;
    let mut sum_rg = 0.0f64;
    let mut sum_yb = 0.0f64;
    let mut sum_rg2 = 0.0f64;
    let mut sum_yb2 = 0.0f64;
    let mut count = 0usize;
    for i in 0..n {
        if frame.alpha.as_ref().is_some_and(|a| a[i] == 0) {
            continue;
        }
        let r = f64::from(frame.red[i]) * scale;
        let g = f64::from(frame.green[i]) * scale;
        let b = f64::from(frame.blue[i]) * scale;
        let rg = r - g;
        let yb = 0.5 * (r + g) - b;
        sum_rg += rg;
        sum_yb += yb;
        sum_rg2 += rg * rg;
        sum_yb2 += yb * yb;
        count += 1;
    }
    if count == 0 {
        return 0.0;
    }
    let inv = 1.0 / count as f64;
    let mu_rg = sum_rg * inv;
    let mu_yb = sum_yb * inv;
    let var_rg = (sum_rg2 * inv - mu_rg * mu_rg).max(0.0);
    let var_yb = (sum_yb2 * inv - mu_yb * mu_yb).max(0.0);
    (var_rg + var_yb).sqrt() + 0.3 * (mu_rg * mu_rg + mu_yb * mu_yb).sqrt()
}

/// Compute exact RGB PSNR (dB) and mean-channel SSIM between a ground-truth
/// reference frame and a colorized candidate frame.
pub fn compute_psnr_ssim(reference: &Frame, candidate: &Frame) -> R<(f64, f64)> {
    let n = geometry(reference)?;
    if geometry(candidate)? != n
        || reference.width != candidate.width
        || reference.height != candidate.height
    {
        return Err("PSNR/SSIM requires matching frame geometry".into());
    }
    let inv = 1.0 / 65535.0;
    let mut mse = 0.0f64;
    let mut sum_x = [0.0f64; 3];
    let mut sum_y = [0.0f64; 3];
    for i in 0..n {
        let rx = f64::from(reference.red[i]) * inv;
        let gx = f64::from(reference.green[i]) * inv;
        let bx = f64::from(reference.blue[i]) * inv;
        let ry = f64::from(candidate.red[i]) * inv;
        let gy = f64::from(candidate.green[i]) * inv;
        let by = f64::from(candidate.blue[i]) * inv;
        mse += (rx - ry).powi(2) + (gx - gy).powi(2) + (bx - by).powi(2);
        sum_x[0] += rx;
        sum_x[1] += gx;
        sum_x[2] += bx;
        sum_y[0] += ry;
        sum_y[1] += gy;
        sum_y[2] += by;
    }
    mse /= (n * 3) as f64;
    let psnr = if mse <= 1e-12 {
        99.0
    } else {
        10.0 * (1.0 / mse).log10()
    };
    let mu_x = sum_x.map(|s| s / n as f64);
    let mu_y = sum_y.map(|s| s / n as f64);
    let mut var_x = [0.0f64; 3];
    let mut var_y = [0.0f64; 3];
    let mut cov_xy = [0.0f64; 3];
    for i in 0..n {
        let x = [
            f64::from(reference.red[i]) * inv - mu_x[0],
            f64::from(reference.green[i]) * inv - mu_x[1],
            f64::from(reference.blue[i]) * inv - mu_x[2],
        ];
        let y = [
            f64::from(candidate.red[i]) * inv - mu_y[0],
            f64::from(candidate.green[i]) * inv - mu_y[1],
            f64::from(candidate.blue[i]) * inv - mu_y[2],
        ];
        for c in 0..3 {
            var_x[c] += x[c] * x[c];
            var_y[c] += y[c] * y[c];
            cov_xy[c] += x[c] * y[c];
        }
    }
    let c1 = 0.01f64.powi(2);
    let c2 = 0.03f64.powi(2);
    let mut ssim_sum = 0.0f64;
    for c in 0..3 {
        let vx = var_x[c] / n as f64;
        let vy = var_y[c] / n as f64;
        let cxy = cov_xy[c] / n as f64;
        let num = (2.0 * mu_x[c] * mu_y[c] + c1) * (2.0 * cxy + c2);
        let den = (mu_x[c].powi(2) + mu_y[c].powi(2) + c1) * (vx + vy + c2);
        ssim_sum += num / den;
    }
    Ok((psnr, (ssim_sum / 3.0).clamp(0.0, 1.0)))
}

/// Flow-warped Temporal Color Difference Consistency (CDC) across consecutive
/// frames. Lower values indicate stronger temporal color stability and less
/// flickering (measured as mean motion-compensated chroma L2 difference).
pub fn compute_temporal_cdc(
    frames: &[Frame],
    patch_radius: usize,
    search_radius: usize,
    tolerance: f64,
) -> f64 {
    if frames.len() < 2 {
        return 0.0;
    }
    let stop = AtomicBool::new(false);
    let settings = Settings {
        patch_radius: patch_radius.max(1),
        search_radius: search_radius.max(4),
        tolerance: tolerance.max(0.02),
        workers: 1,
        accelerator: AcceleratorMode::Cpu,
        ..Settings::default()
    };
    let mut total_err = 0.0f64;
    let mut total_w = 0.0f64;
    for pair in frames.windows(2) {
        let Ok((prev, _)) = Reference::plane_with_accel(&pair[0], 1, false, None, &stop) else {
            continue;
        };
        let Ok((curr, _)) = Reference::plane_with_accel(&pair[1], 1, false, None, &stop) else {
            continue;
        };
        if prev.width != curr.width || prev.height != curr.height {
            continue;
        }
        let w0 = pair[0].weights();
        let w1 = pair[1].weights();
        let n = curr.points.len();
        let step = (n / 2048).max(1);
        for i in (0..n).step_by(step) {
            let (best_idx, conf) = curr.correspondence_index(i, &prev, &settings);
            if conf < 0.25 {
                continue;
            }
            let y0 = light(&pair[0], best_idx, w0);
            let cr0 = f64::from(pair[0].red[best_idx]) / 65535.0 - y0;
            let cb0 = f64::from(pair[0].blue[best_idx]) / 65535.0 - y0;
            let y1 = light(&pair[1], i, w1);
            let cr1 = f64::from(pair[1].red[i]) / 65535.0 - y1;
            let cb1 = f64::from(pair[1].blue[i]) / 65535.0 - y1;
            let diff = ((cr1 - cr0).powi(2) + (cb1 - cb0).powi(2)).sqrt();
            total_err += diff * conf;
            total_w += conf;
        }
    }
    if total_w > 0.0 {
        total_err / total_w
    } else {
        0.0
    }
}

/// Single typed difference between baseline and proposed/refined settings.
#[derive(Clone, Debug, PartialEq)]
pub struct ParameterDiff {
    pub field: String,
    pub before: Value,
    pub after: Value,
    pub reason: String,
}

impl ParameterDiff {
    pub fn to_json(&self) -> Value {
        json!({
            "field": self.field,
            "before": self.before,
            "after": self.after,
            "reason": self.reason,
        })
    }
}

/// Compute exact typed parameter differences between two settings values.
pub fn compute_parameter_diff(
    before: &Settings,
    after: &Settings,
    reasons: &std::collections::BTreeMap<String, String>,
) -> Vec<ParameterDiff> {
    let mut diffs = Vec::new();
    let push_f64 = |diffs: &mut Vec<ParameterDiff>, field: &str, a: f64, b: f64, default_reason: &str| {
        if (a - b).abs() > 1e-6 {
            diffs.push(ParameterDiff {
                field: field.to_owned(),
                before: json!(a),
                after: json!(b),
                reason: reasons
                    .get(field)
                    .cloned()
                    .unwrap_or_else(|| default_reason.to_owned()),
            });
        }
    };
    let push_usize = |diffs: &mut Vec<ParameterDiff>, field: &str, a: usize, b: usize, default_reason: &str| {
        if a != b {
            diffs.push(ParameterDiff {
                field: field.to_owned(),
                before: json!(a),
                after: json!(b),
                reason: reasons
                    .get(field)
                    .cloned()
                    .unwrap_or_else(|| default_reason.to_owned()),
            });
        }
    };
    push_f64(
        &mut diffs,
        "saturation",
        before.saturation,
        after.saturation,
        "Adjusted chroma gain for scene dynamic range and gamut headroom",
    );
    push_f64(
        &mut diffs,
        "reference_strength",
        before.reference_strength,
        after.reference_strength,
        "Adjusted reference chroma blend share",
    );
    push_f64(
        &mut diffs,
        "propagation",
        before.propagation,
        after.propagation,
        "Adjusted temporal propagation for scene stability",
    );
    push_f64(
        &mut diffs,
        "scene_threshold",
        before.scene_threshold,
        after.scene_threshold,
        "Adjusted scene-cut reset threshold for contrast distribution",
    );
    push_f64(
        &mut diffs,
        "tolerance",
        before.tolerance,
        after.tolerance,
        "Adjusted luminance edge affinity tolerance",
    );
    push_usize(
        &mut diffs,
        "search_radius",
        before.search_radius,
        after.search_radius,
        "Adjusted motion correspondence search radius",
    );
    push_usize(
        &mut diffs,
        "patch_radius",
        before.patch_radius,
        after.patch_radius,
        "Adjusted multi-scale structure patch radius",
    );
    push_f64(
        &mut diffs,
        "semantic_strength",
        before.semantic_strength,
        after.semantic_strength,
        "Adjusted semantic material prior confidence weight",
    );
    push_f64(
        &mut diffs,
        "color_temperature",
        before.color_temperature,
        after.color_temperature,
        "Adjusted scene color temperature balance",
    );
    push_usize(
        &mut diffs,
        "refinement_passes",
        before.refinement_passes,
        after.refinement_passes,
        "Adjusted edge-aware chroma diffusion refinement passes",
    );
    if before.prompt != after.prompt {
        diffs.push(ParameterDiff {
            field: "prompt".to_owned(),
            before: json!(before.prompt),
            after: json!(after.prompt),
            reason: reasons
                .get("prompt")
                .cloned()
                .unwrap_or_else(|| "Updated scene/object color prompt".to_owned()),
        });
    }
    if before.semantic_anchors != after.semantic_anchors {
        diffs.push(ParameterDiff {
            field: "semantic_anchors".to_owned(),
            before: json!(before
                .semantic_anchors
                .iter()
                .map(SemanticAnchor::to_json)
                .collect::<Vec<_>>()),
            after: json!(after
                .semantic_anchors
                .iter()
                .map(SemanticAnchor::to_json)
                .collect::<Vec<_>>()),
            reason: reasons
                .get("semantic_anchors")
                .cloned()
                .unwrap_or_else(|| "Updated localized semantic color anchors for ambiguous regions".to_owned()),
        });
    }
    diffs
}

/// Analyze global luminance distribution, horizon structure, orientation
/// coherence, segmented instances, and semantic material ambiguity of a source frame.
pub fn analyze_scene(frame: &Frame, settings: &Settings, stop: &AtomicBool) -> R<SceneAnalysis> {
    let workers = settings.worker_count();
    let allow_simd = !matches!(settings.accelerator, AcceleratorMode::Cpu);
    let (plane, _) = Reference::plane_with_accel(frame, workers, allow_simd, None, stop)?;
    Ok(plane.analyze_scene(settings.patch_radius.max(1), settings.tolerance))
}

/// Evaluate deterministic colorization quality metrics on a colorized result
/// compared against its grayscale/original source frame.
pub fn critique_frame(
    source: &Frame,
    colorized: &Frame,
    analysis: &SceneAnalysis,
    settings: &Settings,
) -> R<ColorizationCritique> {
    let n = geometry(source)?;
    if geometry(colorized)? != n || source.width != colorized.width || source.height != colorized.height
    {
        return Err("Critique requires matching source and colorized frame geometry".into());
    }
    let w = source.weights();
    let mut max_luma_error = 0.0f64;
    let mut sum_luma_error = 0.0f64;
    let mut clipped = 0usize;
    let mut sum_chroma = 0.0f64;
    let mut sum_chroma_sq = 0.0f64;
    let mut hue_bins = [0usize; 8];
    let mut visible = 0usize;
    let mut bleed_num = 0.0f64;
    let mut bleed_den = 0.0f64;
    let mut cr_plane = vec![0.0f32; n];
    let mut cb_plane = vec![0.0f32; n];
    let mut y_plane = vec![0.0f32; n];

    for i in 0..n {
        if source.alpha.as_ref().is_some_and(|a| a[i] == 0) {
            continue;
        }
        visible += 1;
        let ys = light(source, i, w);
        let yc = light(colorized, i, w);
        y_plane[i] = ys as f32;
        let err = (yc - ys).abs();
        max_luma_error = max_luma_error.max(err);
        sum_luma_error += err;

        let r = f64::from(colorized.red[i]) / 65535.0;
        let g = f64::from(colorized.green[i]) / 65535.0;
        let b = f64::from(colorized.blue[i]) / 65535.0;
        let cr = r - yc;
        let cb = b - yc;
        cr_plane[i] = cr as f32;
        cb_plane[i] = cb as f32;
        let mag = (cr * cr + cb * cb).sqrt();
        sum_chroma += mag;
        sum_chroma_sq += mag * mag;

        if ys > 0.08
            && ys < 0.92
            && (r <= 1e-4 || r >= 0.9999 || g <= 1e-4 || g >= 0.9999 || b <= 1e-4 || b >= 0.9999)
        {
            clipped += 1;
        }
        if mag > 0.015 {
            let angle = cb.atan2(cr) + std::f64::consts::PI;
            let bin = ((angle / std::f64::consts::TAU) * 8.0).floor() as usize;
            hue_bins[bin.min(7)] += 1;
        }
    }

    let denom = visible.max(1) as f64;
    let mean_luma_error = sum_luma_error / denom;
    let gamut_clip_ratio = clipped as f64 / denom;
    let mean_chroma = sum_chroma / denom;
    let chroma_var = (sum_chroma_sq / denom - mean_chroma * mean_chroma).max(0.0);
    let chroma_std = chroma_var.sqrt();
    let populated_bins = hue_bins
        .iter()
        .filter(|&&c| c as f64 >= (denom * 0.01).max(1.0))
        .count();
    let hue_diversity = populated_bins as f64 / 8.0;
    let colorfulness_index = compute_colorfulness_index(colorized);

    let width = source.width;
    let height = source.height;
    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            if x + 1 < width {
                let j = i + 1;
                let dy = (y_plane[i] - y_plane[j]).abs() as f64;
                if dy > settings.tolerance * 2.5 {
                    let dc = ((cr_plane[i] - cr_plane[j]).powi(2)
                        + (cb_plane[i] - cb_plane[j]).powi(2))
                    .sqrt() as f64;
                    let avg_c = 0.5
                        * ((cr_plane[i].hypot(cb_plane[i]) + cr_plane[j].hypot(cb_plane[j]))
                            as f64);
                    if avg_c > 0.03 {
                        let bleed = (1.0 - (dc / (avg_c * 1.5)).min(1.0)) * avg_c;
                        bleed_num += bleed;
                        bleed_den += 1.0;
                    }
                }
            }
        }
    }
    let edge_bleed_index = if bleed_den > 0.0 {
        (bleed_num / bleed_den).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let mut findings = Vec::new();
    if gamut_clip_ratio > 0.08 {
        findings.push(json!({
            "code": "gamut_clipping",
            "severity": "warning",
            "metric": gamut_clip_ratio,
            "message": format!("{:.1}% of midtone pixels reached RGB gamut limits; lower saturation for smoother rolloff", gamut_clip_ratio * 100.0),
        }));
    }
    if mean_chroma < 0.035 && settings.saturation > 0.0 {
        findings.push(json!({
            "code": "low_chroma",
            "severity": "info",
            "metric": mean_chroma,
            "message": "Colorization is subdued; increasing saturation or semantic_strength can enrich natural hues",
        }));
    }
    if analysis.ambiguity_score > 0.58
        && settings.semantic_anchors.is_empty()
        && settings.prompt.is_none()
    {
        findings.push(json!({
            "code": "high_scene_ambiguity",
            "severity": "info",
            "metric": analysis.ambiguity_score,
            "message": "Scene contains ambiguous midtone regions; a color prompt, semantic anchors, or reference frames can lock exact object hues",
        }));
    }
    if edge_bleed_index > 0.14 {
        findings.push(json!({
            "code": "edge_bleed",
            "severity": "warning",
            "metric": edge_bleed_index,
            "message": "Chroma transitions across strong luminance boundaries can be sharpened by reducing tolerance",
        }));
    }
    if max_luma_error > 0.004 {
        findings.push(json!({
            "code": "luma_quantization_drift",
            "severity": "warning",
            "metric": max_luma_error,
            "message": "Elevated luma quantization residual detected",
        }));
    }

    let luma_score = (1.0 - (max_luma_error / 0.01).min(1.0)) * 35.0;
    let gamut_score = (1.0 - (gamut_clip_ratio / 0.25).min(1.0)) * 25.0;
    let diversity_score = ((hue_diversity * 0.65) + (mean_chroma / 0.12).min(1.0) * 0.35) * 20.0;
    let edge_score = (1.0 - (edge_bleed_index / 0.35).min(1.0)) * 20.0;
    let quality_score = (luma_score + gamut_score + diversity_score + edge_score).clamp(0.0, 100.0);

    Ok(ColorizationCritique {
        max_luma_error,
        mean_luma_error,
        gamut_clip_ratio,
        mean_chroma,
        chroma_std,
        hue_diversity,
        colorfulness_index,
        edge_bleed_index,
        ambiguity_score: analysis.ambiguity_score,
        quality_score,
        findings,
    })
}

/// Deterministic scene-adaptive proposal for initial colorization parameters
/// and localized semantic anchors. Runs with zero AI dependencies.
pub fn propose_deterministic_settings(
    analysis: &SceneAnalysis,
    current: &Settings,
) -> (Settings, Vec<ParameterDiff>) {
    let mut proposed = current.clone();
    let mut reasons = std::collections::BTreeMap::new();

    if analysis.scene_class == "low_key_night" {
        proposed.saturation = (current.saturation * 0.85).clamp(0.65, 1.05);
        proposed.color_temperature = -0.18;
        proposed.tolerance = (current.tolerance * 0.85).clamp(0.04, 0.12);
        reasons.insert(
            "saturation".into(),
            "Moderated saturation to preserve natural low-key night tones".into(),
        );
        reasons.insert(
            "color_temperature".into(),
            "Cooler moonlight balance inferred from low-key luminance distribution".into(),
        );
        reasons.insert(
            "tolerance".into(),
            "Tightened edge affinity tolerance for dark shadow separation".into(),
        );
    } else if analysis.scene_class == "interior_portrait" {
        proposed.color_temperature = 0.16;
        proposed.semantic_strength = (current.semantic_strength.max(1.1)).min(1.35);
        proposed.refinement_passes = current.refinement_passes.max(3);
        reasons.insert(
            "color_temperature".into(),
            "Warm tungsten balance inferred for interior/portrait scene".into(),
        );
        reasons.insert(
            "semantic_strength".into(),
            "Increased semantic prior weight for smooth midtone skin/interior separation".into(),
        );
        reasons.insert(
            "refinement_passes".into(),
            "Added edge-aware diffusion passes for smooth portrait tone continuity".into(),
        );
    } else if analysis.scene_class == "exterior_daylight" {
        proposed.saturation = (current.saturation.max(1.08)).min(1.25);
        proposed.semantic_strength = (current.semantic_strength.max(1.15)).min(1.4);
        proposed.refinement_passes = current.refinement_passes.max(2);
        reasons.insert(
            "saturation".into(),
            "Daylight exterior dynamic range supports richer sky and foliage chroma".into(),
        );
        reasons.insert(
            "semantic_strength".into(),
            "Strengthened horizon-guided sky/foliage semantic inference".into(),
        );
    } else if analysis.scene_class == "architectural" {
        proposed.saturation = (current.saturation * 0.92).clamp(0.75, 1.05);
        proposed.tolerance = (current.tolerance * 0.8).clamp(0.035, 0.1);
        proposed.refinement_passes = current.refinement_passes.max(3);
        reasons.insert(
            "saturation".into(),
            "Controlled chroma for structured masonry and architectural surfaces".into(),
        );
        reasons.insert(
            "tolerance".into(),
            "Sharpened luminance edge affinity to preserve crisp architectural lines".into(),
        );
        reasons.insert(
            "refinement_passes".into(),
            "Increased edge-aware diffusion passes for uniform planar facades".into(),
        );
    } else if analysis.scene_class == "earth_horizon" {
        proposed.saturation = (current.saturation.max(1.05)).min(1.25);
        proposed.semantic_strength = (current.semantic_strength.max(1.15)).min(1.4);
        proposed.refinement_passes = current.refinement_passes.max(2);
        reasons.insert(
            "saturation".into(),
            "Orbital daylight over ocean and cloud decks supports richer natural chroma".into(),
        );
        reasons.insert(
            "semantic_strength".into(),
            "Strengthened sky, water, and earth semantic inference for the orbital horizon".into(),
        );
        reasons.insert(
            "refinement_passes".into(),
            "Edge-aware diffusion across the smooth atmospheric limb gradient".into(),
        );
    }

    if analysis.dynamic_range < 0.35 {
        proposed.tolerance = (proposed.tolerance * 0.75).clamp(0.03, 0.12);
        reasons.insert(
            "tolerance".into(),
            "Low contrast source benefits from tighter luma match tolerance".into(),
        );
    }

    if proposed.semantic_anchors.is_empty()
        && analysis.sky_share > 0.18
        && analysis.estimated_horizon > 0.2
    {
        proposed.semantic_anchors.push(SemanticAnchor {
            x: 0.5,
            y: (analysis.estimated_horizon * 0.45).clamp(0.08, 0.42),
            radius: 0.35,
            red: 0.46,
            green: 0.66,
            blue: 0.88,
            weight: 0.45,
            label: "inferred_sky".into(),
        });
        reasons.insert(
            "semantic_anchors".into(),
            "Added upper-frame sky anchor above the measured horizon".into(),
        );
    }

    let diff = compute_parameter_diff(current, &proposed, &reasons);
    (proposed, diff)
}

/// Deterministic recursive semantic refinement driven by measured critique
/// findings (R18). Operates fully without AI.
pub fn refine_deterministic_settings(
    critique: &ColorizationCritique,
    analysis: &SceneAnalysis,
    current: &Settings,
    feedback: Option<&str>,
) -> (Settings, Vec<ParameterDiff>) {
    let mut refined = current.clone();
    let mut reasons = std::collections::BTreeMap::new();

    if critique.gamut_clip_ratio > 0.08 {
        let factor = (1.0 - (critique.gamut_clip_ratio * 0.9).min(0.35)).max(0.65);
        refined.saturation = (refined.saturation * factor).clamp(0.4, 2.5);
        reasons.insert(
            "saturation".into(),
            format!(
                "Reduced saturation to mitigate {:.1}% gamut clipping",
                critique.gamut_clip_ratio * 100.0
            ),
        );
    } else if critique.mean_chroma < 0.035 && refined.saturation > 0.0 {
        refined.saturation = (refined.saturation * 1.2).min(1.65);
        refined.semantic_strength = (refined.semantic_strength * 1.15).min(1.6);
        reasons.insert(
            "saturation".into(),
            "Boosted saturation to address subdued chroma measurement".into(),
        );
        reasons.insert(
            "semantic_strength".into(),
            "Raised semantic strength for clearer hue separation".into(),
        );
    }

    if critique.edge_bleed_index > 0.14 {
        refined.tolerance = (refined.tolerance * 0.78).clamp(0.025, 0.18);
        reasons.insert(
            "tolerance".into(),
            "Tightened edge tolerance to reduce cross-boundary chroma bleed".into(),
        );
    }

    if critique.ambiguity_score > 0.55 && refined.refinement_passes < 4 {
        refined.refinement_passes = (refined.refinement_passes + 1).min(4);
        reasons.insert(
            "refinement_passes".into(),
            "Increased edge-aware chroma diffusion passes to stabilize ambiguous regions".into(),
        );
    }

    if let Some(note) = feedback {
        let lower = note.to_ascii_lowercase();
        if lower.contains("warm") || lower.contains("golden") || lower.contains("sepia") {
            refined.color_temperature = (refined.color_temperature + 0.25).clamp(-1.0, 1.0);
            reasons.insert(
                "color_temperature".into(),
                "Shifted color temperature warmer per user feedback".into(),
            );
        } else if lower.contains("cool") || lower.contains("blue") || lower.contains("cold") {
            refined.color_temperature = (refined.color_temperature - 0.25).clamp(-1.0, 1.0);
            reasons.insert(
                "color_temperature".into(),
                "Shifted color temperature cooler per user feedback".into(),
            );
        }
        if lower.contains("vivid") || lower.contains("vibrant") || lower.contains("rich") {
            refined.saturation = (refined.saturation * 1.2).clamp(0.1, 2.5);
            reasons.insert(
                "saturation".into(),
                "Increased saturation per user feedback".into(),
            );
        } else if lower.contains("subtle")
            || lower.contains("muted")
            || lower.contains("desaturat")
        {
            refined.saturation = (refined.saturation * 0.8).clamp(0.1, 2.5);
            reasons.insert(
                "saturation".into(),
                "Reduced saturation for subtler tones per user feedback".into(),
            );
        }
        if lower.contains("sharp") || lower.contains("bleed") || lower.contains("edge") {
            refined.tolerance = (refined.tolerance * 0.8).clamp(0.02, 0.2);
            reasons.insert(
                "tolerance".into(),
                "Tightened edge tolerance per user feedback".into(),
            );
        }
        if lower.contains("flicker") || lower.contains("stable") || lower.contains("smooth") {
            refined.propagation = (refined.propagation + 0.1).clamp(0.0, 1.0);
            reasons.insert(
                "propagation".into(),
                "Raised temporal propagation for smoother inter-frame stability".into(),
            );
        }
        // If feedback specifies explicit object/color directives, promote it to prompt.
        if !parse_color_prompt(Some(note)).is_empty() && refined.prompt.is_none() {
            refined.prompt = Some(note.trim().chars().take(512).collect());
            reasons.insert(
                "prompt".into(),
                "Promoted object/color directives from user feedback into prompt".into(),
            );
        }
    }

    if analysis.ambiguity_score > 0.6
        && refined.semantic_anchors.is_empty()
        && refined.saturation == current.saturation
        && refined.tolerance == current.tolerance
    {
        refined.refinement_passes = (refined.refinement_passes + 1).min(5);
        reasons.insert(
            "refinement_passes".into(),
            "Added diffusion pass for ambiguous scene coherence".into(),
        );
    }

    let diff = compute_parameter_diff(current, &refined, &reasons);
    (refined, diff)
}

/// Fast O(N) edge-preserving guided filter (He, Sun & Tang 2013) using
/// integral images. Guidance `Y` preserves sharp luminance edges while removing
/// chroma haloing and superpixel seams.
fn guided_filter_chroma(
    y_plane: &[f32],
    cr_in: &[f32],
    cb_in: &[f32],
    width: usize,
    height: usize,
    radius: usize,
    eps: f64,
) -> (Vec<f32>, Vec<f32>) {
    let n = width * height;
    if width < 8 || height < 8 || radius == 0 || n == 0 {
        return (cr_in.to_vec(), cb_in.to_vec());
    }
    let r = radius.min(width / 4).min(height / 4).max(1);
    let box_mean = |src: &[f64]| -> Vec<f64> {
        let stride = width + 1;
        let mut sat = vec![0.0f64; (height + 1) * stride];
        for y in 0..height {
            let mut row_acc = 0.0f64;
            for x in 0..width {
                row_acc += src[y * width + x];
                sat[(y + 1) * stride + (x + 1)] = sat[y * stride + (x + 1)] + row_acc;
            }
        }
        let mut out = vec![0.0f64; n];
        for y in 0..height {
            let y0 = y.saturating_sub(r);
            let y1 = (y + r + 1).min(height);
            for x in 0..width {
                let x0 = x.saturating_sub(r);
                let x1 = (x + r + 1).min(width);
                let area = ((y1 - y0) * (x1 - x0)) as f64;
                let sum = sat[y1 * stride + x1] - sat[y0 * stride + x1]
                    - sat[y1 * stride + x0]
                    + sat[y0 * stride + x0];
                out[y * width + x] = sum / area;
            }
        }
        out
    };

    let y64: Vec<f64> = y_plane.iter().map(|&v| f64::from(v)).collect();
    let yy: Vec<f64> = y64.iter().map(|&v| v * v).collect();
    let mean_y = box_mean(&y64);
    let mean_yy = box_mean(&yy);

    let filter_channel = |p_in: &[f32]| -> Vec<f32> {
        let p64: Vec<f64> = p_in.iter().map(|&v| f64::from(v)).collect();
        let yp: Vec<f64> = y64.iter().zip(&p64).map(|(&y, &p)| y * p).collect();
        let mean_p = box_mean(&p64);
        let mean_yp = box_mean(&yp);
        let mut a = vec![0.0f64; n];
        let mut b = vec![0.0f64; n];
        for i in 0..n {
            let var_y = (mean_yy[i] - mean_y[i] * mean_y[i]).max(0.0);
            let cov_yp = mean_yp[i] - mean_y[i] * mean_p[i];
            let ai = cov_yp / (var_y + eps);
            a[i] = ai;
            b[i] = mean_p[i] - ai * mean_y[i];
        }
        let mean_a = box_mean(&a);
        let mean_b = box_mean(&b);
        let mut out = vec![0.0f32; n];
        for i in 0..n {
            out[i] = (mean_a[i] * y64[i] + mean_b[i]) as f32;
        }
        out
    };

    (filter_channel(cr_in), filter_channel(cb_in))
}

/// Calibrated BT.709 `(R'-Y', B'-Y')` chrominance centroids for the 8 semantic
/// material classes: `[sky, water, foliage, skin, earth_wood, architecture, shadow, highlight]`.
const SEMANTIC_PALETTE: [Chroma; 8] = [
    Chroma { red: -0.218, blue: 0.278 }, // sky
    Chroma { red: -0.175, blue: 0.235 }, // water
    Chroma { red: -0.138, blue: -0.196 }, // foliage
    Chroma { red: 0.178, blue: -0.122 }, // skin
    Chroma { red: 0.145, blue: -0.132 }, // earth / wood / sand
    Chroma { red: 0.026, blue: -0.016 }, // architecture / stone
    Chroma { red: -0.062, blue: 0.094 }, // deep shadow (cool)
    Chroma { red: -0.088, blue: 0.108 }, // bright highlight / open sky
];

/// A source luminance plane paired with a color field. Alpha on a guide is
/// confidence, never a replacement for the source's own alpha.
pub struct Reference {
    width: usize,
    height: usize,
    points: Vec<Point>,
    _memory: BudgetLease,
}

impl Reference {
    fn plane_with_accel(
        source: &Frame,
        workers: usize,
        allow_simd: bool,
        precomputed_luma: Option<&[f32]>,
        stop: &AtomicBool,
    ) -> R<(Self, &'static str)> {
        let n = geometry(source)?;
        let memory = reserve_budget((n as u64).saturating_mul(size_of::<Point>() as u64))?;
        let mut points = buffer(n)?;
        let weights = source.weights();
        let luma_backend: &'static str;
        if let Some(luma) = precomputed_luma {
            luma_backend = "gpu_luma";
            parallel(&mut points, workers, stop, |i| Point {
                y: luma[i],
                coverage: source
                    .alpha
                    .as_ref()
                    .map_or(1.0, |alpha| alpha[i] as f32 / 65535.0),
                color: Chroma::default(),
            })?;
        } else {
            let mut luma = buffer::<f32>(n)?;
            let w32 = [weights[0] as f32, weights[1] as f32, weights[2] as f32];
            if workers == 1 {
                luma_backend = disc_os_ffi::simd_kernels::colorize_luma_plane_f32(
                    &source.red,
                    &source.green,
                    &source.blue,
                    w32,
                    &mut luma,
                    allow_simd,
                );
            } else {
                luma_backend =
                    disc_os_ffi::simd_kernels::colorization_luma_vector_backend(allow_simd);
                thread::scope(|scope| -> R<()> {
                    let mut handles = Vec::new();
                    handles
                        .try_reserve_exact(workers)
                        .map_err(|e| format!("Worker allocation: {e}"))?;
                    let mut tail = luma.as_mut_slice();
                    let mut start = 0usize;
                    for i in 0..workers {
                        checkpoint(stop)?;
                        let count = n / workers + usize::from(i < n % workers);
                        let (band, rest) = tail.split_at_mut(count);
                        tail = rest;
                        let r = &source.red[start..start + count];
                        let g = &source.green[start..start + count];
                        let b = &source.blue[start..start + count];
                        handles.push(
                            thread::Builder::new()
                                .spawn_scoped(scope, move || {
                                    disc_os_ffi::simd_kernels::colorize_luma_plane_f32(
                                        r, g, b, w32, band, allow_simd,
                                    );
                                })
                                .map_err(|e| format!("Cannot start colorization worker: {e}"))?,
                        );
                        start += count;
                    }
                    for handle in handles {
                        handle.join().map_err(|_| "Colorization worker stopped")?;
                    }
                    Ok(())
                })?;
            }
            parallel(&mut points, workers, stop, |i| Point {
                y: luma[i],
                coverage: source
                    .alpha
                    .as_ref()
                    .map_or(1.0, |alpha| alpha[i] as f32 / 65535.0),
                color: Chroma::default(),
            })?;
        }
        Ok((
            Self {
                width: source.width,
                height: source.height,
                points,
                _memory: memory,
            },
            luma_backend,
        ))
    }

    /// Align a colored image to a source presentation frame. Resample only
    /// chroma, using alpha-weighted bilinear interpolation at pixel centers.
    pub fn new(source: &Frame, painted: &Frame, settings: &Settings, stop: &AtomicBool) -> R<Self> {
        geometry(painted)?;
        let workers = settings.worker_count();
        let allow_simd = !matches!(settings.accelerator, AcceleratorMode::Cpu);
        let (mut layer, _) = Self::plane_with_accel(source, workers, allow_simd, None, stop)?;
        let weights = painted.weights();
        let axis = |pos: usize, from: usize, to: usize| {
            let p =
                ((pos as f64 + 0.5) * from as f64 / to as f64 - 0.5).clamp(0.0, (from - 1) as f64);
            [
                (p as usize, 1.0 - p.fract()),
                ((p as usize + 1).min(from - 1), p.fract()),
            ]
        };
        let mut visible = false;
        for (i, point) in layer.points.iter_mut().enumerate() {
            checkpoint(stop)?;
            let mut sum = [0.0; 3];
            for (row, dy) in axis(i / source.width, painted.height, source.height) {
                for (col, dx) in axis(i % source.width, painted.width, source.width) {
                    let j = row * painted.width + col;
                    let weight = dx
                        * dy
                        * painted
                            .alpha
                            .as_ref()
                            .map_or(1.0, |a| f64::from(a[j]) / 65535.0);
                    let y = light(painted, j, weights);
                    sum[0] += weight * (f64::from(painted.red[j]) / 65535.0 - y);
                    sum[1] += weight * (f64::from(painted.blue[j]) / 65535.0 - y);
                    sum[2] += weight;
                }
            }
            if point.coverage > 0.0 {
                point.coverage = sum[2] as f32;
            }
            if point.coverage > 0.0 {
                point.color = Chroma {
                    red: (sum[0] / sum[2]) as f32,
                    blue: (sum[1] / sum[2]) as f32,
                };
                visible |= point.color.red.abs().max(point.color.blue.abs()) > f32::EPSILON;
            }
        }
        if !visible {
            return Err("The reference frame contains no visible color".into());
        }
        Ok(layer)
    }

    fn cross(&self, i: usize, radius: usize) -> [f32; 4] {
        let x = i % self.width;
        let y = i / self.width;
        let neighbors = [
            i - x.min(radius),
            i + (self.width - 1 - x).min(radius),
            i - y.min(radius) * self.width,
            i + (self.height - 1 - y).min(radius) * self.width,
        ];
        neighbors.map(|j| {
            if self.points[j].coverage > 0.0 {
                self.points[j].y
            } else {
                self.points[i].y
            }
        })
    }

    fn diagonals(&self, i: usize, radius: usize) -> [f32; 4] {
        let x = i % self.width;
        let y = i / self.width;
        let lx = x.saturating_sub(radius);
        let rx = (x + radius).min(self.width - 1);
        let ty = y.saturating_sub(radius);
        let by = (y + radius).min(self.height - 1);
        let neighbors = [
            ty * self.width + lx,
            ty * self.width + rx,
            by * self.width + lx,
            by * self.width + rx,
        ];
        neighbors.map(|j| {
            if self.points[j].coverage > 0.0 {
                self.points[j].y
            } else {
                self.points[i].y
            }
        })
    }

    /// Segment the luminance frame into edge-respecting SLIC-inspired
    /// superpixel instances and compute multi-scale per-instance material
    /// descriptors, salience, and prompt-guided color priors.
    fn segment_instances(
        &self,
        radius: usize,
        tolerance: f64,
        scene: &SceneAnalysis,
        directives: &[PromptDirective],
        weights: [f64; 3],
    ) -> Option<InstanceMap> {
        if self.width < 8 || self.height < 8 {
            return None;
        }
        let n = self.points.len();
        let step = (self.width.min(self.height) / 6).clamp(6, 24);
        let gx = self.width.div_ceil(step);
        let gy = self.height.div_ceil(step);
        let k = gx * gy;
        if k == 0 {
            return None;
        }

        // Seed cluster centers on a regular grid, nudged to lowest-gradient
        // pixel in a 3x3 neighborhood so seeds stay off strong edges.
        let mut centers = vec![(0.0f32, 0.0f32, 0.0f32); k]; // (x, y, luma)
        for cy in 0..gy {
            for cx in 0..gx {
                let bx = (cx * step + step / 2).min(self.width - 1);
                let by = (cy * step + step / 2).min(self.height - 1);
                let mut best_x = bx;
                let mut best_y = by;
                let mut best_g = f32::INFINITY;
                for dy in -1i32..=1 {
                    let ny = (by as i32 + dy).clamp(0, self.height as i32 - 1) as usize;
                    for dx in -1i32..=1 {
                        let nx = (bx as i32 + dx).clamp(0, self.width as i32 - 1) as usize;
                        let idx = ny * self.width + nx;
                        let c = self.cross(idx, 1);
                        let g = (c[1] - c[0]).abs() + (c[3] - c[2]).abs();
                        if g < best_g {
                            best_g = g;
                            best_x = nx;
                            best_y = ny;
                        }
                    }
                }
                centers[cy * gx + cx] = (
                    best_x as f32,
                    best_y as f32,
                    self.points[best_y * self.width + best_x].y,
                );
            }
        }

        let mut labels = vec![0u32; n];
        let mut dists = vec![f32::INFINITY; n];
        let inv_s2 = 1.0f32 / ((step * step) as f32);
        let m_luma = (tolerance as f32 * 2.0).clamp(0.055, 0.22);
        let inv_m2 = 1.0f32 / (m_luma * m_luma);
        let search = step as i32;

        // 3 deterministic SLIC assignment + update iterations.
        for _ in 0..3 {
            dists.fill(f32::INFINITY);
            for (cid, &(cx, cy, cl)) in centers.iter().enumerate() {
                let x0 = (cx as i32 - search).max(0) as usize;
                let x1 = (cx as i32 + search + 1).min(self.width as i32) as usize;
                let y0 = (cy as i32 - search).max(0) as usize;
                let y1 = (cy as i32 + search + 1).min(self.height as i32) as usize;
                for y in y0..y1 {
                    let dy = y as f32 - cy;
                    let dy2 = dy * dy;
                    let row_off = y * self.width;
                    for x in x0..x1 {
                        let idx = row_off + x;
                        let dx = x as f32 - cx;
                        let dl = self.points[idx].y - cl;
                        let d = dl * dl * inv_m2 + (dx * dx + dy2) * inv_s2;
                        if d < dists[idx] {
                            dists[idx] = d;
                            labels[idx] = cid as u32;
                        }
                    }
                }
            }
            let mut sum_x = vec![0.0f64; k];
            let mut sum_y = vec![0.0f64; k];
            let mut sum_l = vec![0.0f64; k];
            let mut cnt = vec![0u32; k];
            for y in 0..self.height {
                let row_off = y * self.width;
                for x in 0..self.width {
                    let idx = row_off + x;
                    let cid = labels[idx] as usize;
                    sum_x[cid] += x as f64;
                    sum_y[cid] += y as f64;
                    sum_l[cid] += f64::from(self.points[idx].y);
                    cnt[cid] += 1;
                }
            }
            for cid in 0..k {
                if cnt[cid] > 0 {
                    let inv = 1.0 / f64::from(cnt[cid]);
                    centers[cid] = (
                        (sum_x[cid] * inv) as f32,
                        (sum_y[cid] * inv) as f32,
                        (sum_l[cid] * inv) as f32,
                    );
                }
            }
        }

        // Accumulate multi-scale descriptors per superpixel instance.
        struct Accum {
            count: u32,
            sum_x: f64,
            sum_y: f64,
            sum_l: f64,
            sum_l2: f64,
            sum_tex: f64,
            jxx: f64,
            jyy: f64,
            jxy: f64,
            above_h: u32,
            bnd_diff: f64,
            bnd_cnt: u32,
        }
        let mut acc: Vec<Accum> = (0..k)
            .map(|_| Accum {
                count: 0,
                sum_x: 0.0,
                sum_y: 0.0,
                sum_l: 0.0,
                sum_l2: 0.0,
                sum_tex: 0.0,
                jxx: 0.0,
                jyy: 0.0,
                jxy: 0.0,
                above_h: 0,
                bnd_diff: 0.0,
                bnd_cnt: 0,
            })
            .collect();
        let rad = radius.max(1);
        let horizon_row = (scene.estimated_horizon * self.height as f64) as usize;
        for y in 0..self.height {
            let row_off = y * self.width;
            for x in 0..self.width {
                let idx = row_off + x;
                if self.points[idx].coverage <= 0.0 {
                    continue;
                }
                let cid = labels[idx] as usize;
                let l = f64::from(self.points[idx].y);
                let c = self.cross(idx, rad);
                let gx_v = f64::from(c[1] - c[0]);
                let gy_v = f64::from(c[3] - c[2]);
                let lap = (f64::from(c[0] + c[1] + c[2] + c[3]) - 4.0 * l).abs();
                let a = &mut acc[cid];
                a.count += 1;
                a.sum_x += x as f64;
                a.sum_y += y as f64;
                a.sum_l += l;
                a.sum_l2 += l * l;
                a.sum_tex += (lap + 0.5 * (gx_v.abs() + gy_v.abs())).sqrt().min(1.0);
                a.jxx += gx_v * gx_v;
                a.jyy += gy_v * gy_v;
                a.jxy += gx_v * gy_v;
                if y < horizon_row {
                    a.above_h += 1;
                }
                // Boundary contrast with neighboring superpixels.
                if x + 1 < self.width {
                    let nid = labels[idx + 1] as usize;
                    if nid != cid {
                        let dl = (l - f64::from(self.points[idx + 1].y)).abs();
                        acc[cid].bnd_diff += dl;
                        acc[cid].bnd_cnt += 1;
                        acc[nid].bnd_diff += dl;
                        acc[nid].bnd_cnt += 1;
                    }
                }
                if y + 1 < self.height {
                    let nid = labels[idx + self.width] as usize;
                    if nid != cid {
                        let dl = (l - f64::from(self.points[idx + self.width].y)).abs();
                        acc[cid].bnd_diff += dl;
                        acc[cid].bnd_cnt += 1;
                        acc[nid].bnd_diff += dl;
                        acc[nid].bnd_cnt += 1;
                    }
                }
            }
        }

        let smooth = |v: f32| {
            let t = v.clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let inv_w = 1.0 / self.width.max(1) as f64;
        let inv_h = 1.0 / self.height.max(1) as f64;
        let inv_n = 1.0 / n.max(1) as f64;

        let mut descriptors = Vec::with_capacity(k);
        for a in &acc {
            if a.count == 0 {
                descriptors.push(InstanceDescriptor::default());
                continue;
            }
            let inv_c = 1.0 / f64::from(a.count);
            let cx = (a.sum_x * inv_c * inv_w) as f32;
            let cy = (a.sum_y * inv_c * inv_h) as f32;
            let mean_luma = (a.sum_l * inv_c).clamp(0.0, 1.0) as f32;
            let std_luma = (a.sum_l2 * inv_c - (mean_luma as f64).powi(2))
                .max(0.0)
                .sqrt() as f32;
            let mean_texture = (a.sum_tex * inv_c).clamp(0.0, 1.0) as f32;
            // Structure tensor coherence: ((Jxx - Jyy)^2 + 4 Jxy^2) / (Jxx + Jyy)^2.
            let trace = a.jxx + a.jyy + 1e-6;
            let aniso = (((a.jxx - a.jyy).powi(2) + 4.0 * a.jxy * a.jxy).sqrt() / trace)
                .clamp(0.0, 1.0) as f32;
            let boundary_contrast = if a.bnd_cnt > 0 {
                (a.bnd_diff / f64::from(a.bnd_cnt)).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            let above_horizon_frac = a.above_h as f32 / a.count as f32;
            let area_frac = (f64::from(a.count) * inv_n) as f32;
            let elevation = 1.0 - cy;

            // Salience: distinct compact/central midtone object separated from
            // neighbors by a clear luminance boundary.
            let center_prior =
                (1.0 - ((cx - 0.5).powi(2) + (cy - 0.55).powi(2)).sqrt() * 1.4).clamp(0.0, 1.0);
            let contrast_cue = smooth(boundary_contrast * 4.5);
            let midtone_cue = (4.0 * mean_luma * (1.0 - mean_luma)).clamp(0.0, 1.0);
            let salience = (0.45 * contrast_cue + 0.35 * center_prior + 0.20 * midtone_cue)
                .clamp(0.0, 1.0);

            // Instance-level material likelihoods combining descriptor, spatial
            // layout, and global scene context (preventing skin/sky cross-talk
            // and lower-frame sky leakage).
            let upper_sky_gate = smooth((elevation - 0.34) * 3.2);
            let p_sky = smooth((mean_luma - 0.42) * 3.0)
                * upper_sky_gate
                * (0.35 + 0.65 * above_horizon_frac)
                * (1.0 - mean_texture * 0.85)
                * (0.85 + 0.65 * scene.daylight_weight as f32);
            let mid_band = smooth((cy - 0.25) * 3.5) * (1.0 - smooth((cy - 0.72) * 3.8));
            let p_water = smooth((mean_luma - 0.22) * 2.6)
                * (1.0 - smooth((mean_luma - 0.62) * 3.5))
                * mid_band
                * (1.0 - above_horizon_frac * 0.9)
                * (1.0 - mean_texture * 0.75)
                * (0.35 + 0.65 * aniso)
                * (0.45 + 0.55 * scene.daylight_weight as f32);
            let p_foliage = smooth((mean_texture - 0.08) * 3.0)
                * (1.0 - smooth((mean_luma - 0.60) * 2.8))
                * (1.0 - upper_sky_gate * above_horizon_frac * 0.85)
                * (1.0 - 0.35 * aniso)
                * (0.95 + 0.55 * scene.daylight_weight as f32);
            let portrait_gate = (0.15 + 1.35 * scene.interior_weight as f32)
                * (1.0 - above_horizon_frac * scene.daylight_weight as f32 * 0.92)
                * (0.35 + 0.65 * center_prior);
            let p_skin = smooth((mean_luma - 0.34) * 3.4)
                * (1.0 - smooth((mean_luma - 0.78) * 3.4))
                * (1.0 - mean_texture * 0.92)
                * (1.0 - 0.50 * aniso)
                * portrait_gate;
            let p_earth = smooth((mean_luma - 0.14) * 3.4)
                * (1.0 - smooth((mean_luma - 0.74) * 2.8))
                * smooth((cy - 0.45) * 3.0)
                * (0.55 + 0.45 * mean_texture);
            let p_arch = smooth((mean_luma - 0.20) * 2.5)
                * (1.0 - smooth((mean_luma - 0.82) * 3.0))
                * (0.25 + 0.75 * aniso)
                * (1.0 - upper_sky_gate * above_horizon_frac * 0.8)
                * (0.30 + 1.15 * scene.architectural_weight as f32);
            let p_shadow = (1.0 - smooth((mean_luma - 0.08) * 3.8))
                * (0.95 + 0.5 * scene.night_weight as f32);
            let p_highlight = smooth((mean_luma - 0.78) * 4.5) * (1.0 - mean_texture * 0.6);

            let raw = [
                p_sky,
                p_water,
                p_foliage,
                p_skin,
                p_earth,
                p_arch,
                p_shadow,
                p_highlight,
            ];
            // Temperature-sharpened posterior (`gamma = 1.85`) prevents weak
            // opposite-hue classes from cancelling confident material colors to gray.
            let sharp = raw.map(|v| v.max(0.0).powf(1.85));
            let sum_sharp: f32 = sharp.iter().sum::<f32>() + 1e-6;
            let probs = sharp.map(|v| v / sum_sharp);

            let mut cr = 0.0f32;
            let mut cb = 0.0f32;
            let mut max_p = 0.0f32;
            for c_idx in 0..8 {
                cr += probs[c_idx] * SEMANTIC_PALETTE[c_idx].red;
                cb += probs[c_idx] * SEMANTIC_PALETTE[c_idx].blue;
                max_p = max_p.max(probs[c_idx]);
            }
            let envelope = 4.0 * mean_luma * (1.0 - mean_luma);
            let mut chroma = Chroma {
                red: cr * envelope,
                blue: cb * envelope,
            };
            let mut confidence = max_p;

            // Apply natural-language prompt directives directly to matching instances.
            if !directives.is_empty() {
                let prompt_env = envelope.sqrt().clamp(0.30, 1.0);
                let mut dir_w_sum = 0.0f64;
                let mut dir_peak = 0.0f64;
                let mut dir_r = 0.0f64;
                let mut dir_b = 0.0f64;
                for dir in directives {
                    let zone_w = match dir.zone {
                        SpatialZone::Any => 1.0,
                        SpatialZone::Top => smooth((0.6 - cy) * 3.0) as f64,
                        SpatialZone::Bottom => smooth((cy - 0.4) * 3.0) as f64,
                        SpatialZone::Left => smooth((0.6 - cx) * 3.0) as f64,
                        SpatialZone::Right => smooth((cx - 0.4) * 3.0) as f64,
                        SpatialZone::Center => {
                            (1.0 - ((cx - 0.5).powi(2) + (cy - 0.5).powi(2)).sqrt() * 2.2)
                                .clamp(0.0, 1.0) as f64
                        }
                    };
                    let class_w = match dir.target {
                        PromptTarget::Sky => {
                            (smooth((probs[0] - 0.16) * 3.4) * upper_sky_gate) as f64
                        }
                        PromptTarget::Water => {
                            let water_like = probs[1].max(
                                mid_band
                                    * (1.0 - mean_texture * 0.8)
                                    * smooth((mean_luma - 0.22) * 3.0)
                                    * (1.0 - smooth((mean_luma - 0.56) * 4.5)),
                            );
                            smooth((water_like - 0.18) * 3.4) as f64
                        }
                        PromptTarget::Foliage => {
                            let foliage_like = probs[2].max(
                                smooth((mean_texture - 0.08) * 3.5)
                                    * (1.0 - upper_sky_gate * above_horizon_frac * 0.85)
                                    * (1.0 - smooth((mean_luma - 0.60) * 3.0)),
                            );
                            smooth((foliage_like - 0.16) * 3.4) as f64
                        }
                        PromptTarget::Skin => smooth((probs[3] - 0.18) * 3.4) as f64,
                        PromptTarget::EarthWood => {
                            let ground_like = probs[4].max(
                                smooth((cy - 0.60) * 4.0) * smooth((mean_luma - 0.35) * 2.5),
                            );
                            smooth((ground_like - 0.18) * 3.4) as f64
                        }
                        PromptTarget::Architecture => {
                            let arch_like = probs[5].max(
                                (1.0 - upper_sky_gate)
                                    * aniso
                                    * smooth((boundary_contrast - 0.05) * 4.0),
                            );
                            smooth((arch_like - 0.18) * 3.4) as f64
                        }
                        PromptTarget::Shadow => smooth((probs[6] - 0.20) * 3.4) as f64,
                        PromptTarget::Highlight => {
                            let hi_like = probs[7].max(smooth((mean_luma - 0.76) * 5.0));
                            smooth((hi_like - 0.18) * 3.4) as f64
                        }
                        PromptTarget::Foreground => {
                            // High salience, sharp-boundary, smooth-interior midtone object
                            // distinct from sky and textured foliage background.
                            let fg_like = salience
                                * (1.0 - upper_sky_gate * 0.9)
                                * (1.0 - mean_texture * 0.75)
                                * smooth((boundary_contrast - 0.05) * 5.5);
                            smooth((fg_like - 0.14) * 3.6) as f64
                        }
                        PromptTarget::Background => {
                            f64::from((1.0 - salience * 0.85).clamp(0.0, 1.0) * 0.40)
                        }
                        PromptTarget::Global => 0.25,
                    };
                    let w = dir.strength * zone_w * class_w;
                    if w > 0.06 {
                        let raw_c =
                            Chroma::from_rgb(dir.rgb[0], dir.rgb[1], dir.rgb[2], weights);
                        let target_c = Chroma {
                            red: raw_c.red * prompt_env,
                            blue: raw_c.blue * prompt_env,
                        };
                        dir_w_sum += w;
                        dir_peak = dir_peak.max(w);
                        dir_r += w * f64::from(target_c.red);
                        dir_b += w * f64::from(target_c.blue);
                    }
                }
                if dir_w_sum > 1e-5 {
                    let target_c = Chroma {
                        red: (dir_r / dir_w_sum) as f32,
                        blue: (dir_b / dir_w_sum) as f32,
                    };
                    let share = dir_peak.min(0.96);
                    chroma = chroma.mix(target_c, share);
                    confidence = confidence.max(share as f32);
                }
            }

            descriptors.push(InstanceDescriptor {
                cx,
                cy,
                mean_luma,
                std_luma,
                mean_texture,
                orientation_coherence: aniso,
                area_frac,
                chroma,
                confidence,
            });
        }

        Some(InstanceMap {
            labels,
            descriptors,
        })
    }

    fn analyze_scene(&self, radius: usize, tolerance: f64) -> SceneAnalysis {
        let mut hist = [0u64; 256];
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut visible = 0u64;
        let mut row_luma = vec![0.0f64; self.height];
        let mut row_count = vec![0u64; self.height];
        let mut h_energy = 0.0f64;
        let mut v_energy = 0.0f64;
        let mut iso_energy = 0.0f64;
        let mut dark_rows = 0.0f64;
        let mut dark_sum = 0.0f64;
        let mut dark_sum_sq = 0.0f64;
        let mut dark_count = 0u64;
        let mut bright_rows = 0.0f64;
        let mut bright_count = 0u64;

        for (i, p) in self.points.iter().enumerate() {
            if p.coverage <= 0.0 {
                continue;
            }
            let y = f64::from(p.y).clamp(0.0, 1.0);
            visible += 1;
            sum += y;
            sum_sq += y * y;
            let row_frac = (i / self.width) as f64 / self.height as f64;
            if y < 0.06 {
                dark_rows += row_frac;
                dark_sum += y;
                dark_sum_sq += y * y;
                dark_count += 1;
            } else if y > 0.35 {
                bright_rows += row_frac;
                bright_count += 1;
            }
            let bin = ((y * 255.0).round() as usize).min(255);
            hist[bin] += 1;
            let row = i / self.width;
            row_luma[row] += y;
            row_count[row] += 1;

            let cross = self.cross(i, radius.max(1));
            let gx = f64::from((cross[1] - cross[0]).abs());
            let gy = f64::from((cross[3] - cross[2]).abs());
            v_energy += gx;
            h_energy += gy;
            iso_energy += (gx * gy).sqrt();
        }

        let denom = visible.max(1) as f64;
        let mean_luma = sum / denom;
        let std_luma = (sum_sq / denom - mean_luma * mean_luma).max(0.0).sqrt();

        let percentile = |frac: f64| -> f64 {
            let target = (frac * denom).ceil() as u64;
            let mut acc = 0u64;
            for (bin, &c) in hist.iter().enumerate() {
                acc += c;
                if acc >= target {
                    return bin as f64 / 255.0;
                }
            }
            1.0
        };
        let p05 = percentile(0.05);
        let p25 = percentile(0.25);
        let p50 = percentile(0.50);
        let p75 = percentile(0.75);
        let p95 = percentile(0.95);
        let dynamic_range = (p95 - p05).clamp(0.0, 1.0);

        let mut estimated_horizon = 0.45f64;
        if self.height >= 4 {
            let mut best_score = 0.0f64;
            let row_means: Vec<f64> = row_luma
                .iter()
                .zip(&row_count)
                .map(|(&s, &c)| if c > 0 { s / c as f64 } else { mean_luma })
                .collect();
            let lo = (self.height / 8).max(1);
            let hi = (self.height * 7 / 8).max(lo + 1).min(self.height - 1);
            for split in lo..hi {
                let top_mean = row_means[..split].iter().sum::<f64>() / split as f64;
                let bot_mean =
                    row_means[split..].iter().sum::<f64>() / (self.height - split) as f64;
                let transition = (row_means[split - 1] - row_means[split]).abs();
                let score = (top_mean - bot_mean).max(0.0) * 1.4 + transition;
                if score > best_score + 1e-6 {
                    best_score = score;
                    estimated_horizon = split as f64 / self.height as f64;
                }
            }
        }

        let horizontal_energy = (h_energy / denom).min(1.0);
        let vertical_energy = (v_energy / denom).min(1.0);
        let isotropic_texture = (iso_energy / denom).min(1.0);
        let directional_bias = (horizontal_energy - vertical_energy).abs()
            / (horizontal_energy + vertical_energy + 1e-4);

        // Orbital Earth-horizon signature: a near-black space zone sitting above a
        // broadly brighter, daylight-lit Earth surface. Night cityscapes fail the
        // mean-luma guard, interiors fail the centroid geometry, and letterboxed
        // or sky-topped architecture keeps too little near-black coverage.
        let space_share = dark_count as f64 / denom;
        let bright_share = bright_count as f64 / denom;
        let dark_centroid = if dark_count > 0 {
            dark_rows / dark_count as f64
        } else {
            1.0
        };
        let dark_std = if dark_count > 0 {
            let n = dark_count as f64;
            let m = dark_sum / n;
            ((dark_sum_sq / n) - m * m).max(0.0).sqrt()
        } else {
            1.0
        };
        let bright_centroid = if bright_count > 0 {
            bright_rows / bright_count as f64
        } else {
            0.0
        };
        let orbital_geometry = space_share >= 0.05
            && bright_share >= 0.25
            && mean_luma >= 0.26
            && dark_std <= 0.04
            && ((dark_centroid < 0.45 && bright_centroid > 0.45)
                || (dark_centroid > 0.55 && bright_centroid < 0.55));
        let orbital_gate = if orbital_geometry {
            ((space_share - 0.04) * 5.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let orbital_raw =
            if orbital_gate > 0.0 { (0.3 + orbital_gate * 2.7).clamp(0.05, 3.0) } else { 0.05 };

        let top_half_rows = (self.height / 2).max(1);
        let top_bright = (0..top_half_rows)
            .map(|r| {
                if row_count[r] > 0 {
                    row_luma[r] / row_count[r] as f64
                } else {
                    mean_luma
                }
            })
            .sum::<f64>()
            / top_half_rows as f64;
        let bottom_bright = (top_half_rows..self.height)
            .map(|r| {
                if row_count[r] > 0 {
                    row_luma[r] / row_count[r] as f64
                } else {
                    mean_luma
                }
            })
            .sum::<f64>()
            / (self.height - top_half_rows).max(1) as f64;

        let daylight_raw = ((top_bright - bottom_bright).max(0.0) * 3.0
            + dynamic_range * 1.2
            + (mean_luma - 0.35).max(0.0))
        .clamp(0.05, 3.0);
        let night_raw =
            ((0.38 - mean_luma).max(0.0) * 4.5 + (0.55 - p75).max(0.0) * 2.0).clamp(0.05, 3.0);
        // The orbital limb's single dominant horizon edge otherwise reads as
        // directional masonry structure, so gate the architectural response by
        // the orbital signature before it enters the normalized posterior.
        let arch_raw = (directional_bias * 2.5 + (horizontal_energy + vertical_energy) * 1.8)
            .clamp(0.05, 3.0)
            * (1.0 - orbital_gate * 0.65);
        let interior_raw = ((1.0 - (top_bright - bottom_bright).abs() * 2.0).max(0.0)
            + (0.28 - isotropic_texture).max(0.0) * 2.0
            + (1.0 - (mean_luma - 0.48).abs() * 2.5).max(0.0))
        .clamp(0.05, 3.0);
        let total_w = daylight_raw + night_raw + arch_raw + interior_raw + orbital_raw;
        let daylight_weight = daylight_raw / total_w;
        let night_weight = night_raw / total_w;
        let architectural_weight = arch_raw / total_w;
        let interior_weight = interior_raw / total_w;
        let orbital_weight = orbital_raw / total_w;

        let scene_class = if orbital_weight >= daylight_weight
            && orbital_weight >= night_weight
            && orbital_weight >= interior_weight
            && orbital_weight >= architectural_weight
        {
            "earth_horizon"
        } else if night_weight >= daylight_weight
            && night_weight >= interior_weight
            && night_weight >= architectural_weight
        {
            "low_key_night"
        } else if architectural_weight >= daylight_weight && architectural_weight >= interior_weight {
            "architectural"
        } else if daylight_weight >= interior_weight {
            "exterior_daylight"
        } else {
            "interior_portrait"
        }
        .to_owned();

        let mut provisional = SceneAnalysis {
            width: self.width,
            height: self.height,
            mean_luma,
            std_luma,
            p05,
            p25,
            p50,
            p75,
            p95,
            dynamic_range,
            estimated_horizon,
            horizontal_energy,
            vertical_energy,
            isotropic_texture,
            scene_class,
            daylight_weight,
            interior_weight,
            night_weight,
            architectural_weight,
            orbital_weight,
            sky_share: 0.0,
            foliage_share: 0.0,
            skin_share: 0.0,
            earth_share: 0.0,
            water_share: 0.0,
            architecture_share: 0.0,
            shadow_share: 0.0,
            highlight_share: 0.0,
            ambiguity_score: 0.0,
            instance_count: 0,
        };

        let step = (self.points.len() / 4096).max(1);
        let mut shares = [0.0f64; 8];
        let mut entropy_sum = 0.0f64;
        let mut sampled = 0usize;
        for i in (0..self.points.len()).step_by(step) {
            if self.points[i].coverage <= 0.0 {
                continue;
            }
            let (_, _, probs) = self.semantic_posterior(i, radius, tolerance, &provisional);
            let mut h = 0.0f64;
            for (k, &p) in probs.iter().enumerate() {
                shares[k] += f64::from(p);
                if p > 1e-6 {
                    h -= f64::from(p) * f64::from(p).ln();
                }
            }
            entropy_sum += h / (8.0f64).ln();
            sampled += 1;
        }
        let s_denom = sampled.max(1) as f64;
        provisional.sky_share = shares[0] / s_denom;
        provisional.water_share = shares[1] / s_denom;
        provisional.foliage_share = shares[2] / s_denom;
        provisional.skin_share = shares[3] / s_denom;
        provisional.earth_share = shares[4] / s_denom;
        provisional.architecture_share = shares[5] / s_denom;
        provisional.shadow_share = shares[6] / s_denom;
        provisional.highlight_share = shares[7] / s_denom;
        provisional.ambiguity_score = (entropy_sum / s_denom).clamp(0.0, 1.0);
        if self.width >= 8 && self.height >= 8 {
            let s = (self.width.min(self.height) / 6).clamp(6, 24);
            provisional.instance_count = self.width.div_ceil(s) * self.height.div_ceil(s);
        }
        provisional
    }

    /// Multi-scale local semantic material posterior over 8 material classes:
    /// `[sky, water, foliage, skin, earth_wood, architecture, shadow, highlight]`.
    fn semantic_posterior(
        &self,
        i: usize,
        radius: usize,
        tolerance: f64,
        scene: &SceneAnalysis,
    ) -> (Chroma, f32, [f32; 8]) {
        let l = self.points[i].y;
        let mut weight = 1.0f32;
        let mut local = l;
        let mut texture = 0.0f32;
        let mut gx_sum = 0.0f32;
        let mut gy_sum = 0.0f32;
        let affinity = |d: f32| (1.0 / (1.0 + (f64::from(d) / tolerance).powi(2))) as f32;
        for spacing in [radius, radius.saturating_mul(3)] {
            let cross = self.cross(i, spacing);
            for n in cross {
                let share = affinity(l - n);
                local += n * share;
                weight += share;
            }
            gx_sum += (cross[1] - cross[0]).abs();
            gy_sum += (cross[3] - cross[2]).abs();
            for [a, b] in [[cross[0], cross[1]], [cross[2], cross[3]]] {
                let (u, v) = (a - l, b - l);
                let ridge = if u * v > 0.0 {
                    u.abs().min(v.abs())
                } else {
                    0.0
                };
                let bend = (u + v).abs() * 0.5 * affinity(u.abs().max(v.abs()));
                texture += ridge.max(bend).sqrt();
            }
        }
        let tone = (local / weight).clamp(0.0, 1.0);
        let y_norm = (i / self.width) as f32 / self.height.max(1) as f32;
        let elevation = 1.0 - y_norm;
        let horizon = scene.estimated_horizon as f32;
        let above_horizon = ((horizon - y_norm) * 3.0 + 0.5).clamp(0.0, 1.0);
        let detail = texture.min(1.0);
        let coherence = ((gx_sum - gy_sum).abs() / (gx_sum + gy_sum + 1e-4)).clamp(0.0, 1.0);
        let smooth = |v: f32| {
            let t = v.clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };

        let p_sky = smooth((tone - 0.44) * 2.8)
            * (0.28 + 0.72 * above_horizon.max(elevation))
            * (1.0 - detail)
            * (0.75 + 0.5 * scene.daylight_weight as f32);
        let p_water = smooth((tone - 0.25) * 2.4)
            * (1.0 - smooth((tone - 0.78) * 3.5))
            * (1.0 - above_horizon)
            * (1.0 - detail * 0.8)
            * (0.4 + 0.6 * coherence)
            * (0.35 + 0.45 * scene.daylight_weight as f32);
        let p_foliage = smooth(detail)
            * (1.0 - smooth((tone - 0.58) * 2.8))
            * (1.0 - 0.45 * elevation)
            * (1.0 - 0.35 * coherence)
            * (0.85 + 0.45 * scene.daylight_weight as f32);
        let p_skin = smooth((tone - 0.32) * 3.4)
            * (1.0 - smooth((tone - 0.78) * 3.4))
            * (1.0 - detail)
            * (1.0 - 0.5 * coherence)
            * (0.55 + 0.85 * scene.interior_weight as f32);
        let p_earth = smooth((tone - 0.14) * 3.4)
            * (1.0 - smooth((tone - 0.68) * 2.8))
            * (0.4 + 0.6 * (1.0 - elevation))
            * (0.65 + 0.35 * detail);
        let p_arch = smooth((tone - 0.22) * 2.5)
            * (1.0 - smooth((tone - 0.82) * 3.0))
            * coherence
            * (0.35 + 0.9 * scene.architectural_weight as f32);
        let p_shadow = (1.0 - smooth((tone - 0.08) * 3.8))
            * (0.95 + 0.5 * scene.night_weight as f32);
        let p_highlight = smooth((tone - 0.72) * 3.6) * (1.0 - detail * 0.6);

        let raw = [
            p_sky,
            p_water,
            p_foliage,
            p_skin,
            p_earth,
            p_arch,
            p_shadow,
            p_highlight,
        ];
        let sharp = raw.map(|v| v.max(0.0).powf(1.5));
        let sum_sharp: f32 = sharp.iter().sum::<f32>() + 1e-6;
        let probs = sharp.map(|v| v / sum_sharp);

        let mut cr = 0.0f32;
        let mut cb = 0.0f32;
        let mut max_p = 0.0f32;
        for k in 0..8 {
            cr += probs[k] * SEMANTIC_PALETTE[k].red;
            cb += probs[k] * SEMANTIC_PALETTE[k].blue;
            max_p = max_p.max(probs[k]);
        }

        let envelope = 4.0 * tone * (1.0 - tone);
        let chroma = Chroma {
            red: cr * envelope,
            blue: cb * envelope,
        };
        (chroma, max_p, probs)
    }

    /// Compute full-frame semantic automatic chroma field fusing:
    /// 1. Superpixel instance-level descriptors & persistent shot memory,
    /// 2. Natural-language prompt directives,
    /// 3. Localized semantic anchors,
    /// 4. Multi-scale edge-aware affinity diffusion, and
    /// 5. Edge-preserving fast guided chroma filtering.
    fn compute_semantic_field(
        &self,
        settings: &Settings,
        weights: [f64; 3],
        scene: &SceneAnalysis,
        instances: Option<&InstanceMap>,
        workers: usize,
        stop: &AtomicBool,
    ) -> R<Vec<Chroma>> {
        let n = self.points.len();
        let _mem = reserve_budget((n as u64).saturating_mul(size_of::<(Chroma, f32)>() as u64))?;
        let mut initial = buffer::<(Chroma, f32)>(n)?;
        let anchor_data: Vec<(f64, f64, f64, f32, Chroma, f64)> = settings
            .semantic_anchors
            .iter()
            .map(|a| {
                let ax = ((a.x * (self.width.saturating_sub(1)) as f64).round() as usize)
                    .min(self.width - 1);
                let ay = ((a.y * (self.height.saturating_sub(1)) as f64).round() as usize)
                    .min(self.height - 1);
                let anchor_y = self.points[ay * self.width + ax].y;
                (a.x, a.y, a.radius, anchor_y, a.chroma(weights), a.weight)
            })
            .collect();

        let temp = settings.color_temperature as f32;
        let strength = settings.semantic_strength as f32;
        let has_prompt = settings
            .prompt
            .as_deref()
            .is_some_and(|p| !p.trim().is_empty());
        parallel(&mut initial, workers, stop, |i| {
            let (local_color, local_conf, _) =
                self.semantic_posterior(i, settings.patch_radius, settings.tolerance, scene);
            let (mut color, mut conf) = if let Some(inst_map) = instances {
                let cid = inst_map.labels[i] as usize;
                let desc = &inst_map.descriptors[cid];
                // Blend instance-coherent semantic chroma with local luminance-preserving detail.
                let inst_share = if has_prompt { 0.92 } else { 0.72 };
                (
                    local_color.mix(desc.chroma, inst_share),
                    local_conf.max(desc.confidence),
                )
            } else {
                (local_color, local_conf)
            };
            color = color.scale(strength);
            if temp.abs() > 1e-6 {
                let l = self.points[i].y;
                let env = (4.0 * l * (1.0 - l)).clamp(0.0, 1.0);
                color.red += temp * 0.095 * env;
                color.blue -= temp * 0.095 * env;
            }
            if !anchor_data.is_empty() {
                let px = (i % self.width) as f64 / self.width.max(1) as f64;
                let py = (i / self.width) as f64 / self.height.max(1) as f64;
                let ly = self.points[i].y;
                let mut total_w = 0.0f64;
                let mut peak_w = 0.0f64;
                let mut mix_r = 0.0f64;
                let mut mix_b = 0.0f64;
                for &(ax, ay, rad, anchor_y, ac, aw) in &anchor_data {
                    let dx = (px - ax) / rad;
                    let dy = (py - ay) / rad;
                    let dist2 = dx * dx + dy * dy;
                    if dist2 > 9.0 {
                        continue;
                    }
                    let spatial = (-0.5 * dist2).exp();
                    let luma_diff = f64::from(ly - anchor_y) / (settings.tolerance * 2.5);
                    let range = (-0.5 * luma_diff * luma_diff).exp();
                    let w = aw * spatial * range;
                    total_w += w;
                    peak_w = peak_w.max(w);
                    mix_r += w * f64::from(ac.red);
                    mix_b += w * f64::from(ac.blue);
                }
                if total_w > 1e-5 {
                    let target = Chroma {
                        red: (mix_r / total_w) as f32,
                        blue: (mix_b / total_w) as f32,
                    };
                    // Peak-weight mix prevents overlapping anchors from stacking past 1.0.
                    let share = peak_w.min(1.0);
                    color = color.mix(target, share);
                    conf = conf.max(share as f32);
                }
            }
            (color, conf)
        })?;

        let mut field: Vec<Chroma> = initial.iter().map(|&(c, _)| c).collect();
        let confs: Vec<f32> = initial.iter().map(|&(_, cf)| cf).collect();
        drop(initial);

        // Multi-scale edge-aware bilateral chroma diffusion propagates confident
        // instance/anchor/prompt colors across homogeneous objects while stopping
        // sharply at luminance boundaries.
        if settings.refinement_passes > 0 && self.width > 1 && self.height > 1 {
            let mut next = buffer::<Chroma>(n)?;
            let inv_tol2 = (1.0 / (settings.tolerance * settings.tolerance)) as f32;
            let scales = [
                1usize,
                settings.patch_radius.max(2),
                (settings.patch_radius.max(2) * 2).min(8),
            ];
            for pass in 0..settings.refinement_passes {
                let step = scales[pass % scales.len()];
                parallel(&mut next, workers, stop, |i| {
                    if self.points[i].coverage <= 0.0 {
                        return field[i];
                    }
                    let x = i % self.width;
                    let y = i / self.width;
                    let l0 = self.points[i].y;
                    let self_w = 1.0 + confs[i] * 2.5;
                    let mut sum_r = field[i].red * self_w;
                    let mut sum_b = field[i].blue * self_w;
                    let mut sum_w = self_w;
                    let neighbors = [
                        i - x.min(step),
                        i + (self.width - 1 - x).min(step),
                        i - y.min(step) * self.width,
                        i + (self.height - 1 - y).min(step) * self.width,
                    ];
                    for j in neighbors {
                        if j == i || self.points[j].coverage <= 0.0 {
                            continue;
                        }
                        let dl = l0 - self.points[j].y;
                        let aff = (-0.5 * dl * dl * inv_tol2).exp();
                        let nw = aff * (0.35 + 0.65 * confs[j]);
                        sum_r += field[j].red * nw;
                        sum_b += field[j].blue * nw;
                        sum_w += nw;
                    }
                    Chroma {
                        red: sum_r / sum_w,
                        blue: sum_b / sum_w,
                    }
                })?;
                std::mem::swap(&mut field, &mut next);
            }

            // Edge-preserving fast guided chroma filter removes residual
            // superpixel boundaries and aligns chroma cleanly with luminance edges.
            if self.width >= 8 && self.height >= 8 {
                let y_plane: Vec<f32> = self.points.iter().map(|p| p.y).collect();
                let cr_in: Vec<f32> = field.iter().map(|c| c.red).collect();
                let cb_in: Vec<f32> = field.iter().map(|c| c.blue).collect();
                let eps = (settings.tolerance * 0.45).powi(2).max(1e-5);
                let (cr_f, cb_f) = guided_filter_chroma(
                    &y_plane,
                    &cr_in,
                    &cb_in,
                    self.width,
                    self.height,
                    settings.patch_radius.max(2),
                    eps,
                );
                for i in 0..n {
                    if self.points[i].coverage > 0.0 {
                        field[i] = Chroma {
                            red: cr_f[i],
                            blue: cb_f[i],
                        };
                    }
                }
            }
        }
        Ok(field)
    }

    /// Coarse-to-fine 8-point gradient+luma correspondence returning `(best_index, confidence)`.
    /// Zero displacement wins exact ties so static textures and flats never crawl.
    fn correspondence_index(&self, i: usize, other: &Self, settings: &Settings) -> (usize, f64) {
        let y = self.points[i].y;
        let patch = self.cross(i, settings.patch_radius);
        let diag = self.diagonals(i, settings.patch_radius);
        let cost = |j: usize| {
            let target = other.points[j];
            if target.coverage == 0.0 {
                return f32::INFINITY;
            }
            let around = other.cross(j, settings.patch_radius);
            let around_d = other.diagonals(j, settings.patch_radius);
            let mut error = 0.0f32;
            for k in 0..4 {
                error += ((patch[k] - y) - (around[k] - target.y)).abs();
                error += 0.5 * ((diag[k] - y) - (around_d[k] - target.y)).abs();
            }
            (y - target.y).abs() + error / 12.0
        };
        let mut best = i;
        let mut error = cost(i);
        let radius = settings.search_radius.min(self.width.max(self.height) - 1);
        if radius != 0 && f64::from(error) > settings.tolerance / 8.0 {
            let (x, row) = (i % self.width, i / self.width);
            let mut step = 1usize << radius.ilog2();
            while step != 0 && error > 0.0 {
                let (cx, cy) = (best % self.width, best / self.width);
                for ny in [cy.saturating_sub(step), cy, cy.saturating_add(step)] {
                    if ny >= self.height || ny.abs_diff(row) > radius {
                        continue;
                    }
                    for nx in [cx.saturating_sub(step), cx, cx.saturating_add(step)] {
                        if nx >= self.width || nx.abs_diff(x) > radius {
                            continue;
                        }
                        let j = ny * self.width + nx;
                        let e = cost(j);
                        if e < error
                            || (e == error
                                && nx.abs_diff(x) + ny.abs_diff(row)
                                    < (best % self.width).abs_diff(x)
                                        + (best / self.width).abs_diff(row))
                        {
                            best = j;
                            error = e;
                        }
                    }
                }
                step /= 2;
            }
        }
        let residual = f64::from(error) / settings.tolerance;
        let confidence = (1.0 - residual * residual).max(0.0).powi(2);
        (best, confidence)
    }

    fn correspondence(&self, i: usize, other: &Self, settings: &Settings) -> (Point, f64) {
        let (best, confidence) = self.correspondence_index(i, other, settings);
        (other.points[best], confidence)
    }

    /// Aperture-aware forward-backward occlusion-checked temporal correspondence.
    /// Rigid non-occluded translations and homogeneous moving object interiors
    /// retain exact confidence (1.0), while true cross-boundary occlusions
    /// attenuate smoothly to prevent chroma smear.
    fn correspondence_fb(&self, i: usize, other: &Self, settings: &Settings) -> (Point, f64) {
        let (best, confidence) = self.correspondence_index(i, other, settings);
        if confidence <= 0.0 || best == i {
            return (other.points[best], confidence);
        }
        let (back, _) = other.correspondence_index(best, self, settings);
        let dx = (back % self.width).abs_diff(i % self.width);
        let dy = (back / self.width).abs_diff(i / self.width);
        let fb_dist = dx + dy;
        let same_surface = f64::from((self.points[back].y - self.points[i].y).abs())
            <= settings.tolerance * 0.5;
        let occ_factor = if fb_dist <= 2 || same_surface {
            1.0
        } else {
            let excess = (fb_dist - 2) as f64;
            1.0 / (1.0 + (excess * 0.65).powi(2))
        };
        (other.points[best], confidence * occ_factor)
    }
}

#[derive(Default, Debug)]
pub struct Statistics {
    pub frames: usize,
    pub cuts: usize,
    pub propagated_pixels: u64,
    pub max_luma_error: f64,
    pub execution: ExecutionReceipt,
    pub last_scene: Option<SceneAnalysis>,
}

pub struct Colorizer {
    settings: Settings,
    history: Option<Reference>,
    shot_memory: Vec<InstanceMemory>,
    pub stats: Statistics,
}

impl Colorizer {
    pub fn new(settings: Settings) -> R<Self> {
        settings.validate()?;
        Ok(Self {
            settings,
            history: None,
            shot_memory: Vec::new(),
            stats: Statistics::default(),
        })
    }

    /// Process one display frame. A keyframe locks direct spatial alignment
    /// and resets recurrence. Each subsequent frame also consults the original
    /// guides and occlusion-checked temporal correspondence + persistent shot
    /// instance memory, preventing motion drift and flickering.
    pub fn apply(
        &mut self,
        frame: &mut Frame,
        references: &[(&Reference, f64)],
        keyframe: bool,
        stop: &AtomicBool,
    ) -> R<()> {
        let frame_started = Instant::now();
        let settings = self.settings.clone();
        let workers = settings.worker_count();
        let allow_simd = !matches!(settings.accelerator, AcceleratorMode::Cpu);
        let policy = crate::memory_budget::shared_system_policy();
        let (accels, discovered) = discover_accelerators_snapshot();

        // Attempt optional GPU luma acceleration with process-cached measurement
        // and truthful deterministic multicore CPU SIMD fallback.
        let mut device_backend: Option<(String, String, bool, u64, u64)> = None;
        let mut fallback: Option<(String, String)> = None;
        let gpu_luma = match try_gpu_npu_luma(frame, &settings, &policy, stop) {
            Ok(res) => {
                device_backend = Some((
                    res.backend.clone(),
                    res.device_name.clone(),
                    res.unified,
                    res.resident_bytes,
                    res.transfer_bytes,
                ));
                Some(res)
            }
            Err(reason) => {
                if matches!(
                    settings.accelerator,
                    AcceleratorMode::Gpu | AcceleratorMode::Npu
                ) {
                    fallback = Some((settings.accelerator.key().to_owned(), reason));
                } else if settings.accelerator == AcceleratorMode::Auto
                    && (gpu_masked_by_env() || !accels.is_empty())
                {
                    fallback = Some(("auto_gpu_npu".to_owned(), reason));
                }
                None
            }
        };

        let (mut current, luma_backend) = Reference::plane_with_accel(
            frame,
            workers,
            allow_simd,
            gpu_luma.as_ref().map(|r| r.luma.as_slice()),
            stop,
        )?;
        let shape = (current.width, current.height);
        if references
            .iter()
            .any(|(r, weight)| (r.width, r.height) != shape || !(0.0..=1.0).contains(weight))
            || self
                .history
                .as_ref()
                .is_some_and(|h| (h.width, h.height) != shape)
        {
            return Err("Invalid reference weights or changing picture dimensions".into());
        }
        let cut = self.history.as_ref().is_some_and(|old| {
            let (distance, area) =
                current
                    .points
                    .iter()
                    .zip(&old.points)
                    .fold((0.0, 0.0), |(d, a), (p, q)| {
                        let share = f64::from(p.coverage.min(q.coverage));
                        (d + share * f64::from((p.y - q.y).abs()), a + share)
                    });
            area == 0.0 || distance > settings.scene_threshold * area
        });
        if keyframe || cut {
            self.shot_memory.clear();
        }
        let history = self
            .history
            .as_ref()
            .filter(|_| !keyframe && !cut && settings.propagation > 0.0);
        let weights = frame.weights();
        let deep = frame.depth > 8;
        let mut scene = current.analyze_scene(settings.patch_radius.max(1), settings.tolerance);
        let directives = parse_color_prompt(settings.prompt.as_deref());
        let instances = current.segment_instances(
            settings.patch_radius.max(1),
            settings.tolerance,
            &scene,
            &directives,
            weights,
        );
        if let Some(map) = &instances {
            scene.instance_count = map.descriptors.len();
        }
        // Precompute per-instance persistent shot memory fallback chroma for
        // disoccluded/low-confidence regions (consulted only when direct
        // temporal correspondence has low reliability, preserving exact
        // determinism on static or cleanly tracked pixels).
        let inst_memory_fallback: Vec<Option<(Chroma, f64)>> = match &instances {
            Some(map) if !self.shot_memory.is_empty() && history.is_some() => map
                .descriptors
                .iter()
                .map(|desc| {
                    let mut best_sim = 0.0f32;
                    let mut best_chroma = Chroma::default();
                    for mem in &self.shot_memory {
                        let dl = (desc.mean_luma - mem.mean_luma).abs()
                            / (settings.tolerance as f32 * 2.0).max(0.05);
                        let dt = (desc.mean_texture - mem.mean_texture).abs() / 0.25;
                        let ds = (desc.std_luma - mem.std_luma).abs() / 0.12;
                        let da =
                            (desc.orientation_coherence - mem.orientation_coherence).abs() / 0.35;
                        let dp = ((desc.cx - mem.cx).powi(2) + (desc.cy - mem.cy).powi(2)).sqrt()
                            / 0.45;
                        let dist2 =
                            dl * dl + 0.5 * dt * dt + 0.35 * ds * ds + 0.25 * da * da + 0.3 * dp * dp;
                        let sim = (-0.5 * dist2).exp() * mem.confidence;
                        if sim > best_sim {
                            best_sim = sim;
                            best_chroma = mem.chroma;
                        }
                    }
                    (best_sim > 0.50).then_some((best_chroma, f64::from(best_sim)))
                })
                .collect(),
            _ => Vec::new(),
        };
        let auto_field = current.compute_semantic_field(
            &settings,
            weights,
            &scene,
            instances.as_ref(),
            workers,
            stop,
        )?;

        #[derive(Clone, Copy, Default)]
        struct ChromaResult {
            display: Chroma,
            tracked: Chroma,
            inherited: bool,
        }
        let n = current.points.len();
        let _memory = reserve_budget((n as u64).saturating_mul(size_of::<ChromaResult>() as u64))?;
        let mut chroma_out = buffer::<ChromaResult>(n)?;
        parallel(&mut chroma_out, workers, stop, |i| {
            let automatic = auto_field[i];
            let mut contribution = 0.0;
            let mut guide = Chroma::default();
            for &(reference, weight) in references {
                let (point, confidence) = if keyframe {
                    (reference.points[i], 1.0)
                } else {
                    current.correspondence(i, reference, &settings)
                };
                let share = weight * confidence;
                if share > 0.0 && settings.reference_strength > 0.0 {
                    let hint = automatic.mix(
                        point.color,
                        settings.reference_strength * f64::from(point.coverage),
                    );
                    contribution += share;
                    guide = guide.mix(hint, share / contribution);
                }
            }
            let guided = contribution.min(1.0);
            let mut inherited = false;
            let mut tracked = automatic;
            let mut color = automatic;
            if let Some(old) = history {
                let (prior, confidence) = current.correspondence_fb(i, old, &settings);
                let reliable = confidence * f64::from(prior.coverage);
                let share = settings.propagation * reliable;
                color = automatic.mix(prior.color, share);
                tracked = if !references.is_empty() && settings.reference_strength > 0.0 {
                    automatic.mix(prior.color, reliable)
                } else {
                    color
                };
                // When direct pixel correspondence is occluded or uncertain,
                // consult persistent shot instance memory to keep object hues
                // consistent across disocclusions without flickering.
                if reliable < 0.45 && guided < 0.5 {
                    if let Some(map) = &instances {
                        let cid = map.labels[i] as usize;
                        if let Some(Some((mem_chroma, sim))) = inst_memory_fallback.get(cid) {
                            let recovery = settings.propagation * (1.0 - reliable) * (*sim) * 0.65;
                            color = color.mix(*mem_chroma, recovery);
                            tracked = tracked.mix(*mem_chroma, recovery);
                        }
                    }
                }
                inherited = guided < 1.0 && share > 0.0 && current.points[i].coverage > 0.0;
            }
            color = color.mix(guide, guided);
            ChromaResult {
                display: color,
                tracked: tracked.mix(guide, guided),
                inherited,
            }
        })?;
        checkpoint(stop)?;

        // Synthesize final RGB16 planes using runtime-dispatched SIMD vector
        // kernels (or scalar fallback) across workers.
        let mut luma64 = buffer::<f64>(n)?;
        let mut cr_disp = buffer::<f32>(n)?;
        let mut cb_disp = buffer::<f32>(n)?;
        for i in 0..n {
            luma64[i] = light(frame, i, weights);
            cr_disp[i] = chroma_out[i].display.red;
            cb_disp[i] = chroma_out[i].display.blue;
        }
        let mut out_r = buffer::<u16>(n)?;
        let mut out_g = buffer::<u16>(n)?;
        let mut out_b = buffer::<u16>(n)?;
        let synth_backend: &'static str;
        if workers == 1 {
            synth_backend = disc_os_ffi::simd_kernels::colorize_synthesize_rgb16_span(
                &luma64,
                &cr_disp,
                &cb_disp,
                weights,
                settings.saturation,
                deep,
                &mut out_r,
                &mut out_g,
                &mut out_b,
                allow_simd,
            );
        } else {
            synth_backend = disc_os_ffi::simd_kernels::colorization_vector_backend(allow_simd);
            thread::scope(|scope| -> R<()> {
                let mut handles = Vec::new();
                handles
                    .try_reserve_exact(workers)
                    .map_err(|e| format!("Worker allocation: {e}"))?;
                let mut r_tail = out_r.as_mut_slice();
                let mut g_tail = out_g.as_mut_slice();
                let mut b_tail = out_b.as_mut_slice();
                let mut start = 0usize;
                for i in 0..workers {
                    checkpoint(stop)?;
                    let count = n / workers + usize::from(i < n % workers);
                    let (rb, rr) = r_tail.split_at_mut(count);
                    let (gb, gr) = g_tail.split_at_mut(count);
                    let (bb, br) = b_tail.split_at_mut(count);
                    r_tail = rr;
                    g_tail = gr;
                    b_tail = br;
                    let ly = &luma64[start..start + count];
                    let cr = &cr_disp[start..start + count];
                    let cb = &cb_disp[start..start + count];
                    handles.push(
                        thread::Builder::new()
                            .spawn_scoped(scope, move || {
                                disc_os_ffi::simd_kernels::colorize_synthesize_rgb16_span(
                                    ly,
                                    cr,
                                    cb,
                                    weights,
                                    settings.saturation,
                                    deep,
                                    rb,
                                    gb,
                                    bb,
                                    allow_simd,
                                );
                            })
                            .map_err(|e| format!("Cannot start colorization worker: {e}"))?,
                    );
                    start += count;
                }
                for handle in handles {
                    handle.join().map_err(|_| "Colorization worker stopped")?;
                }
                Ok(())
            })?;
        }
        checkpoint(stop)?;

        for (i, sample) in chroma_out.into_iter().enumerate() {
            let point = &mut current.points[i];
            if point.coverage == 0.0 {
                continue;
            }
            let before = luma64[i];
            frame.red[i] = out_r[i];
            frame.green[i] = out_g[i];
            frame.blue[i] = out_b[i];
            point.color = sample.tracked;
            let error = (light(frame, i, weights) - before).abs();
            self.stats.max_luma_error = self.stats.max_luma_error.max(error);
            self.stats.propagated_pixels += u64::from(sample.inherited);
        }

        // Update persistent shot instance memory from finalized tracked colors.
        if let Some(inst_map) = &instances {
            let k = inst_map.descriptors.len();
            let mut sum_r = vec![0.0f64; k];
            let mut sum_b = vec![0.0f64; k];
            let mut cnt = vec![0u32; k];
            for (i, pt) in current.points.iter().enumerate() {
                if pt.coverage > 0.0 {
                    let cid = inst_map.labels[i] as usize;
                    sum_r[cid] += f64::from(pt.color.red);
                    sum_b[cid] += f64::from(pt.color.blue);
                    cnt[cid] += 1;
                }
            }
            self.shot_memory.clear();
            for (cid, desc) in inst_map.descriptors.iter().enumerate() {
                if cnt[cid] > 0 && desc.area_frac > 0.002 {
                    let inv = 1.0 / f64::from(cnt[cid]);
                    self.shot_memory.push(InstanceMemory {
                        mean_luma: desc.mean_luma,
                        std_luma: desc.std_luma,
                        mean_texture: desc.mean_texture,
                        orientation_coherence: desc.orientation_coherence,
                        cx: desc.cx,
                        cy: desc.cy,
                        chroma: Chroma {
                            red: (sum_r[cid] * inv) as f32,
                            blue: (sum_b[cid] * inv) as f32,
                        },
                        confidence: desc.confidence,
                    });
                }
            }
            // Keep at most 64 most confident/salient instances per shot.
            if self.shot_memory.len() > 64 {
                self.shot_memory.sort_by(|a, b| {
                    b.confidence
                        .partial_cmp(&a.confidence)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                self.shot_memory.truncate(64);
            }
        }

        let elapsed_us = frame_started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        let host_resident = (n as u64)
            .saturating_mul((size_of::<Point>() + size_of::<Chroma>() + 24) as u64);
        let unified = policy.capacity.unified
            || cfg!(target_arch = "aarch64")
            || accels.iter().any(|a| a.unified);
        let frame_receipt = if let Some((backend, dev_name, dev_unified, dev_res, dev_xfer)) =
            device_backend
        {
            ExecutionReceipt {
                requested: settings.accelerator.key().to_owned(),
                selected: format!("{backend}+{synth_backend}"),
                device_name: dev_name,
                device_class: backend,
                cpu_isa: disc_os_ffi::simd_kernels::detected_cpu_isa()
                    .into_iter()
                    .map(str::to_owned)
                    .collect(),
                workers,
                unified_memory: dev_unified,
                resident_bytes: host_resident.max(dev_res),
                transfer_bytes: dev_xfer,
                memory_mode: memory_mode_label(&policy),
                precision: if deep { "16-bit" } else { "8-bit" }.to_owned(),
                elapsed_us,
                fallback: None,
                discovered_accelerators: discovered,
            }
        } else {
            let selected = if luma_backend == synth_backend {
                synth_backend.to_owned()
            } else {
                format!("{luma_backend}+{synth_backend}")
            };
            let device_class = if selected == "cpu_scalar" {
                "cpu"
            } else {
                "cpu_vector"
            };
            ExecutionReceipt {
                requested: settings.accelerator.key().to_owned(),
                selected: selected.clone(),
                device_name: format!("Host CPU ({workers} threads, {selected})"),
                device_class: device_class.to_owned(),
                cpu_isa: disc_os_ffi::simd_kernels::detected_cpu_isa()
                    .into_iter()
                    .map(str::to_owned)
                    .collect(),
                workers,
                unified_memory: unified,
                resident_bytes: host_resident,
                transfer_bytes: 0,
                memory_mode: memory_mode_label(&policy),
                precision: if deep { "16-bit" } else { "8-bit" }.to_owned(),
                elapsed_us,
                fallback,
                discovered_accelerators: discovered,
            }
        };

        frame.depth = if deep { 16 } else { 8 };
        self.history = Some(current);
        self.stats.cuts += usize::from(cut);
        self.stats.frames += 1;
        self.stats.execution.merge(&frame_receipt);
        self.stats.last_scene = Some(scene);
        Ok(())
    }
}

