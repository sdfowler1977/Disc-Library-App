//! Continuous reconstruction of straight RGBA16 samples on a unit lattice.
//!
//! Each knot carries the value and two limited tangents of a local plane.
//! Tensor Hermite basis functions blend these planes into a C1 field (zero
//! twist). A request evaluates the field directly at the destination centres
//! or integrates it over the pixel cells. No intermediate raster is scaled.
//!
//! Compute execution supports compatible GPU/NPU acceleration through native
//! operating-system compute interfaces, runtime-dispatched CPU SIMD vector
//! kernels across Arm64 (SME2/SVE2/SVE/NEON) and x86-64 (AVX-512F/AVX2+FMA/
//! AVX2/SSE4.2), and a deterministic multicore scalar CPU baseline with
//! measured execution reporting and truthful fallback.

use crate::hdr_color::TransferFunction;
use crate::memory_budget::{self, BudgetPolicy, DispatchLease, ResourceMode};
use disc_os_ffi::simd_kernels::{
    continuous_scale_accumulate_knots_f64, continuous_scale_accumulate_precomputed_f64,
    continuous_scale_vector_backend, detected_cpu_isa, ContinuousScaleKnot,
};
use serde_json::{json, Value};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::thread;
use std::time::Instant;

type R<T> = Result<T, String>;
pub type Pixel = [u16; 4];
type Light = [f64; 4];

/// Supported compute accelerator preferences for continuous-scale upscaling.
pub const ACCELERATOR_MODES: &[&str] = &["auto", "gpu", "npu", "simd", "cpu"];

/// Compute accelerator preference for continuous-scale reconstruction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AcceleratorMode {
    /// Automatically discover and schedule compatible GPU/NPU accelerators or
    /// runtime-dispatched multicore CPU SIMD with deterministic CPU fallback.
    #[default]
    Auto,
    /// Prefer a verified compatible GPU with deterministic multicore CPU SIMD fallback.
    Gpu,
    /// Prefer a verified compatible NPU with deterministic multicore CPU SIMD fallback.
    Npu,
    /// Run directly on runtime-dispatched multicore CPU SIMD vector kernels.
    Simd,
    /// Disable GPU, NPU, and CPU vector SIMD instructions and run deterministic
    /// multicore scalar CPU code.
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
            other => Err(format!("Unknown accelerator {other}")),
        }
    }
}

/// Measured compute execution receipt distinguishing advertised host hardware
/// from actual measured execution.
#[derive(Clone, Debug, Default, PartialEq)]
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
    /// Merge frame-level receipts across a multi-frame movie export.
    pub fn merge(&mut self, other: &ExecutionReceipt) {
        if self.selected.is_empty() {
            *self = other.clone();
            return;
        }
        self.workers = self.workers.max(other.workers);
        self.resident_bytes = self.resident_bytes.max(other.resident_bytes);
        self.transfer_bytes = self.transfer_bytes.saturating_add(other.transfer_bytes);
        self.elapsed_us = self.elapsed_us.saturating_add(other.elapsed_us);
        if self.fallback.is_none() && other.fallback.is_some() {
            self.fallback = other.fallback.clone();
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

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub width: u32,
    pub height: u32,
    /// Fraction of the quintic edge residual in the cardinal basis.
    pub detail_strength: f64,
    pub antialiasing: bool,
    /// Zero follows the active CPU policy.
    pub workers: usize,
    /// Compute accelerator route (`auto`, `gpu`, `npu`, `simd`, `cpu`).
    pub accelerator: AcceleratorMode,
}

impl Settings {
    pub fn validate(self) -> R<()> {
        if self.width == 0 || self.height == 0 {
            return Err("Output width and height must be positive".into());
        }
        if !(0.0..=1.0).contains(&self.detail_strength) {
            return Err("detail_strength must be a fraction from 0 to 1".into());
        }
        Ok(())
    }
}

fn check(cancel: &AtomicBool) -> R<()> {
    if cancel.load(Ordering::Acquire) {
        return Err("Continuous-scale upscaling cancelled".into());
    }
    Ok(())
}

fn buffer<T>(length: usize) -> R<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(length)
        .map_err(|e| format!("Cannot reserve reconstruction storage: {e}"))?;
    Ok(v)
}

fn memory_mode_label(policy: &BudgetPolicy) -> String {
    match policy.mode {
        ResourceMode::Yolo => "yolo".to_owned(),
        ResourceMode::Performance => "performance".to_owned(),
        ResourceMode::Standard => "standard".to_owned(),
    }
}

fn discover_accelerators_snapshot() -> (Vec<disc_os_ffi::accel::Accelerator>, Vec<Value>) {
    let mut found = disc_os_ffi::accel::accelerators();
    found.sort_by(|a, b| {
        (a.device.kind.label(), &a.device.name, &a.device.path).cmp(&(
            b.device.kind.label(),
            &b.device.name,
            &b.device.path,
        ))
    });
    let json_list = found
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
    (found, json_list)
}

fn accelerator_route_accepts(mode: AcceleratorMode, backend: &str) -> bool {
    match mode {
        AcceleratorMode::Auto => matches!(backend, "gpu" | "npu"),
        AcceleratorMode::Gpu => backend == "gpu",
        AcceleratorMode::Npu => backend == "npu",
        AcceleratorMode::Simd | AcceleratorMode::Cpu => false,
    }
}

#[derive(Clone, Copy, Debug)]
struct Tap {
    index: usize,
    value: f64,
    slope: f64,
}

#[derive(Clone, Copy)]
struct Axis {
    source: usize,
    step: f64,
    integrate: bool,
    detail: f64,
}

impl Axis {
    fn new(source: usize, dest: u32, settings: Settings) -> Self {
        Self {
            source,
            step: source as f64 / f64::from(dest),
            integrate: settings.antialiasing && source != dest as usize,
            detail: settings.detail_strength,
        }
    }

    fn max_taps(self) -> usize {
        // A footprint crosses at most ceil(step) + 1 intervals. A point
        // always fits in one interval, even on a heavily reduced axis.
        self.source.min(if self.integrate {
            self.step.ceil() as usize + 2
        } else {
            2
        })
    }

    // Right-hand value and both tangents. The quintic minus cubic residual
    // vanishes with its derivative at the endpoints. Sharing its correction
    // between the tangents makes it exactly zero on a linear ramp.
    fn basis(self, t: f64) -> [f64; 3] {
        let u = 1.0 - t;
        let edge = self.detail * 3.0 * t * t * u * u * (2.0 * t - 1.0);
        [
            t * t * (3.0 - 2.0 * t) + edge,
            t * u * u - 0.5 * edge,
            -u * t * t - 0.5 * edge,
        ]
    }

    fn weights(self, dst: usize, taps: &mut Vec<Tap>) {
        let centre = (dst as f64 + 0.5) * self.step - 0.5;
        let mut add = |index: usize, value: f64, slope: f64| {
            if let Some(last) = taps.last_mut().filter(|s| s.index == index) {
                last.value += value;
                last.slope += slope;
            } else if value != 0.0 || slope != 0.0 {
                taps.push(Tap {
                    index,
                    value,
                    slope,
                });
            }
        };
        let end = self.source - 1;
        if !self.integrate {
            let x = centre.clamp(0.0, end as f64);
            let i = x.floor() as usize;
            let [v, a, b] = self.basis(x - i as f64);
            add(i, 1.0 - v, a);
            add((i + 1).min(end), v, b);
            return;
        }

        // Split at every source knot, including on extreme reductions.
        // Three-point Gaussian quadrature is exact for this degree-five
        // polynomial and avoids subtracting nearly equal antiderivatives.
        let left = dst as f64 * self.step - 0.5;
        let right = (dst + 1) as f64 * self.step - 0.5;
        let span = right - left;
        if left < 0.0 {
            add(0, (right.min(0.0) - left) / span, 0.0);
        }
        let mut x = left.max(0.0);
        let stop = right.min(end as f64);
        while x < stop {
            let i = x.floor() as usize;
            let next = stop.min((i + 1) as f64);
            let mid = (x + next) * 0.5 - i as f64;
            let offset = (next - x) * 0.5 * (3.0_f64 / 5.0).sqrt();
            let lo = self.basis(mid - offset);
            let hi = self.basis(mid + offset);
            let centre = self.basis(mid);
            let weight = (next - x) / span;
            let integral = |k: usize| (5.0 * (lo[k] + hi[k]) + 8.0 * centre[k]) * weight / 18.0;
            let v = integral(0);
            add(i, weight - v, integral(1));
            add(i + 1, v, integral(2));
            x = next;
        }
        if right > end as f64 {
            add(end, (right - left.max(end as f64)) / span, 0.0);
        }
    }
}

#[derive(Clone, Copy)]
enum Curve {
    Signal(TransferFunction),
    Srgb,
    Linear,
}

impl Curve {
    fn new(transfer: Option<u16>) -> Self {
        match transfer {
            Some(1 | 6 | 14 | 15) => Self::Signal(TransferFunction::HighDefinition),
            Some(16) => Self::Signal(TransferFunction::PerceptualQuantiser),
            Some(18) => Self::Signal(TransferFunction::HybridLogarithmic),
            None | Some(13) => Self::Srgb,
            _ => Self::Linear,
        }
    }

    fn decode(self, x: f64) -> f64 {
        match self {
            Self::Signal(curve) => curve.to_linear(x),
            Self::Srgb if x <= 0.04045 => x / 12.92,
            Self::Srgb => ((x + 0.055) / 1.055).powf(2.4),
            Self::Linear => x,
        }
    }

    fn encode(self, x: f64) -> f64 {
        match self {
            Self::Signal(curve) => curve.from_linear(x),
            Self::Srgb if x <= 0.0031308 => x * 12.92,
            Self::Srgb => 1.055 * x.powf(1.0 / 2.4) - 0.055,
            Self::Linear => x,
        }
    }
}

/// The harmonic mean keeps a tangent on the common side of two secants.
/// Opposite signs and plateaux have a stationary point at the knot.
fn harmonic_tangent(l: f64, r: f64) -> f64 {
    if l * r > 0.0 {
        2.0 * l * r / (l + r)
    } else {
        0.0
    }
}

/// Verified accelerator output from either full separable GPU matrix
/// reconstruction or GPU/NPU secant-field extraction paired with multicore CPU
/// SIMD accumulation.
enum AcceleratorDispatch {
    FullFrame {
        pixels: Vec<Pixel>,
        _lease: DispatchLease,
        backend: String,
        device_name: String,
        unified: bool,
        resident_bytes: u64,
        transfer_bytes: u64,
        precision: &'static str,
    },
    SecantField {
        values: Vec<Light>,
        tangents_x: Vec<Light>,
        tangents_y: Vec<Light>,
        _lease: DispatchLease,
        backend: String,
        device_name: String,
        unified: bool,
        resident_bytes: u64,
        transfer_bytes: u64,
        precision: &'static str,
    },
}

/// Reusable geometry and transfer table. The only destination pixels in
/// flight are ordered row segments, one per worker plus the consumer's row.
pub struct Plan {
    source_width: usize,
    width: usize,
    height: usize,
    x: Vec<Tap>,
    ranges: Vec<usize>,
    y: Axis,
    curve: Curve,
    table: Vec<f64>,
    workers: usize,
    segments: usize,
    accelerator: AcceleratorMode,
    policy: BudgetPolicy,
    plan_bytes: u64,
    _lease: DispatchLease,
}

impl Plan {
    pub fn new(
        source: (usize, usize),
        transfer: Option<u16>,
        settings: Settings,
        policy: &BudgetPolicy,
        cancel: &AtomicBool,
    ) -> R<Self> {
        check(cancel)?;
        settings.validate()?;
        let (sw, sh) = source;
        if sw == 0
            || sh == 0
            || sw.checked_mul(sh).is_none()
            || sw > u32::MAX as usize
            || sh > u32::MAX as usize
        {
            return Err("Invalid reconstruction source dimensions".into());
        }
        let width = settings.width as usize;
        let height = settings.height as usize;
        let workers = if settings.workers == 0 {
            memory_budget::auto_parallel_encodes(policy.mode, memory_budget::host_cpu_cores())
        } else {
            settings.workers
        };
        let segments = workers.div_ceil(height).min(width);
        height.checked_mul(segments).ok_or("Output grid overflow")?;
        let x_axis = Axis::new(sw, settings.width, settings);
        let y = Axis::new(sh, settings.height, settings);
        let xtaps = width
            .checked_mul(x_axis.max_taps())
            .ok_or("Horizontal footprint overflow")?;
        let bytes =
            (xtaps as u128 + x_axis.max_taps() as u128 + workers as u128 * y.max_taps() as u128)
                * size_of::<Tap>() as u128
                + (width as u128 + 1) * size_of::<usize>() as u128
                + 65536 * size_of::<f64>() as u128
                + ((workers as u128 + 1) * width.div_ceil(segments) as u128 + width as u128)
                    * size_of::<Pixel>() as u128
                + workers as u128 * size_of::<mpsc::Receiver<R<Vec<Pixel>>>>() as u128;
        let plan_bytes = u64::try_from(bytes).map_err(|_| "Reconstruction memory size overflow")?;
        let _lease = memory_budget::reserve_dispatch(policy, plan_bytes, None)?;
        let curve = Curve::new(transfer);
        let mut table = buffer(65536)?;
        table.extend((0..=u16::MAX).map(|v| curve.decode(f64::from(v) / 65535.0)));
        let mut x = buffer(xtaps)?;
        let mut ranges = buffer(width + 1)?;
        let mut taps = buffer(x_axis.max_taps())?;
        for col in 0..width {
            check(cancel)?;
            ranges.push(x.len());
            // Never combine taps across a pixel boundary.
            taps.clear();
            x_axis.weights(col, &mut taps);
            x.extend_from_slice(&taps);
        }
        ranges.push(x.len());
        Ok(Self {
            source_width: sw,
            width,
            height,
            x,
            ranges,
            y,
            curve,
            table,
            workers,
            segments,
            accelerator: settings.accelerator,
            policy: policy.clone(),
            plan_bytes,
            _lease,
        })
    }

    pub fn workers(&self) -> usize {
        self.workers
    }

    pub fn accelerator(&self) -> AcceleratorMode {
        self.accelerator
    }

    #[inline]
    fn decode_light(&self, pixel: Pixel) -> Light {
        let [r, g, b, alpha] = pixel;
        let a = f64::from(alpha) / 65535.0;
        [
            self.table[r as usize] * a,
            self.table[g as usize] * a,
            self.table[b as usize] * a,
            a,
        ]
    }

    #[inline]
    fn encode_light(&self, sum: Light) -> Pixel {
        let alpha = (sum[3] * 65535.0).round() as u16;
        if alpha == 0 {
            return [0; 4];
        }
        let rgb =
            |v: f64| (self.curve.encode((v / sum[3]).clamp(0.0, 1.0)) * 65535.0).round() as u16;
        [rgb(sum[0]), rgb(sum[1]), rgb(sum[2]), alpha]
    }

    fn pixel_with_knots(
        &self,
        source: &impl Fn(usize) -> Pixel,
        x: usize,
        rows: &[Tap],
        knots: &mut Vec<ContinuousScaleKnot>,
        allow_simd: bool,
    ) -> (Pixel, &'static str) {
        let columns = &self.x[self.ranges[x]..self.ranges[x + 1]];
        if rows.len() == 1 && columns.len() == 1 {
            return (
                source(rows[0].index * self.source_width + columns[0].index),
                continuous_scale_vector_backend(allow_simd),
            );
        }
        let w = self.source_width;
        let h = self.y.source;
        knots.clear();
        for row in rows {
            for col in columns {
                let i = row.index * w + col.index;
                let center = self.decode_light(source(i));
                let raw_dx = col.slope * row.value;
                let raw_dy = row.slope * col.value;
                let (dx, left, right) = if raw_dx != 0.0 && col.index > 0 && col.index + 1 < w {
                    (
                        raw_dx,
                        self.decode_light(source(i - 1)),
                        self.decode_light(source(i + 1)),
                    )
                } else {
                    (0.0, center, center)
                };
                let (dy, up, down) = if raw_dy != 0.0 && row.index > 0 && row.index + 1 < h {
                    (
                        raw_dy,
                        self.decode_light(source(i - w)),
                        self.decode_light(source(i + w)),
                    )
                } else {
                    (0.0, center, center)
                };
                knots.push(ContinuousScaleKnot {
                    center,
                    left,
                    right,
                    up,
                    down,
                    weight: col.value * row.value,
                    dx,
                    dy,
                });
            }
        }
        let (sum, backend) = continuous_scale_accumulate_knots_f64(knots, allow_simd);
        (self.encode_light(sum), backend)
    }

    fn build_cpu_receipt(
        &self,
        selected: &str,
        elapsed_us: u64,
        fallback: Option<(String, String)>,
    ) -> ExecutionReceipt {
        let (accels, discovered) = discover_accelerators_snapshot();
        let device_class = if selected == "cpu_scalar" {
            "cpu"
        } else {
            "cpu_vector"
        };
        let unified = self.policy.capacity.unified
            || cfg!(target_arch = "aarch64")
            || accels.iter().any(|a| a.unified);
        ExecutionReceipt {
            requested: self.accelerator.key().to_owned(),
            selected: selected.to_owned(),
            device_name: format!("Host CPU ({} threads, {selected})", self.workers),
            device_class: device_class.to_owned(),
            cpu_isa: detected_cpu_isa().into_iter().map(str::to_owned).collect(),
            workers: self.workers,
            unified_memory: unified,
            resident_bytes: self.plan_bytes,
            transfer_bytes: 0,
            memory_mode: memory_mode_label(&self.policy),
            precision: "rgba16_f64".to_owned(),
            elapsed_us,
            fallback,
            discovered_accelerators: discovered,
        }
    }

    /// Attempt compatible GPU/NPU acceleration via native OS compute interfaces
    /// (`disc_os_ffi::compute::convolve` and `disc_os_ffi::compute::matmul_gpu`),
    /// enforcing active R16 memory budgets and validating readback accuracy
    /// against the deterministic `f64` reference before accepting any output.
    fn try_accelerator_dispatch(
        &self,
        source: &impl Fn(usize) -> Pixel,
        cancel: &AtomicBool,
    ) -> Result<AcceleratorDispatch, (Option<String>, String)> {
        if matches!(
            self.accelerator,
            AcceleratorMode::Cpu | AcceleratorMode::Simd
        ) {
            return Err((None, "CPU/SIMD route selected".into()));
        }
        let sw = self.source_width;
        let sh = self.y.source;
        if sw < 16 || sh < 16 || self.width < 16 || self.height < 16 {
            return Err((
                None,
                "picture dimensions below GPU/NPU tile threshold".into(),
            ));
        }
        let report = match self.accelerator {
            AcceleratorMode::Gpu => disc_os_ffi::compute::probe_gpu_only(),
            AcceleratorMode::Npu | AcceleratorMode::Auto => disc_os_ffi::compute::probe(),
            AcceleratorMode::Simd | AcceleratorMode::Cpu => unreachable!(),
        };
        let plane = sw
            .checked_mul(sh)
            .ok_or_else(|| (None, "source dimensions overflow".to_owned()))?;
        let chw_len = plane
            .checked_mul(4)
            .ok_or_else(|| (None, "accelerator input tensor overflows".to_owned()))?;
        let secant_len = plane
            .checked_mul(16)
            .ok_or_else(|| (None, "accelerator secant tensor overflows".to_owned()))?;
        let transfer_bytes =
            (chw_len.saturating_add(secant_len)).saturating_mul(size_of::<f32>()) as u64;
        let filter_bytes = (16 * 4 * 9 * size_of::<f32>()) as u64;
        let device_resident = transfer_bytes.saturating_add(filter_bytes);

        let Some(device) = report.devices.iter().find(|d| {
            let verified = match d.backend.as_str() {
                "gpu" => report.gpu.is_ok(),
                "npu" => report.npu.is_ok(),
                _ => false,
            };
            if !verified || !accelerator_route_accepts(self.accelerator, &d.backend) {
                return false;
            }
            let mut dev_policy = self.policy.clone();
            dev_policy.capacity.accelerator_total = d
                .dedicated_bytes
                .filter(|v| *v != 0)
                .or(d.shared_bytes)
                .unwrap_or(0);
            dev_policy.mode.is_yolo() || dev_policy.accelerator_ceiling() >= device_resident
        }) else {
            return Err((
                None,
                "no verified compatible GPU/NPU device within memory budget".into(),
            ));
        };

        let dev_backend = device.backend.clone();
        let dev_id = format!("{}:{}", device.backend, device.id);
        let dev_name = format!("{} ({})", device.name, dev_id);
        let unified = device.dedicated_bytes.unwrap_or(0) == 0;

        // Reserve host storage for CHW input + readback + tangent planes.
        let host_bytes = (chw_len.saturating_mul(size_of::<f32>()) as u64)
            .saturating_add((plane.saturating_mul(3 * size_of::<Light>())) as u64);
        let lease = memory_budget::reserve_dispatch(&self.policy, host_bytes, None)
            .map_err(|e| (Some(dev_backend.clone()), e))?;

        let mut chw = vec![0.0f32; chw_len];
        let mut values = Vec::new();
        values.try_reserve_exact(plane).map_err(|e| {
            (
                Some(dev_backend.clone()),
                format!("Host light reserve failed: {e}"),
            )
        })?;
        for row in 0..sh {
            check(cancel).map_err(|e| (Some(dev_backend.clone()), e))?;
            for col in 0..sw {
                let idx = row * sw + col;
                let light = self.decode_light(source(idx));
                values.push(light);
                for ch in 0..4 {
                    chw[ch * plane + idx] = light[ch] as f32;
                }
            }
        }

        // OIHW 3x3 depthwise secant filters:
        //   0..4:   left secant  (v - left)
        //   4..8:   right secant (right - v)
        //   8..12:  up secant    (v - up)
        //   12..16: down secant  (down - v)
        let mut weights = vec![0.0f32; 16 * 4 * 9];
        for c in 0..4 {
            let set = |w: &mut [f32], out_c: usize, tap: usize, val: f32| {
                w[(out_c * 4 + c) * 9 + tap] = val;
            };
            set(&mut weights, c, 3, -1.0);
            set(&mut weights, c, 4, 1.0);
            set(&mut weights, 4 + c, 4, -1.0);
            set(&mut weights, 4 + c, 5, 1.0);
            set(&mut weights, 8 + c, 1, -1.0);
            set(&mut weights, 8 + c, 4, 1.0);
            set(&mut weights, 12 + c, 4, -1.0);
            set(&mut weights, 12 + c, 7, 1.0);
        }

        let secants = disc_os_ffi::compute::with_job_device(&dev_id, || {
            disc_os_ffi::compute::convolve(dev_backend == "npu", &chw, sw, sh, 4, 16, &weights)
        })
        .map_err(|e| (Some(dev_backend.clone()), e))?;
        drop(chw);
        if secants.len() != secant_len || secants.iter().any(|v| !v.is_finite()) {
            return Err((
                Some(dev_backend),
                "accelerator returned non-finite or short secant readback".into(),
            ));
        }

        // Verify numerical equivalence on sampled interior knots against deterministic f64 reference.
        let step_y = ((sh - 2) / 8).max(1);
        let step_x = ((sw - 2) / 8).max(1);
        for y in (1..sh - 1).step_by(step_y) {
            for x in (1..sw - 1).step_by(step_x) {
                let idx = y * sw + x;
                for c in 0..4 {
                    let ref_lx = (values[idx][c] - values[idx - 1][c]) as f32;
                    let ref_rx = (values[idx + 1][c] - values[idx][c]) as f32;
                    let ref_ly = (values[idx][c] - values[idx - sw][c]) as f32;
                    let ref_ry = (values[idx + sw][c] - values[idx][c]) as f32;
                    let got_lx = secants[c * plane + idx];
                    let got_rx = secants[(4 + c) * plane + idx];
                    let got_ly = secants[(8 + c) * plane + idx];
                    let got_ry = secants[(12 + c) * plane + idx];
                    if (got_lx - ref_lx).abs() > 1e-4
                        || (got_rx - ref_rx).abs() > 1e-4
                        || (got_ly - ref_ly).abs() > 1e-4
                        || (got_ry - ref_ry).abs() > 1e-4
                    {
                        return Err((
                            Some(dev_backend),
                            "accelerator secant readback diverged from deterministic reference"
                                .into(),
                        ));
                    }
                }
            }
        }

        let mut tangents_x = vec![[0.0f64; 4]; plane];
        let mut tangents_y = vec![[0.0f64; 4]; plane];
        for y in 0..sh {
            check(cancel).map_err(|e| (Some(dev_backend.clone()), e))?;
            for x in 0..sw {
                let idx = y * sw + x;
                if x > 0 && x + 1 < sw {
                    for c in 0..4 {
                        tangents_x[idx][c] = harmonic_tangent(
                            f64::from(secants[c * plane + idx]),
                            f64::from(secants[(4 + c) * plane + idx]),
                        );
                    }
                }
                if y > 0 && y + 1 < sh {
                    for c in 0..4 {
                        tangents_y[idx][c] = harmonic_tangent(
                            f64::from(secants[(8 + c) * plane + idx]),
                            f64::from(secants[(12 + c) * plane + idx]),
                        );
                    }
                }
            }
        }
        drop(secants);

        // For Linux GPU devices, attempt full separable matrix-multiply
        // reconstruction when the dense basis matrices fit comfortably in budget.
        if dev_backend == "gpu"
            && sw <= 2048
            && sh <= 2048
            && self.width <= 2048
            && self.height <= 2048
        {
            if let Ok(full) = self.try_gpu_separable_matmul(
                source,
                &dev_id,
                &dev_name,
                unified,
                &values,
                &tangents_x,
                &tangents_y,
                device_resident,
                transfer_bytes,
                cancel,
            ) {
                return Ok(full);
            }
        }

        let precision = if dev_backend == "npu" {
            "rgba16_f32_npu_f64_cpu"
        } else {
            "rgba16_f32_gpu_f64_cpu"
        };
        Ok(AcceleratorDispatch::SecantField {
            values,
            tangents_x,
            tangents_y,
            _lease: lease,
            backend: dev_backend,
            device_name: dev_name,
            unified,
            resident_bytes: self.plan_bytes.saturating_add(device_resident),
            transfer_bytes: if unified { 0 } else { transfer_bytes },
            precision,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn try_gpu_separable_matmul(
        &self,
        source: &impl Fn(usize) -> Pixel,
        dev_id: &str,
        dev_name: &str,
        unified: bool,
        values: &[Light],
        tangents_x: &[Light],
        tangents_y: &[Light],
        prior_resident: u64,
        prior_transfer: u64,
        cancel: &AtomicBool,
    ) -> R<AcceleratorDispatch> {
        let sw = self.source_width;
        let sh = self.y.source;
        let dw = self.width;
        let dh = self.height;
        let wx_elems = (2 * sw)
            .checked_mul(dw)
            .ok_or("Horizontal basis matrix overflow")?;
        let wy_elems = dh
            .checked_mul(2 * sh)
            .ok_or("Vertical basis matrix overflow")?;
        let h_in_elems = (4 * sh)
            .checked_mul(2 * sw)
            .ok_or("Horizontal input matrix overflow")?;
        let v_out_elems = dh
            .checked_mul(4 * dw)
            .ok_or("Vertical output matrix overflow")?;
        let total_f32 = wx_elems
            .saturating_add(wy_elems)
            .saturating_add(h_in_elems)
            .saturating_add(v_out_elems);
        let mat_bytes = (total_f32 as u64).saturating_mul(size_of::<f32>() as u64);
        let lease = memory_budget::reserve_dispatch(&self.policy, mat_bytes, None)?;

        // Horizontal pass:
        //   H_val[4*sh, dw] = [values, tangents_x]_[4*sh, 2*sw] * [Wx_val; Wx_slope]_[2*sw, dw]
        //   H_ty[4*sh, dw]  = [tangents_y]_[4*sh, sw]           * [Wx_val]_[sw, dw]
        let mut wx_both = vec![0.0f32; wx_elems];
        let mut wx_only = vec![0.0f32; sw * dw];
        for col in 0..dw {
            for tap in &self.x[self.ranges[col]..self.ranges[col + 1]] {
                wx_both[tap.index * dw + col] = tap.value as f32;
                wx_both[(sw + tap.index) * dw + col] = tap.slope as f32;
                wx_only[tap.index * dw + col] = tap.value as f32;
            }
        }
        let mut src_val_tx = vec![0.0f32; h_in_elems];
        let mut src_ty = vec![0.0f32; 4 * sh * sw];
        for y in 0..sh {
            check(cancel)?;
            for x in 0..sw {
                let idx = y * sw + x;
                for c in 0..4 {
                    let row = y * 4 + c;
                    src_val_tx[row * (2 * sw) + x] = values[idx][c] as f32;
                    src_val_tx[row * (2 * sw) + sw + x] = tangents_x[idx][c] as f32;
                    src_ty[row * sw + x] = tangents_y[idx][c] as f32;
                }
            }
        }

        let (h_val, h_ty) = disc_os_ffi::compute::with_job_device(dev_id, || -> R<_> {
            let hv = disc_os_ffi::compute::matmul_gpu(&src_val_tx, &wx_both, 4 * sh, 2 * sw, dw)?;
            let ht = disc_os_ffi::compute::matmul_gpu(&src_ty, &wx_only, 4 * sh, sw, dw)?;
            Ok((hv, ht))
        })?;
        drop(src_val_tx);
        drop(src_ty);
        drop(wx_both);
        drop(wx_only);

        // Vertical pass:
        //   Out[dh, 4*dw] = [Wy_val, Wy_slope]_[dh, 2*sh] * [H_val_T; H_ty_T]_[2*sh, 4*dw]
        let mut wy_both = vec![0.0f32; wy_elems];
        let mut row_taps = buffer(self.y.max_taps())?;
        for y in 0..dh {
            row_taps.clear();
            self.y.weights(y, &mut row_taps);
            for tap in &row_taps {
                wy_both[y * (2 * sh) + tap.index] = tap.value as f32;
                wy_both[y * (2 * sh) + sh + tap.index] = tap.slope as f32;
            }
        }
        let mut v_in = vec![0.0f32; 2 * sh * 4 * dw];
        for y in 0..sh {
            check(cancel)?;
            for x in 0..dw {
                for c in 0..4 {
                    let dst_col = x * 4 + c;
                    let src_pos = (y * 4 + c) * dw + x;
                    v_in[y * (4 * dw) + dst_col] = h_val[src_pos];
                    v_in[(sh + y) * (4 * dw) + dst_col] = h_ty[src_pos];
                }
            }
        }
        drop(h_val);
        drop(h_ty);

        let out_f32 = disc_os_ffi::compute::with_job_device(dev_id, || {
            disc_os_ffi::compute::matmul_gpu(&wy_both, &v_in, dh, 2 * sh, 4 * dw)
        })?;
        drop(wy_both);
        drop(v_in);
        if out_f32.len() != v_out_elems || out_f32.iter().any(|v| !v.is_finite()) {
            return Err("GPU separable reconstruction returned invalid data".into());
        }

        // Verify sampled destination pixels against exact deterministic f64 reference.
        let mut knots = Vec::new();
        let step_y = (dh / 8).max(1);
        let step_x = (dw / 8).max(1);
        for y in (0..dh).step_by(step_y) {
            row_taps.clear();
            self.y.weights(y, &mut row_taps);
            for x in (0..dw).step_by(step_x) {
                let (ref_px, _) = self.pixel_with_knots(source, x, &row_taps, &mut knots, false);
                let base = (y * dw + x) * 4;
                let gpu_px = self.encode_light([
                    f64::from(out_f32[base]),
                    f64::from(out_f32[base + 1]),
                    f64::from(out_f32[base + 2]),
                    f64::from(out_f32[base + 3]),
                ]);
                for c in 0..4 {
                    if gpu_px[c].abs_diff(ref_px[c]) > 4 {
                        return Err("GPU separable reconstruction diverged from reference".into());
                    }
                }
            }
        }

        let mut pixels = buffer(dw * dh)?;
        for y in 0..dh {
            check(cancel)?;
            for x in 0..dw {
                let base = (y * dw + x) * 4;
                pixels.push(self.encode_light([
                    f64::from(out_f32[base]),
                    f64::from(out_f32[base + 1]),
                    f64::from(out_f32[base + 2]),
                    f64::from(out_f32[base + 3]),
                ]));
            }
        }
        let total_transfer = prior_transfer.saturating_add(mat_bytes);
        Ok(AcceleratorDispatch::FullFrame {
            pixels,
            _lease: lease,
            backend: "gpu".to_owned(),
            device_name: dev_name.to_owned(),
            unified,
            resident_bytes: self
                .plan_bytes
                .saturating_add(prior_resident)
                .saturating_add(mat_bytes),
            transfer_bytes: if unified { 0 } else { total_transfer },
            precision: "rgba16_f32_gpu",
        })
    }

    /// Read straight samples by source index, emit rows in raster order, and
    /// return the measured compute execution receipt.
    pub fn render_measured(
        &self,
        source: impl Fn(usize) -> Pixel + Sync,
        cancel: &AtomicBool,
        mut write: impl FnMut(usize, &[Pixel]) -> R<()>,
    ) -> R<ExecutionReceipt> {
        check(cancel)?;
        let started = Instant::now();
        let allow_simd = self.accelerator != AcceleratorMode::Cpu;
        let mut fallback: Option<(String, String)> = None;
        let mut accel_dispatch: Option<AcceleratorDispatch> = None;

        if matches!(
            self.accelerator,
            AcceleratorMode::Auto | AcceleratorMode::Gpu | AcceleratorMode::Npu
        ) {
            match self.try_accelerator_dispatch(&source, cancel) {
                Ok(dispatched) => accel_dispatch = Some(dispatched),
                Err((attempted_backend, reason)) => {
                    if matches!(
                        self.accelerator,
                        AcceleratorMode::Gpu | AcceleratorMode::Npu
                    ) {
                        fallback = Some((self.accelerator.key().to_owned(), reason));
                    } else if let Some(backend) = attempted_backend {
                        fallback = Some((backend, reason));
                    }
                }
            }
        }

        if let Some(AcceleratorDispatch::FullFrame {
            pixels,
            backend,
            device_name,
            unified,
            resident_bytes,
            transfer_bytes,
            precision,
            ..
        }) = accel_dispatch
        {
            for y in 0..self.height {
                check(cancel)?;
                let start = y * self.width;
                write(y, &pixels[start..start + self.width])?;
            }
            let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
            let (_, discovered) = discover_accelerators_snapshot();
            return Ok(ExecutionReceipt {
                requested: self.accelerator.key().to_owned(),
                selected: backend.clone(),
                device_name,
                device_class: backend,
                cpu_isa: detected_cpu_isa().into_iter().map(str::to_owned).collect(),
                workers: self.workers,
                unified_memory: unified,
                resident_bytes,
                transfer_bytes,
                memory_mode: memory_mode_label(&self.policy),
                precision: precision.to_owned(),
                elapsed_us,
                fallback: None,
                discovered_accelerators: discovered,
            });
        }

        let secant_field = match accel_dispatch {
            Some(AcceleratorDispatch::SecantField {
                values,
                tangents_x,
                tangents_y,
                _lease,
                backend,
                device_name,
                unified,
                resident_bytes,
                transfer_bytes,
                precision,
            }) => Some((
                values,
                tangents_x,
                tangents_y,
                _lease,
                backend,
                device_name,
                unified,
                resident_bytes,
                transfer_bytes,
                precision,
            )),
            _ => None,
        };

        let jobs = self.height * self.segments;
        let expected_backend = continuous_scale_vector_backend(allow_simd);
        thread::scope(|scope| {
            let mut lanes = buffer(self.workers)?;
            let source = &source;
            let secant_ref = secant_field
                .as_ref()
                .map(|(v, tx, ty, ..)| (v.as_slice(), tx.as_slice(), ty.as_slice()));
            for worker in 0..self.workers {
                check(cancel)?;
                let (send, recv) = mpsc::sync_channel(0);
                lanes.push(recv);
                thread::Builder::new()
                    .spawn_scoped(scope, move || {
                        let work = || -> R<()> {
                            let mut rows = buffer(self.y.max_taps())?;
                            let mut knots = Vec::new();
                            let mut p_vals = Vec::new();
                            let mut p_tx = Vec::new();
                            let mut p_ty = Vec::new();
                            let mut p_w = Vec::new();
                            let mut p_dx = Vec::new();
                            let mut p_dy = Vec::new();
                            for job in (worker..jobs).step_by(self.workers) {
                                check(cancel)?;
                                let segment = job % self.segments;
                                let start = segment * self.width / self.segments;
                                let end = (segment + 1) * self.width / self.segments;
                                rows.clear();
                                self.y.weights(job / self.segments, &mut rows);
                                let mut pixels = buffer(end - start)?;
                                if let Some((vals, tx, ty)) = secant_ref {
                                    for x in start..end {
                                        check(cancel)?;
                                        let cols = &self.x[self.ranges[x]..self.ranges[x + 1]];
                                        if rows.len() == 1 && cols.len() == 1 {
                                            pixels.push(source(
                                                rows[0].index * self.source_width + cols[0].index,
                                            ));
                                            continue;
                                        }
                                        p_vals.clear();
                                        p_tx.clear();
                                        p_ty.clear();
                                        p_w.clear();
                                        p_dx.clear();
                                        p_dy.clear();
                                        for row in &rows {
                                            for col in cols {
                                                let idx = row.index * self.source_width + col.index;
                                                p_vals.push(vals[idx]);
                                                p_tx.push(tx[idx]);
                                                p_ty.push(ty[idx]);
                                                p_w.push(col.value * row.value);
                                                p_dx.push(col.slope * row.value);
                                                p_dy.push(row.slope * col.value);
                                            }
                                        }
                                        let (sum, _) = continuous_scale_accumulate_precomputed_f64(
                                            &p_vals, &p_tx, &p_ty, &p_w, &p_dx, &p_dy, allow_simd,
                                        );
                                        pixels.push(self.encode_light(sum));
                                    }
                                } else {
                                    for x in start..end {
                                        check(cancel)?;
                                        let (px, _) = self.pixel_with_knots(
                                            source, x, &rows, &mut knots, allow_simd,
                                        );
                                        pixels.push(px);
                                    }
                                }
                                if send.send(Ok(pixels)).is_err() {
                                    break;
                                }
                            }
                            Ok(())
                        };
                        if let Err(e) = work() {
                            let _ = send.send(Err(e));
                        }
                    })
                    .map_err(|e| format!("Cannot start {} scaling workers: {e}", self.workers))?;
            }
            let mut row = buffer(self.width)?;
            for job in 0..jobs {
                check(cancel)?;
                let part = lanes[job % self.workers]
                    .recv()
                    .map_err(|_| "Scaling worker stopped")??;
                row.extend_from_slice(&part);
                if job % self.segments == self.segments - 1 {
                    check(cancel)?;
                    write(job / self.segments, &row)?;
                    row.clear();
                }
            }
            check(cancel)
        })?;

        let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        if let Some((
            _,
            _,
            _,
            _,
            backend,
            device_name,
            unified,
            resident_bytes,
            transfer_bytes,
            precision,
        )) = secant_field
        {
            let (_, discovered) = discover_accelerators_snapshot();
            Ok(ExecutionReceipt {
                requested: self.accelerator.key().to_owned(),
                selected: backend.clone(),
                device_name,
                device_class: backend,
                cpu_isa: detected_cpu_isa().into_iter().map(str::to_owned).collect(),
                workers: self.workers,
                unified_memory: unified,
                resident_bytes,
                transfer_bytes,
                memory_mode: memory_mode_label(&self.policy),
                precision: precision.to_owned(),
                elapsed_us,
                fallback: None,
                discovered_accelerators: discovered,
            })
        } else {
            Ok(self.build_cpu_receipt(expected_backend, elapsed_us, fallback))
        }
    }

    /// Read straight samples by source index and emit rows in raster order.
    /// Rendezvous channels provide backpressure even if the encoder stalls.
    /// Dropping the receivers releases all workers on any failure.
    pub fn render(
        &self,
        source: impl Fn(usize) -> Pixel + Sync,
        cancel: &AtomicBool,
        write: impl FnMut(usize, &[Pixel]) -> R<()>,
    ) -> R<()> {
        self.render_measured(source, cancel, write).map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(width: u32, height: u32) -> Settings {
        Settings {
            width,
            height,
            detail_strength: 0.6,
            antialiasing: true,
            workers: 3,
            accelerator: AcceleratorMode::Auto,
        }
    }

    fn render(sw: usize, pixels: &[Pixel], s: Settings) -> Vec<Pixel> {
        let stop = AtomicBool::new(false);
        let p = Plan::new(
            (sw, pixels.len() / sw),
            Some(8),
            s,
            &memory_budget::shared_system_policy(),
            &stop,
        )
        .unwrap();
        let mut output = vec![];
        p.render(
            |i| pixels[i],
            &stop,
            |y, row| {
                assert_eq!(output.len(), y * s.width as usize);
                output.extend_from_slice(row);
                Ok(())
            },
        )
        .unwrap();
        output
    }

    fn render_with_receipt(
        sw: usize,
        pixels: &[Pixel],
        s: Settings,
    ) -> (Vec<Pixel>, ExecutionReceipt) {
        let stop = AtomicBool::new(false);
        let p = Plan::new(
            (sw, pixels.len() / sw),
            Some(8),
            s,
            &memory_budget::shared_system_policy(),
            &stop,
        )
        .unwrap();
        let mut output = vec![];
        let receipt = p
            .render_measured(
                |i| pixels[i],
                &stop,
                |y, row| {
                    assert_eq!(output.len(), y * s.width as usize);
                    output.extend_from_slice(row);
                    Ok(())
                },
            )
            .unwrap();
        (output, receipt)
    }

    #[test]
    fn exact_knots_linear_interior_and_nonuniform_scale() {
        let pixels: Vec<_> = (0..49)
            .map(|i| [1000 + i % 7 * 511, i / 7 * 1024, 311, 65535])
            .collect();
        assert_eq!(render(7, &pixels, settings(7, 7)), pixels);
        let resized = render(7, &pixels, settings(19, 11));
        for y in 3..8 {
            for x in 5..14 {
                let u = (x as f64 + 0.5) * 7.0 / 19.0 - 0.5;
                let v = (y as f64 + 0.5) * 7.0 / 11.0 - 0.5;
                assert_eq!(
                    resized[y * 19 + x],
                    [
                        (1000.0 + u * 511.0).round() as u16,
                        (v * 1024.0).round() as u16,
                        311,
                        65535
                    ]
                );
            }
        }
    }

    #[test]
    fn footprint_integrates_all_cells_and_detail_changes_the_transition() {
        let pixels: Vec<_> = (0..96)
            .map(|i| [if i % 2 == 0 { 0 } else { 65535 }, 63, 97, 65535])
            .collect();
        let mut s = settings(3, 1);
        let aa = render(96, &pixels, s);
        assert!(aa.iter().all(|p| p[0].abs_diff(32768) < 350));
        s.width = 7;
        let aa = render(96, &pixels, s);
        s.antialiasing = false;
        assert_ne!(aa, render(96, &pixels, s));
        let sharp = render(2, &pixels[..2], s);
        s.detail_strength = 0.0;
        let smooth = render(2, &pixels[..2], s);
        assert!(sharp[2][0] < smooth[2][0]);
        assert_eq!(sharp[3][0], smooth[3][0]);
    }

    #[test]
    fn premultiplication_excludes_hidden_colour_and_keeps_low_bits() {
        let input = [[65535, 0, 0, 0], [0, 12345, 302, 43211]];
        let result = render(2, &input, settings(15, 3));
        assert!(result.iter().any(|p| p[3] > 0 && p[3] < 43211));
        for p in result.iter().filter(|p| p[3] > 0) {
            assert_eq!(p[..3], [0, 12345, 302]);
        }
        let single = render(1, &input[1..], settings(8201, 1));
        assert!(single.iter().all(|pixel| pixel == &input[1]));
    }

    #[test]
    fn workers_are_deterministic_and_explicit_counts_survive_yolo() {
        let mut s = settings(87, 1);
        let policy = BudgetPolicy {
            mode: memory_budget::ResourceMode::Yolo,
            ..memory_budget::shared_system_policy()
        };
        for requested in [0, 1, 73] {
            s.workers = requested;
            let plan = Plan::new((2, 2), None, s, &policy, &AtomicBool::new(false)).unwrap();
            assert_eq!(
                plan.workers(),
                if requested == 0 {
                    memory_budget::host_cpu_cores()
                } else {
                    requested
                }
            );
        }
        let pixels: Vec<_> = (0..28).map(|i| [i * 1123, i, 100, 52321]).collect();
        let many = render(7, &pixels, s);
        s.workers = 1;
        assert_eq!(many, render(7, &pixels, s));
    }

    #[test]
    fn cancellation_and_writer_errors_release_waiting_workers() {
        for cancel in [true, false] {
            let stop = AtomicBool::new(false);
            let plan = Plan::new(
                (6, 5),
                None,
                settings(17, 200),
                &memory_budget::shared_system_policy(),
                &stop,
            )
            .unwrap();
            let error = plan
                .render(
                    |_| [123; 4],
                    &stop,
                    |y, _| {
                        assert_eq!(y, 0);
                        if cancel {
                            stop.store(true, Ordering::Release);
                            Ok(())
                        } else {
                            Err("write failed".into())
                        }
                    },
                )
                .unwrap_err();
            assert!(error.contains(if cancel { "cancelled" } else { "write failed" }));
        }
    }

    #[test]
    fn point_queries_only_admit_the_neighbouring_knots() {
        let mut s = settings(1, 1);
        s.antialiasing = false;
        s.workers = 1;
        let stop = AtomicBool::new(false);
        let p = Plan::new(
            (u32::MAX as usize, 1),
            Some(8),
            s,
            &memory_budget::shared_system_policy(),
            &stop,
        )
        .unwrap();
        p.render(
            |index| {
                assert_eq!(index, (u32::MAX / 2) as usize);
                [321, 654, 987, 65535]
            },
            &stop,
            |_, row| {
                assert_eq!(row, [[321, 654, 987, 65535]]);
                Ok(())
            },
        )
        .unwrap();
    }

    #[test]
    fn invalid_geometry_and_nonfinite_detail_are_refused() {
        assert!(settings(0, 1).validate().is_err());
        for detail_strength in [-0.1, 1.01, f64::NAN, f64::INFINITY] {
            assert!(Settings {
                detail_strength,
                ..settings(1, 2)
            }
            .validate()
            .is_err());
        }
    }

    #[test]
    fn accelerator_modes_parse_and_produce_equivalent_output_with_measured_receipts() {
        for mode in ACCELERATOR_MODES {
            assert_eq!(AcceleratorMode::parse(mode).unwrap().key(), *mode);
        }
        assert!(AcceleratorMode::parse("tpu").is_err());

        let pixels: Vec<Pixel> = (0..(18 * 18))
            .map(|i| {
                let x = (i % 18) as u16;
                let y = (i / 18) as u16;
                [
                    x.wrapping_mul(3200).wrapping_add(y * 900),
                    y.wrapping_mul(3400),
                    ((x + y) % 9) * 7000,
                    if i % 11 == 0 { 0 } else { 42000 + x * 1000 },
                ]
            })
            .collect();

        let (cpu_out, cpu_receipt) = render_with_receipt(
            18,
            &pixels,
            Settings {
                accelerator: AcceleratorMode::Cpu,
                ..settings(29, 23)
            },
        );
        assert_eq!(cpu_receipt.requested, "cpu");
        assert_eq!(cpu_receipt.selected, "cpu_scalar");
        assert_eq!(cpu_receipt.device_class, "cpu");
        assert_eq!(cpu_receipt.precision, "rgba16_f64");
        assert_eq!(cpu_receipt.transfer_bytes, 0);
        assert!(cpu_receipt.resident_bytes > 0);
        assert!(!cpu_receipt.cpu_isa.is_empty());
        assert!(cpu_receipt.fallback.is_none());

        let expected_simd = continuous_scale_vector_backend(true);
        let (simd_out, simd_receipt) = render_with_receipt(
            18,
            &pixels,
            Settings {
                accelerator: AcceleratorMode::Simd,
                ..settings(29, 23)
            },
        );
        assert_eq!(simd_receipt.requested, "simd");
        assert_eq!(simd_receipt.selected, expected_simd);
        assert_eq!(
            simd_receipt.device_class,
            if expected_simd == "cpu_scalar" {
                "cpu"
            } else {
                "cpu_vector"
            }
        );
        assert!(simd_receipt.fallback.is_none());
        assert_eq!(simd_out, cpu_out);

        for (mode, label) in [
            (AcceleratorMode::Auto, "auto"),
            (AcceleratorMode::Gpu, "gpu"),
            (AcceleratorMode::Npu, "npu"),
        ] {
            let (out, receipt) = render_with_receipt(
                18,
                &pixels,
                Settings {
                    accelerator: mode,
                    ..settings(29, 23)
                },
            );
            assert_eq!(receipt.requested, label);
            assert!(!receipt.selected.is_empty());
            assert!(receipt.resident_bytes > 0);
            assert_eq!(receipt.workers, 3);
            if matches!(mode, AcceleratorMode::Gpu | AcceleratorMode::Npu)
                && receipt.selected == expected_simd
            {
                assert_eq!(receipt.selected, expected_simd);
                let (from, reason) = receipt
                    .fallback
                    .as_ref()
                    .expect("unavailable GPU/NPU request must record truthful fallback");
                assert_eq!(from, label);
                assert!(!reason.is_empty());
            }
            for (got, expected) in out.iter().zip(cpu_out.iter()) {
                for c in 0..4 {
                    assert!(
                        got[c].abs_diff(expected[c]) <= 1,
                        "mode={label} ch={c}: got={} expected={}",
                        got[c],
                        expected[c]
                    );
                }
            }
        }
    }

    #[test]
    fn accelerator_route_selection_keeps_gpu_and_npu_classes_independent() {
        assert!(accelerator_route_accepts(AcceleratorMode::Auto, "gpu"));
        assert!(accelerator_route_accepts(AcceleratorMode::Auto, "npu"));
        assert!(accelerator_route_accepts(AcceleratorMode::Gpu, "gpu"));
        assert!(!accelerator_route_accepts(AcceleratorMode::Gpu, "npu"));
        assert!(accelerator_route_accepts(AcceleratorMode::Npu, "npu"));
        assert!(!accelerator_route_accepts(AcceleratorMode::Npu, "gpu"));
        assert!(!accelerator_route_accepts(AcceleratorMode::Cpu, "npu"));
        assert!(!accelerator_route_accepts(AcceleratorMode::Simd, "gpu"));
    }

    #[test]
    fn cuda_visibility_cannot_suppress_accelerator_discovery() {
        // Regression: a vendor visibility variable must not short-circuit
        // discovery of unrelated compute devices; only the driver that owns
        // the variable interprets it. Reported device memory can differ with
        // the variable, so the device identity fields are compared.
        let identity = |devices: Vec<Value>| {
            devices
                .iter()
                .map(|device| {
                    (
                        device["kind"].as_str().unwrap_or_default().to_owned(),
                        device["name"].as_str().unwrap_or_default().to_owned(),
                        device["path"].as_str().unwrap_or_default().to_owned(),
                        device["compute"].as_bool().unwrap_or_default(),
                    )
                })
                .collect::<Vec<_>>()
        };
        let previous = std::env::var_os("CUDA_VISIBLE_DEVICES");
        let baseline = identity(discover_accelerators_snapshot().1);
        for masked in [Some(String::new()), Some("-1".to_owned()), None] {
            match &masked {
                Some(value) => std::env::set_var("CUDA_VISIBLE_DEVICES", value),
                None => std::env::remove_var("CUDA_VISIBLE_DEVICES"),
            }
            assert_eq!(
                identity(discover_accelerators_snapshot().1),
                baseline,
                "accelerator discovery changed under CUDA_VISIBLE_DEVICES={masked:?}"
            );
        }
        match &previous {
            Some(value) => std::env::set_var("CUDA_VISIBLE_DEVICES", value),
            None => std::env::remove_var("CUDA_VISIBLE_DEVICES"),
        }
    }
}
