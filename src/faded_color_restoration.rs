//! Shot analysis and correction for faded recordings. All estimates use the
//! source signal's own code range. Only coefficients cross a shot boundary.
//! The decoder can discard each picture as soon as it has been measured.

use crate::media_pipeline::{
    compute::{parallel_map_workers, ComputeTopology, MemoryBudget},
    types::MemoryPolicy,
};
use crate::time_remap::{ChromaSubsampling, YuvPicture};
use serde_json::{json, Value};
use std::ops::Range;

type Result<T> = std::result::Result<T, String>;

/// Compatibility default from src/faded_color_restoration.rs:827 at 486cf20d.
/// Both chroma dimensions were required to span at least 16 samples.
pub const DEFAULT_MIN_CHROMA_TILE: u32 = 16;

// PrecisionVideoReader::open floors capacity at 2. Automatic sizes follow
// 486cf20d, src/faded_color_restoration.rs:15–26 (4, 16, max(32, frames)).
/// Minimum decoded frame cache capacity per video reader.
pub const MIN_READ_CACHE_FRAMES: usize = 2;

/// Default automatic decoded frame cache capacity in Standard mode.
pub const DEFAULT_STANDARD_READ_CACHE_FRAMES: usize = 4;

/// Default automatic decoded frame cache capacity in Performance mode.
pub const DEFAULT_PERFORMANCE_READ_CACHE_FRAMES: usize = 16;

/// Minimum automatic decoded frame cache capacity in YOLO mode; longer clips
/// scale to the full clip length without an artificial software cache cap.
pub const DEFAULT_YOLO_MIN_READ_CACHE_FRAMES: usize = 32;

/// Resolve effective decoded frame cache capacity from the runtime setting,
/// active R16 resource policy, and source frame count.
///
/// - Positive explicit values are honored without capping (floored at
///   `MIN_READ_CACHE_FRAMES` to match `PrecisionVideoReader`).
/// - Zero selects automatically from the active Standard, Performance, or YOLO
///   resource mode.
pub fn resolve_read_cache_frames(
    requested: usize,
    policy: MemoryPolicy,
    frame_count: usize,
) -> usize {
    if requested > 0 {
        requested.max(MIN_READ_CACHE_FRAMES)
    } else {
        match policy {
            MemoryPolicy::Standard => DEFAULT_STANDARD_READ_CACHE_FRAMES,
            MemoryPolicy::Performance => DEFAULT_PERFORMANCE_READ_CACHE_FRAMES,
            MemoryPolicy::Yolo => frame_count.max(DEFAULT_YOLO_MIN_READ_CACHE_FRAMES),
        }
    }
}

/// Compute accelerator policy for faded-color restoration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcceleratorMode {
    /// Discover and schedule compatible GPU, NPU, media, and CPU-vector
    /// accelerators by default (R20), falling back deterministically to
    /// multicore CPU when unavailable or over budget.
    Auto,
    /// Prefer verified OS-native GPU compute/media accelerators with CPU fallback.
    Gpu,
    /// Prefer verified OS-native NPU compute accelerators with CPU fallback.
    Npu,
    /// Use runtime-dispatched multicore CPU SIMD vector kernels without
    /// discrete GPU/NPU offload.
    Simd,
    /// Explicitly disable hardware and SIMD accelerators (scalar multicore CPU).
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

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "gpu" => Ok(Self::Gpu),
            "npu" => Ok(Self::Npu),
            "simd" => Ok(Self::Simd),
            "cpu" => Ok(Self::Cpu),
            other => Err(format!(
                "Unknown accelerator {other:?}; expected one of auto, gpu, npu, simd, cpu"
            )),
        }
    }
}

/// True when GPU/NPU probing is masked via `CUDA_VISIBLE_DEVICES=""` or `"-1"`.
pub fn gpu_masked_by_env() -> bool {
    std::env::var_os("CUDA_VISIBLE_DEVICES").is_some_and(|value| value.is_empty() || value == "-1")
}

/// Snapshot of OS-discovered accelerators without touching masked GPU devices.
pub fn discover_accelerators_snapshot() -> (Vec<disc_os_ffi::accel::Accelerator>, Vec<Value>) {
    if gpu_masked_by_env() {
        return (Vec::new(), Vec::new());
    }
    let mut found = disc_os_ffi::accel::accelerators();
    found.sort_by(|a, b| {
        (a.device.kind.label(), &a.device.name, &a.device.path).cmp(&(
            b.device.kind.label(),
            &b.device.name,
            &b.device.path,
        ))
    });
    let summary = found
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
    (found, summary)
}

/// Measured R20 execution receipt for faded-color restoration.
#[derive(Clone, Debug, PartialEq)]
pub struct ComputeReceipt {
    pub requested_accelerator: String,
    pub accelerators_enabled: bool,
    pub selected_backend: String,
    pub device_class: String,
    pub device_name: String,
    pub cpu_isa: Vec<String>,
    pub media_encoder: Option<String>,
    pub unified_memory: bool,
    pub gpu_npu_dispatches: u64,
    pub transfer_bytes: u64,
    pub fallback_used: bool,
    pub fallback_reason: Option<String>,
    pub discovered_accelerators: Vec<Value>,
}

impl ComputeReceipt {
    pub fn cpu_baseline(
        settings: Settings,
        topology: &ComputeTopology,
        workers: usize,
        simd_executed: bool,
        fallback_used: bool,
        fallback_reason: Option<String>,
    ) -> Self {
        let (accels, discovered) = discover_accelerators_snapshot();
        let backend = disc_os_ffi::simd_kernels::faded_color_vector_backend(simd_executed);
        let device_class = if backend == "cpu_scalar" {
            "cpu"
        } else {
            "cpu_vector"
        };
        let unified = topology.memory.unified_memory || accels.iter().any(|a| a.unified);
        Self {
            requested_accelerator: settings.accelerator.key().to_owned(),
            accelerators_enabled: topology.accelerators_enabled,
            selected_backend: backend.to_owned(),
            device_class: device_class.to_owned(),
            device_name: format!("Host CPU ({workers} threads, {backend})"),
            cpu_isa: disc_os_ffi::simd_kernels::detected_cpu_isa()
                .into_iter()
                .map(str::to_owned)
                .collect(),
            media_encoder: None,
            unified_memory: unified,
            gpu_npu_dispatches: 0,
            transfer_bytes: 0,
            fallback_used,
            fallback_reason,
            discovered_accelerators: discovered,
        }
    }

    pub fn merge(&mut self, other: &Self) {
        self.gpu_npu_dispatches = self
            .gpu_npu_dispatches
            .saturating_add(other.gpu_npu_dispatches);
        self.transfer_bytes = self.transfer_bytes.saturating_add(other.transfer_bytes);
        self.unified_memory |= other.unified_memory;
        if other.gpu_npu_dispatches > 0 {
            self.selected_backend = other.selected_backend.clone();
            self.device_class = other.device_class.clone();
            self.device_name = other.device_name.clone();
        } else if self.gpu_npu_dispatches == 0 && other.device_class == "cpu_vector" {
            self.selected_backend = other.selected_backend.clone();
            self.device_class = other.device_class.clone();
            self.device_name = other.device_name.clone();
        }
        if other.fallback_used {
            // A measured frame fallback takes precedence over an advisory
            // discovery note, e.g. a small plane on a masked host.
            if !self.fallback_used || self.fallback_reason.is_none() {
                self.fallback_reason.clone_from(&other.fallback_reason);
            }
            self.fallback_used = true;
        } else if self.fallback_reason.is_none() && other.fallback_reason.is_some() {
            self.fallback_reason = other.fallback_reason.clone();
        }
        if other.media_encoder.is_some() {
            self.media_encoder = other.media_encoder.clone();
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "requested_accelerator": self.requested_accelerator,
            "accelerators_enabled": self.accelerators_enabled,
            "selected_backend": self.selected_backend,
            "device_class": self.device_class,
            "device_name": self.device_name,
            "cpu_isa": self.cpu_isa,
            "media_encoder": self.media_encoder,
            "unified_memory": self.unified_memory,
            "gpu_npu_dispatches": self.gpu_npu_dispatches,
            "transfer_bytes": self.transfer_bytes,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "discovered_accelerators": self.discovered_accelerators,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub strength: f64,
    pub balance_strength: f64,
    pub contrast_strength: f64,
    pub color_strength: f64,
    pub black_percentile: f64,
    pub white_percentile: f64,
    pub target_black: f64,
    pub target_white: f64,
    pub target_chroma: f64,
    pub neutral_radius: f64,
    pub lighting_protection: f64,
    pub cut_threshold: f64,
    /// Time constant in seconds. Zero disables temporal blending.
    pub temporal_smoothing: f64,
    /// Fraction of measured within-shot balance drift to follow.
    pub drift_tracking: f64,
    pub workers: usize,
    /// Compute accelerator policy (`auto`, `gpu`, `npu`, `simd`, `cpu`).
    pub accelerator: AcceleratorMode,
    /// Decoded frame cache capacity (`0` = automatic per active resource mode).
    pub read_cache_frames: usize,
    /// Smallest eligible chroma width and height in samples, after subsampling.
    pub min_chroma_tile: u32,
}

impl Settings {
    fn chroma_tile_fits(&self, width: u32, height: u32) -> bool {
        width >= self.min_chroma_tile && height >= self.min_chroma_tile
    }

    // Settings domain (docs/faded-color-restoration.md): fractions [0,1],
    // percentiles [0,100], and nonnegative elapsed seconds. Zero means off.
    pub fn validate(&self) -> Result<()> {
        // A nonempty chroma plane has at least one sample on each axis.
        if self.min_chroma_tile == 0 {
            return Err("min_chroma_tile must be a positive sample count".into());
        }
        for (key, v) in [
            ("strength", self.strength),
            ("balance_strength", self.balance_strength),
            ("contrast_strength", self.contrast_strength),
            ("color_strength", self.color_strength),
            ("target_black", self.target_black),
            ("target_white", self.target_white),
            ("target_chroma", self.target_chroma),
            ("neutral_radius", self.neutral_radius),
            ("lighting_protection", self.lighting_protection),
            ("cut_threshold", self.cut_threshold),
            ("drift_tracking", self.drift_tracking),
        ] {
            if !(0.0..=1.0).contains(&v) {
                return Err(format!("{key} must be between 0 and 1"));
            }
        }
        if !(0.0 <= self.black_percentile
            && self.black_percentile < self.white_percentile
            && self.white_percentile <= 100.0)
        {
            return Err("Require 0 <= black_percentile < white_percentile <= 100".into());
        }
        if self.target_black >= self.target_white {
            return Err("target_black must be below target_white".into());
        }
        if !self.temporal_smoothing.is_finite() || self.temporal_smoothing < 0.0 {
            return Err("temporal_smoothing must be a nonnegative number of seconds".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Signal {
    width: usize,
    height: usize,
    depth: u8,
    chroma: ChromaSubsampling,
    black: f64,
    span: f64,
    center: f64,
    chroma_span: f64,
    max: f64,
}

impl Signal {
    // Nominal 8-bit Y 16..235 (219), C 16..240 (224), center 128,
    // scaled by 2^(depth-8). Full-range YuvPicture uses 0..2^depth-1.
    // 4:2:0 shares a 2×2 footprint, 4:2:2 a 2×1 footprint, 4:4:4 a 1×1.
    fn new(frame: &YuvPicture) -> Self {
        let scale = f64::from(1u32 << (frame.bit_depth() - 8));
        let full = frame.color().full_range;
        let max = f64::from(frame.max_sample());
        Self {
            width: frame.width() as usize,
            height: frame.height() as usize,
            depth: frame.bit_depth(),
            chroma: frame.chroma(),
            black: if full { 0.0 } else { 16.0 * scale },
            span: if full { max } else { 219.0 * scale },
            center: 128.0 * scale,
            chroma_span: if full { max } else { 224.0 * scale },
            max,
        }
    }

    fn luma(self, code: u16) -> f64 {
        (f64::from(code) - self.black) / self.span
    }

    fn chroma_index(self, x: usize, y: usize) -> usize {
        match self.chroma {
            ChromaSubsampling::Yuv420 => y / 2 * self.width.div_ceil(2) + x / 2,
            ChromaSubsampling::Yuv422 => y * self.width.div_ceil(2) + x / 2,
            ChromaSubsampling::Yuv444 => y * self.width + x,
        }
    }
}

// Integral reductions keep percentiles, cut decisions and corrections identical
// across worker counts. Chroma moments use the original, unrounded code values.
#[derive(Clone, Copy, Default)]
struct Sums {
    count: u64,
    y: u128,
    u: i128,
    v: i128,
    energy: u128,
}

impl Sums {
    fn add(&mut self, y: u16, u: i64, v: i64, weight: u64) {
        self.count += weight;
        self.y += u128::from(y) * u128::from(weight);
        self.u += i128::from(u) * i128::from(weight);
        self.v += i128::from(v) * i128::from(weight);
        self.energy += (u * u + v * v) as u128 * u128::from(weight);
    }

    fn merge(&mut self, other: &Self) {
        self.count += other.count;
        self.y += other.y;
        self.u += other.u;
        self.v += other.v;
        self.energy += other.energy;
    }

    // One is the least positive sample count. Empty sums stay zero in
    // weighted means, support, distance and variance (no phantom samples).
    fn mean(&self, signal: Signal) -> [f64; 3] {
        let n = self.count.max(1) as f64;
        [
            (self.y as f64 / n - signal.black) / signal.span,
            self.u as f64 / n / signal.chroma_span,
            self.v as f64 / n / signal.chroma_span,
        ]
    }
}

// Shot comparison grid from 486cf20d, Histogram::measure: 4×4 = 16 regions.
// Two neutral bands split at the midpoint 0.5. Unit weights use u16::MAX
// (65535) for unity. Histograms have one bin per code, 0..2^depth-1.
struct Histogram {
    luma: Vec<u64>,
    total: Sums,
    neutrals: [Sums; 2],
    tiles: [Sums; 16],
}

impl Histogram {
    fn empty(signal: Signal) -> Self {
        Self {
            luma: vec![0; 1 << signal.depth],
            total: Sums::default(),
            neutrals: [Sums::default(); 2],
            tiles: [Sums::default(); 16],
        }
    }

    fn merge(&mut self, other: &Self) {
        for (out, value) in self.luma.iter_mut().zip(&other.luma) {
            *out += value;
        }
        self.total.merge(&other.total);
        for (out, value) in self.neutrals.iter_mut().zip(&other.neutrals) {
            out.merge(value);
        }
        for (out, value) in self.tiles.iter_mut().zip(&other.tiles) {
            out.merge(value);
        }
    }

    // A zero-based rank spans 0..count-1. Measured anchors use [0,1]
    // even when full storage includes superwhite or sub-black samples.
    fn percentile(&self, percent: f64, signal: Signal) -> f64 {
        let rank = (self.total.count.saturating_sub(1) as f64 * percent / 100.0).round() as u64;
        let mut n = 0;
        for (code, frequency) in self.luma.iter().enumerate() {
            n += frequency;
            if n > rank {
                return signal.luma(code as u16).clamp(0.0, 1.0);
            }
        }
        0.0
    }

    fn measure(frame: &YuvPicture, pixels: Range<usize>, radius: f64) -> Self {
        let s = Signal::new(frame);
        let mut hist = Self::empty(s);
        let radius2 = (radius * s.chroma_span).powi(2);
        for i in pixels {
            if frame.alpha().is_some_and(|alpha| alpha[i] == 0) {
                continue;
            }
            let x = i % s.width;
            let y = i / s.width;
            let j = s.chroma_index(x, y);
            let code = frame.y()[i].min(s.max as u16);
            let u = i64::from(frame.cb()[j]) - s.center as i64;
            let v = i64::from(frame.cr()[j]) - s.center as i64;
            hist.luma[code as usize] += 1;
            hist.total.add(code, u, v, 1);
            hist.tiles[(y * 4 / s.height) * 4 + x * 4 / s.width].add(code, u, v, 1);
            // A smooth radial weight excludes strongly coloured objects. Split
            // the neutral axis to distinguish a pedestal cast from gain drift.
            let r2 = (u * u + v * v) as f64;
            let light = s.luma(code);
            if r2 < radius2 && light > 0.0 && light < 1.0 {
                let weight = ((1.0 - r2 / radius2).powi(2) * f64::from(u16::MAX)).round() as u64;
                hist.neutrals[usize::from(light >= 0.5)].add(code, u, v, weight);
            }
        }
        hist
    }

    fn balance(&self, s: Signal) -> Balance {
        let mut combined = self.neutrals[0];
        combined.merge(&self.neutrals[1]);
        let [_, u, v] = combined.mean(s);
        let mut result = Balance::default();
        for (i, sums) in self.neutrals.iter().enumerate() {
            let [_, a, b] = sums.mean(s);
            result.axis[i] = if sums.count == 0 { [u, v] } else { [a, b] };
        }
        result.support =
            combined.count as f64 / (f64::from(u16::MAX) * self.total.count.max(1) as f64);
        result
    }

    // Use common coverage (smaller count), then the larger of the two
    // measured differences. A normalized cut score saturates at 1.
    fn distance(&self, other: &Self, s: Signal) -> f64 {
        // Compare both location and distribution. Cumulative histogram
        // distances change continuously when a tone moves by one code.
        let mut spatial = 0.0;
        let mut weight = 0.0;
        for (a, b) in self.tiles.iter().zip(&other.tiles) {
            let [y, u, v] = a.mean(s);
            let [l, p, q] = b.mean(s);
            let n = a.count.min(b.count) as f64;
            spatial += n * (y - l).abs().hypot((u - p).hypot(v - q));
            weight += n;
        }
        let (mut a, mut b, mut area) = (0u64, 0u64, 0.0);
        for (left, right) in self.luma.iter().zip(&other.luma) {
            a += left;
            b += right;
            area += (a as f64 / self.total.count.max(1) as f64
                - b as f64 / other.total.count.max(1) as f64)
                .abs();
        }
        (spatial / weight.max(1.0)).max(area / s.span).min(1.0)
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Balance {
    /// Cb and Cr deviation at the shadow and highlight neutral anchors.
    pub axis: [[f64; 2]; 2],
    pub support: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shot {
    pub start: usize,
    pub end: usize,
    pub cut_score: f64,
    pub black: f64,
    pub white: f64,
    pub balance: Balance,
    pub chroma_rms: f64,
    pub fade: f64,
    pub confidence: f64,
    pub contrast: f64,
    pub chroma_gain: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Correction {
    pub cast: [[f64; 2]; 2],
    // Displacements of the two luma anchors, not the sample values.
    pub shadows: f64,
    pub highlights: f64,
    pub chroma_boost: f64,
}

impl Correction {
    fn blend(mut self, other: Self, weight: f64) -> Self {
        let mix = |a: f64, b: f64| a + weight * (b - a);
        for i in 0..2 {
            for c in 0..2 {
                self.cast[i][c] = mix(self.cast[i][c], other.cast[i][c]);
            }
        }
        self.shadows = mix(self.shadows, other.shadows);
        self.highlights = mix(self.highlights, other.highlights);
        self.chroma_boost = mix(self.chroma_boost, other.chroma_boost);
        self
    }
}

struct Measurement {
    seconds: f64,
    balance: Balance,
    monochrome: bool,
}

pub struct Analysis {
    settings: Settings,
    signal: Signal,
    current: Histogram,
    previous: Option<Histogram>,
    shots: Vec<Shot>,
    frames: Vec<Measurement>,
    start: usize,
    cut_score: f64,
    pub threads: usize,
}

pub struct Plan {
    pub shots: Vec<Shot>,
    pub corrections: Vec<Correction>,
    pub threads: usize,
    signal: Signal,
    settings: Settings,
}

fn partitions(len: usize, workers: usize) -> Vec<Range<usize>> {
    // One task per available slot. Empty partitions have no pixels to process.
    let tasks = workers.min(len);
    (0..tasks)
        .map(|i| {
            let boundary = |j| (j as u128 * len as u128 / tasks as u128) as usize;
            boundary(i)..boundary(i + 1)
        })
        .collect()
}

impl Settings {
    pub fn worker_count(&self, topology: &ComputeTopology) -> usize {
        if self.workers == 0 {
            // One runnable caller is guaranteed even if discovery yields zero.
            topology.cpu_cores.max(1)
        } else {
            self.workers
        }
    }

    pub fn histogram_bytes(&self, topology: &ComputeTopology, depth: u8, pixels: usize) -> u64 {
        // One u64 (8 bytes) per bin. Allow three aggregates (current shot,
        // previous frame and reduction) in addition to nonempty partitions.
        let each = (1u64 << depth) * 8 + std::mem::size_of::<Histogram>() as u64;
        (self.worker_count(topology).min(pixels) as u64 + 3).saturating_mul(each)
    }

    pub fn effective_read_cache_frames(&self, policy: MemoryPolicy, frame_count: usize) -> usize {
        resolve_read_cache_frames(self.read_cache_frames, policy, frame_count)
    }
}

impl Analysis {
    pub fn new(settings: Settings, first: &YuvPicture) -> Result<Self> {
        settings.validate()?;
        let signal = Signal::new(first);
        Ok(Self {
            settings,
            signal,
            current: Histogram::empty(signal),
            previous: None,
            shots: Vec::new(),
            frames: Vec::new(),
            start: 0,
            cut_score: 0.0,
            threads: 0,
        })
    }

    pub fn push(
        &mut self,
        frame: &YuvPicture,
        seconds: f64,
        topology: &ComputeTopology,
    ) -> Result<()> {
        if Signal::new(frame) != self.signal {
            return Err("Source picture format changed".into());
        }
        if !seconds.is_finite()
            || seconds < 0.0
            || self.frames.last().is_some_and(|f| f.seconds >= seconds)
        {
            return Err("Source presentation times must increase".into());
        }
        let cfg = self.settings;
        let workers = cfg.worker_count(topology);
        let (parts, receipt) = parallel_map_workers(
            topology,
            "color analysis",
            workers,
            cfg.workers != 0,
            &partitions(frame.y().len(), workers),
            |range| Histogram::measure(frame, range.clone(), cfg.neutral_radius),
        );
        self.threads = self.threads.max(receipt.threads);
        let mut parts = parts.into_iter();
        let mut histogram = parts.next().ok_or("Source has no pixels")?;
        for part in parts {
            histogram.merge(&part);
        }
        if let Some(prev) = &self.previous {
            let score = histogram.distance(prev, self.signal);
            if score > cfg.cut_threshold {
                self.close_shot();
                self.current = Histogram::empty(self.signal);
                self.start = self.frames.len();
                self.cut_score = score;
            }
        }
        self.frames.push(Measurement {
            seconds,
            balance: histogram.balance(self.signal),
            monochrome: histogram.total.energy == 0,
        });
        self.current.merge(&histogram);
        self.previous = Some(histogram);
        Ok(())
    }

    // Variance and expansion distances are nonnegative by definition.
    // Relative spread, trust, confidence and symmetry are fractions [0,1].
    // 2*min(a,b)/(a+b) and 4*x*(1-x) peak at 1 for equal shares.
    fn close_shot(&mut self) {
        let h = &self.current;
        let s = self.signal;
        let cfg = self.settings;
        let black = h.percentile(cfg.black_percentile, s);
        let white = h.percentile(cfg.white_percentile, s);
        let balance = h.balance(s);
        let [_, u, v] = h.total.mean(s);
        let energy = h.total.energy as f64 / h.total.count.max(1) as f64 / s.chroma_span.powi(2);
        // Remove the cast before judging how much colour remains.
        let chroma_rms = (energy - u * u - v * v).max(0.0).sqrt();
        let relative = if cfg.target_chroma > 0.0 {
            (chroma_rms / cfg.target_chroma).min(1.0)
        } else {
            1.0
        };
        let fade = 1.0 - relative;
        let span = white - black;
        // Lack of tonal coverage and neutral support are evidence against
        // interpreting scene illumination as tape damage. A flat field has
        // no reliable anchors even with protection disabled.
        let trust = balance.support.sqrt() * (span * (1.0 + span)).min(1.0);
        let confidence = if span > 0.0 {
            1.0 - cfg.lighting_protection * (1.0 - trust)
        } else {
            0.0
        };
        // A one-sided histogram is often a night scene or backlighting.
        let low = (black - cfg.target_black).max(0.0);
        let high = (cfg.target_white - white).max(0.0);
        let symmetry = if low + high > 0.0 {
            2.0 * low.min(high) / (low + high)
        } else {
            0.0
        };
        let confidence_mix = cfg.strength * confidence;
        let contrast = confidence_mix
            * cfg.contrast_strength
            * (1.0 - cfg.lighting_protection * (1.0 - symmetry));
        // The gain tapers back to unity at the noise floor and at the
        // desired colour spread. Exact monochrome stays monochrome.
        let chroma_gain =
            1.0 + confidence_mix * cfg.color_strength * fade * (4.0 * relative * fade);
        self.shots.push(Shot {
            start: self.start,
            end: self.frames.len(),
            cut_score: self.cut_score,
            black,
            white,
            balance,
            chroma_rms,
            fade,
            confidence,
            contrast,
            chroma_gain,
        });
    }

    pub fn finish(mut self) -> Result<Plan> {
        if self.frames.is_empty() {
            return Err("No video frames".into());
        }
        self.close_shot();
        let cfg = self.settings;
        let mut corrections = Vec::with_capacity(self.frames.len());
        let mut links = vec![0.0; self.frames.len()];
        let mut previous: Option<&Shot> = None;
        for shot in &self.shots {
            for i in shot.start..shot.end {
                let frame = self.frames[i].balance;
                let mut cast = shot.balance.axis;
                for (band, channels) in cast.iter_mut().enumerate() {
                    for (c, v) in channels.iter_mut().enumerate() {
                        *v += cfg.drift_tracking * frame.support * (frame.axis[band][c] - *v);
                        *v *= cfg.strength * cfg.balance_strength * shot.confidence;
                    }
                }
                corrections.push(Correction {
                    cast,
                    shadows: shot.contrast * (shot.black - cfg.target_black).max(0.0),
                    highlights: shot.contrast * (cfg.target_white - shot.white).max(0.0),
                    chroma_boost: shot.chroma_gain - 1.0,
                });
                if i != 0 && cfg.temporal_smoothing > 0.0 {
                    let elapsed = self.frames[i].seconds - self.frames[i - 1].seconds;
                    let decay = (-elapsed / cfg.temporal_smoothing).exp();
                    links[i] = if i == shot.start {
                        let prior = previous.unwrap();
                        // Uncertain or differently lit shots break the filter.
                        let mut delta: f64 = 0.0;
                        for b in 0..2 {
                            let [u, v] = shot.balance.axis[b];
                            let [a, d] = prior.balance.axis[b];
                            delta = delta.max((u - a).hypot(v - d));
                        }
                        // IEEE binary64 spacing at 1 (2^-52) protects zero radii
                        // and zero-width tonal spans. Similarity cannot be negative.
                        let similarity =
                            (1.0 - delta / cfg.neutral_radius.max(f64::EPSILON)).max(0.0);
                        decay * similarity * prior.confidence.min(shot.confidence)
                    } else {
                        decay
                    };
                }
            }
            previous = Some(shot);
        }
        // Zero-phase exponential smoothing on presentation time. Each pass
        // uses the untouched estimates, avoiding a directional edit bias.
        let mut reverse = corrections.clone();
        for i in 1..corrections.len() {
            corrections[i] = corrections[i].blend(corrections[i - 1], links[i]);
        }
        for i in (1..reverse.len()).rev() {
            reverse[i - 1] = reverse[i - 1].blend(reverse[i], links[i]);
        }
        for ((out, back), frame) in corrections.iter_mut().zip(reverse).zip(&self.frames) {
            // Equal weights for the two temporal directions (1/2 each).
            *out = out.blend(back, 0.5);
            // A grayscale insert can have excellent neutral support. Neither
            // a shared shot estimate nor a neighboring cast may tint it.
            if frame.monochrome {
                out.cast = [[0.0; 2]; 2];
                out.chroma_boost = 0.0;
            }
        }
        Ok(Plan {
            signal: self.signal,
            settings: cfg,
            shots: self.shots,
            corrections,
            threads: self.threads,
        })
    }
}

struct DeviceChromaBalance {
    u: Vec<f32>,
    v: Vec<f32>,
    backend: String,
    device_name: String,
    unified: bool,
    transfer_bytes: u64,
}

fn compute_memory_mode(policy: MemoryPolicy) -> disc_os_ffi::compute::ComputeMemoryMode {
    match policy {
        MemoryPolicy::Standard => disc_os_ffi::compute::ComputeMemoryMode::Standard,
        MemoryPolicy::Performance => disc_os_ffi::compute::ComputeMemoryMode::Performance,
        MemoryPolicy::Yolo => disc_os_ffi::compute::ComputeMemoryMode::Yolo,
    }
}

/// Optional OS-native GPU/NPU chroma white-balance offload via a 1x1 CHW
/// convolution (`[cb_norm, cr_norm, luma_t, 1.0] -> [u_balanced, v_balanced]`).
/// Validates readback precision against the deterministic f64 reference before
/// accepting; any absence, policy disable, budget limit, or mismatch falls back
/// cleanly to multicore CPU SIMD.
#[allow(clippy::too_many_arguments)]
fn try_device_chroma_balance(
    settings: Settings,
    topology: &ComputeTopology,
    cw: usize,
    ch: usize,
    signal: Signal,
    cb: &[u16],
    cr: &[u16],
    t_vals: &[f64],
    cast: [[f64; 2]; 2],
) -> std::result::Result<DeviceChromaBalance, String> {
    if matches!(
        settings.accelerator,
        AcceleratorMode::Cpu | AcceleratorMode::Simd
    ) {
        return Err("CPU/SIMD accelerator selected".into());
    }
    if !topology.accelerators_enabled {
        return Err("accelerators disabled by policy".into());
    }
    if gpu_masked_by_env() {
        return Err("GPU/NPU dispatch disabled by CUDA_VISIBLE_DEVICES".into());
    }
    // 486cf20d, try_device_chroma_balance: up to 12 bits on f32.
    // The 0.0001 normalized readback tolerance is at most 0.4095 code
    // at 12 bits (4095 maximum), but 6.5535 at 16 bits. Keep f64 above 12.
    if signal.depth > 12 {
        return Err("16-bit chroma precision uses exact f64 multicore CPU SIMD".into());
    }
    let plane = cw
        .checked_mul(ch)
        .ok_or_else(|| "chroma dimensions overflow".to_owned())?;
    if cb.len() < plane || cr.len() < plane || t_vals.len() < plane {
        return Err("chroma plane buffer length mismatch".into());
    }
    let input_len = plane
        .checked_mul(4)
        .ok_or_else(|| "accelerator input tensor overflows".to_owned())?;
    let output_len = plane
        .checked_mul(2)
        .ok_or_else(|| "accelerator output tensor overflows".to_owned())?;
    let transfer_bytes =
        (input_len.saturating_add(output_len)).saturating_mul(std::mem::size_of::<f32>()) as u64;
    // Two outputs × four inputs × 3×3 taps = 72 binary32 weights (4 bytes each).
    let resident_bytes = transfer_bytes.saturating_add(72 * 4);

    let report = match settings.accelerator {
        AcceleratorMode::Gpu => disc_os_ffi::compute::probe_gpu_only(),
        AcceleratorMode::Npu | AcceleratorMode::Auto => disc_os_ffi::compute::probe(),
        AcceleratorMode::Simd | AcceleratorMode::Cpu => unreachable!(),
    };
    let want_backend = match settings.accelerator {
        AcceleratorMode::Gpu => Some("gpu"),
        AcceleratorMode::Npu => Some("npu"),
        _ => None,
    };
    let Some(device) = report.devices.iter().find(|d| {
        let ok = match d.backend.as_str() {
            "gpu" => report.gpu.is_ok(),
            "npu" => report.npu.is_ok(),
            _ => false,
        };
        if !ok || want_backend.is_some_and(|w| w != d.backend) {
            return false;
        }
        if topology.memory.policy == MemoryPolicy::Yolo {
            return true;
        }
        let dev_cap = d
            .dedicated_bytes
            .filter(|&v| v > 0)
            .or(d.shared_bytes)
            .unwrap_or(topology.memory.total_system_bytes);
        // MemoryBudget::compute uses half capacity in Standard and at least
        // half after its 2 GiB Performance reserve. YOLO bypasses this ceiling.
        let ceiling = MemoryBudget::compute(dev_cap, d.unified, topology.memory.policy)
            .resident_ceiling_bytes;
        ceiling >= resident_bytes
    }) else {
        return Err("no verified compatible GPU/NPU device within memory budget".into());
    };

    let mut input = vec![0.0f32; input_len];
    let (ch0, rest) = input.split_at_mut(plane);
    let (ch1, rest) = rest.split_at_mut(plane);
    let (ch2, ch3) = rest.split_at_mut(plane);
    for j in 0..plane {
        ch0[j] = ((f64::from(cb[j]) - signal.center) / signal.chroma_span) as f32;
        ch1[j] = ((f64::from(cr[j]) - signal.center) / signal.chroma_span) as f32;
        ch2[j] = t_vals[j] as f32;
        ch3[j] = 1.0f32;
    }

    // OIHW [2][4][3][3] with only center tap [4] nonzero = exact 1x1 affine white balance:
    // u = ch0 - (cast[1][0] - cast[0][0]) * t - cast[0][0]
    // v = ch1 - (cast[1][1] - cast[0][1]) * t - cast[0][1]
    let mut weights = [0.0f32; 2 * 4 * 9];
    weights[4] = 1.0;
    weights[2 * 9 + 4] = -(cast[1][0] - cast[0][0]) as f32;
    weights[3 * 9 + 4] = -cast[0][0] as f32;
    weights[4 * 9 + 9 + 4] = 1.0;
    weights[4 * 9 + 2 * 9 + 4] = -(cast[1][1] - cast[0][1]) as f32;
    weights[4 * 9 + 3 * 9 + 4] = -cast[0][1] as f32;

    let device_id = format!("{}:{}", device.backend, device.id);
    let is_npu = device.backend == "npu";
    let output = disc_os_ffi::compute::with_job_device(&device_id, || {
        disc_os_ffi::compute::with_job_memory_mode(
            compute_memory_mode(topology.memory.policy),
            || disc_os_ffi::compute::convolve(is_npu, &input, cw, ch, 4, 2, &weights),
        )
    })?;
    drop(input);
    if output.len() != output_len || output.iter().any(|v| !v.is_finite()) {
        return Err("accelerator returned non-finite or short chroma readback".into());
    }
    let (u_out, v_out) = output.split_at(plane);
    // Check every output sample, including the last one on partial tiles.
    for idx in 0..plane {
        let t = t_vals[idx];
        let cast_u = cast[0][0] * (1.0 - t) + cast[1][0] * t;
        let cast_v = cast[0][1] * (1.0 - t) + cast[1][1] * t;
        let ref_u = (f64::from(cb[idx]) - signal.center) / signal.chroma_span - cast_u;
        let ref_v = (f64::from(cr[idx]) - signal.center) / signal.chroma_span - cast_v;
        if (f64::from(u_out[idx]) - ref_u).abs() > 1e-4
            || (f64::from(v_out[idx]) - ref_v).abs() > 1e-4
        {
            return Err("accelerator chroma readback diverged from deterministic reference".into());
        }
    }
    let unified = device.unified || device.dedicated_bytes.unwrap_or(0) == 0;
    Ok(DeviceChromaBalance {
        u: u_out.to_vec(),
        v: v_out.to_vec(),
        backend: device.backend.clone(),
        device_name: format!("{} ({})", device.name, device_id),
        unified,
        transfer_bytes: if unified { 0 } else { transfer_bytes },
    })
}

impl Plan {
    pub fn compute_receipt(&self, topology: &ComputeTopology) -> ComputeReceipt {
        let allow_simd = self.settings.accelerator != AcceleratorMode::Cpu;
        let workers = self.settings.worker_count(topology);
        let fallback_reason = if !topology.accelerators_enabled
            && matches!(self.settings.accelerator, AcceleratorMode::Auto)
        {
            Some("accelerators disabled by policy".to_owned())
        } else if gpu_masked_by_env()
            && matches!(
                self.settings.accelerator,
                AcceleratorMode::Auto | AcceleratorMode::Gpu | AcceleratorMode::Npu
            )
        {
            Some("GPU/NPU dispatch disabled by CUDA_VISIBLE_DEVICES".to_owned())
        } else {
            None
        };
        let fallback_used = matches!(
            self.settings.accelerator,
            AcceleratorMode::Gpu | AcceleratorMode::Npu
        ) && fallback_reason.is_some();
        ComputeReceipt::cpu_baseline(
            self.settings,
            topology,
            workers,
            allow_simd,
            fallback_used,
            fallback_reason,
        )
    }

    pub fn restore(
        &self,
        index: usize,
        frame: &YuvPicture,
        topology: &ComputeTopology,
    ) -> Result<YuvPicture> {
        self.restore_with_receipt(index, frame, topology)
            .map(|(picture, _)| picture)
    }

    pub fn restore_with_receipt(
        &self,
        index: usize,
        frame: &YuvPicture,
        topology: &ComputeTopology,
    ) -> Result<(YuvPicture, ComputeReceipt)> {
        let correction = *self
            .corrections
            .get(index)
            .ok_or("No correction for this frame")?;
        let s = self.signal;
        if Signal::new(frame) != s {
            return Err("Source picture format changed between passes".into());
        }
        let workers = self.settings.worker_count(topology);
        let allow_simd = self.settings.accelerator != AcceleratorMode::Cpu;
        if correction == Correction::default() {
            return Ok((
                frame.clone(),
                ComputeReceipt::cpu_baseline(
                    self.settings,
                    topology,
                    workers,
                    allow_simd,
                    false,
                    None,
                ),
            ));
        }
        let shot = &self.shots[self.shots.partition_point(|shot| shot.end <= index)];
        let ranges = partitions(frame.y().len(), workers);
        let (cw, ch) = frame.chroma_dimensions();
        let (sx, sy) = match s.chroma {
            ChromaSubsampling::Yuv420 => (2, 2),
            ChromaSubsampling::Yuv422 => (2, 1),
            ChromaSubsampling::Yuv444 => (1, 1),
        };
        // Limit smoothed shifts to the actual nonnegative target gaps.
        // Both CPU and device anchors intersect the chroma footprint with the
        // source rectangle and interpolate in [0,1] between black and white.
        let low = correction
            .shadows
            .min((shot.black - self.settings.target_black).max(0.0));
        let high = correction
            .highlights
            .min((self.settings.target_white - shot.white).max(0.0));

        // Precompute chroma local normalized luma anchors in parallel when GPU/NPU
        // offload is eligible so a single tensor dispatch balances the whole chroma plane.
        // The device minimum is a scheduling preference, never a frame crop.
        let mut device_balance: Option<DeviceChromaBalance> = None;
        let mut fallback_used = false;
        let mut fallback_reason: Option<String> = None;
        let device_requested = matches!(
            self.settings.accelerator,
            AcceleratorMode::Auto | AcceleratorMode::Gpu | AcceleratorMode::Npu
        );
        if device_requested && !self.settings.chroma_tile_fits(cw, ch) {
            fallback_used = true;
            fallback_reason = Some(format!(
                "Chroma plane {cw}×{ch} below GPU/NPU tile minimum of {} samples per axis",
                self.settings.min_chroma_tile
            ));
        } else if device_requested {
            let chroma_len = frame.cb().len();
            let chroma_ranges = partitions(chroma_len, workers);
            let (t_parts, _) = parallel_map_workers(
                topology,
                "chroma luma anchors",
                workers,
                self.settings.workers != 0,
                &chroma_ranges,
                |range| {
                    let mut ts = Vec::with_capacity(range.len());
                    for j in range.clone() {
                        let x = j % cw as usize * sx;
                        let y = j / cw as usize * sy;
                        let mut level = 0.0;
                        let mut count = 0;
                        for row in y..(y + sy).min(s.height) {
                            for col in x..(x + sx).min(s.width) {
                                level += s.luma(frame.y()[row * s.width + col]);
                                count += 1;
                            }
                        }
                        let t = ((level / count as f64 - shot.black)
                            / (shot.white - shot.black).max(f64::EPSILON))
                        .clamp(0.0, 1.0);
                        ts.push(t);
                    }
                    ts
                },
            );
            let mut t_all = Vec::with_capacity(chroma_len);
            for part in t_parts {
                t_all.extend(part);
            }
            match try_device_chroma_balance(
                self.settings,
                topology,
                cw as usize,
                ch as usize,
                s,
                frame.cb(),
                frame.cr(),
                &t_all,
                correction.cast,
            ) {
                Ok(dev) => device_balance = Some(dev),
                Err(reason) => {
                    if matches!(
                        self.settings.accelerator,
                        AcceleratorMode::Gpu | AcceleratorMode::Npu
                    ) || !topology.accelerators_enabled
                        || gpu_masked_by_env()
                    {
                        fallback_used = matches!(
                            self.settings.accelerator,
                            AcceleratorMode::Gpu | AcceleratorMode::Npu
                        ) || gpu_masked_by_env();
                        fallback_reason = Some(reason);
                    }
                }
            }
        }

        let dev_uv = device_balance
            .as_ref()
            .map(|dev| (dev.u.as_slice(), dev.v.as_slice()));

        let (parts, exec_receipt) = parallel_map_workers(
            topology,
            "color restoration",
            workers,
            self.settings.workers != 0,
            &ranges,
            |range| {
                // Continue the curve to the signal endpoints. Values in the
                // footroom and headroom are retained, not clipped to legal range.
                let mut luma = vec![0u16; range.len()];
                disc_os_ffi::simd_kernels::faded_color_restore_luma_u16(
                    &frame.y()[range.clone()],
                    &mut luma,
                    s.black,
                    s.span,
                    s.max,
                    shot.black,
                    shot.white,
                    low,
                    high,
                    allow_simd,
                );
                let boundary =
                    |i| (i as u128 * frame.cb().len() as u128 / frame.y().len() as u128) as usize;
                let chroma = boundary(range.start)..boundary(range.end);
                let clen = chroma.len();
                let mut t_slice = Vec::with_capacity(clen);
                for j in chroma.clone() {
                    let x = j % cw as usize * sx;
                    let y = j / cw as usize * sy;
                    let mut level = 0.0;
                    let mut count = 0;
                    for row in y..(y + sy).min(s.height) {
                        for col in x..(x + sx).min(s.width) {
                            level += s.luma(frame.y()[row * s.width + col]);
                            count += 1;
                        }
                    }
                    let t = ((level / count as f64 - shot.black)
                        / (shot.white - shot.black).max(f64::EPSILON))
                    .clamp(0.0, 1.0);
                    t_slice.push(t);
                }
                let mut cb = vec![0u16; clen];
                let mut cr = vec![0u16; clen];
                let pre = dev_uv.map(|(pu, pv)| (&pu[chroma.clone()], &pv[chroma.clone()]));
                disc_os_ffi::simd_kernels::faded_color_restore_chroma_u16(
                    &frame.cb()[chroma.clone()],
                    &frame.cr()[chroma.clone()],
                    &t_slice,
                    &mut cb,
                    &mut cr,
                    s.center,
                    s.chroma_span,
                    s.max,
                    correction.cast,
                    correction.chroma_boost,
                    pre,
                    allow_simd,
                );
                (luma, cb, cr)
            },
        );
        let mut y = Vec::with_capacity(frame.y().len());
        let mut cb = Vec::with_capacity(frame.cb().len());
        let mut cr = Vec::with_capacity(frame.cr().len());
        for (l, u, v) in parts {
            y.extend(l);
            cb.extend(u);
            cr.extend(v);
        }
        let picture = YuvPicture::new(
            frame.width(),
            frame.height(),
            s.depth,
            s.chroma,
            frame.color(),
            y,
            cb,
            cr,
            frame.alpha().map(<[u16]>::to_vec),
        )
        .map_err(|e| e.to_string())?;
        let receipt = if let Some(dev) = device_balance {
            let (_, discovered) = discover_accelerators_snapshot();
            ComputeReceipt {
                requested_accelerator: self.settings.accelerator.key().to_owned(),
                accelerators_enabled: topology.accelerators_enabled,
                selected_backend: dev.backend.clone(),
                device_class: dev.backend,
                device_name: dev.device_name,
                cpu_isa: disc_os_ffi::simd_kernels::detected_cpu_isa()
                    .into_iter()
                    .map(str::to_owned)
                    .collect(),
                media_encoder: None,
                unified_memory: dev.unified,
                gpu_npu_dispatches: 1,
                transfer_bytes: dev.transfer_bytes,
                fallback_used: false,
                fallback_reason: None,
                discovered_accelerators: discovered,
            }
        } else {
            ComputeReceipt::cpu_baseline(
                self.settings,
                topology,
                exec_receipt.threads.max(1),
                allow_simd,
                fallback_used,
                fallback_reason,
            )
        };
        Ok((picture, receipt))
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            strength: 1.0,
            balance_strength: 1.0,
            contrast_strength: 1.0,
            color_strength: 1.0,
            black_percentile: 1.0,
            white_percentile: 99.0,
            target_black: 0.02,
            target_white: 0.98,
            target_chroma: 0.09,
            neutral_radius: 0.085,
            lighting_protection: 1.0,
            cut_threshold: 0.22,
            temporal_smoothing: 0.4,
            drift_tracking: 0.5,
            workers: 0,
            accelerator: AcceleratorMode::Auto,
            read_cache_frames: 0,
            min_chroma_tile: DEFAULT_MIN_CHROMA_TILE,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::active_topology;
    use crate::time_remap::ColorMetadata;

    fn bars(cast: i32, reverse: bool) -> YuvPicture {
        let mut y: Vec<u16> = (0..1024).map(|i| 48 + (i % 32) * 5).collect();
        if reverse {
            y.reverse();
        }
        let cb = (0..256)
            .map(|i| {
                (128 + cast
                    + match i % 4 {
                        0 => -10,
                        3 => 10,
                        _ => 0,
                    }) as u16
            })
            .collect();
        YuvPicture::new(
            32,
            32,
            8,
            ChromaSubsampling::Yuv420,
            ColorMetadata::bt601(),
            y,
            cb,
            vec![(128 - cast) as u16; 256],
            None,
        )
        .unwrap()
    }

    fn plan(settings: Settings, frames: &[YuvPicture]) -> Plan {
        let mut a = Analysis::new(settings, &frames[0]).unwrap();
        let topology = active_topology(false);
        for (i, frame) in frames.iter().enumerate() {
            a.push(frame, i as f64 / 25.0, &topology).unwrap();
        }
        a.finish().unwrap()
    }

    #[test]
    fn percentiles_ignore_impulses_and_strength_controls_the_actual_signal() {
        let mut frame = bars(5, false);
        let mut y = frame.y().to_vec();
        y[50] = 16;
        y[77] = 235;
        frame = YuvPicture::new(
            32,
            32,
            8,
            frame.chroma(),
            frame.color(),
            y,
            frame.cb().to_vec(),
            frame.cr().to_vec(),
            None,
        )
        .unwrap();
        let topology = active_topology(false);
        let mut settings = Settings::default();
        let mut previous = 49;
        for strength in [0.0, 0.5, 1.0] {
            settings.strength = strength;
            let p = plan(settings, std::slice::from_ref(&frame));
            assert_eq!(p.shots[0].black, 32.0 / 219.0);
            let out = p.restore(0, &frame, &topology).unwrap();
            assert!(out.y()[0] < previous);
            previous = out.y()[0];
            if strength == 0.0 {
                assert_eq!(out, frame);
            } else {
                assert!(out.cr()[0] > 123);
                assert!(out.cb()[3] - out.cb()[0] > 20);
                assert_eq!(out.y()[50], 16);
                assert_eq!(out.y()[77], 235);
            }
        }
        settings.black_percentile = 0.0;
        settings.white_percentile = 100.0;
        let p = plan(settings, &[frame]);
        assert_eq!((p.shots[0].black, p.shots[0].white), (0.0, 1.0));
    }

    #[test]
    fn smoothing_is_bidirectional_across_cuts_and_tracks_drift_inside_shots() {
        let frames = [bars(2, false), bars(4, false), bars(7, true), bars(8, true)];
        let smooth = plan(Settings::default(), &frames);
        let raw = plan(
            Settings {
                temporal_smoothing: 0.0,
                ..Default::default()
            },
            &frames,
        );
        assert_eq!(smooth.shots.len(), 2);
        assert_eq!(smooth.shots[1].start, 2);
        let step = |p: &Plan| p.corrections[2].cast[0][0] - p.corrections[1].cast[0][0];
        assert!(step(&smooth).abs() < step(&raw).abs());
        assert_ne!(raw.corrections[0].cast, raw.corrections[1].cast);
        let fixed = plan(
            Settings {
                drift_tracking: 0.0,
                temporal_smoothing: 0.0,
                ..Default::default()
            },
            &frames,
        );
        assert_eq!(fixed.corrections[0], fixed.corrections[1]);
        assert_ne!(fixed.corrections[1], fixed.corrections[2]);
    }

    #[test]
    fn lighting_and_monochrome_do_not_inherit_neighboring_casts() {
        let frames = [bars(6, false), bars(38, true), bars(-4, false)];
        let p = plan(Settings::default(), &frames);
        assert_eq!(p.shots.len(), 3);
        assert_eq!(p.shots[1].confidence, 0.0);
        assert_eq!(
            p.restore(1, &frames[1], &active_topology(false)).unwrap(),
            frames[1]
        );
        let frame = YuvPicture::new(
            32,
            32,
            8,
            ChromaSubsampling::Yuv420,
            ColorMetadata::bt709(),
            vec![140; 1024],
            vec![128; 256],
            vec![128; 256],
            None,
        )
        .unwrap();
        let p = plan(Settings::default(), &[frame]);
        assert_eq!(p.corrections[0], Correction::default());
    }

    #[test]
    fn grayscale_insert_keeps_neutral_chroma_across_and_within_shots() {
        let gray = YuvPicture::new(
            32,
            32,
            8,
            ChromaSubsampling::Yuv420,
            ColorMetadata::bt601(),
            bars(0, true).y().to_vec(),
            vec![128; 256],
            vec![128; 256],
            None,
        )
        .unwrap();
        let frames = [bars(6, false), gray, bars(6, false)];
        for (cut_threshold, count) in [(0.22, 3), (1.0, 1)] {
            let p = plan(
                Settings {
                    cut_threshold,
                    ..Default::default()
                },
                &frames,
            );
            assert_eq!(p.shots.len(), count);
            let out = p.restore(1, &frames[1], &active_topology(false)).unwrap();
            assert_eq!(out.cb(), frames[1].cb());
            assert_eq!(out.cr(), frames[1].cr());
            assert!(out.y()[0] > frames[1].y()[0]);
        }
    }

    #[test]
    fn signal_precision_alpha_and_explicit_workers_survive_both_passes() {
        let mut topo = active_topology(false);
        topo.cpu_cores = 2;
        let alpha: Vec<u16> = (0..1024).collect();
        let frame = YuvPicture::new(
            32,
            32,
            10,
            ChromaSubsampling::Yuv444,
            ColorMetadata {
                full_range: true,
                ..ColorMetadata::bt709()
            },
            (0..1024).map(|i| 110 + i % 801).collect(),
            vec![529; 1024],
            vec![498; 1024],
            Some(alpha),
        )
        .unwrap();
        let run = |workers| {
            let settings = Settings {
                workers,
                ..Default::default()
            };
            let mut a = Analysis::new(settings, &frame).unwrap();
            a.push(&frame, 0.0, &topo).unwrap();
            assert_eq!(a.threads, if workers == 0 { 2 } else { workers });
            let p = a.finish().unwrap();
            let pic = p.restore(0, &frame, &topo).unwrap();
            assert_eq!(pic.alpha(), frame.alpha());
            assert_eq!(pic.bit_depth(), 10);
            assert_eq!(pic.chroma(), frame.chroma());
            assert!(pic.y().iter().any(|v| *v > 255 && *v % 4 != 0));
            (p.shots, pic)
        };
        assert_eq!(run(0), run(1));
        assert_eq!(run(1), run(7));
    }

    #[test]
    fn read_cache_frames_honors_explicit_overrides_and_uncapped_yolo() {
        assert_eq!(
            resolve_read_cache_frames(0, MemoryPolicy::Standard, 120),
            DEFAULT_STANDARD_READ_CACHE_FRAMES
        );
        assert_eq!(
            resolve_read_cache_frames(0, MemoryPolicy::Performance, 120),
            DEFAULT_PERFORMANCE_READ_CACHE_FRAMES
        );
        let yolo_small = resolve_read_cache_frames(0, MemoryPolicy::Yolo, 12);
        assert_eq!(yolo_small, DEFAULT_YOLO_MIN_READ_CACHE_FRAMES);
        assert!(yolo_small > DEFAULT_PERFORMANCE_READ_CACHE_FRAMES);
        let yolo_long = resolve_read_cache_frames(0, MemoryPolicy::Yolo, 500);
        assert_eq!(yolo_long, 500);
        assert_eq!(resolve_read_cache_frames(1, MemoryPolicy::Standard, 120), 2);
        assert_eq!(resolve_read_cache_frames(9, MemoryPolicy::Standard, 120), 9);
        assert_eq!(
            resolve_read_cache_frames(64, MemoryPolicy::Standard, 120),
            64
        );
        assert_eq!(resolve_read_cache_frames(7, MemoryPolicy::Yolo, 500), 7);
    }

    #[test]
    fn chroma_tile_minimum_checks_both_axes_before_device_work() {
        let mut settings = Settings::default();
        assert_eq!(settings.min_chroma_tile, 16);
        assert!(settings.chroma_tile_fits(16, 16));
        assert!(!settings.chroma_tile_fits(15, 16));
        assert!(!settings.chroma_tile_fits(16, 15));
        settings.min_chroma_tile = 1;
        assert!(settings.chroma_tile_fits(1, 1));
        settings.min_chroma_tile = 0;
        assert!(settings.validate().is_err());

        let frame = bars(7, false);
        let topology = active_topology(false);
        let run = |accelerator, min_chroma_tile| {
            let settings = Settings {
                accelerator,
                min_chroma_tile,
                ..Default::default()
            };
            plan(settings, std::slice::from_ref(&frame))
                .restore_with_receipt(0, &frame, &topology)
                .unwrap()
        };
        let (reference, _) = run(AcceleratorMode::Cpu, 1);
        for mode in [
            AcceleratorMode::Auto,
            AcceleratorMode::Gpu,
            AcceleratorMode::Npu,
        ] {
            // A 32×32 4:2:0 frame has a 16×16 chroma plane.
            let (picture, blocked) = run(mode, 17);
            assert_eq!(picture, reference);
            assert!(blocked.fallback_used);
            assert_eq!(blocked.gpu_npu_dispatches, 0);
            assert!(blocked.fallback_reason.unwrap().contains("17 samples"));
            let (picture, eligible) = run(mode, 16);
            assert_eq!(picture, reference);
            assert_eq!(
                eligible.fallback_reason.as_deref(),
                Some("accelerators disabled by policy")
            );
        }
    }

    #[test]
    fn accelerator_modes_produce_bit_identical_output_and_truthful_receipts() {
        assert_eq!(
            AcceleratorMode::parse("auto").unwrap(),
            AcceleratorMode::Auto
        );
        assert_eq!(AcceleratorMode::parse("gpu").unwrap(), AcceleratorMode::Gpu);
        assert_eq!(AcceleratorMode::parse("npu").unwrap(), AcceleratorMode::Npu);
        assert_eq!(
            AcceleratorMode::parse("simd").unwrap(),
            AcceleratorMode::Simd
        );
        assert_eq!(AcceleratorMode::parse("cpu").unwrap(), AcceleratorMode::Cpu);
        assert!(AcceleratorMode::parse("quantum").is_err());

        let frame = bars(7, false);
        let topo_enabled = active_topology(true);
        let topo_disabled = active_topology(false);
        let cpu_settings = Settings {
            accelerator: AcceleratorMode::Cpu,
            ..Default::default()
        };
        let simd_settings = Settings {
            accelerator: AcceleratorMode::Simd,
            ..Default::default()
        };
        let auto_settings = Settings {
            accelerator: AcceleratorMode::Auto,
            ..Default::default()
        };
        let (pic_cpu, rc_cpu) = plan(cpu_settings, std::slice::from_ref(&frame))
            .restore_with_receipt(0, &frame, &topo_disabled)
            .unwrap();
        let (pic_simd, rc_simd) = plan(simd_settings, std::slice::from_ref(&frame))
            .restore_with_receipt(0, &frame, &topo_disabled)
            .unwrap();
        let (pic_auto, rc_auto) = plan(auto_settings, std::slice::from_ref(&frame))
            .restore_with_receipt(0, &frame, &topo_enabled)
            .unwrap();
        assert_eq!(pic_cpu, pic_simd);
        assert_eq!(pic_cpu, pic_auto);
        assert_eq!(rc_cpu.selected_backend, "cpu_scalar");
        assert!(!rc_cpu.accelerators_enabled);
        assert_eq!(rc_simd.requested_accelerator, "simd");
        assert!(rc_auto.accelerators_enabled);
        assert!(!rc_auto.cpu_isa.is_empty());
    }
}
