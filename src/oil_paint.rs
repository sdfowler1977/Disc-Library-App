//!
//! The engine paints a picture with brush strokes.
//!
//! A picture is read for the direction its contours run in. The strokes are
//! laid along those contours with a brush of the requested size, the paint is
//! laid over a canvas weave, and the result is mixed back with the picture it
//! came from. The stroke field, the brush marks and the canvas are all fixed
//! by the request, so one picture and one request always paint the same way,
//! and a clip keeps the same strokes from one frame to the next.
//!
//! The paint is counted in whole numbers, so the picture a run paints does
//! not depend on how many workers laid the strokes down. The strokes sit on a
//! fixed lattice and the brush marks are read out of the request's own seed,
//! so nothing about a frame moves when the frame after it arrives.

use crate::memory_budget::{reserve_dispatch, BudgetPolicy, DispatchLease};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

type R<T> = Result<T, String>;

/// The name the operation surface uses.
pub const OPERATION: &str = "oil_paint_effect";

/// Default minimum image edge (in pixels) eligible for GPU/NPU accelerator
/// dispatch. Runtime-configurable via `accelerator_min_edge`; `0` disables the
/// cutoff.
pub const DEFAULT_ACCELERATOR_MIN_EDGE: u32 = 16;

/// The compute accelerator preferences a painting carries.
pub const ACCELERATOR_MODES: &[&str] = &["auto", "gpu", "npu", "simd", "cpu"];

/// The fields one oil painting request carries.
pub const REQUEST_FIELDS: &[&str] = &[
    "source",
    "output",
    "brush_size",
    "stroke_length",
    "detail",
    "canvas_texture",
    "canvas_grain",
    "blend",
    "directions",
    "anisotropy",
    "temporal_smoothing",
    "spacing",
    "seed",
    "workers",
    "accelerator",
    "accelerator_min_edge",
    "bitrate_kbps",
];

/// The weight of one brush mark is counted in this many parts, so the paint a
/// pixel carries is a whole number and the same picture paints the same way
/// however many workers laid the strokes down.
const WEIGHT_SCALE: u64 = 4096;

/// The paint one pixel carries, counted in whole numbers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Paint {
    /// The weight of the marks that reached the pixel.
    weight: u64,
    /// The red the marks carried.
    red: u64,
    /// The green the marks carried.
    green: u64,
    /// The blue the marks carried.
    blue: u64,
}

/// The compute accelerator a painting prefers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcceleratorMode {
    /// Any accelerator the host offers, and the multicore CPU otherwise.
    Auto,
    /// A graphics processor.
    Gpu,
    /// A neural accelerator.
    Npu,
    /// The vector units of the host processor.
    Simd,
    /// The scalar units of the host processor.
    Cpu,
}

impl AcceleratorMode {
    /// The name the operation surface uses.
    pub fn key(&self) -> &'static str {
        match self {
            AcceleratorMode::Auto => "auto",
            AcceleratorMode::Gpu => "gpu",
            AcceleratorMode::Npu => "npu",
            AcceleratorMode::Simd => "simd",
            AcceleratorMode::Cpu => "cpu",
        }
    }

    /// Read an accelerator from the name the operation surface uses.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(AcceleratorMode::Auto),
            "gpu" => Ok(AcceleratorMode::Gpu),
            "npu" => Ok(AcceleratorMode::Npu),
            "simd" => Ok(AcceleratorMode::Simd),
            "cpu" => Ok(AcceleratorMode::Cpu),
            other => Err(format!("Unknown compute accelerator {other}")),
        }
    }
}

/// The control set one oil painting request carries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// The width of the brush, in pixels.
    pub brush_size: u32,
    /// The length of one stroke along a contour, in pixels.
    pub stroke_length: u32,
    /// The share of the picture's own detail the paint keeps. At one the
    /// paint carries the picture unchanged, and at zero the strokes smear
    /// the picture along the contour they sit on.
    pub detail: f64,
    /// The share of the canvas weave the paint shows.
    pub canvas_texture: f64,
    /// The distance between two threads of the canvas, in pixels.
    pub canvas_grain: u32,
    /// The share of the picture the paint replaces.
    pub blend: f64,
    /// The number of directions a contour may run in.
    pub directions: u32,
    /// The share of a stroke that follows the contour it sits on.
    pub anisotropy: f64,
    /// The share of the previous frame's direction a frame keeps. At one the
    /// strokes hold their direction for the whole clip.
    pub temporal_smoothing: f64,
    /// The distance between two strokes, as a share of the brush width.
    pub spacing: f64,
    /// The seed the brush marks vary on.
    pub seed: u32,
    /// The workers the painting runs on. Zero lets the active resource policy
    /// choose the count.
    pub workers: usize,
    /// The compute accelerator preference (`auto`, `gpu`, `npu`, `simd`, `cpu`).
    pub accelerator: AcceleratorMode,
    /// Minimum picture width and height (in pixels) eligible for GPU/NPU
    /// accelerator dispatch. `0` disables the small-image cutoff.
    pub accelerator_min_edge: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            brush_size: 8,
            stroke_length: 24,
            detail: 0.35,
            canvas_texture: 0.25,
            canvas_grain: 8,
            blend: 0.85,
            directions: 24,
            anisotropy: 0.85,
            temporal_smoothing: 0.65,
            spacing: 0.75,
            seed: 1,
            workers: 0,
            accelerator: AcceleratorMode::Auto,
            accelerator_min_edge: DEFAULT_ACCELERATOR_MIN_EDGE,
        }
    }
}

impl Settings {
    /// Read the whole control set from one operation request. A field the
    /// request leaves out keeps the product default for it.
    pub fn from_json(request: &Value) -> R<Self> {
        if !request.is_object() {
            return Err("The oil painting request must be a JSON object".into());
        }
        let mut settings = Settings::default();
        for key in [
            "brush_size",
            "stroke_length",
            "canvas_grain",
            "directions",
            "seed",
            "accelerator_min_edge",
        ] {
            let Some(value) = request.get(key) else {
                continue;
            };
            let number = value
                .as_u64()
                .ok_or_else(|| format!("{key} must be a whole number, got {value}"))?;
            let number = u32::try_from(number)
                .map_err(|_| format!("{key} carries {number}, which is out of range"))?;
            match key {
                "brush_size" => settings.brush_size = number,
                "stroke_length" => settings.stroke_length = number,
                "canvas_grain" => settings.canvas_grain = number,
                "directions" => settings.directions = number,
                "accelerator_min_edge" => settings.accelerator_min_edge = number,
                _ => settings.seed = number,
            }
        }
        settings.detail = number_field(request, "detail", settings.detail)?;
        settings.canvas_texture = number_field(request, "canvas_texture", settings.canvas_texture)?;
        settings.blend = number_field(request, "blend", settings.blend)?;
        settings.anisotropy = number_field(request, "anisotropy", settings.anisotropy)?;
        settings.temporal_smoothing =
            number_field(request, "temporal_smoothing", settings.temporal_smoothing)?;
        settings.spacing = number_field(request, "spacing", settings.spacing)?;
        if let Some(value) = request.get("workers") {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("workers must be a whole number, got {value}"))?;
            settings.workers = usize::try_from(number)
                .map_err(|_| format!("workers carries {number}, which is out of range"))?;
        }
        if let Some(value) = request.get("accelerator") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("accelerator must be text, got {value}"))?;
            settings.accelerator = AcceleratorMode::parse(text)?;
        }
        settings.validate()?;
        Ok(settings)
    }

    /// Whether the control set is within the range the brush can work with.
    pub fn validate(&self) -> R<()> {
        if self.brush_size == 0 {
            return Err("brush_size must be at least 1 pixel".into());
        }
        if self.stroke_length == 0 {
            return Err("stroke_length must be at least 1 pixel".into());
        }
        if self.canvas_grain == 0 {
            return Err("canvas_grain must be at least 1 pixel".into());
        }
        if self.directions == 0 {
            return Err("directions must be at least 1".into());
        }
        for (name, value) in [
            ("detail", self.detail),
            ("canvas_texture", self.canvas_texture),
            ("blend", self.blend),
            ("anisotropy", self.anisotropy),
            ("temporal_smoothing", self.temporal_smoothing),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!(
                    "{name} carries {value}, which is outside the share of 0 to 1"
                ));
            }
        }
        if !(0.25..=4.0).contains(&self.spacing) {
            return Err(format!(
                "spacing carries {}, which is outside the share of 0.25 to 4 of the brush width",
                self.spacing
            ));
        }
        validate_worker_capacity(self.workers)?;
        Ok(())
    }

    /// The distance between two strokes, in pixels.
    fn stroke_spacing(&self) -> f64 {
        (self.spacing * f64::from(self.brush_size)).max(1.0)
    }

    /// The width of the angle one direction of a contour covers, in radians.
    fn direction_width(&self) -> f64 {
        std::f64::consts::TAU / f64::from(self.directions)
    }
}

/// Read a number a request carries, keeping the current value when the
/// request leaves the field out.
fn number_field(request: &Value, key: &str, current: f64) -> R<f64> {
    match request.get(key) {
        None | Some(Value::Null) => Ok(current),
        Some(value) => value
            .as_f64()
            .filter(|number| number.is_finite())
            .ok_or_else(|| format!("{key} must be a number, got {value}")),
    }
}

/// Refuse a request that carries a field the engine does not read.
pub fn validate_request_object(fields: &serde_json::Map<String, Value>) -> R<()> {
    for key in fields.keys() {
        if !REQUEST_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown {OPERATION} field '{key}'"));
        }
    }
    Ok(())
}

/// Validate persisted `{OPERATION}` saved defaults before writing to or
/// reading from `studio.json`. Every control is checked so turning the brush
/// back on never uncovers invalid saved defaults.
pub fn validate_defaults(input: &Value) -> R<()> {
    let fields = input
        .as_object()
        .ok_or("The oil painting defaults must be a JSON object")?;
    for field in ["source", "output"] {
        if fields.contains_key(field) {
            return Err(format!(
                "Provide {field} with the operation, not as a saved default"
            ));
        }
    }
    validate_request_object(fields)?;
    Settings::from_json(input)?.validate()
}

/// A picture the engine paints, read and written one row at a time.
pub trait Picture: Sync {
    /// The width of the picture, in pixels.
    fn width(&self) -> usize;
    /// The height of the picture, in pixels.
    fn height(&self) -> usize;
    /// The largest colour value the picture stores.
    fn scale(&self) -> u32;
    /// The colour of a pixel, as the whole numbers the picture stores.
    fn colour(&self, index: usize) -> [u32; 3];
    /// Read one row of the picture into the given buffer.
    fn read_row(&self, row: usize, out: &mut Vec<[u32; 3]>);
    /// Write one row of the picture back.
    fn write_row(&mut self, row: usize, colours: &[[u32; 3]]);
}

/// A picture of eight bit pixels, held as red, green, blue and alpha bytes.
struct Bytes8<'a> {
    /// The pixels of the picture.
    data: &'a mut [u8],
    /// The width of the picture, in pixels.
    width: usize,
    /// The height of the picture, in pixels.
    height: usize,
}

impl Picture for Bytes8<'_> {
    fn width(&self) -> usize {
        self.width
    }

    fn height(&self) -> usize {
        self.height
    }

    fn scale(&self) -> u32 {
        255
    }

    fn colour(&self, index: usize) -> [u32; 3] {
        let offset = index * 4;
        [
            u32::from(self.data[offset]),
            u32::from(self.data[offset + 1]),
            u32::from(self.data[offset + 2]),
        ]
    }

    fn read_row(&self, row: usize, out: &mut Vec<[u32; 3]>) {
        out.clear();
        out.reserve(self.width);
        let base = row * self.width * 4;
        for x in 0..self.width {
            let offset = base + x * 4;
            out.push([
                u32::from(self.data[offset]),
                u32::from(self.data[offset + 1]),
                u32::from(self.data[offset + 2]),
            ]);
        }
    }

    fn write_row(&mut self, row: usize, colours: &[[u32; 3]]) {
        let base = row * self.width * 4;
        for (x, colour) in colours.iter().enumerate() {
            let offset = base + x * 4;
            self.data[offset] = colour[0] as u8;
            self.data[offset + 1] = colour[1] as u8;
            self.data[offset + 2] = colour[2] as u8;
        }
    }
}

/// A picture of sixteen bit pixels.
struct Samples16<'a> {
    /// The pixels of the picture.
    data: &'a mut [crate::video_filters::Sample16],
    /// The width of the picture, in pixels.
    width: usize,
    /// The height of the picture, in pixels.
    height: usize,
}

impl Picture for Samples16<'_> {
    fn width(&self) -> usize {
        self.width
    }

    fn height(&self) -> usize {
        self.height
    }

    fn scale(&self) -> u32 {
        65535
    }

    fn colour(&self, index: usize) -> [u32; 3] {
        let sample = self.data[index];
        [u32::from(sample.r), u32::from(sample.g), u32::from(sample.b)]
    }

    fn read_row(&self, row: usize, out: &mut Vec<[u32; 3]>) {
        out.clear();
        out.reserve(self.width);
        let base = row * self.width;
        for x in 0..self.width {
            let sample = self.data[base + x];
            out.push([u32::from(sample.r), u32::from(sample.g), u32::from(sample.b)]);
        }
    }

    fn write_row(&mut self, row: usize, colours: &[[u32; 3]]) {
        let base = row * self.width;
        for (x, colour) in colours.iter().enumerate() {
            let sample = &mut self.data[base + x];
            sample.r = colour[0] as u16;
            sample.g = colour[1] as u16;
            sample.b = colour[2] as u16;
        }
    }
}

/// The contour direction of a frame, kept between the frames of a clip so
/// the strokes hold their direction.
pub struct FrameMemory {
    /// The width of the picture, in pixels.
    width: usize,
    /// The height of the picture, in pixels.
    height: usize,
    /// The angle the local contour runs at, per pixel, in radians.
    angles: Vec<f32>,
    /// The direction the strokes take, per pixel.
    bins: Vec<u32>,
    /// How firmly the picture shows a contour, per pixel, in parts of 256.
    strength: Vec<u8>,
    /// Resident bytes reserved for this persistent contour history.
    resident_bytes: u64,
    /// Keeps the resident memory budget reservation alive until dropped.
    _lease: DispatchLease,
}

impl FrameMemory {
    /// Allocate and budget an empty contour memory for a picture of the given size.
    pub fn new(width: usize, height: usize, policy: &BudgetPolicy) -> R<Self> {
        let count = width
            .checked_mul(height)
            .ok_or("Picture dimensions overflow")?;
        let bytes_per_pixel = std::mem::size_of::<f32>()
            + std::mem::size_of::<u32>()
            + std::mem::size_of::<u8>();
        let bytes = count
            .checked_mul(bytes_per_pixel)
            .and_then(|size| u64::try_from(size).ok())
            .ok_or("Oil paint contour history byte count overflows")?;
        let mut lease = reserve_dispatch(policy, bytes, None)
            .map_err(|err| format!("Oil paint contour history ({bytes} bytes): {err}"))?;
        let mut angles = Vec::new();
        angles
            .try_reserve_exact(count)
            .map_err(|err| format!("Oil paint could not reserve the contour angles: {err}"))?;
        angles.resize(count, 0.0);
        let mut bins = Vec::new();
        bins.try_reserve_exact(count)
            .map_err(|err| format!("Oil paint could not reserve the contour directions: {err}"))?;
        bins.resize(count, 0);
        let mut strength = Vec::new();
        strength
            .try_reserve_exact(count)
            .map_err(|err| format!("Oil paint could not reserve the contour strength: {err}"))?;
        strength.resize(count, 0);
        lease
            .resize(policy, bytes)
            .map_err(|err| format!("Oil paint contour history: {err}"))?;
        Ok(FrameMemory {
            width,
            height,
            angles,
            bins,
            strength,
            resident_bytes: bytes,
            _lease: lease,
        })
    }

    /// Resident bytes held by this persistent contour history.
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// Whether the memory holds the direction of a frame already.
    fn holds(&self, width: usize, height: usize) -> bool {
        self.width == width && self.height == height && !self.angles.is_empty()
    }
}

/// The contour direction of one frame.
struct Contours {
    /// The direction the strokes take, per pixel.
    bins: Vec<u32>,
    /// How firmly the picture shows a contour, per pixel, in parts of 256.
    strength: Vec<u8>,
}

/// One brush mark, laid along a contour.
#[derive(Clone, Copy, Debug, Default)]
struct Dab {
    /// The centre of the mark, in pixels.
    x: f64,
    /// The centre of the mark, in pixels.
    y: f64,
    /// The direction the mark runs in, in radians.
    angle: f64,
    /// The colour the mark carries.
    colour: [u32; 3],
}

/// The strokes one frame lays down.
struct Strokes {
    /// The brush marks, in the order of the lattice.
    dabs: Vec<Dab>,
    /// The number of lattice cells across the picture.
    cells_x: usize,
    /// The number of lattice cells down the picture.
    cells_y: usize,
    /// The distance between two strokes, in pixels.
    spacing: f64,
}

/// Measured compute execution receipt for R4/R16/R20 transparency.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExecutionReceipt {
    /// Requested accelerator policy (`auto`, `gpu`, `npu`, `simd`, `cpu`).
    pub requested: String,
    /// Actual compute backend executed (e.g. `cpu_scalar`, `gpu`, `npu`).
    pub selected: String,
    /// Human-readable device identity that executed the kernel.
    pub device_name: String,
    /// Device class (`gpu`, `npu`, `cpu_matrix`, `cpu_vector`, or `cpu`).
    pub device_class: String,
    /// CPU vector/matrix ISA features detected on the host.
    pub cpu_isa: Vec<String>,
    /// Number of CPU worker threads used for band execution.
    pub workers: usize,
    /// Whether physical memory backing is coherent/unified.
    pub unified_memory: bool,
    /// Measured resident working bytes for the painting execution.
    pub resident_bytes: u64,
    /// Measured host-to-device and device-to-host transfer bytes (`0` on CPU/unified zero-copy).
    pub transfer_bytes: u64,
    /// Active R16 resource mode (`standard`, `performance`, or `yolo`).
    pub memory_mode: String,
    /// Sample precision executed (`rgba16_f64` or `rgba8_f64`).
    pub precision: String,
    /// Measured execution duration in microseconds.
    pub elapsed_us: u64,
    /// Truthful fallback detail when a requested/higher tier could not execute.
    pub fallback: Option<(String, String)>,
    /// Discovered hardware accelerators on this host.
    pub discovered_accelerators: Vec<Value>,
}

impl ExecutionReceipt {
    /// Merge frame-level receipts across a video clip.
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

    /// Serialize the measured execution receipt for CLI/RPC/GUI surfaces.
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

/// What one painting run measured.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// The brush marks the frame laid down.
    pub strokes: u64,
    /// The pixels the frame carried.
    pub pixels: u64,
    /// The pixels the paint covered.
    pub painted_pixels: u64,
    /// The resolved worker count requested for the painting (see
    /// `execution.workers` for the measured worker thread count).
    pub workers: usize,
    /// How long the painting took, in milliseconds.
    pub elapsed_ms: u128,
    /// Measured compute backend, ISA, residency, transfers, and fallback receipt.
    pub execution: ExecutionReceipt,
}

impl Report {
    /// Fold the measurement of one band or frame of the picture into the whole.
    pub fn merge(&mut self, other: &Report) {
        self.strokes += other.strokes;
        self.pixels += other.pixels;
        self.painted_pixels += other.painted_pixels;
        self.workers = self.workers.max(other.workers);
        self.elapsed_ms = self.elapsed_ms.saturating_add(other.elapsed_ms);
        self.execution.merge(&other.execution);
    }

    /// The measurement as the operation receipt carries it.
    pub fn to_json(&self, settings: &Settings) -> Value {
        let pixels = self.pixels.max(1) as f64;
        json!({
            "brush_size": settings.brush_size,
            "stroke_length": settings.stroke_length,
            "detail": settings.detail,
            "canvas_texture": settings.canvas_texture,
            "canvas_grain": settings.canvas_grain,
            "blend": settings.blend,
            "directions": settings.directions,
            "anisotropy": settings.anisotropy,
            "temporal_smoothing": settings.temporal_smoothing,
            "spacing": settings.spacing,
            "seed": settings.seed,
            "accelerator_min_edge": settings.accelerator_min_edge,
            "strokes": self.strokes,
            "pixels": self.pixels,
            "painted_pixels": self.painted_pixels,
            "coverage": self.painted_pixels as f64 / pixels,
            "workers": self.workers,
            "requested_workers": self.workers,
            "measured_workers": self.execution.workers,
            "elapsed_ms": self.elapsed_ms,
            "execution": self.execution.to_json(),
        })
    }
}

/// Minimum virtual/resident stack footprint per additional worker thread
/// (64 KiB), used to reject physically impossible worker counts with a scoped
/// error without imposing an arbitrary fixed cap on valid explicit requests.
const MIN_WORKER_STACK_BYTES: u64 = 64 * 1024;

/// Stride of one band plan descriptor, used to guard against capacity overflow
/// before allocating execution plans.
const BAND_PLAN_ENTRY_BYTES: usize = std::mem::size_of::<(usize, usize)>();

/// Reject worker magnitudes that would overflow allocation or stack capacity
/// arithmetic before any execution plan is constructed.
fn validate_worker_capacity(workers: usize) -> R<()> {
    let plan_bytes = workers
        .checked_mul(BAND_PLAN_ENTRY_BYTES)
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| {
            format!("workers carries {workers}, which overflows execution plan capacity")
        })?;
    let _ = plan_bytes;
    let stack_bytes = u64::try_from(workers)
        .ok()
        .and_then(|count| count.checked_mul(MIN_WORKER_STACK_BYTES))
        .filter(|&bytes| bytes <= isize::MAX as u64)
        .ok_or_else(|| {
            format!("workers carries {workers}, which overflows worker stack capacity")
        })?;
    let _ = stack_bytes;
    Ok(())
}

/// Validate that the resolved worker count fits within overflow limits,
/// measured system memory, and the active memory budget before planning bands.
fn validate_worker_budget(workers: usize, policy: &BudgetPolicy) -> R<()> {
    validate_worker_capacity(workers)?;
    if workers > 1 {
        let extra_workers = (workers - 1) as u64;
        let min_stack_bytes = extra_workers
            .checked_mul(MIN_WORKER_STACK_BYTES)
            .ok_or_else(|| {
                format!("workers carries {workers}, which overflows worker stack capacity")
            })?;
        if policy.capacity.system_total > 0 && min_stack_bytes > policy.capacity.system_total {
            return Err(format!(
                "workers carries {workers}, which requires at least {min_stack_bytes} bytes of worker stack and exceeds measured system memory ({} bytes)",
                policy.capacity.system_total
            ));
        }
        let plan_bytes = (workers as u64)
            .checked_mul(BAND_PLAN_ENTRY_BYTES as u64)
            .ok_or_else(|| {
                format!("workers carries {workers}, which overflows execution plan capacity")
            })?;
        if !policy.mode.is_yolo() {
            let _ = reserve_dispatch(policy, plan_bytes, None).map_err(|err| {
                format!("workers carries {workers}, which exceeds the active memory budget: {err}")
            })?;
        }
    }
    Ok(())
}

/// The number of workers a painting runs on.
///
/// A worker count the user asked for is honoured as it stands. A request that
/// names none lets the active resource policy choose the count.
pub fn effective_workers(requested: usize, policy: &BudgetPolicy) -> usize {
    if requested > 0 {
        return requested;
    }
    crate::memory_budget::auto_parallel_encodes(policy.mode, policy.runtime_limits().cpu_cores)
}

/// Build the compute topology matching the active [`BudgetPolicy`] for the
/// shared bounded compute scheduler.
fn compute_topology(policy: &BudgetPolicy) -> crate::media_pipeline::compute::ComputeTopology {
    let mem_policy = match policy.mode {
        crate::memory_budget::ResourceMode::Standard => {
            crate::media_pipeline::types::MemoryPolicy::Standard
        }
        crate::memory_budget::ResourceMode::Performance => {
            crate::media_pipeline::types::MemoryPolicy::Performance
        }
        crate::memory_budget::ResourceMode::Yolo => {
            crate::media_pipeline::types::MemoryPolicy::Yolo
        }
    };
    let ceiling_override = if mem_policy == crate::media_pipeline::types::MemoryPolicy::Yolo {
        None
    } else {
        Some(policy.system_ceiling())
    };
    crate::media_pipeline::compute::ComputeTopology::discover_with_memory(
        policy.capacity.system_total,
        ceiling_override,
        mem_policy,
        hardware_accelerators_disabled_reason().is_none(),
    )
}

/// Scheduler context passed to band-parallel stages so default requests share
/// the process-wide bounded compute scheduler while explicit user worker
/// requests and YOLO runs honor R16.
struct BandExecution {
    topology: crate::media_pipeline::compute::ComputeTopology,
    workers: usize,
    explicit: bool,
}

impl BandExecution {
    fn new(settings: &Settings, workers: usize, policy: &BudgetPolicy) -> Self {
        Self {
            topology: compute_topology(policy),
            workers: workers.max(1),
            explicit: settings.workers != 0,
        }
    }
}

/// The rows of every band a picture is painted in, validated against overflow
/// and budget limits and bounded to at most one non-empty band per row.
fn band_plan(height: usize, workers: usize, policy: &BudgetPolicy) -> R<Vec<(usize, usize)>> {
    validate_worker_budget(workers, policy)?;
    let bands = workers.max(1).min(height.max(1));
    let base = height / bands;
    let extra = height % bands;
    let mut plan = Vec::new();
    plan.try_reserve_exact(bands).map_err(|err| {
        format!("Oil paint could not allocate band execution plan for {bands} bands: {err}")
    })?;
    let mut top = 0usize;
    for index in 0..bands {
        let count = base + usize::from(index < extra);
        plan.push((top, top + count));
        top += count;
    }
    Ok(plan)
}

/// Run one piece of work over every band of a picture through the shared
/// bounded compute scheduler, returning the measured worker thread count or
/// the first scoped failure. Every scheduled band finishes before a failure is
/// reported, so a partly painted picture is never returned as success.
fn run_bands<F, T>(exec: &BandExecution, items: Vec<(usize, usize, T)>, work: F) -> R<usize>
where
    F: Fn(usize, usize, T) -> R<()> + Sync,
    T: Send,
{
    if items.is_empty() {
        return Ok(0);
    }
    let mut wrapped = Vec::new();
    wrapped
        .try_reserve_exact(items.len())
        .map_err(|err| format!("Oil paint could not allocate band dispatch slots: {err}"))?;
    for (top, bottom, item) in items {
        wrapped.push((top, bottom, std::sync::Mutex::new(Some(item))));
    }
    let work = &work;
    let (outcomes, receipt) = crate::media_pipeline::compute::parallel_map_workers(
        &exec.topology,
        OPERATION,
        exec.workers,
        exec.explicit,
        &wrapped,
        |(top, bottom, slot)| {
            let item = match slot.lock() {
                Ok(mut guard) => match guard.take() {
                    Some(item) => item,
                    None => {
                        return Err("Oil paint band was dispatched more than once".to_owned());
                    }
                },
                Err(_) => return Err("Oil paint worker slot was poisoned".to_owned()),
            };
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                work(*top, *bottom, item)
            })) {
                Ok(result) => result,
                Err(payload) => {
                    let message = payload
                        .downcast_ref::<&str>()
                        .map(|text| (*text).to_owned())
                        .or_else(|| payload.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "worker thread aborted unexpectedly".to_owned());
                    Err(format!("Oil paint worker failed: {message}"))
                }
            }
        },
    );
    for outcome in outcomes {
        outcome?;
    }
    Ok(receipt.threads.max(1))
}

/// Split a plane of rows into the rows of every band, so each band owns the
/// rows it paints and no two bands write to the same place.
fn split_plane<'a, T>(
    plane: &'a mut [T],
    width: usize,
    plan: &[(usize, usize)],
) -> R<Vec<&'a mut [T]>> {
    let mut rest = plane;
    let mut chunks = Vec::new();
    chunks
        .try_reserve_exact(plan.len())
        .map_err(|err| format!("Oil paint could not allocate mutable plane bands: {err}"))?;
    for &(top, bottom) in plan {
        let rows = bottom - top;
        let (head, tail) = rest.split_at_mut(rows * width);
        rest = tail;
        chunks.push(head);
    }
    Ok(chunks)
}

/// A buffer the engine fills, kept against the resident memory budget.
struct PaintBuffer<T> {
    /// The bytes of the buffer.
    data: Vec<T>,
    /// Keeps the reservation alive until the buffer is freed.
    _lease: DispatchLease,
}

impl<T: Clone + Default> PaintBuffer<T> {
    /// Reserve and fill a buffer of the given length.
    fn allocate(length: usize, policy: &BudgetPolicy, purpose: &str) -> R<Self> {
        let bytes = length
            .checked_mul(std::mem::size_of::<T>())
            .and_then(|size| u64::try_from(size).ok())
            .ok_or_else(|| format!("Oil paint {purpose} byte count overflows"))?;
        let mut lease = reserve_dispatch(policy, bytes, None)
            .map_err(|err| format!("Oil paint {purpose} ({bytes} bytes): {err}"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(length)
            .map_err(|err| format!("Oil paint could not allocate {purpose}: {err}"))?;
        lease.resize(policy, bytes)
            .map_err(|err| format!("Oil paint {purpose}: {err}"))?;
        data.resize(length, T::default());
        Ok(Self { data, _lease: lease })
    }
}

/// A hash of the seed, a lattice cell and a purpose, used for the brush
/// marks. The same seed and the same cell always give the same mark.
fn cell_hash(seed: u32, gx: u64, gy: u64, salt: u64) -> u64 {
    let mut value = (seed as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(gx.wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        .wrapping_add(gy.wrapping_mul(0x1656_67B1_9E37_79F9))
        .wrapping_add(salt.wrapping_mul(0x27D4_EB2F_1656_67C5));
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

/// A number in the range zero to one from a hash.
fn hash_unit(hash: u64) -> f64 {
    (hash >> 11) as f64 / (1u64 << 53) as f64
}

/// An angle in the range minus one half turn to one half turn.
fn wrap_angle(angle: f64) -> f64 {
    let mut wrapped = angle % std::f64::consts::TAU;
    if wrapped > std::f64::consts::PI {
        wrapped -= std::f64::consts::TAU;
    } else if wrapped <= -std::f64::consts::PI {
        wrapped += std::f64::consts::TAU;
    }
    wrapped
}

/// Blur a plane along a row. The running total of every row is carried along
/// the row, so every pixel costs the same no matter how wide the window is.
///
/// The plane and the scratch hold the same band of rows, so a band can be
/// blurred on a worker of its own.
fn blur_horizontal(plane: &mut [f32], scratch: &mut [f32], width: usize, radius: usize) {
    if radius == 0 || width == 0 || plane.is_empty() {
        return;
    }
    let height = plane.len() / width;
    for y in 0..height {
        let row = &plane[y * width..y * width + width];
        let prefix = &mut scratch[y * width..y * width + width];
        let mut sum = 0.0f32;
        for x in 0..width {
            sum += row[x];
            prefix[x] = sum;
        }
    }
    let mut row = vec![0.0f32; width];
    for y in 0..height {
        row.copy_from_slice(&plane[y * width..y * width + width]);
        let prefix = &scratch[y * width..y * width + width];
        for x in 0..width {
            let left = x.saturating_sub(radius);
            let total = prefix[x] - if left > 0 { prefix[left - 1] } else { 0.0 };
            plane[y * width + x] = total / (x - left + 1) as f32;
        }
    }
}

/// Reason why hardware GPU/NPU accelerators are disabled by the host
/// environment or active runtime policy, or `None` when accelerators may be
/// probed and dispatched.
fn hardware_accelerators_disabled_reason() -> Option<&'static str> {
    if !crate::overrides::accelerators_enabled() {
        return Some("hardware accelerators are disabled by active policy");
    }
    if std::env::var("DISC_LIBRARY_DISABLE_ACCELERATORS")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes"
            )
        })
    {
        return Some("hardware accelerators are disabled by active policy");
    }
    if disc_os_ffi::compute::accelerators_masked() {
        return Some("hardware accelerators are disabled by the host environment");
    }
    None
}

fn simd_backend_rank(backend: &str) -> u8 {
    match backend {
        "cpu_sme2" => 8,
        "cpu_sme" => 7,
        "cpu_sve2" => 6,
        "cpu_avx512f" => 5,
        "cpu_avx2" => 4,
        "cpu_sve" => 3,
        "cpu_neon" => 2,
        "cpu_sse42" => 1,
        _ => 0,
    }
}

fn simd_rank_to_backend(rank: u8) -> &'static str {
    match rank {
        8 => "cpu_sme2",
        7 => "cpu_sme",
        6 => "cpu_sve2",
        5 => "cpu_avx512f",
        4 => "cpu_avx2",
        3 => "cpu_sve",
        2 => "cpu_neon",
        1 => "cpu_sse42",
        _ => "cpu_scalar",
    }
}

fn record_simd_backend(slot: &AtomicU8, backend: &str) {
    slot.fetch_max(simd_backend_rank(backend), Ordering::Relaxed);
}

/// Blur a plane down a column. The running total of every column is carried
/// down the picture, so every pixel costs the same no matter how tall the
/// window is.
fn blur_vertical(
    plane: &mut [f32],
    width: usize,
    height: usize,
    radius: usize,
    prefix: &mut [f32],
    allow_simd: bool,
    executed_simd: &AtomicU8,
) {
    if radius == 0 || width == 0 || height == 0 {
        return;
    }
    prefix[..width].copy_from_slice(&plane[..width]);
    for y in 1..height {
        let base = y * width;
        let (head, tail) = prefix.split_at_mut(base);
        let above = &head[(y - 1) * width..];
        let here = &mut tail[..width];
        let source = &plane[base..base + width];
        let backend =
            disc_os_ffi::simd_kernels::oil_paint_row_add_f32(above, source, here, allow_simd);
        record_simd_backend(executed_simd, backend);
    }
    for y in 0..height {
        let base = y * width;
        let top = y.saturating_sub(radius);
        let bottom = (y + radius).min(height - 1);
        let count = (bottom - top + 1) as f32;
        let bottom_row = &prefix[bottom * width..bottom * width + width];
        let top_prev = if top > 0 {
            Some(&prefix[(top - 1) * width..(top - 1) * width + width])
        } else {
            None
        };
        let backend = disc_os_ffi::simd_kernels::oil_paint_box_blur_row_f32(
            bottom_row,
            top_prev,
            count,
            &mut plane[base..base + width],
            allow_simd,
        );
        record_simd_backend(executed_simd, backend);
    }
}

/// The luma of a colour, in the range zero to one.
fn luma_of(colour: [u32; 3], scale: f32) -> f32 {
    (0.2126 * colour[0] as f32 + 0.7152 * colour[1] as f32 + 0.0722 * colour[2] as f32) / scale
}

fn validate_luma_readback<P: Picture + ?Sized>(picture: &P, output: &[f32], plane: usize) -> R<()> {
    if output.len() != plane {
        return Err(format!(
            "the accelerator returned {} luma values for {plane} pixels",
            output.len()
        ));
    }
    let scale = picture.scale() as f32;
    for (index, &value) in output.iter().enumerate() {
        let reference = luma_of(picture.colour(index), scale);
        // Device input is normalised before the convolution. Allow the existing
        // rounding tolerance, but require a finite match at every pixel.
        if !value.is_finite() || !reference.is_finite() || (value - reference).abs() > 1e-4 {
            return Err(format!(
                "the accelerator luma differs from the reference at pixel {index}"
            ));
        }
    }
    Ok(())
}

/// Split a plane of rows into the rows of every band, for a plane that is
/// only read.
fn plane_chunks<'a, T>(
    plane: &'a [T],
    width: usize,
    plan: &[(usize, usize)],
) -> R<Vec<&'a [T]>> {
    let mut rest = plane;
    let mut chunks = Vec::new();
    chunks
        .try_reserve_exact(plan.len())
        .map_err(|err| format!("Oil paint could not allocate read-only plane bands: {err}"))?;
    for &(_top, bottom) in plan {
        let len = (bottom - _top) * width;
        let (head, tail) = rest.split_at(len);
        rest = tail;
        chunks.push(head);
    }
    Ok(chunks)
}

/// The luma of a picture read back from an accelerator.
struct DeviceLuma {
    /// The luma of every pixel, in the range zero to one.
    luma: Vec<f32>,
    /// Keeps the reservation alive until the luma is freed.
    _lease: DispatchLease,
    /// The backend that measured the luma.
    backend: String,
    /// The device that measured the luma.
    device_name: String,
    /// Whether the device shares the host memory.
    unified: bool,
    /// The bytes the device held.
    resident_bytes: u64,
    /// The bytes that crossed the device boundary.
    transfer_bytes: u64,
}

/// Where the luma of a picture came from.
enum LumaSource {
    /// The luma the host processor measured.
    Cpu(PaintBuffer<f32>),
    /// The luma an accelerator measured.
    Device(DeviceLuma),
}

/// The luma of a picture, measured across bands on the shared bounded compute
/// scheduler using runtime-dispatched SIMD or scalar kernels.
fn cpu_luma_plane<P: Picture + ?Sized>(
    picture: &P,
    width: usize,
    height: usize,
    policy: &BudgetPolicy,
    exec: &BandExecution,
    plan: &[(usize, usize)],
    allow_simd: bool,
    executed_simd: &AtomicU8,
) -> R<(PaintBuffer<f32>, usize)> {
    let count = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow")?;
    let scale = picture.scale() as f32;
    let mut plane = PaintBuffer::<f32>::allocate(count, policy, "luma plane")?;
    let parts = split_plane(&mut plane.data, width, plan)?;
    let mut items = Vec::new();
    items
        .try_reserve_exact(plan.len())
        .map_err(|err| format!("Oil paint could not allocate luma band queue: {err}"))?;
    for ((top, bottom), part) in plan.iter().copied().zip(parts) {
        items.push((top, bottom, part));
    }
    let used_workers = run_bands(exec, items, |top, bottom, part| {
        let mut row = Vec::new();
        for y in top..bottom {
            picture.read_row(y, &mut row);
            let base = (y - top) * width;
            let backend = disc_os_ffi::simd_kernels::oil_paint_luma_row(
                &row,
                scale,
                &mut part[base..base + width],
                allow_simd,
            );
            record_simd_backend(executed_simd, backend);
        }
        Ok(())
    })?;
    Ok((plane, used_workers))
}

/// Measure the luma of a picture on a graphics processor or a neural
/// accelerator, and check the readback against the deterministic reference
/// before accepting it.
///
/// The reason for refusing the accelerator is returned so the painting can
/// fall back to the host processor and say that it did.
fn try_accelerator_luma<P: Picture + ?Sized>(
    settings: &Settings,
    picture: &P,
    width: usize,
    height: usize,
    policy: &BudgetPolicy,
) -> Result<DeviceLuma, String> {
    if matches!(
        settings.accelerator,
        AcceleratorMode::Cpu | AcceleratorMode::Simd
    ) {
        return Err("the host processor was selected".into());
    }
    let min_edge = settings.accelerator_min_edge as usize;
    if min_edge > 0 && (width < min_edge || height < min_edge) {
        return Err(format!(
            "the picture ({width}x{height}) is below the configured accelerator_min_edge threshold ({min_edge} px)"
        ));
    }
    if let Some(reason) = hardware_accelerators_disabled_reason() {
        return Err(reason.into());
    }
    let report = match settings.accelerator {
        AcceleratorMode::Gpu => disc_os_ffi::compute::probe_gpu_only(),
        AcceleratorMode::Npu | AcceleratorMode::Auto => disc_os_ffi::compute::probe(),
        AcceleratorMode::Simd | AcceleratorMode::Cpu => unreachable!(),
    };
    let plane = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow".to_owned())?;
    let input_len = plane
        .checked_mul(3)
        .ok_or("The accelerator input tensor overflows".to_owned())?;
    let output_len = plane;
    let transfer_bytes = (input_len.saturating_add(output_len))
        .saturating_mul(std::mem::size_of::<f32>()) as u64;
    let resident_bytes = transfer_bytes.saturating_add(27 * 4);
    let want_backend = match settings.accelerator {
        AcceleratorMode::Gpu => Some("gpu"),
        AcceleratorMode::Npu => Some("npu"),
        _ => None,
    };
    let Some(device) = report.devices.iter().find(|device| {
        let ok = match device.backend.as_str() {
            "gpu" => report.gpu.is_ok(),
            "npu" => report.npu.is_ok(),
            _ => false,
        };
        if !ok || want_backend.is_some_and(|wanted| wanted != device.backend) {
            return false;
        }
        let mut device_policy = policy.clone();
        device_policy.capacity.accelerator_total = device
            .dedicated_bytes
            .filter(|value| *value != 0)
            .or(device.shared_bytes)
            .unwrap_or(0);
        device_policy.mode.is_yolo() || device_policy.accelerator_ceiling() >= resident_bytes
    }) else {
        return Err("no verified compatible accelerator is within the memory budget".into());
    };
    let mut input = PaintBuffer::<f32>::allocate(input_len, policy, "accelerator luma input")?;
    let scale = picture.scale() as f32;
    for index in 0..plane {
        let colour = picture.colour(index);
        input.data[index] = colour[0] as f32 / scale;
        input.data[plane + index] = colour[1] as f32 / scale;
        input.data[2 * plane + index] = colour[2] as f32 / scale;
    }
    // A one by one kernel with only the centre tap filled, which measures
    // the Rec. 709 luma of the picture exactly.
    let mut weights = [0.0f32; 27];
    weights[4] = 0.2126;
    weights[9 + 4] = 0.7152;
    weights[18 + 4] = 0.0722;
    let id = format!("{}:{}", device.backend, device.id);
    struct RestoreDevice(Option<String>);
    impl Drop for RestoreDevice {
        fn drop(&mut self) {
            disc_os_ffi::compute::JOB_DEVICE.set(self.0.take());
        }
    }
    let _restore = RestoreDevice(disc_os_ffi::compute::JOB_DEVICE.replace(Some(id.clone())));
    let output = disc_os_ffi::compute::convolve(
        device.backend == "npu",
        &input.data,
        width,
        height,
        3,
        1,
        &weights,
    )?;
    drop(input);
    validate_luma_readback(picture, &output, output_len)?;
    let out_bytes = (output_len * std::mem::size_of::<f32>()) as u64;
    let lease = reserve_dispatch(policy, out_bytes, None)
        .map_err(|err| format!("accelerator luma readback ({out_bytes} bytes): {err}"))?;
    let unified = device.dedicated_bytes.unwrap_or(0) == 0;
    Ok(DeviceLuma {
        luma: output,
        _lease: lease,
        backend: device.backend.clone(),
        device_name: format!("{} ({})", device.name, id),
        unified,
        resident_bytes,
        transfer_bytes: if unified { 0 } else { transfer_bytes },
    })
}

/// Read the contour direction of a picture.
///
/// The direction comes from the structure tensor of the luma, so the contour
/// a pixel sits on is read from the neighbourhood around it and not from the
/// pixel alone. The strength of the contour tells the brush how firmly to
/// follow it.
#[allow(clippy::type_complexity)]
fn contours<P: Picture + ?Sized>(
    picture: &P,
    width: usize,
    height: usize,
    settings: &Settings,
    memory: Option<&mut FrameMemory>,
    policy: &BudgetPolicy,
    exec: &BandExecution,
    plan: &[(usize, usize)],
) -> R<(
    Contours,
    Option<DeviceLuma>,
    &'static str,
    Option<(String, String)>,
    u64,
    usize,
)> {
    let count = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow")?;
    let allow_simd = !matches!(settings.accelerator, AcceleratorMode::Cpu);
    let executed_simd = AtomicU8::new(0);
    let mut peak_workers = 1usize;
    // The luma of the picture, measured on an accelerator when one is
    // available and checked against the reference, and on the host processor
    // (SIMD or scalar) otherwise.
    let mut fallback = None;
    let source = match try_accelerator_luma(settings, picture, width, height, policy) {
        Ok(device) => LumaSource::Device(device),
        Err(reason) => {
            if !matches!(
                settings.accelerator,
                AcceleratorMode::Cpu | AcceleratorMode::Simd
            ) {
                fallback = Some((settings.accelerator.key().to_owned(), reason));
            }
            let (plane, used) = cpu_luma_plane(
                picture,
                width,
                height,
                policy,
                exec,
                plan,
                allow_simd,
                &executed_simd,
            )?;
            peak_workers = peak_workers.max(used);
            LumaSource::Cpu(plane)
        }
    };
    let mut jxx = PaintBuffer::<f32>::allocate(count, policy, "contour plane")?;
    let mut jxy = PaintBuffer::<f32>::allocate(count, policy, "contour plane")?;
    let mut jyy = PaintBuffer::<f32>::allocate(count, policy, "contour plane")?;
    let mut scratch = PaintBuffer::<f32>::allocate(count, policy, "contour scratch")?;
    let mut angles = PaintBuffer::<f32>::allocate(count, policy, "contour angles")?;
    let mut bins = PaintBuffer::<u32>::allocate(count, policy, "contour directions")?;
    let mut strength = PaintBuffer::<u8>::allocate(count, policy, "contour strength")?;
    // Peak host bytes simultaneously resident during contour analysis:
    // luma (f32) + jxx/jxy/jyy/scratch/angles (5 * f32) + bins (u32) + strength (u8).
    let contours_peak_bytes = (count as u64).saturating_mul(
        (6 * std::mem::size_of::<f32>()
            + std::mem::size_of::<u32>()
            + std::mem::size_of::<u8>()) as u64,
    );

    let previous = memory
        .as_deref()
        .filter(|frame| frame.holds(width, height))
        .map(|frame| {
            (
                frame.angles.as_slice(),
                frame.bins.as_slice(),
                frame.strength.as_slice(),
            )
        });
    let radius = (settings.brush_size / 2).max(1) as usize;
    let width_of_direction = settings.direction_width();
    let hold = settings.temporal_smoothing.clamp(0.0, 1.0) as f32;
    let directions = settings.directions;

    {
        let luma = match &source {
            LumaSource::Cpu(plane) => plane.data.as_slice(),
            LumaSource::Device(device) => device.luma.as_slice(),
        };
        // The gradient of the luma, measured across bands on the shared
        // bounded compute scheduler using runtime-dispatched SIMD or scalar kernels.
        {
            let a_parts = split_plane(&mut jxx.data, width, plan)?;
            let b_parts = split_plane(&mut jxy.data, width, plan)?;
            let c_parts = split_plane(&mut jyy.data, width, plan)?;
            let parts = a_parts.into_iter().zip(b_parts).zip(c_parts);
            let mut items = Vec::new();
            items
                .try_reserve_exact(plan.len())
                .map_err(|err| format!("Oil paint could not allocate tensor band queue: {err}"))?;
            for ((top, bottom), ((a, b), c)) in plan.iter().copied().zip(parts) {
                items.push((top, bottom, (a, b, c)));
            }
            let simd_slot = &executed_simd;
            let used = run_bands(exec, items, |top, bottom, (a, b, c)| {
                for y in top..bottom {
                    let base = y * width;
                    let upper = if y == 0 {
                        &luma[base..base + width]
                    } else {
                        &luma[base - width..base]
                    };
                    let middle = &luma[base..base + width];
                    let lower = if y + 1 == height {
                        middle
                    } else {
                        &luma[base + width..base + 2 * width]
                    };
                    let row_off = (y - top) * width;
                    let backend = disc_os_ffi::simd_kernels::oil_paint_structure_tensor_row(
                        upper,
                        middle,
                        lower,
                        &mut a[row_off..row_off + width],
                        &mut b[row_off..row_off + width],
                        &mut c[row_off..row_off + width],
                        allow_simd,
                    );
                    record_simd_backend(simd_slot, backend);
                }
                Ok(())
            })?;
            peak_workers = peak_workers.max(used);
        }

        // The horizontal blur of every plane, scheduled across bands on the
        // shared bounded compute scheduler.
        {
            let a_parts = split_plane(&mut jxx.data, width, plan)?;
            let b_parts = split_plane(&mut jxy.data, width, plan)?;
            let c_parts = split_plane(&mut jyy.data, width, plan)?;
            let scratch_parts = split_plane(&mut scratch.data, width, plan)?;
            let parts = a_parts
                .into_iter()
                .zip(b_parts)
                .zip(c_parts)
                .zip(scratch_parts);
            let mut items = Vec::new();
            items
                .try_reserve_exact(plan.len())
                .map_err(|err| format!("Oil paint could not allocate blur band queue: {err}"))?;
            for ((top, bottom), (((a, b), c), d)) in plan.iter().copied().zip(parts) {
                items.push((top, bottom, (a, b, c, d)));
            }
            let used = run_bands(exec, items, |_top, _bottom, (a, b, c, d)| {
                blur_horizontal(a, d, width, radius);
                blur_horizontal(b, d, width, radius);
                blur_horizontal(c, d, width, radius);
                Ok(())
            })?;
            peak_workers = peak_workers.max(used);
        }
        // The vertical blur carries a running total down every column, so it
        // runs over the whole picture.
        for plane in [&mut jxx.data, &mut jxy.data, &mut jyy.data] {
            blur_vertical(
                plane,
                width,
                height,
                radius,
                &mut scratch.data,
                allow_simd,
                &executed_simd,
            );
        }

        // The mean of the gradient tells the reading how much of the picture
        // is contour and how much of it is noise.
        let mut gradient_total = 0.0f64;
        for index in 0..count {
            let trace = jxx.data[index] + jyy.data[index];
            let spread =
                ((jxx.data[index] - jyy.data[index]).powi(2) + 4.0 * jxy.data[index].powi(2))
                    .max(0.0)
                    .sqrt();
            let largest = 0.5 * (trace + spread);
            gradient_total += (largest.max(0.0) as f64).sqrt();
        }
        let mean_gradient = gradient_total / count.max(1) as f64;
        let floor = (0.25 * mean_gradient).max(0.002) as f32;
        let ceiling = (2.0 * floor as f64).max(0.02) as f32;
        {
            let a_parts = plane_chunks(&jxx.data, width, plan)?;
            let b_parts = plane_chunks(&jxy.data, width, plan)?;
            let c_parts = plane_chunks(&jyy.data, width, plan)?;
            let angle_parts = split_plane(&mut angles.data, width, plan)?;
            let bin_parts = split_plane(&mut bins.data, width, plan)?;
            let strength_parts = split_plane(&mut strength.data, width, plan)?;
            let parts = a_parts
                .into_iter()
                .zip(b_parts)
                .zip(c_parts)
                .zip(angle_parts)
                .zip(bin_parts)
                .zip(strength_parts);
            let mut items = Vec::new();
            items
                .try_reserve_exact(plan.len())
                .map_err(|err| format!("Oil paint could not allocate contour band queue: {err}"))?;
            for ((top, bottom), (((((a, b), c), d), e), f)) in plan.iter().copied().zip(parts) {
                items.push((top, bottom, (a, b, c, d, e, f)));
            }
            let used = run_bands(exec, items, |top, bottom, (a, b, c, d, e, f)| {
                for y in top..bottom {
                    for x in 0..width {
                        let index = y * width + x;
                        let (angle, bin, firm) = direction_at(
                            index,
                            a[index - top * width],
                            b[index - top * width],
                            c[index - top * width],
                            floor,
                            ceiling,
                            width_of_direction,
                            hold,
                            directions,
                            previous,
                        );
                        let slot = (y - top) * width + x;
                        d[slot] = angle;
                        e[slot] = bin;
                        f[slot] = firm;
                    }
                }
                Ok(())
            })?;
            peak_workers = peak_workers.max(used);
        }
    }
    drop(jxx);
    drop(jxy);
    drop(jyy);
    drop(scratch);
    if let Some(memory) = memory {
        memory.angles.copy_from_slice(&angles.data);
        memory.bins.copy_from_slice(&bins.data);
        memory.strength.copy_from_slice(&strength.data);
    }
    let cpu_backend = simd_rank_to_backend(executed_simd.load(Ordering::Relaxed));
    if settings.accelerator == AcceleratorMode::Simd && cpu_backend == "cpu_scalar" {
        let reason = if disc_os_ffi::simd_kernels::oil_paint_vector_backend(true) == "cpu_scalar" {
            "no supported CPU SIMD vector ISA is available on this host".to_owned()
        } else {
            format!(
                "picture width ({width} px) is narrower than the minimum SIMD vector width (4 px)"
            )
        };
        fallback = Some(("simd".to_owned(), reason));
    }
    let device = match source {
        LumaSource::Cpu(_) => None,
        LumaSource::Device(device) => Some(device),
    };
    Ok((
        Contours {
            bins: bins.data,
            strength: strength.data,
        },
        device,
        cpu_backend,
        fallback,
        contours_peak_bytes,
        peak_workers,
    ))
}

/// The direction a contour runs at, and how firmly the picture shows it.
fn direction_at(
    index: usize,
    jxx: f32,
    jxy: f32,
    jyy: f32,
    floor: f32,
    ceiling: f32,
    width_of_direction: f64,
    hold: f32,
    directions: u32,
    previous: Option<(&[f32], &[u32], &[u8])>,
) -> (f32, u32, u8) {
    let trace = jxx + jyy;
    let spread = ((jxx - jyy).powi(2) + 4.0 * jxy * jxy).max(0.0).sqrt();
    let largest = 0.5 * (trace + spread);
    let gradient = (largest.max(0.0) as f64).sqrt() as f32;
    // The coherence of the tensor says how firmly the neighbourhood runs in
    // one direction, and the gradient says how much of it there is.
    let coherence = if trace > 1e-12 {
        (spread / trace).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let ramp = ((gradient - floor) / (ceiling - floor)).clamp(0.0, 1.0);
    let fade = ramp * ramp * (3.0 - 2.0 * ramp);
    let confident = (coherence * fade).clamp(0.0, 1.0);
    let gradient_angle = 0.5 * (2.0 * jxy).atan2(jxx - jyy);
    // The contour runs across the gradient.
    let contour = gradient_angle + std::f32::consts::FRAC_PI_2;
    let mut angle = contour;
    let mut firm = confident;
    if let Some((held_angles, _, held_strength)) = previous {
        if held_strength[index] > 0 {
            if confident > 0.0 {
                angle = held_angles[index]
                    + (1.0 - hold)
                        * wrap_angle(contour as f64 - held_angles[index] as f64) as f32;
            } else {
                // The contour has gone out of the picture, but the direction
                // it ran at is kept so the strokes do not jump.
                angle = held_angles[index];
                firm = 0.0;
            }
        }
    }
    let bin = match previous {
        Some((_, held_bins, held_strength)) if held_strength[index] > 0 && directions > 1 => {
            let held = held_bins[index] as f64;
            let centre = (held + 0.5) * width_of_direction;
            let delta = wrap_angle(angle as f64 - centre);
            // The direction only turns once the contour has moved well past
            // the edge of the direction it held, so a contour that wavers does
            // not make the strokes turn back and forth.
            let threshold = width_of_direction * 0.75;
            if delta > threshold {
                ((held as u64 + 1) % u64::from(directions)) as u32
            } else if delta < -threshold {
                ((held as u64 + u64::from(directions) - 1) % u64::from(directions)) as u32
            } else {
                held as u32
            }
        }
        _ => {
            let mut normalised = angle as f64 % std::f64::consts::TAU;
            if normalised < 0.0 {
                normalised += std::f64::consts::TAU;
            }
            ((normalised / width_of_direction) as u64 % u64::from(directions)) as u32
        }
    };
    (angle, bin, (firm * 255.0).round() as u8)
}

/// The colour of a picture at a place that is not on a pixel, read from the
/// four pixels around it.
fn bilinear<P: Picture + ?Sized>(
    picture: &P,
    width: usize,
    height: usize,
    x: f64,
    y: f64,
) -> [f64; 3] {
    let x = x.clamp(0.0, (width - 1) as f64);
    let y = y.clamp(0.0, (height - 1) as f64);
    let left = x.floor() as usize;
    let top = y.floor() as usize;
    let right = (left + 1).min(width - 1);
    let bottom = (top + 1).min(height - 1);
    let along = x - left as f64;
    let down = y - top as f64;
    let mut sum = [0.0f64; 3];
    for (offset, weight) in [
        (top * width + left, (1.0 - along) * (1.0 - down)),
        (top * width + right, along * (1.0 - down)),
        (bottom * width + left, (1.0 - along) * down),
        (bottom * width + right, along * down),
    ] {
        let colour = picture.colour(offset);
        for channel in 0..3 {
            sum[channel] += colour[channel] as f64 * weight;
        }
    }
    sum
}

/// Number of samples before the next interpolation boundary in this axis.
/// Reflect backwards travel so that the next boundary is always to the right.
fn edge_span(position: f64, delta: f64, last: f64) -> usize {
    let position = if delta < 0.0 {
        last - position
    } else {
        position
    };
    if delta == 0.0 || last == 0.0 || position >= last {
        return usize::MAX;
    }
    let next = if position < 0.0 {
        0.0
    } else {
        position.floor() + 1.0
    };
    ((next - position) / delta.abs()).ceil() as usize
}

/// The colour one brush mark carries.
///
/// The mark reads the picture along the contour it sits on, so the paint it
/// carries follows the contour. The detail control says how far the mark
/// reads: at one it reads the pixel it sits on, and at zero it reads the
/// whole length of the stroke.
fn dab_colour<P: Picture + ?Sized>(
    picture: &P,
    width: usize,
    height: usize,
    x: f64,
    y: f64,
    angle: f64,
    settings: &Settings,
) -> [u32; 3] {
    let half_length = f64::from(settings.stroke_length) * 0.25 * (1.0 - settings.detail);
    let count = if half_length < 0.5 {
        1usize
    } else {
        (2.0 * half_length).round() as usize + 1
    };
    let (sine, cosine) = angle.sin_cos();
    let position = |step: f64| {
        let along = if count == 1 {
            0.0
        } else {
            -1.0 + 2.0 * step / (count - 1) as f64
        };
        (
            x + along * half_length * cosine,
            y + along * half_length * sine,
        )
    };
    let spacing = 2.0 * half_length / (count - 1).max(1) as f64;
    let (right, bottom) = ((width - 1) as f64, (height - 1) as f64);
    let mut sum = [0.0f64; 3];
    let mut step = 0;
    while step < count {
        let (mut sx, mut sy) = position(step as f64);
        let mut span = 1;
        if sx < 0.0 || sx > right || sy < 0.0 || sy > bottom {
            // A very long stroke can extend billions of samples past an edge.
            // With one axis clamped, interpolation is linear until the next
            // grid line. Its midpoint gives the exact mean of this whole run.
            span = edge_span(sx, spacing * cosine, right)
                .min(edge_span(sy, spacing * sine, bottom))
                .clamp(1, count - step);
            (sx, sy) = position(step as f64 + (span - 1) as f64 * 0.5);
        }
        let colour = bilinear(picture, width, height, sx, sy);
        for channel in 0..3 {
            sum[channel] += colour[channel] * span as f64;
        }
        step += span;
    }
    let scale = f64::from(picture.scale());
    let mut carried = [0u32; 3];
    for channel in 0..3 {
        let value = (sum[channel] / count as f64).round().clamp(0.0, scale);
        carried[channel] = value as u32;
    }
    carried
}

/// The brush marks one frame lays down.
#[allow(clippy::too_many_arguments)]
fn strokes<P: Picture + ?Sized>(
    picture: &P,
    width: usize,
    height: usize,
    settings: &Settings,
    contours: &Contours,
    policy: &BudgetPolicy,
    exec: &BandExecution,
    workers: usize,
) -> R<(Strokes, usize)> {
    let spacing = settings.stroke_spacing();
    let cells_x = ((width as f64) / spacing).ceil().max(1.0) as usize;
    let cells_y = ((height as f64) / spacing).ceil().max(1.0) as usize;
    let count = cells_x
        .checked_mul(cells_y)
        .ok_or("The stroke lattice size overflows")?;
    let mut dabs = PaintBuffer::<Dab>::allocate(count, policy, "brush marks")?;
    let width_of_direction = settings.direction_width();
    // The lattice is shared out over the bounded compute scheduler in whole
    // rows of cells, so every band marks its own rows and no two bands mark
    // the same one.
    let lattice_plan = band_plan(cells_y, workers, policy)?;
    let parts = split_plane(&mut dabs.data, cells_x, &lattice_plan)?;
    let mut items = Vec::new();
    items
        .try_reserve_exact(lattice_plan.len())
        .map_err(|err| format!("Oil paint could not allocate stroke band queue: {err}"))?;
    for ((top, bottom), part) in lattice_plan.iter().copied().zip(parts) {
        items.push((top, bottom, part));
    }
    let used_workers = run_bands(exec, items, |top, bottom, part| {
        for gy in top..bottom {
            for gx in 0..cells_x {
                let offset_x = cell_hash(settings.seed, gx as u64, gy as u64, 1);
                let offset_y = cell_hash(settings.seed, gx as u64, gy as u64, 2);
                let bearing = cell_hash(settings.seed, gx as u64, gy as u64, 3);
                let x = (gx as f64 + 0.5) * spacing
                    + (hash_unit(offset_x) - 0.5) * 0.9 * spacing;
                let y = (gy as f64 + 0.5) * spacing
                    + (hash_unit(offset_y) - 0.5) * 0.9 * spacing;
                let base = std::f64::consts::TAU * hash_unit(bearing);
                // The contour the mark sits on decides how much of the mark
                // runs along it and how much of it keeps its own bearing.
                let column = (x.round().max(0.0) as usize).min(width - 1);
                let row = (y.round().max(0.0) as usize).min(height - 1);
                let index = row * width + column;
                let firm = f64::from(contours.strength[index]) / 255.0 * settings.anisotropy;
                let held = (contours.bins[index] as f64 + 0.5) * width_of_direction;
                let (base_sine, base_cosine) = base.sin_cos();
                let (held_sine, held_cosine) = held.sin_cos();
                let mut direction_x = (1.0 - firm) * base_cosine + firm * held_cosine;
                let mut direction_y = (1.0 - firm) * base_sine + firm * held_sine;
                let length = (direction_x * direction_x + direction_y * direction_y).sqrt();
                let angle = if length > 1e-9 {
                    direction_x /= length;
                    direction_y /= length;
                    direction_y.atan2(direction_x)
                } else {
                    base
                };
                let colour = dab_colour(picture, width, height, x, y, angle, settings);
                let slot = &mut part[(gy - top) * cells_x + gx];
                slot.x = x;
                slot.y = y;
                slot.angle = angle;
                slot.colour = colour;
            }
        }
        Ok(())
    })?;
    Ok((
        Strokes {
            dabs: dabs.data,
            cells_x,
            cells_y,
            spacing,
        },
        used_workers,
    ))
}

/// The paint the brush marks of one band leave on the picture.
fn accumulate(
    strokes: &Strokes,
    settings: &Settings,
    width: usize,
    top: usize,
    bottom: usize,
    paint: &mut [Paint],
) {
    let rows = bottom.saturating_sub(top);
    if rows == 0 {
        return;
    }
    let half_length = f64::from(settings.stroke_length) * 0.5;
    let half_width = f64::from(settings.brush_size) * 0.5;
    let reach = half_length + half_width;
    let spacing = strokes.spacing;
    let first_row = ((top as f64 - reach) / spacing).floor().max(0.0) as usize;
    let last_row = (((bottom as f64 + reach) / spacing).ceil() as usize)
        .min(strokes.cells_y)
        .max(first_row);
    for gy in first_row..last_row {
        for gx in 0..strokes.cells_x {
            let dab = &strokes.dabs[gy * strokes.cells_x + gx];
            if dab.y + reach < top as f64 || dab.y - reach > bottom as f64 {
                continue;
            }
            let (sine, cosine) = dab.angle.sin_cos();
            let span_x = (half_length * cosine.abs() + half_width * sine.abs()).ceil() as i64;
            let span_y = (half_length * sine.abs() + half_width * cosine.abs()).ceil() as i64;
            let first_x = (dab.x - span_x as f64).floor().max(0.0) as usize;
            let last_x = ((dab.x + span_x as f64).ceil() as f64).max(0.0) as usize;
            let first_y = (dab.y - span_y as f64).floor().max(top as f64) as usize;
            let last_y = ((dab.y + span_y as f64).ceil() as f64).max(0.0) as usize;
            if first_y >= bottom || last_y <= top {
                continue;
            }
            let first_y = first_y.max(top);
            let last_y = last_y.min(bottom);
            for y in first_y..last_y {
                let row = (y - top) * width;
                let dy = y as f64 - dab.y;
                for x in first_x..last_x.min(width) {
                    let dx = x as f64 - dab.x;
                    let along = dx * cosine + dy * sine;
                    let across = -dx * sine + dy * cosine;
                    let radius = (along / half_length).powi(2) + (across / half_width).powi(2);
                    if radius >= 1.0 {
                        continue;
                    }
                    // The brush mark is round, and the bristles of the brush
                    // run along the stroke.
                    let falloff = (1.0 - radius) * (1.0 - radius);
                    let bristle = 0.85
                        + 0.15 * (std::f64::consts::TAU * across / half_width.max(0.5)).cos();
                    let weight = (falloff * bristle * WEIGHT_SCALE as f64).round();
                    if weight < 1.0 {
                        continue;
                    }
                    let weight = weight as u64;
                    let slot = &mut paint[row + x];
                    slot.weight += weight;
                    slot.red += u64::from(dab.colour[0]) * weight;
                    slot.green += u64::from(dab.colour[1]) * weight;
                    slot.blue += u64::from(dab.colour[2]) * weight;
                }
            }
        }
    }
}

/// The weave of the canvas, in the range zero to one.
fn weave(x: usize, y: usize, settings: &Settings) -> f64 {
    let period = f64::from(settings.canvas_grain);
    let phase = (settings.seed % 360) as f64 / 360.0 * period;
    let across = std::f64::consts::TAU * (x as f64 + phase) / period;
    let down = std::f64::consts::TAU * (y as f64 + phase) / period;
    let warp = 0.5 + 0.5 * across.sin();
    let weft = 0.5 + 0.5 * down.sin();
    warp * weft
}

/// Lay the paint over the picture and write it back.
fn compose<P: Picture + ?Sized>(
    picture: &mut P,
    paint: &[Paint],
    settings: &Settings,
    width: usize,
    height: usize,
) -> (u64, u64) {
    let scale = f64::from(picture.scale());
    let blend = settings.blend;
    let mut pixels = 0u64;
    let mut painted = 0u64;
    let mut source = Vec::new();
    let mut result = Vec::new();
    for y in 0..height {
        picture.read_row(y, &mut source);
        result.clear();
        result.reserve(source.len());
        for x in 0..width {
            let slot = &paint[y * width + x];
            let carried = if slot.weight > 0 {
                let weight = slot.weight as f64;
                painted += 1;
                [
                    slot.red as f64 / weight,
                    slot.green as f64 / weight,
                    slot.blue as f64 / weight,
                ]
            } else {
                [
                    f64::from(source[x][0]),
                    f64::from(source[x][1]),
                    f64::from(source[x][2]),
                ]
            };
            // The paint sinks into the weave of the canvas.
            let grain = 1.0 - settings.canvas_texture * (1.0 - weave(x, y, settings));
            let mut colour = [0u32; 3];
            for channel in 0..3 {
                let from = f64::from(source[x][channel]);
                let value = from * (1.0 - blend) + carried[channel] * grain * blend;
                colour[channel] = value.round().clamp(0.0, scale) as u32;
            }
            result.push(colour);
            pixels += 1;
        }
        picture.write_row(y, &result);
    }
    (pixels, painted)
}

/// Paint one picture and report what the painting measured.
///
/// The memory carries the direction of the frame before, so a clip keeps the
/// same strokes from one frame to the next. A picture that is painted on its
/// own starts from a fresh direction.
pub fn paint<P: Picture + ?Sized>(
    picture: &mut P,
    settings: &Settings,
    memory: Option<&mut FrameMemory>,
    policy: &BudgetPolicy,
) -> R<Report> {
    let started = Instant::now();
    settings.validate()?;
    let width = picture.width();
    let height = picture.height();
    let frame_memory_bytes = memory.as_deref().map_or(0, FrameMemory::resident_bytes);
    let mut report = Report::default();
    if width == 0 || height == 0 {
        let workers = effective_workers(settings.workers, policy);
        validate_worker_budget(workers, policy)?;
        let fallback = if settings.accelerator == AcceleratorMode::Simd {
            Some((
                "simd".to_owned(),
                "empty picture has no pixels for SIMD execution".to_owned(),
            ))
        } else {
            None
        };
        report.workers = workers.max(1);
        report.elapsed_ms = started.elapsed().as_millis();
        report.execution = build_receipt(
            settings,
            0,
            frame_memory_bytes,
            precision_of(picture),
            0,
            None,
            "cpu_scalar",
            fallback,
            policy,
        );
        return Ok(report);
    }
    let workers = effective_workers(settings.workers, policy);
    let plan = band_plan(height, workers, policy)?;
    let exec = BandExecution::new(settings, workers, policy);
    let (contours, device, cpu_backend, fallback, contours_peak_bytes, contour_workers) =
        contours(picture, width, height, settings, memory, policy, &exec, &plan)?;
    let contours_out_bytes = (width * height) as u64
        * (std::mem::size_of::<u32>() + std::mem::size_of::<u8>()) as u64;
    let (strokes, stroke_workers) =
        strokes(picture, width, height, settings, &contours, policy, &exec, workers)?;
    let strokes_bytes = (strokes.dabs.len() * std::mem::size_of::<Dab>()) as u64;
    drop(contours);
    report.strokes = strokes.dabs.len() as u64;
    report.pixels = (width * height) as u64;

    // Every band paints the rows it owns, and no band paints the rows of
    // another, so the paint a pixel carries does not depend on how the rows
    // were shared out.
    let mut paint = PaintBuffer::<Paint>::allocate(width * height, policy, "paint accumulator")?;
    let paint_bytes = ((width * height) * std::mem::size_of::<Paint>()) as u64;
    let accumulate_workers = {
        let chunks = split_plane(&mut paint.data, width, &plan)?;
        let mut items = Vec::new();
        items
            .try_reserve_exact(plan.len())
            .map_err(|err| format!("Oil paint could not allocate paint band queue: {err}"))?;
        for ((top, bottom), chunk) in plan.iter().copied().zip(chunks) {
            items.push((top, bottom, chunk));
        }
        run_bands(&exec, items, |top, bottom, chunk| {
            accumulate(&strokes, settings, width, top, bottom, chunk);
            Ok(())
        })?
    };
    let measured_workers = contour_workers
        .max(stroke_workers)
        .max(accumulate_workers)
        .max(1);
    let (pixels, covered) = compose(picture, &paint.data, settings, width, height);
    let peak_working_bytes = contours_peak_bytes
        .max(contours_out_bytes.saturating_add(strokes_bytes))
        .max(strokes_bytes.saturating_add(paint_bytes));
    let resident_bytes = peak_working_bytes.saturating_add(frame_memory_bytes);
    report.pixels = pixels;
    report.painted_pixels = covered;
    report.workers = workers.max(1);
    report.elapsed_ms = started.elapsed().as_millis();
    report.execution = build_receipt(
        settings,
        measured_workers,
        resident_bytes,
        precision_of(picture),
        started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        device.as_ref(),
        cpu_backend,
        fallback,
        policy,
    );
    Ok(report)
}

/// The precision the picture carries.
fn precision_of<P: Picture + ?Sized>(picture: &P) -> &'static str {
    if picture.scale() > 255 {
        "rgba16_f64"
    } else {
        "rgba8_f64"
    }
}

/// Paint a picture of eight bit pixels, held as red, green, blue and alpha
/// bytes, and report what the painting measured.
pub fn paint_bytes(
    rgba: &mut [u8],
    width: usize,
    height: usize,
    settings: &Settings,
    memory: Option<&mut FrameMemory>,
    policy: &BudgetPolicy,
) -> R<Report> {
    let expected = width
        .checked_mul(height)
        .and_then(|count| count.checked_mul(4))
        .ok_or("Picture byte count overflows")?;
    if rgba.len() < expected {
        return Err(format!(
            "Oil paint RGBA buffer is short: expected {expected} bytes, got {}",
            rgba.len()
        ));
    }
    let mut picture = Bytes8 {
        data: &mut rgba[..expected],
        width,
        height,
    };
    paint(&mut picture, settings, memory, policy)
}

/// Paint a picture of sixteen bit pixels and report what the painting
/// measured.
pub fn paint_samples(
    samples: &mut [crate::video_filters::Sample16],
    width: usize,
    height: usize,
    settings: &Settings,
    memory: Option<&mut FrameMemory>,
    policy: &BudgetPolicy,
) -> R<Report> {
    let expected = width
        .checked_mul(height)
        .ok_or("Picture pixel count overflows")?;
    if samples.len() < expected {
        return Err(format!(
            "Oil paint sample buffer is short: expected {expected} samples, got {}",
            samples.len()
        ));
    }
    let mut picture = Samples16 {
        data: &mut samples[..expected],
        width,
        height,
    };
    paint(&mut picture, settings, memory, policy)
}

/// The label of the active resource mode.
fn memory_mode_label(policy: &BudgetPolicy) -> String {
    match policy.mode {
        crate::memory_budget::ResourceMode::Yolo => "yolo".to_owned(),
        crate::memory_budget::ResourceMode::Performance => "performance".to_owned(),
        crate::memory_budget::ResourceMode::Standard => "standard".to_owned(),
    }
}

/// Snapshot of discovered non-CPU accelerators without probing disabled devices.
fn discover_accelerators_snapshot() -> (Vec<disc_os_ffi::accel::Accelerator>, Vec<Value>) {
    if hardware_accelerators_disabled_reason().is_some() {
        return (Vec::new(), Vec::new());
    }
    let mut found = disc_os_ffi::accel::accelerators();
    found.sort_by(|a, b| {
        (a.device.kind.label(), &a.device.name, &a.device.path)
            .cmp(&(b.device.kind.label(), &b.device.name, &b.device.path))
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

/// Build a truthful execution receipt for the painting, naming the backend
/// that measured the picture and saying so when a requested backend was
/// refused.
#[allow(clippy::too_many_arguments)]
fn build_receipt(
    settings: &Settings,
    workers: usize,
    resident_bytes: u64,
    precision: &str,
    elapsed_us: u64,
    device: Option<&DeviceLuma>,
    cpu_backend: &str,
    fallback: Option<(String, String)>,
    policy: &BudgetPolicy,
) -> ExecutionReceipt {
    let (accels, discovered) = discover_accelerators_snapshot();
    let unified = policy.capacity.unified
        || cfg!(target_arch = "aarch64")
        || accels.iter().any(|a| a.unified);
    let cpu_isa: Vec<String> = disc_os_ffi::simd_kernels::detected_cpu_isa()
        .into_iter()
        .map(str::to_owned)
        .collect();
    match device {
        Some(device) => ExecutionReceipt {
            requested: settings.accelerator.key().to_owned(),
            selected: device.backend.clone(),
            device_name: device.device_name.clone(),
            device_class: device.backend.clone(),
            cpu_isa,
            workers,
            unified_memory: device.unified || unified,
            resident_bytes: device.resident_bytes.max(resident_bytes),
            transfer_bytes: device.transfer_bytes,
            memory_mode: memory_mode_label(policy),
            precision: precision.to_owned(),
            elapsed_us,
            fallback,
            discovered_accelerators: discovered,
        },
        None => {
            let device_class = match cpu_backend {
                "cpu_scalar" => "cpu",
                "cpu_sme" | "cpu_sme2" => "cpu_matrix",
                _ => "cpu_vector",
            };
            ExecutionReceipt {
                requested: settings.accelerator.key().to_owned(),
                selected: cpu_backend.to_owned(),
                device_name: format!("Host CPU ({workers} threads, {cpu_backend})"),
                device_class: device_class.to_owned(),
                cpu_isa,
                workers,
                unified_memory: unified,
                resident_bytes,
                transfer_bytes: 0,
                memory_mode: memory_mode_label(policy),
                precision: precision.to_owned(),
                elapsed_us,
                fallback,
                discovered_accelerators: discovered,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy() -> BudgetPolicy {
        crate::memory_budget::shared_system_policy()
    }

    /// A picture with a bright square on a dark ground.
    fn fixture(width: usize, height: usize) -> Vec<u8> {
        let mut rgba = vec![0u8; width * height * 4];
        for y in 0..height {
            for x in 0..width {
                let inside =
                    x > width / 3 && x < width * 2 / 3 && y > height / 3 && y < height * 2 / 3;
                let offset = (y * width + x) * 4;
                let tone = if inside { 220u8 } else { 30u8 };
                rgba[offset] = tone;
                rgba[offset + 1] = tone;
                rgba[offset + 2] = tone;
                rgba[offset + 3] = 255;
            }
        }
        rgba
    }

    fn settings_for(workers: usize) -> Settings {
        Settings {
            brush_size: 6,
            stroke_length: 16,
            workers,
            ..Settings::default()
        }
    }

    #[test]
    fn long_stroke_colour_includes_every_intervening_pixel() {
        let mut data: Vec<u8> = (0..65)
            .flat_map(|x| {
                if x % 2 == 0 {
                    [0, 255, 49, 255]
                } else {
                    [255, 0, 49, 255]
                }
            })
            .collect();
        let picture = Bytes8 {
            data: &mut data,
            width: 65,
            height: 1,
        };
        let mut settings = Settings {
            stroke_length: 128,
            detail: 0.0,
            ..Settings::default()
        };
        let colour = |settings: &Settings| dab_colour(&picture, 65, 1, 32.0, 0.0, 0.0, settings);
        // The 65 equally spaced positions include 32 red and 33 green pixels.
        assert_eq!(colour(&settings), [126, 129, 49]);
        settings.detail = 1.0;
        assert_eq!(colour(&settings), [0, 255, 49]);
    }

    #[test]
    fn long_strokes_preserve_edge_weights_and_fractional_interpolation() {
        let (width, height) = (9, 7);
        let mut data: Vec<u8> = (0..width * height)
            .flat_map(|i| [(i * 71) as u8, (i * 19) as u8, (i * 37) as u8, 255])
            .collect();
        let picture = Bytes8 {
            data: &mut data,
            width,
            height,
        };
        let mut settings = Settings {
            stroke_length: 1024,
            detail: 0.0,
            ..Settings::default()
        };
        for angle in [0.0f64, 0.01, -0.027, 1.572, 2.5, -3.14] {
            let (sin, cos) = angle.sin_cos();
            let mut sum = [0.0; 3];
            for step in -256..=256 {
                let sample = bilinear(
                    &picture,
                    width,
                    height,
                    3.2 + step as f64 * cos,
                    2.7 + step as f64 * sin,
                );
                for channel in 0..3 {
                    sum[channel] += sample[channel];
                }
            }
            assert_eq!(
                dab_colour(&picture, width, height, 3.2, 2.7, angle, &settings),
                sum.map(|v| (v / 513.0).round() as u32)
            );
        }
        settings.stroke_length = u32::MAX;
        let left = picture.colour(0);
        let right = picture.colour(width - 1);
        assert_eq!(
            dab_colour(&picture, width, height, 4.0, 0.0, 0.0, &settings),
            std::array::from_fn(|c| (left[c] + right[c]) / 2)
        );
    }

    #[test]
    fn accelerator_luma_rejects_corruption_at_every_position_and_wrong_lengths() {
        let (width, height) = (32, 24);
        let mut data = fixture(width, height);
        let picture = Bytes8 {
            data: &mut data,
            width,
            height,
        };
        let size = width * height;
        let mut output: Vec<_> = (0..size)
            .map(|index| luma_of(picture.colour(index), 255.0))
            .collect();
        let validate = |values: &[f32]| validate_luma_readback(&picture, values, size);
        validate(&output).unwrap();
        for index in 0..size {
            let original = output[index];
            output[index] = 1.0 - original;
            assert!(
                validate(&output).is_err(),
                "undetected error at pixel {index}"
            );
            output[index] = original;
        }
        assert!(validate(&output[..size - 1]).is_err());
        output.push(0.0);
        assert!(validate(&output).is_err());
        output.pop();
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            output[size - 1] = invalid;
            assert!(validate(&output).is_err());
        }
    }

    #[test]
    fn a_painting_is_the_same_however_many_workers_lay_the_strokes_down() {
        let width = 48;
        let height = 32;
        let source = fixture(width, height);
        let mut one = source.clone();
        let mut many = source.clone();
        paint_bytes(&mut one, width, height, &settings_for(1), None, &policy()).unwrap();
        paint_bytes(&mut many, width, height, &settings_for(7), None, &policy()).unwrap();
        assert_eq!(one, many, "the paint must not depend on the worker count");
    }

    #[test]
    fn the_seed_changes_the_brush_marks_and_the_request_keeps_them() {
        let width = 48;
        let height = 32;
        let source = fixture(width, height);
        let mut first = source.clone();
        let mut second = source.clone();
        let mut other = source.clone();
        let base = settings_for(2);
        let mut changed = base;
        changed.seed = base.seed.wrapping_add(1);
        paint_bytes(&mut first, width, height, &base, None, &policy()).unwrap();
        paint_bytes(&mut second, width, height, &base, None, &policy()).unwrap();
        paint_bytes(&mut other, width, height, &changed, None, &policy()).unwrap();
        assert_eq!(first, second, "the same request must paint the same way");
        assert_ne!(first, other, "a different seed must paint a different way");
    }

    #[test]
    fn a_blend_of_nothing_leaves_the_picture_alone() {
        let width = 32;
        let height = 24;
        let source = fixture(width, height);
        let mut painted = source.clone();
        let mut settings = settings_for(2);
        settings.blend = 0.0;
        paint_bytes(&mut painted, width, height, &settings, None, &policy()).unwrap();
        assert_eq!(
            painted, source,
            "a blend of nothing must leave the picture alone"
        );
    }

    #[test]
    fn the_detail_control_keeps_more_of_the_picture_when_it_rises() {
        let width = 64;
        let height = 48;
        let mut source = fixture(width, height);
        // A fine checker on top of the picture, so detail has something to keep.
        for y in 0..height {
            for x in 0..width {
                let offset = (y * width + x) * 4;
                if (x + y) % 2 == 0 {
                    source[offset] = source[offset].saturating_add(40);
                    source[offset + 1] = source[offset + 1].saturating_add(40);
                    source[offset + 2] = source[offset + 2].saturating_add(40);
                }
            }
        }
        let mut kept = source.clone();
        let mut smeared = source.clone();
        let mut detail = settings_for(2);
        detail.detail = 1.0;
        let mut flat = settings_for(2);
        flat.detail = 0.0;
        paint_bytes(&mut kept, width, height, &detail, None, &policy()).unwrap();
        paint_bytes(&mut smeared, width, height, &flat, None, &policy()).unwrap();
        let difference = |a: &[u8], b: &[u8]| -> u64 {
            a.chunks_exact(4)
                .zip(b.chunks_exact(4))
                .map(|(left, right)| {
                    u64::from(left[0].abs_diff(right[0]))
                        + u64::from(left[1].abs_diff(right[1]))
                        + u64::from(left[2].abs_diff(right[2]))
                })
                .sum()
        };
        let kept_difference = difference(&kept, &source);
        let smeared_difference = difference(&smeared, &source);
        assert!(
            kept_difference < smeared_difference,
            "keeping the detail must stay closer to the picture ({kept_difference} against {smeared_difference})"
        );
    }

    #[test]
    fn the_strokes_follow_the_contour_they_sit_on() {
        let width = 64;
        let height = 64;
        // A picture with a vertical edge down the middle.
        let mut rgba = vec![0u8; width * height * 4];
        for y in 0..height {
            for x in 0..width {
                let offset = (y * width + x) * 4;
                let tone = if x < width / 2 { 20u8 } else { 230u8 };
                rgba[offset] = tone;
                rgba[offset + 1] = tone;
                rgba[offset + 2] = tone;
                rgba[offset + 3] = 255;
            }
        }
        let picture = Bytes8 {
            data: &mut rgba,
            width,
            height,
        };
        let settings = settings_for(1);
        let budget = policy();
        let plan = band_plan(height, 1, &budget).unwrap();
        let exec = BandExecution::new(&settings, 1, &budget);
        let (read, _device, _cpu_backend, _fallback, _peak, _used_workers) =
            contours(&picture, width, height, &settings, None, &budget, &exec, &plan).unwrap();
        let middle = read.strength[(height / 2) * width + width / 2];
        let away = read.strength[(height / 2) * width + 4];
        assert!(
            middle > away,
            "the contour must be read at the edge ({middle} against {away})"
        );
    }

    #[test]
    fn a_clip_keeps_its_strokes_from_one_frame_to_the_next() {
        let width = 48;
        let height = 32;
        let source = fixture(width, height);
        let mut memory = FrameMemory::new(width, height, &policy()).unwrap();
        let mut first = source.clone();
        let mut second = source.clone();
        paint_bytes(
            &mut first,
            width,
            height,
            &settings_for(2),
            Some(&mut memory),
            &policy(),
        )
        .unwrap();
        paint_bytes(
            &mut second,
            width,
            height,
            &settings_for(2),
            Some(&mut memory),
            &policy(),
        )
        .unwrap();
        assert_eq!(
            first, second,
            "the same frame must paint the same way in a clip"
        );
    }

    #[test]
    fn a_request_that_names_an_unknown_field_is_refused() {
        let fields = serde_json::Map::new();
        assert!(validate_request_object(&fields).is_ok());
        let mut fields = serde_json::Map::new();
        fields.insert("brush".into(), json!(4));
        let err = validate_request_object(&fields).unwrap_err();
        assert!(err.contains("brush"), "{err}");
    }

    #[test]
    fn the_control_set_refuses_a_value_outside_its_range() {
        let mut settings = Settings::default();
        settings.blend = 1.5;
        assert!(settings.validate().is_err());
        let mut settings = Settings::default();
        settings.brush_size = 0;
        assert!(settings.validate().is_err());
        let mut settings = Settings::default();
        settings.directions = 0;
        assert!(settings.validate().is_err());
    }

    #[test]
    fn simd_mode_dispatches_real_vector_kernels_and_matches_scalar_output() {
        let width = 32;
        let height = 24;
        let source = fixture(width, height);
        let mut cpu_buf = source.clone();
        let mut simd_buf = source.clone();
        let mut auto_buf = source.clone();

        let mut cpu_settings = settings_for(2);
        cpu_settings.accelerator = AcceleratorMode::Cpu;
        let mut simd_settings = settings_for(2);
        simd_settings.accelerator = AcceleratorMode::Simd;
        let mut auto_settings = settings_for(2);
        auto_settings.accelerator = AcceleratorMode::Auto;

        let cpu_report =
            paint_bytes(&mut cpu_buf, width, height, &cpu_settings, None, &policy()).unwrap();
        let simd_report =
            paint_bytes(&mut simd_buf, width, height, &simd_settings, None, &policy()).unwrap();
        let auto_report =
            paint_bytes(&mut auto_buf, width, height, &auto_settings, None, &policy()).unwrap();

        assert_eq!(simd_buf, cpu_buf, "SIMD output must match scalar output");
        assert_eq!(auto_buf, cpu_buf, "Auto output must match scalar output");

        assert_eq!(cpu_report.execution.requested, "cpu");
        assert_eq!(cpu_report.execution.selected, "cpu_scalar");
        assert_eq!(cpu_report.execution.device_class, "cpu");
        assert!(cpu_report.execution.fallback.is_none());

        let expected_vector = disc_os_ffi::simd_kernels::oil_paint_vector_backend(true);
        assert_eq!(simd_report.execution.requested, "simd");
        assert_eq!(simd_report.execution.selected, expected_vector);
        if expected_vector == "cpu_scalar" {
            assert_eq!(simd_report.execution.device_class, "cpu");
            assert!(simd_report.execution.fallback.is_some());
        } else {
            let class = match expected_vector {
                "cpu_sme" | "cpu_sme2" => "cpu_matrix",
                _ => "cpu_vector",
            };
            assert_eq!(simd_report.execution.device_class, class);
            assert!(
                simd_report.execution.fallback.is_none(),
                "successful SIMD dispatch must not report fallback: {:?}",
                simd_report.execution.fallback
            );
            if auto_report.execution.device_class != "gpu"
                && auto_report.execution.device_class != "npu"
            {
                assert_eq!(
                    auto_report.execution.selected, expected_vector,
                    "auto CPU fallback must dispatch real SIMD kernels"
                );
                assert_eq!(auto_report.execution.device_class, class);
            }
        }
    }

    #[test]
    fn simd_mode_reports_truthful_fallback_when_width_is_narrower_than_vector_lanes() {
        let width = 2;
        let height = 4;
        let mut rgba = fixture(width, height);
        let mut settings = settings_for(1);
        settings.accelerator = AcceleratorMode::Simd;
        let report = paint_bytes(&mut rgba, width, height, &settings, None, &policy()).unwrap();
        assert_eq!(report.execution.requested, "simd");
        assert_eq!(report.execution.selected, "cpu_scalar");
        assert_eq!(report.execution.device_class, "cpu");
        let (from, reason) = report
            .execution
            .fallback
            .as_ref()
            .expect("narrow-image SIMD fallback must be reported");
        assert_eq!(from, "simd");
        assert!(!reason.is_empty());
    }

    #[test]
    fn frame_memory_reserves_budget_and_is_included_in_resident_bytes() {
        let width = 32;
        let height = 24;
        let expected_frame_mem = (width
            * height
            * (std::mem::size_of::<f32>()
                + std::mem::size_of::<u32>()
                + std::mem::size_of::<u8>())) as u64;

        // A tight Standard ceiling smaller than FrameMemory must refuse the allocation.
        let tight_cfg = crate::memory_budget::BudgetConfig {
            mode: crate::memory_budget::ResourceMode::Standard,
            ceiling: crate::memory_budget::Ceiling::Bytes(expected_frame_mem / 2),
            reserve: None,
        };
        let _local_tight = crate::memory_budget::enter_local_config(tight_cfg);
        let tight_policy = tight_cfg.to_policy(crate::memory_budget::measure_cached());
        let refused = FrameMemory::new(width, height, &tight_policy);
        assert!(
            refused.is_err(),
            "FrameMemory::new must refuse allocations exceeding the active Standard budget"
        );
        drop(_local_tight);

        // YOLO mode lifts software budget caps so FrameMemory succeeds.
        let yolo_cfg = crate::memory_budget::BudgetConfig::new(
            crate::memory_budget::ResourceMode::Yolo,
        );
        let _local_yolo = crate::memory_budget::enter_local_config(yolo_cfg);
        let yolo_policy = yolo_cfg.to_policy(crate::memory_budget::measure_cached());
        let mut memory = FrameMemory::new(width, height, &yolo_policy).unwrap();
        assert_eq!(memory.resident_bytes(), expected_frame_mem);

        let source = fixture(width, height);
        let mut without_buf = source.clone();
        let mut with_buf = source.clone();
        let without = paint_bytes(
            &mut without_buf,
            width,
            height,
            &settings_for(2),
            None,
            &yolo_policy,
        )
        .unwrap();
        let with = paint_bytes(
            &mut with_buf,
            width,
            height,
            &settings_for(2),
            Some(&mut memory),
            &yolo_policy,
        )
        .unwrap();
        assert_eq!(
            with.execution.resident_bytes,
            without.execution.resident_bytes + expected_frame_mem,
            "execution receipt resident_bytes must include persistent FrameMemory"
        );
    }

    #[test]
    fn accelerator_min_edge_is_runtime_configurable_and_controls_dispatch_cutoff() {
        let parsed_default = Settings::from_json(&json!({})).unwrap();
        assert_eq!(
            parsed_default.accelerator_min_edge,
            DEFAULT_ACCELERATOR_MIN_EDGE
        );
        let parsed_zero = Settings::from_json(&json!({"accelerator_min_edge": 0})).unwrap();
        assert_eq!(parsed_zero.accelerator_min_edge, 0);
        let parsed_large = Settings::from_json(&json!({"accelerator_min_edge": 256})).unwrap();
        assert_eq!(parsed_large.accelerator_min_edge, 256);
        assert!(Settings::from_json(&json!({"accelerator_min_edge": -1})).is_err());

        let width = 24;
        let height = 24;
        let mut buf = fixture(width, height);
        let mut raised = settings_for(1);
        raised.accelerator = AcceleratorMode::Auto;
        raised.accelerator_min_edge = 64;
        let report_raised =
            paint_bytes(&mut buf, width, height, &raised, None, &policy()).unwrap();
        let (from, reason) = report_raised
            .execution
            .fallback
            .as_ref()
            .expect("24x24 below 64 px threshold must report threshold fallback");
        assert_eq!(from, "auto");
        assert!(
            reason.contains("accelerator_min_edge") && reason.contains("64 px"),
            "unexpected fallback reason: {reason}"
        );

        let mut small_buf = fixture(12, 12);
        let mut lowered = settings_for(1);
        lowered.accelerator = AcceleratorMode::Auto;
        lowered.accelerator_min_edge = 0;
        let report_lowered =
            paint_bytes(&mut small_buf, 12, 12, &lowered, None, &policy()).unwrap();
        if let Some((_, reason)) = &report_lowered.execution.fallback {
            assert!(
                !reason.contains("accelerator_min_edge"),
                "accelerator_min_edge == 0 must disable the small-image cutoff: {reason}"
            );
        }
    }

    #[test]
    fn shared_policy_override_disables_hardware_accelerators_without_vendor_names() {
        let _lock = crate::overrides::test_env_lock();
        let prev = crate::overrides::get_cli_override("accelerator");
        crate::overrides::set_cli_override("accelerator", "--accelerator", "cpu");
        let reason = hardware_accelerators_disabled_reason();
        let (found, json_list) = discover_accelerators_snapshot();
        match prev {
            Some((flag, value)) => crate::overrides::set_cli_override("accelerator", &flag, &value),
            None => crate::overrides::remove_cli_override("accelerator"),
        }
        let reason = reason.expect("policy --accelerator cpu must disable hardware accelerators");
        assert_eq!(
            reason,
            "hardware accelerators are disabled by active policy",
            "expected neutral policy disable reason"
        );
        assert!(found.is_empty());
        assert!(json_list.is_empty());
    }

    #[test]
    fn extreme_worker_counts_return_scoped_errors_without_panicking() {
        let budget = policy();

        // JSON request parsing rejects u64::MAX without panicking.
        let json_err = Settings::from_json(&json!({"workers": u64::MAX}))
            .expect_err("workers = u64::MAX must return a scoped error");
        assert!(
            json_err.contains("workers"),
            "error must name workers: {json_err}"
        );

        // Direct Rust API rejects overflowing and physically impossible worker counts.
        for bad_workers in [usize::MAX, isize::MAX as usize, 10_000_000_000usize] {
            let plan_err = band_plan(48, bad_workers, &budget)
                .expect_err("impossible worker count must fail band_plan");
            assert!(
                plan_err.contains("workers"),
                "band_plan error for {bad_workers} must name workers: {plan_err}"
            );

            let mut rgba = fixture(16, 16);
            let mut settings = settings_for(bad_workers);
            settings.accelerator = AcceleratorMode::Cpu;
            let paint_err = paint_bytes(&mut rgba, 16, 16, &settings, None, &budget)
                .expect_err("impossible worker count must fail paint_bytes");
            assert!(
                paint_err.contains("workers"),
                "paint_bytes error for {bad_workers} must name workers: {paint_err}"
            );
        }

        // Valid explicit worker count above height succeeds and allocates only
        // non-empty row bands.
        let plan = band_plan(48, 96, &budget).expect("96 explicit workers must plan cleanly");
        assert_eq!(plan.len(), 48);
        assert_eq!(plan.first().copied(), Some((0, 1)));
        assert_eq!(plan.last().copied(), Some((47, 48)));
    }

    #[test]
    fn band_execution_uses_shared_bounded_scheduler_without_oversubscribing_host_cores() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering as AtomicOrdering},
            Arc, Barrier,
        };

        let host_cores = crate::memory_budget::host_cpu_cores();
        let std_cfg = crate::memory_budget::BudgetConfig::new(
            crate::memory_budget::ResourceMode::Standard,
        );
        let std_policy = std_cfg.to_policy(crate::memory_budget::measure_cached());
        let default_workers = effective_workers(0, &std_policy);
        let height = (host_cores * 4).max(8);

        let in_flight = Arc::new(AtomicUsize::new(0));
        let peak_in_flight = Arc::new(AtomicUsize::new(0));
        let start_barrier = Arc::new(Barrier::new(4));

        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                let in_flight = Arc::clone(&in_flight);
                let peak_in_flight = Arc::clone(&peak_in_flight);
                let start_barrier = Arc::clone(&start_barrier);
                let p = std_policy.clone();
                handles.push(scope.spawn(move || {
                    let settings = Settings::default();
                    let plan = band_plan(height, default_workers, &p).unwrap();
                    let exec = BandExecution::new(&settings, default_workers, &p);
                    let items: Vec<(usize, usize, usize)> = plan
                        .iter()
                        .copied()
                        .enumerate()
                        .map(|(idx, (top, bottom))| (top, bottom, idx))
                        .collect();
                    start_barrier.wait();
                    let threads = run_bands(&exec, items, |_top, _bottom, _idx| {
                        let active = in_flight.fetch_add(1, AtomicOrdering::SeqCst) + 1;
                        peak_in_flight.fetch_max(active, AtomicOrdering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(8));
                        in_flight.fetch_sub(1, AtomicOrdering::SeqCst);
                        Ok(())
                    })
                    .unwrap();
                    assert!(threads >= 1 && threads <= host_cores);
                }));
            }
            for handle in handles {
                handle.join().expect("concurrent default oil paint band job completes");
            }
        });

        assert_eq!(in_flight.load(AtomicOrdering::SeqCst), 0);
        let peak = peak_in_flight.load(AtomicOrdering::SeqCst);
        assert!(
            peak <= host_cores,
            "concurrent default oil paint requests oversubscribed host cores: peak={peak}, host_cores={host_cores}"
        );
        if host_cores > 1 {
            assert!(
                peak >= 2,
                "expected bounded multicore execution on multicore host, got peak={peak}"
            );
        }

        // YOLO without an explicit worker count uses all available cores.
        let yolo_cfg = crate::memory_budget::BudgetConfig::new(
            crate::memory_budget::ResourceMode::Yolo,
        );
        let yolo_policy = yolo_cfg.to_policy(crate::memory_budget::measure_cached());
        assert_eq!(effective_workers(0, &yolo_policy), host_cores);
    }

    #[test]
    fn simd_backend_rank_round_trips_only_implemented_arm_and_x86_tiers() {
        let arm_tiers = [
            "cpu_scalar",
            "cpu_neon",
            "cpu_sve",
            "cpu_sve2",
            "cpu_sme",
            "cpu_sme2",
        ];
        let mut prev_rank = None;
        for backend in arm_tiers {
            let rank = simd_backend_rank(backend);
            assert_eq!(
                simd_rank_to_backend(rank),
                backend,
                "backend {backend} must round-trip through simd_backend_rank"
            );
            if let Some(prev) = prev_rank {
                assert!(
                    rank > prev,
                    "expected Arm backend {backend} (rank {rank}) > previous rank {prev}"
                );
            }
            prev_rank = Some(rank);
        }
        // A combined name must never imply additional instructions ran.
        for phantom in [
            "cpu_sme_neon",
            "cpu_sme_sve",
            "cpu_sme_sve2",
            "cpu_sme2_neon",
            "cpu_sme2_sve",
            "cpu_sme2_sve2",
        ] {
            assert_eq!(
                simd_rank_to_backend(simd_backend_rank(phantom)),
                "cpu_scalar",
                "unimplemented backend {phantom} must not map to a claimed vector tier"
            );
        }
        for backend in ["cpu_sse42", "cpu_avx2", "cpu_avx512f"] {
            let rank = simd_backend_rank(backend);
            assert_eq!(simd_rank_to_backend(rank), backend);
        }
    }

    #[test]
    fn report_separates_requested_workers_from_measured_workers_on_small_pictures() {
        let width = 4;
        let height = 4;
        let mut rgba = fixture(width, height);
        let mut settings = settings_for(8);
        settings.accelerator = AcceleratorMode::Cpu;
        let report = paint_bytes(&mut rgba, width, height, &settings, None, &policy()).unwrap();
        assert_eq!(report.workers, 8);
        assert!(
            report.execution.workers >= 1 && report.execution.workers <= height,
            "4x4 picture cannot measure more workers than rows: {}",
            report.execution.workers
        );
        let serialized = report.to_json(&settings);
        assert_eq!(serialized["workers"], json!(8));
        assert_eq!(serialized["requested_workers"], json!(8));
        assert_eq!(
            serialized["measured_workers"],
            json!(report.execution.workers)
        );
        assert_eq!(
            serialized["execution"]["workers"],
            json!(report.execution.workers)
        );
    }
}
