//! Halftone and print-style picture effects.
//!
//! The engine reproduces a printed screen. A picture is separated into inks,
//! every ink is screened through a rotated halftone cell whose dot shape
//! decides where the ink lands, and the inks are laid down on the paper
//! subtractively, so the result reads as ink on stock rather than as pixels.
//!
//! The screen is a threshold screen: every pixel of a cell carries a shape
//! value that ranks it against the rest of the cell, and the ink lands where
//! the local tone beats that rank. The shape value of each dot is scaled by
//! the share of the cell its inked area covers, so a flat tone comes back as
//! the same share of ink.

use crate::memory_budget::{reserve_dispatch, BudgetPolicy, DispatchLease};
use serde_json::{json, Value};
use std::time::Instant;

type R<T> = Result<T, String>;

/// The name the operation surface uses.
pub const OPERATION: &str = "halftone_print";

/// The dot shapes a screen can carry.
pub const DOT_SHAPES: &[&str] = &["circle", "square", "diamond", "line", "cross"];

/// The colour modes a screen can separate a picture into.
pub const COLOR_MODES: &[&str] = &["monochrome", "cmyk"];

/// The dithering a screen can carry.
pub const DITHER_MODES: &[&str] = &["none", "ordered", "error_diffusion"];

/// The compute accelerator preferences a screen can carry.
pub const ACCELERATOR_MODES: &[&str] = &["auto", "gpu", "npu", "simd", "cpu"];

/// The fields one halftone request carries.
pub const REQUEST_FIELDS: &[&str] = &[
    "source",
    "output",
    "cell_size",
    "angle",
    "angle_step",
    "shape",
    "mode",
    "dither",
    "dither_strength",
    "intensity",
    "ink",
    "paper",
    "black_generation",
    "workers",
    "accelerator",
    "bitrate_kbps",
];

/// The angle the colour separations sit at, as the offset from the base
/// angle of the screen. The classic separations put yellow on the base
/// angle, cyan fifteen degrees away, black forty-five and magenta
/// seventy-five, so that no two screens line up with one another.
const SEPARATION_OFFSETS: [f64; 4] = [0.0, 15.0, 75.0, 45.0];

/// The dot shape a screen carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DotShape {
    /// A round dot that grows with the square root of the tone.
    Circle,
    /// A square dot that grows with the square root of the tone.
    Square,
    /// A diamond dot that grows with the square root of the tone.
    Diamond,
    /// A line screen whose band grows with the tone.
    Line,
    /// A cross screen whose arms grow with the tone.
    Cross,
}

impl DotShape {
    /// The name the operation surface uses.
    pub fn key(&self) -> &'static str {
        match self {
            DotShape::Circle => "circle",
            DotShape::Square => "square",
            DotShape::Diamond => "diamond",
            DotShape::Line => "line",
            DotShape::Cross => "cross",
        }
    }

    /// Read a shape from the name the operation surface uses.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "circle" => Ok(DotShape::Circle),
            "square" => Ok(DotShape::Square),
            "diamond" => Ok(DotShape::Diamond),
            "line" => Ok(DotShape::Line),
            "cross" => Ok(DotShape::Cross),
            other => Err(format!("Unknown dot shape {other}")),
        }
    }

    /// The rank of a pixel against the rest of its cell. The rank grows with
    /// the distance from the centre of the cell, so the ink lands in the
    /// middle of the cell first.
    fn rank(&self, du: f64, dv: f64) -> f64 {
        match self {
            DotShape::Circle => du.hypot(dv),
            DotShape::Square => du.abs().max(dv.abs()),
            DotShape::Diamond => du.abs() + dv.abs(),
            DotShape::Line => dv.abs(),
            DotShape::Cross => du.abs().min(dv.abs()),
        }
    }

    /// The share of a cell the inked shape covers at the given rank. Every
    /// shape rises from nothing to the whole cell, so a tone of one always
    /// inks every cell and a tone of nothing never inks one.
    fn area(&self, rank: f64) -> f64 {
        match self {
            DotShape::Circle => circle_area(rank),
            DotShape::Square => (4.0 * rank * rank).min(1.0),
            DotShape::Diamond => diamond_area(rank),
            DotShape::Line => (2.0 * rank).min(1.0),
            DotShape::Cross => cross_area(rank),
        }
    }
}

/// The share of a cell a circle of the given radius covers. The circle
/// reaches past the edge of the cell once it grows, and the corners of the
/// cell are the part it does not cover.
fn circle_area(rank: f64) -> f64 {
    if rank <= 0.5 {
        return std::f64::consts::PI * rank * rank;
    }
    if rank >= std::f64::consts::FRAC_1_SQRT_2 {
        return 1.0;
    }
    let segment = rank * rank * (0.5 / rank).acos() - 0.5 * (rank * rank - 0.25).sqrt();
    (std::f64::consts::PI * rank * rank - 4.0 * segment).clamp(0.0, 1.0)
}

/// The share of a cell a diamond of the given radius covers. The diamond
/// reaches past the edge of the cell once it grows, and the corners of the
/// cell are the part it does not cover.
fn diamond_area(rank: f64) -> f64 {
    if rank <= 0.5 {
        return 2.0 * rank * rank;
    }
    (1.0 - 2.0 * (1.0 - rank) * (1.0 - rank)).clamp(0.0, 1.0)
}

/// The share of a cell a cross of the given half width covers. The cross is
/// the union of two bands, so it covers the whole cell once its half width
/// reaches half a cell.
fn cross_area(rank: f64) -> f64 {
    if rank >= 0.5 {
        return 1.0;
    }
    (4.0 * rank - 4.0 * rank * rank).clamp(0.0, 1.0)
}

/// The colour mode a screen separates a picture into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorMode {
    /// One ink, laid down in the colour the request names.
    Monochrome,
    /// The four process inks, separated from the picture.
    Cmyk,
}

impl ColorMode {
    /// The name the operation surface uses.
    pub fn key(&self) -> &'static str {
        match self {
            ColorMode::Monochrome => "monochrome",
            ColorMode::Cmyk => "cmyk",
        }
    }

    /// Read a mode from the name the operation surface uses.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "monochrome" => Ok(ColorMode::Monochrome),
            "cmyk" => Ok(ColorMode::Cmyk),
            other => Err(format!("Unknown colour mode {other}")),
        }
    }

    /// The inks the mode lays down, in the order the report lists them.
    fn inks(&self) -> &'static [&'static str] {
        match self {
            ColorMode::Monochrome => &["ink"],
            ColorMode::Cmyk => &["cyan", "magenta", "yellow", "black"],
        }
    }
}

/// The dithering a screen carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DitherMode {
    /// The screen alone decides where the ink lands.
    None,
    /// An ordered threshold is laid over the tone before the screen reads it.
    Ordered,
    /// The tone the screen misses is spread over the pixels around it.
    ErrorDiffusion,
}

impl DitherMode {
    /// The name the operation surface uses.
    pub fn key(&self) -> &'static str {
        match self {
            DitherMode::None => "none",
            DitherMode::Ordered => "ordered",
            DitherMode::ErrorDiffusion => "error_diffusion",
        }
    }

    /// Read a dither from the name the operation surface uses.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(DitherMode::None),
            "ordered" => Ok(DitherMode::Ordered),
            "error_diffusion" => Ok(DitherMode::ErrorDiffusion),
            other => Err(format!("Unknown dither mode {other}")),
        }
    }
}

/// The compute accelerator preference a screen request carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcceleratorMode {
    /// Use any eligible discovered GPU/NPU or CPU vector SIMD unit with
    /// deterministic multicore CPU fallback.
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

    /// Read an accelerator preference from the name the operation surface uses.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(AcceleratorMode::Auto),
            "gpu" => Ok(AcceleratorMode::Gpu),
            "npu" => Ok(AcceleratorMode::Npu),
            "simd" => Ok(AcceleratorMode::Simd),
            "cpu" => Ok(AcceleratorMode::Cpu),
            other => Err(format!("Unknown accelerator {other}")),
        }
    }
}

/// The control set one halftone request carries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// The width of one halftone cell, in pixels. The screen frequency is
    /// the reciprocal of this width.
    pub cell_size: u32,
    /// The angle the screen sits at, in degrees.
    pub angle: f64,
    /// The angle the screen turns by on every frame, in degrees. A screen
    /// that stands still keeps this at zero.
    pub angle_step: f64,
    /// The dot shape the screen carries.
    pub shape: DotShape,
    /// The colour mode the picture is separated into.
    pub mode: ColorMode,
    /// The dithering the screen carries.
    pub dither: DitherMode,
    /// The share of the ordered threshold the screen lays over the tone.
    pub dither_strength: f64,
    /// The gain the tone takes before the screen reads it.
    pub intensity: f64,
    /// The colour the monochrome ink lays down.
    pub ink: [u8; 3],
    /// The colour the paper takes.
    pub paper: [u8; 3],
    /// The share of the darkest separation that is laid down as black ink.
    pub black_generation: f64,
    /// The workers the screen runs on. Zero lets the active resource policy
    /// choose the count.
    pub workers: usize,
    /// The compute accelerator preference (`auto`, `gpu`, `npu`, `simd`, `cpu`).
    pub accelerator: AcceleratorMode,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            cell_size: 6,
            angle: 45.0,
            angle_step: 0.0,
            shape: DotShape::Circle,
            mode: ColorMode::Monochrome,
            dither: DitherMode::None,
            dither_strength: 1.0,
            intensity: 1.0,
            ink: [0, 0, 0],
            paper: [255, 255, 255],
            black_generation: 1.0,
            workers: 0,
            accelerator: AcceleratorMode::Auto,
        }
    }
}

impl Settings {
    /// Read the whole control set from one operation request. A field the
    /// request leaves out keeps the product default for it.
    pub fn from_json(request: &Value) -> R<Self> {
        if !request.is_object() {
            return Err("The halftone request must be a JSON object".into());
        }
        let mut settings = Settings::default();
        if let Some(value) = request.get("cell_size") {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("cell_size must be a whole number, got {value}"))?;
            settings.cell_size = u32::try_from(number)
                .map_err(|_| format!("cell_size carries {number}, which is out of range"))?;
        }
        settings.angle = number_field(request, "angle", settings.angle)?;
        settings.angle_step = number_field(request, "angle_step", settings.angle_step)?;
        if let Some(value) = request.get("shape") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("shape must be text, got {value}"))?;
            settings.shape = DotShape::parse(text)?;
        }
        if let Some(value) = request.get("mode") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("mode must be text, got {value}"))?;
            settings.mode = ColorMode::parse(text)?;
        }
        if let Some(value) = request.get("dither") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("dither must be text, got {value}"))?;
            settings.dither = DitherMode::parse(text)?;
        }
        settings.dither_strength = number_field(request, "dither_strength", settings.dither_strength)?;
        settings.intensity = number_field(request, "intensity", settings.intensity)?;
        settings.black_generation = number_field(request, "black_generation", settings.black_generation)?;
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
        if let Some(value) = request.get("ink") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("ink must be text, got {value}"))?;
            settings.ink = parse_colour(text)?;
        }
        if let Some(value) = request.get("paper") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("paper must be text, got {value}"))?;
            settings.paper = parse_colour(text)?;
        }
        settings.validate()?;
        Ok(settings)
    }

    /// Whether the control set is within the range the screen can work with.
    pub fn validate(&self) -> R<()> {
        if self.cell_size == 0 {
            return Err("cell_size must be at least 1 pixel".into());
        }
        if !(0.0..=180.0).contains(&self.angle) {
            return Err(format!(
                "angle carries {}, which is outside the angles of 0 to 180 degrees",
                self.angle
            ));
        }
        if !(-180.0..=180.0).contains(&self.angle_step) {
            return Err(format!(
                "angle_step carries {}, which is outside the steps of -180 to 180 degrees",
                self.angle_step
            ));
        }
        if !(0.0..=1.0).contains(&self.dither_strength) {
            return Err(format!(
                "dither_strength carries {}, which is outside the share of 0 to 1",
                self.dither_strength
            ));
        }
        if !(0.0..=4.0).contains(&self.intensity) {
            return Err(format!(
                "intensity carries {}, which is outside the gain of 0 to 4",
                self.intensity
            ));
        }
        if !(0.0..=1.0).contains(&self.black_generation) {
            return Err(format!(
                "black_generation carries {}, which is outside the share of 0 to 1",
                self.black_generation
            ));
        }
        Ok(())
    }

    /// The inks the screen lays down for the frame, with the colour each ink
    /// removes from the paper and the angle its screen sits at.
    fn inks(&self, frame: u64) -> Vec<Ink> {
        let base = self.angle + self.angle_step * frame as f64;
        match self.mode {
            ColorMode::Monochrome => vec![Ink {
                reflectance: [
                    f64::from(self.ink[0]) / 255.0,
                    f64::from(self.ink[1]) / 255.0,
                    f64::from(self.ink[2]) / 255.0,
                ],
                angle: base,
            }],
            ColorMode::Cmyk => vec![
                Ink {
                    reflectance: [0.0, 1.0, 1.0],
                    angle: base + SEPARATION_OFFSETS[1],
                },
                Ink {
                    reflectance: [1.0, 0.0, 1.0],
                    angle: base + SEPARATION_OFFSETS[2],
                },
                Ink {
                    reflectance: [1.0, 1.0, 0.0],
                    angle: base + SEPARATION_OFFSETS[0],
                },
                Ink {
                    reflectance: [0.0, 0.0, 0.0],
                    angle: base + SEPARATION_OFFSETS[3],
                },
            ],
        }
    }
}

/// One ink the screen lays down.
struct Ink {
    /// The share of each channel the ink leaves on the paper.
    reflectance: [f64; 3],
    /// The angle the screen of this ink sits at.
    angle: f64,
}

/// The rotated position of the pixels inside the halftone lattice.
struct Lattice {
    /// The cosine of the screen angle.
    cosine: f64,
    /// The sine of the screen angle.
    sine: f64,
    /// The width of one cell, in pixels.
    cell: f64,
}

impl Lattice {
    /// The lattice of a screen that sits at the given angle and cell width.
    fn new(angle: f64, cell_size: u32) -> Self {
        let (sine, cosine) = angle.to_radians().sin_cos();
        Lattice {
            cosine,
            sine,
            cell: f64::from(cell_size),
        }
    }

    /// The position of a pixel against the centre of its cell, in cells.
    fn local(&self, x: usize, y: usize) -> (f64, f64) {
        let px = x as f64;
        let py = y as f64;
        let u = px * self.cosine + py * self.sine;
        let v = -px * self.sine + py * self.cosine;
        let cu = u / self.cell;
        let cv = v / self.cell;
        (cu - cu.floor() - 0.5, cv - cv.floor() - 0.5)
    }
}

/// The ordered threshold a screen lays over the tone.
const BAYER_8: [[f64; 8]; 8] = [
    [0.0, 32.0, 8.0, 40.0, 2.0, 34.0, 10.0, 42.0],
    [48.0, 16.0, 56.0, 24.0, 50.0, 18.0, 58.0, 26.0],
    [12.0, 44.0, 4.0, 36.0, 14.0, 46.0, 6.0, 38.0],
    [60.0, 28.0, 52.0, 20.0, 62.0, 30.0, 54.0, 22.0],
    [3.0, 35.0, 11.0, 43.0, 1.0, 33.0, 9.0, 41.0],
    [51.0, 19.0, 59.0, 27.0, 49.0, 17.0, 57.0, 25.0],
    [15.0, 47.0, 7.0, 39.0, 13.0, 45.0, 5.0, 37.0],
    [63.0, 31.0, 55.0, 23.0, 61.0, 29.0, 53.0, 21.0],
];

/// The ordered threshold at a pixel, as a share of one.
fn bayer(x: usize, y: usize) -> f64 {
    BAYER_8[y & 7][x & 7] / 64.0
}

/// A picture the screen can read and write.
pub trait ScreenPlane: Sized + Send {
    /// The width of the picture, in pixels.
    fn width(&self) -> usize;
    /// The height of the picture, in pixels.
    fn height(&self) -> usize;
    /// The row of the whole picture the band starts at. A band read on a
    /// worker of its own carries the row so the screen runs on over the
    /// whole picture instead of starting again at the top of the band.
    fn row_offset(&self) -> usize {
        0
    }
    /// The colour of the pixel at the index, with the alpha beside it.
    fn read(&self, index: usize) -> ([f64; 3], f64);
    /// Write the colour and alpha of the pixel at the index.
    fn write(&mut self, index: usize, rgb: [f64; 3], alpha: f64);
}

/// Measured compute execution receipt for R4/R16/R20 transparency.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExecutionReceipt {
    /// Requested accelerator policy (`auto`, `gpu`, `npu`, `simd`, `cpu`).
    pub requested: String,
    /// Actual compute backend executed (e.g. `cpu_avx2`, `cpu_neon`, `cpu_scalar`, `gpu`, `npu`).
    pub selected: String,
    /// Human-readable device identity that executed the kernel.
    pub device_name: String,
    /// Device class (`gpu`, `npu`, `cpu_vector`, or `cpu`).
    pub device_class: String,
    /// CPU vector/matrix ISA features detected on the host.
    pub cpu_isa: Vec<String>,
    /// Number of CPU worker threads used for band execution.
    pub workers: usize,
    /// Whether physical memory backing is coherent/unified.
    pub unified_memory: bool,
    /// Measured resident working bytes for the screen execution.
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

/// What one screen run measured.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// The pixels the screen covered.
    pub pixels: u64,
    /// The pixels that carry ink.
    pub ink_pixels: u64,
    /// The ink each ink laid down, summed over the pixels it covered.
    pub coverage: [f64; 4],
    /// The number of inks the mode separated the picture into.
    pub inks: usize,
    /// The workers the screen ran on.
    pub workers: usize,
    /// How long the screen took, in milliseconds.
    pub elapsed_ms: u128,
    /// Measured compute backend, ISA, residency, transfers, and fallback receipt.
    pub execution: ExecutionReceipt,
}

impl Report {
    /// Fold the measurement of one band or frame of the picture into the whole.
    pub fn merge(&mut self, other: &Report) {
        self.pixels += other.pixels;
        self.ink_pixels += other.ink_pixels;
        for (into, from) in self.coverage.iter_mut().zip(other.coverage.iter()) {
            *into += from;
        }
        self.inks = self.inks.max(other.inks);
        self.workers = self.workers.max(other.workers);
        self.elapsed_ms = self.elapsed_ms.saturating_add(other.elapsed_ms);
        self.execution.merge(&other.execution);
    }

    /// The measurement as the operation receipt carries it.
    pub fn to_json(&self, settings: &Settings) -> Value {
        let names = settings.mode.inks();
        let pixels = self.pixels.max(1) as f64;
        let inks: Vec<Value> = (0..self.inks)
            .map(|index| {
                json!({
                    "name": names[index],
                    "coverage": self.coverage[index] / pixels,
                })
            })
            .collect();
        json!({
            "mode": settings.mode.key(),
            "shape": settings.shape.key(),
            "dither": settings.dither.key(),
            "accelerator": settings.accelerator.key(),
            "cell_size": settings.cell_size,
            "frequency": 1.0 / f64::from(settings.cell_size),
            "angle": settings.angle,
            "angle_step": settings.angle_step,
            "intensity": settings.intensity,
            "black_generation": settings.black_generation,
            "ink": colour_text(settings.ink),
            "paper": colour_text(settings.paper),
            "pixels": self.pixels,
            "ink_pixels": self.ink_pixels,
            "coverage": self.ink_pixels as f64 / pixels,
            "inks": inks,
            "workers": self.workers,
            "elapsed_ms": self.elapsed_ms,
            "execution": self.execution.to_json(),
        })
    }
}

/// The colour a request names, written the way the receipt carries it.
fn colour_text(colour: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", colour[0], colour[1], colour[2])
}

/// Read a colour from the six hexadecimal digits a request names.
fn parse_colour(text: &str) -> R<[u8; 3]> {
    let trimmed = text.trim();
    let digits = trimmed.strip_prefix('#').unwrap_or(trimmed);
    if digits.len() != 6 || !digits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(format!(
            "{text:?} is not a colour written as six hexadecimal digits"
        ));
    }
    let packed = u32::from_str_radix(digits, 16).map_err(|e| e.to_string())?;
    Ok([
        ((packed >> 16) & 0xff) as u8,
        ((packed >> 8) & 0xff) as u8,
        (packed & 0xff) as u8,
    ])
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
            return Err(format!("Unknown halftone_print field '{key}'"));
        }
    }
    Ok(())
}

/// Validate persisted `halftone_print` saved defaults before writing to or
/// reading from `studio.json`. Every control is checked so turning the
/// screen back on never uncovers invalid saved defaults.
pub fn validate_defaults(input: &Value) -> R<()> {
    let fields = input
        .as_object()
        .ok_or("The halftone defaults must be a JSON object")?;
    for field in ["source", "output"] {
        if fields.contains_key(field) {
            return Err(format!(
                "Provide {field} with the operation, not as a saved default"
            ));
        }
    }
    validate_request_object(fields)?;
    let settings = Settings::from_json(input)?;
    settings.validate()
}

/// Keep the reservation alive until the backing allocation has been freed.
struct ScreenBuffer<T> {
    data: Vec<T>,
    lease: DispatchLease,
}

impl<T> ScreenBuffer<T> {
    fn allocate(count: usize, policy: &BudgetPolicy, purpose: &str) -> R<Self> {
        let byte_count = |len: usize| {
            len.checked_mul(std::mem::size_of::<T>())
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or_else(|| format!("Halftone {purpose} byte count overflows"))
        };
        let bytes = byte_count(count)?;
        let mut lease = reserve_dispatch(policy, bytes, None)
            .map_err(|err| format!("Halftone {purpose} ({bytes} bytes): {err}"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(count)
            .map_err(|err| format!("Halftone could not allocate {purpose}: {err}"))?;
        lease
            .resize(policy, byte_count(data.capacity())?)
            .map_err(|err| format!("Halftone {purpose}: {err}"))?;
        Ok(Self { data, lease })
    }
}

/// The picture a live preview carries, as eight bit red, green, blue and
/// alpha bytes.
pub struct Preview {
    /// The width of the picture, in pixels.
    pub width: usize,
    /// The height of the picture, in pixels.
    pub height: usize,
    /// The pixels of the picture, red, green, blue and alpha each.
    pub rgba: Vec<u8>,
    /// Moves to the canvas along with the pixels.
    pub(crate) _lease: DispatchLease,
}

/// Screen the first frame of a source and return the picture the screen
/// carries, for the live preview of the operation panel.
pub fn preview(request: &Value) -> R<Preview> {
    let settings = Settings::from_json(request)?;
    let source = request
        .get("source")
        .and_then(|value| value.as_str())
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("The halftone preview needs a source picture")?;
    let policy = crate::memory_budget::shared_system_policy();
    let decoded = crate::color_scopes::read_source(
        std::path::Path::new(source),
        crate::color_scopes::VideoSelection::Default,
        false,
    )?;
    let (width, height) = (decoded.frame.width, decoded.frame.height);
    let count = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow")?;
    let rgba_bytes = count
        .checked_mul(4)
        .ok_or("Halftone preview byte count overflows")?;
    let plane_bytes = crate::color_scopes::frame_resident_bytes(&decoded.frame);
    let planes = reserve_dispatch(&policy, plane_bytes, None)
        .map_err(|err| format!("Halftone preview source planes: {err}"))?;
    let frame = decoded.frame;
    let mut samples = ScreenBuffer::allocate(count, &policy, "preview samples")?;
    for index in 0..count {
        samples.data.push(crate::video_filters::Sample16 {
            r: frame.red[index],
            g: frame.green[index],
            b: frame.blue[index],
            a: frame.alpha.as_ref().map_or(65535, |plane| plane[index]),
        });
    }
    drop(frame);
    drop(planes);
    screen_samples(&mut samples.data, width, height, &settings, 0, &policy)?;
    let mut rgba = ScreenBuffer::allocate(rgba_bytes, &policy, "preview RGBA")?;
    for sample in &samples.data {
        rgba.data.extend_from_slice(&sample.to_rgba8());
    }
    Ok(Preview {
        width,
        height,
        rgba: rgba.data,
        _lease: rgba.lease,
    })
}

/// The tone every ink of a pixel carries, from 0 to 1.
fn tones(settings: &Settings, rgb: [f64; 3]) -> [f64; 4] {
    match settings.mode {
        ColorMode::Monochrome => {
            let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
            [(1.0 - luma).clamp(0.0, 1.0), 0.0, 0.0, 0.0]
        }
        ColorMode::Cmyk => {
            let cyan = 1.0 - rgb[0];
            let magenta = 1.0 - rgb[1];
            let yellow = 1.0 - rgb[2];
            let black =
                (cyan.min(magenta).min(yellow) * settings.black_generation).clamp(0.0, 1.0);
            let denom = 1.0 - black;
            if denom <= 0.0 {
                [0.0, 0.0, 0.0, 1.0]
            } else {
                [
                    ((cyan - black) / denom).clamp(0.0, 1.0),
                    ((magenta - black) / denom).clamp(0.0, 1.0),
                    ((yellow - black) / denom).clamp(0.0, 1.0),
                    black,
                ]
            }
        }
    }
}

/// The dither state one screen run carries.
enum Dither {
    None,
    Ordered(f64),
    Diffusion {
        width: usize,
        /// Current and next row errors for each column of each separation.
        errors: ScreenBuffer<[f64; 2]>,
        carries: [f64; 4],
    },
}

impl Dither {
    /// The dither state of a screen over a picture of the given width.
    fn new(settings: &Settings, inks: usize, width: usize, policy: &BudgetPolicy) -> R<Self> {
        match settings.dither {
            DitherMode::None => Ok(Self::None),
            DitherMode::Ordered => Ok(Self::Ordered(settings.dither_strength)),
            DitherMode::ErrorDiffusion => {
                let count = width
                    .checked_mul(inks)
                    .ok_or("Halftone diffusion width overflows")?;
                let mut errors = ScreenBuffer::allocate(count, policy, "diffusion rows")?;
                errors.data.resize(count, [0.0; 2]);
                Ok(Self::Diffusion {
                    width,
                    errors,
                    carries: [0.0; 4],
                })
            }
        }
    }

    /// Take the error the row below carries as the error this row carries.
    fn begin_row(&mut self) {
        if let Self::Diffusion { errors, carries, .. } = self {
            for pair in &mut errors.data {
                *pair = [pair[1], 0.0];
            }
            carries.fill(0.0);
        }
    }

    /// The tone the screen reads at a pixel, with the dithering laid over it.
    fn value(&self, index: usize, x: usize, y: usize, tone: f64) -> f64 {
        match self {
            Self::None => tone,
            Self::Ordered(strength) => tone + strength * (bayer(x, y) - 0.5),
            // The error the screen carries stays inside the share of a cell,
            // so a tone the screen cannot reach does not run away with it.
            Self::Diffusion { width, errors, carries } => {
                (tone + errors.data[index * width + x][0] + carries[index]).clamp(0.0, 1.0)
            }
        }
    }

    /// The tone the screen missed at a pixel, spread over the pixels around.
    fn residual(&mut self, index: usize, x: usize, value: f64, coverage: f64) {
        let Self::Diffusion { width, errors, carries } = self else {
            return;
        };
        let column = index * *width + x;
        let residual = value - coverage;
        carries[index] = residual * (7.0 / 16.0);
        if x > 0 {
            errors.data[column - 1][1] += residual * (3.0 / 16.0);
        }
        errors.data[column][1] += residual * (5.0 / 16.0);
        if x + 1 < *width {
            errors.data[column + 1][1] += residual * (1.0 / 16.0);
        }
    }
}

/// The paper and the ink of one pixel, laid down one over the other.
fn compose(settings: &Settings, inks: &[Ink], coverages: &[f64; 4]) -> [f64; 3] {
    let mut out = [0.0f64; 3];
    for channel in 0..3 {
        let mut value = f64::from(settings.paper[channel]) / 255.0;
        for (index, ink) in inks.iter().enumerate() {
            value *= 1.0 - coverages[index] * (1.0 - ink.reflectance[channel]);
        }
        out[channel] = value;
    }
    out
}

/// How many bands a picture of `height` rows is screened in.
///
/// Zero selects the policy default. Each band needs at least one row.
pub fn effective_workers(
    height: usize,
    requested: usize,
    policy: &crate::memory_budget::BudgetPolicy,
) -> usize {
    let workers = if requested == 0 {
        crate::memory_budget::auto_parallel_encodes(policy.mode, policy.runtime_limits().cpu_cores)
    } else {
        requested
    };
    workers.min(height.max(1))
}

/// Screen one band of a picture and report what the band measured.
fn screen_band<P: ScreenPlane>(
    plane: &mut P,
    settings: &Settings,
    inks: &[Ink],
    lattices: &[Lattice],
    report: &mut Report,
    policy: &BudgetPolicy,
) -> R<()> {
    let width = plane.width();
    let height = plane.height();
    let top = plane.row_offset();
    let mut dither = Dither::new(settings, inks.len(), width, policy)?;
    for y in 0..height {
        let row = top + y;
        dither.begin_row();
        for x in 0..width {
            let index = y * width + x;
            let (rgb, alpha) = plane.read(index);
            let tones = tones(settings, rgb);
            let mut coverages = [0.0f64; 4];
            for ink in 0..inks.len() {
                let (du, dv) = lattices[ink].local(x, row);
                let area = settings.shape.area(settings.shape.rank(du, dv));
                let value = dither.value(ink, x, row, tones[ink] * settings.intensity);
                // The shape covers the share of the cell the area names, and
                // the ink lands once the tone reaches that share. The tone
                // the screen lays down over a cell is therefore the tone of
                // the picture it read.
                let inked = value > 0.0 && area <= value;
                if inked {
                    coverages[ink] = 1.0;
                }
                dither.residual(ink, x, value, coverages[ink]);
            }
            plane.write(index, compose(settings, inks, &coverages), alpha);
            report.pixels += 1;
            if coverages.iter().any(|coverage| *coverage > 0.0) {
                report.ink_pixels += 1;
            }
            for (slot, coverage) in report.coverage.iter_mut().zip(coverages.iter()) {
                *slot += coverage;
            }
        }
    }
    Ok(())
}

/// Screen a picture in place and report what the screen measured.
///
/// The frame number turns the screen angle, so a screen that stands still
/// on one frame turns on the next.
///
/// One picture is read in one run here. A picture that can be split into
/// bands is read band by band on several workers instead.
pub fn screen<P: ScreenPlane>(plane: &mut P, settings: &Settings, frame: u64) -> R<Report> {
    let started = Instant::now();
    let (inks, lattices) = screen_setup(settings, frame);
    let mut report = Report {
        inks: inks.len(),
        ..Report::default()
    };
    let policy = crate::memory_budget::shared_system_policy();
    if plane.width() == 0 || plane.height() == 0 {
        let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        report.elapsed_ms = started.elapsed().as_millis();
        report.execution = build_cpu_receipt(
            settings,
            0,
            0,
            "generic_f64",
            elapsed_us,
            false,
            None,
            &policy,
        );
        return Ok(report);
    }
    report.workers = 1;
    screen_band(plane, settings, &inks, &lattices, &mut report, &policy)?;
    let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
    report.elapsed_ms = started.elapsed().as_millis();
    report.execution = build_cpu_receipt(
        settings,
        report.workers,
        0,
        "generic_f64",
        elapsed_us,
        false,
        None,
        &policy,
    );
    Ok(report)
}

/// The inks and the screens they are laid down through, for one frame.
fn screen_setup(settings: &Settings, frame: u64) -> (Vec<Ink>, Vec<Lattice>) {
    let inks = settings.inks(frame);
    let lattices: Vec<Lattice> = inks
        .iter()
        .map(|ink| Lattice::new(ink.angle, settings.cell_size))
        .collect();
    (inks, lattices)
}

/// Extract a readable message from a panicked worker payload.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(msg) = payload.downcast_ref::<&str>() {
        (*msg).to_owned()
    } else if let Some(msg) = payload.downcast_ref::<String>() {
        msg.clone()
    } else {
        "worker thread aborted unexpectedly".to_owned()
    }
}

/// Screen a set of band planes at once and report what the screen measured.
///
/// Every band is read by a worker of its own, so a picture that is wide
/// enough is screened on several cores at the same time. Any worker panic is
/// propagated as a scoped error after joining all workers so a partially
/// screened picture is never returned as success.
fn screen_planes<P: ScreenPlane>(
    planes: Vec<P>,
    settings: &Settings,
    inks: &[Ink],
    lattices: &[Lattice],
    policy: &BudgetPolicy,
) -> R<Report> {
    let expected_pixels: u64 = planes.iter().try_fold(0u64, |acc, plane| {
        let band_pixels = u64::try_from(
            plane
                .width()
                .checked_mul(plane.height())
                .ok_or("Picture dimensions overflow")?,
        )
        .map_err(|_| "Picture pixel count overflows")?;
        acc.checked_add(band_pixels)
            .ok_or_else(|| "Picture pixel count overflows".to_owned())
    })?;
    let mut report = Report {
        inks: inks.len(),
        ..Report::default()
    };
    let mut worker_error: Option<String> = None;
    let mut spawned_workers: usize = 0;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(planes.len());
        for (band_index, mut plane) in planes.into_iter().enumerate() {
            match std::thread::Builder::new().spawn_scoped(scope, move || {
                let mut band_report = Report {
                    inks: inks.len(),
                    ..Report::default()
                };
                screen_band(&mut plane, settings, inks, lattices, &mut band_report, policy)?;
                Ok::<_, String>(band_report)
            }) {
                Ok(handle) => {
                    spawned_workers += 1;
                    handles.push((band_index, handle));
                }
                Err(err) => {
                    if worker_error.is_none() {
                        worker_error = Some(format!(
                            "Halftone screen worker band {} could not start: {err}",
                            band_index + 1,
                        ));
                    }
                    break;
                }
            }
        }
        for (band_index, handle) in handles {
            match handle.join() {
                Ok(Ok(band_report)) => report.merge(&band_report),
                Ok(Err(err)) => {
                    worker_error.get_or_insert(err);
                }
                Err(payload) => {
                    if worker_error.is_none() {
                        worker_error = Some(format!(
                            "Halftone screen worker band {} panicked: {}",
                            band_index + 1,
                            panic_message(payload.as_ref()),
                        ));
                    }
                }
            }
        }
    });
    if let Some(error) = worker_error {
        return Err(error);
    }
    if report.pixels != expected_pixels {
        return Err(format!(
            "Halftone screen covered {} of {} pixels; refusing partial output",
            report.pixels, expected_pixels
        ));
    }
    report.workers = spawned_workers.max(1);
    Ok(report)
}

/// The rows of every band a picture is read in, distributed evenly across
/// every effective worker so the requested worker count is honoured.
fn band_plan(
    height: usize,
    workers: usize,
    policy: &crate::memory_budget::BudgetPolicy,
) -> Vec<usize> {
    if height == 0 {
        return Vec::new();
    }
    let bands = effective_workers(height, workers, policy);
    let base = height / bands;
    let extra = height % bands;
    (0..bands)
        .map(|index| base + usize::from(index < extra))
        .collect()
}

/// A picture of eight bit pixels, held as red, green, blue and alpha bytes.
struct Bytes<'a> {
    /// The pixels of the picture.
    data: &'a mut [u8],
    /// The width of the picture, in pixels.
    width: usize,
    /// The height of the picture, in pixels.
    height: usize,
    /// The row of the whole picture the band starts at.
    top: usize,
}

impl ScreenPlane for Bytes<'_> {
    fn width(&self) -> usize {
        self.width
    }

    fn height(&self) -> usize {
        self.height
    }

    fn row_offset(&self) -> usize {
        self.top
    }

    fn read(&self, index: usize) -> ([f64; 3], f64) {
        let pixel = &self.data[index * 4..index * 4 + 4];
        (
            [
                f64::from(pixel[0]) / 255.0,
                f64::from(pixel[1]) / 255.0,
                f64::from(pixel[2]) / 255.0,
            ],
            f64::from(pixel[3]) / 255.0,
        )
    }

    fn write(&mut self, index: usize, rgb: [f64; 3], alpha: f64) {
        let pixel = &mut self.data[index * 4..index * 4 + 4];
        for (channel, value) in pixel[..3].iter_mut().zip(rgb.iter()) {
            *channel = (value * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        pixel[3] = (alpha * 255.0).round().clamp(0.0, 255.0) as u8;
    }
}

/// Build kernel parameters for the runtime-dispatched SIMD halftone kernels.
fn build_kernel_params(
    settings: &Settings,
    inks: &[Ink],
    lattices: &[Lattice],
) -> disc_os_ffi::simd_kernels::HalftoneKernelParams {
    let shape = match settings.shape {
        DotShape::Circle => 0,
        DotShape::Square => 1,
        DotShape::Diamond => 2,
        DotShape::Line => 3,
        DotShape::Cross => 4,
    };
    let mut ink_reflectance = [[0.0f64; 3]; 4];
    let mut cosines = [0.0f64; 4];
    let mut sines = [0.0f64; 4];
    for (idx, (ink, lattice)) in inks.iter().zip(lattices.iter()).enumerate().take(4) {
        ink_reflectance[idx] = ink.reflectance;
        cosines[idx] = lattice.cosine;
        sines[idx] = lattice.sine;
    }
    disc_os_ffi::simd_kernels::HalftoneKernelParams {
        shape,
        is_cmyk: settings.mode == ColorMode::Cmyk,
        ordered_dither: settings.dither == DitherMode::Ordered,
        dither_strength: settings.dither_strength,
        intensity: settings.intensity,
        black_generation: settings.black_generation,
        paper: [
            f64::from(settings.paper[0]) / 255.0,
            f64::from(settings.paper[1]) / 255.0,
            f64::from(settings.paper[2]) / 255.0,
        ],
        ink_count: inks.len().min(4),
        ink_reflectance,
        cosines,
        sines,
        cell_size: f64::from(settings.cell_size),
    }
}

/// True when the environment explicitly masks GPU devices (`CUDA_VISIBLE_DEVICES=""` or `"-1"`).
fn gpu_masked_by_env() -> bool {
    std::env::var_os("CUDA_VISIBLE_DEVICES")
        .is_some_and(|value| value.is_empty() || value == "-1")
}

/// Snapshot of discovered non-CPU accelerators without probing masked GPUs.
fn discover_accelerators_snapshot() -> (Vec<disc_os_ffi::accel::Accelerator>, Vec<Value>) {
    if gpu_masked_by_env() {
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

fn memory_mode_label(policy: &BudgetPolicy) -> String {
    match policy.mode {
        crate::memory_budget::ResourceMode::Yolo => "yolo".to_owned(),
        crate::memory_budget::ResourceMode::Performance => "performance".to_owned(),
        crate::memory_budget::ResourceMode::Standard => "standard".to_owned(),
    }
}

/// Build a truthful CPU or CPU-vector SIMD execution receipt.
fn build_cpu_receipt(
    settings: &Settings,
    workers: usize,
    resident_bytes: u64,
    precision: &str,
    elapsed_us: u64,
    simd_executed: bool,
    fallback: Option<(String, String)>,
    policy: &BudgetPolicy,
) -> ExecutionReceipt {
    let (accels, discovered) = discover_accelerators_snapshot();
    let selected = if simd_executed {
        disc_os_ffi::simd_kernels::halftone_vector_backend(true)
    } else {
        "cpu_scalar"
    };
    let device_class = if selected == "cpu_scalar" {
        "cpu"
    } else {
        "cpu_vector"
    };
    let unified = policy.capacity.unified
        || cfg!(target_arch = "aarch64")
        || accels.iter().any(|a| a.unified);
    ExecutionReceipt {
        requested: settings.accelerator.key().to_owned(),
        selected: selected.to_owned(),
        device_name: format!("Host CPU ({workers} threads, {selected})"),
        device_class: device_class.to_owned(),
        cpu_isa: disc_os_ffi::simd_kernels::detected_cpu_isa()
            .into_iter()
            .map(str::to_owned)
            .collect(),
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

/// Result of attempting optional GPU/NPU luminance tone separation for eligible
/// monochrome frames.
struct DeviceLumaResult {
    luma: Vec<f32>,
    _lease: DispatchLease,
    backend: String,
    device_name: String,
    unified: bool,
    resident_bytes: u64,
    transfer_bytes: u64,
}

/// Attempt optional GPU/NPU 1x1 Rec. 709 luminance convolution for eligible
/// monochrome non-diffusion work, validating readback accuracy against the
/// deterministic reference before accepting the result. Returns `Err(reason)`
/// for truthful fallback to multicore CPU SIMD whenever hardware is disabled,
/// masked, absent, over budget, or numerically mismatched.
fn try_gpu_npu_luma(
    settings: &Settings,
    width: usize,
    height: usize,
    policy: &BudgetPolicy,
    fill_planar_rgb: impl FnOnce(&mut [f32]),
    sample_ref_luma: impl Fn(usize) -> f32,
) -> Result<DeviceLumaResult, String> {
    if matches!(settings.accelerator, AcceleratorMode::Cpu | AcceleratorMode::Simd) {
        return Err("CPU/SIMD accelerator selected".into());
    }
    if settings.mode != ColorMode::Monochrome {
        return Err("CMYK nonlinear under-color removal runs on multicore CPU SIMD".into());
    }
    if gpu_masked_by_env() {
        return Err("GPU/NPU dispatch disabled by CUDA_VISIBLE_DEVICES".into());
    }
    if width < 16 || height < 16 {
        return Err("picture dimensions below GPU/NPU tile threshold".into());
    }
    let report = match settings.accelerator {
        AcceleratorMode::Gpu => disc_os_ffi::compute::probe_gpu_only(),
        AcceleratorMode::Npu | AcceleratorMode::Auto => disc_os_ffi::compute::probe(),
        AcceleratorMode::Simd | AcceleratorMode::Cpu => unreachable!(),
    };
    let plane = width
        .checked_mul(height)
        .ok_or_else(|| "picture dimensions overflow".to_owned())?;
    let input_len = plane
        .checked_mul(3)
        .ok_or_else(|| "accelerator input tensor overflows".to_owned())?;
    let output_len = plane;
    let transfer_bytes = (input_len.saturating_add(output_len))
        .saturating_mul(std::mem::size_of::<f32>()) as u64;
    let resident_bytes = transfer_bytes.saturating_add(27 * 4);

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
        let mut dev_policy = policy.clone();
        dev_policy.capacity.accelerator_total = d
            .dedicated_bytes
            .filter(|v| *v != 0)
            .or(d.shared_bytes)
            .unwrap_or(0);
        dev_policy.mode.is_yolo() || dev_policy.accelerator_ceiling() >= resident_bytes
    }) else {
        return Err("no verified compatible GPU/NPU device within memory budget".into());
    };

    let mut input = ScreenBuffer::<f32>::allocate(input_len, policy, "accelerator luma input")?;
    input.data.resize(input_len, 0.0);
    fill_planar_rgb(&mut input.data);

    // 3x3 convolution kernel with only center tap [4] populated = exact 1x1 Rec. 709 luma.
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
    if output.len() != output_len || output.iter().any(|v| !v.is_finite()) {
        return Err("accelerator returned non-finite or short luma readback".into());
    }
    // Verify numerical equivalence against deterministic reference on sampled pixels.
    let step = (plane / 64).max(1);
    for idx in (0..plane).step_by(step) {
        if (output[idx] - sample_ref_luma(idx)).abs() > 1e-4 {
            return Err("accelerator readback diverged from deterministic reference".into());
        }
    }
    let out_bytes = (output_len * std::mem::size_of::<f32>()) as u64;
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

/// Screen a horizontal band of `Sample16` pixels using the runtime-dispatched
/// SIMD halftone kernel in stack-allocated 64-pixel tiles (zero heap allocation).
fn screen_samples_band_simd(
    samples: &mut [crate::video_filters::Sample16],
    width: usize,
    height: usize,
    row_offset: usize,
    params: &disc_os_ffi::simd_kernels::HalftoneKernelParams,
    precomputed_luma: Option<&[f32]>,
    allow_simd: bool,
) -> (disc_os_ffi::simd_kernels::HalftoneBandStats, &'static str) {
    const TILE: usize = 64;
    let mut tile = [[0u16; 4]; TILE];
    let mut stats = disc_os_ffi::simd_kernels::HalftoneBandStats::default();
    let mut backend = disc_os_ffi::simd_kernels::halftone_vector_backend(allow_simd);
    for y in 0..height {
        let row = row_offset + y;
        let row_base = y * width;
        let mut x = 0usize;
        while x < width {
            let len = (width - x).min(TILE);
            for i in 0..len {
                let s = samples[row_base + x + i];
                tile[i] = [s.r, s.g, s.b, s.a];
            }
            let luma_slice = precomputed_luma.map(|slice| &slice[row_base + x..row_base + x + len]);
            let (tile_stats, tile_backend) = disc_os_ffi::simd_kernels::halftone_screen_span_rgba16(
                &mut tile[..len],
                x,
                row,
                params,
                luma_slice,
                allow_simd,
            );
            stats.merge(&tile_stats);
            backend = tile_backend;
            for i in 0..len {
                let px = tile[i];
                let dst = &mut samples[row_base + x + i];
                dst.r = px[0];
                dst.g = px[1];
                dst.b = px[2];
                dst.a = px[3];
            }
            x += len;
        }
    }
    (stats, backend)
}

/// Screen a picture of eight bit pixels, held as red, green, blue and alpha
/// bytes, and report what the screen measured.
pub fn screen_bytes(
    rgba: &mut [u8],
    width: usize,
    height: usize,
    settings: &Settings,
    frame: u64,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<Report> {
    let started = Instant::now();
    let (inks, lattices) = screen_setup(settings, frame);
    let mut report = Report {
        inks: inks.len(),
        ..Report::default()
    };
    if width == 0 || height == 0 {
        let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        report.elapsed_ms = started.elapsed().as_millis();
        report.execution = build_cpu_receipt(
            settings,
            0,
            0,
            "rgba8_f64",
            elapsed_us,
            false,
            None,
            policy,
        );
        return Ok(report);
    }
    let expected_pixels = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow")?;
    let expected_bytes = expected_pixels
        .checked_mul(4)
        .ok_or("Picture byte count overflows")?;
    if rgba.len() < expected_bytes {
        return Err(format!(
            "Halftone RGBA buffer is short: expected {expected_bytes} bytes, got {}",
            rgba.len()
        ));
    }
    let rgba = &mut rgba[..expected_bytes];
    if settings.dither == DitherMode::ErrorDiffusion {
        // The tone the screen misses travels along the row and into the row
        // below it, so the picture is read in one run.
        report.workers = 1;
        let mut plane = Bytes {
            data: rgba,
            width,
            height,
            top: 0,
        };
        screen_band(&mut plane, settings, &inks, &lattices, &mut report, policy)?;
        let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        report.elapsed_ms = started.elapsed().as_millis();
        let fallback = if settings.accelerator != AcceleratorMode::Cpu {
            Some((
                settings.accelerator.key().to_owned(),
                "Floyd-Steinberg error diffusion is inherently sequential across pixel rows; running deterministic CPU scalar path".to_owned(),
            ))
        } else {
            None
        };
        let diffusion_bytes = (width.saturating_mul(inks.len()).saturating_mul(16)) as u64;
        report.execution = build_cpu_receipt(
            settings,
            1,
            (expected_bytes as u64).saturating_add(diffusion_bytes),
            "rgba8_f64",
            elapsed_us,
            false,
            fallback,
            policy,
        );
        return Ok(report);
    }

    let allow_simd = settings.accelerator != AcceleratorMode::Cpu;
    let params = build_kernel_params(settings, &inks, &lattices);
    let mut device_luma: Option<DeviceLumaResult> = None;
    let mut fallback: Option<(String, String)> = None;
    if matches!(
        settings.accelerator,
        AcceleratorMode::Auto | AcceleratorMode::Gpu | AcceleratorMode::Npu
    ) {
        match try_gpu_npu_luma(
            settings,
            width,
            height,
            policy,
            |buf| {
                for ch in 0..3 {
                    let base = ch * expected_pixels;
                    for px in 0..expected_pixels {
                        buf[base + px] = f32::from(rgba[px * 4 + ch]) / 255.0;
                    }
                }
            },
            |idx| {
                let off = idx * 4;
                0.2126 * (f32::from(rgba[off]) / 255.0)
                    + 0.7152 * (f32::from(rgba[off + 1]) / 255.0)
                    + 0.0722 * (f32::from(rgba[off + 2]) / 255.0)
            },
        ) {
            Ok(res) => device_luma = Some(res),
            Err(reason) => {
                if matches!(settings.accelerator, AcceleratorMode::Gpu | AcceleratorMode::Npu) {
                    fallback = Some((settings.accelerator.key().to_owned(), reason));
                }
            }
        }
    }

    let luma_ref = device_luma.as_ref().map(|d| d.luma.as_slice());
    let plan = band_plan(height, settings.workers, policy);
    if plan.len() == 1 {
        report.workers = 1;
        let (stats, _) = disc_os_ffi::simd_kernels::halftone_screen_band_rgba8(
            rgba, width, height, 0, &params, luma_ref, allow_simd,
        );
        report.pixels = stats.pixels;
        report.ink_pixels = stats.ink_pixels;
        report.coverage = stats.coverage;
    } else {
        let row_stride = width * 4;
        let mut rest = rgba;
        let mut top = 0usize;
        let mut bands = Vec::with_capacity(plan.len());
        for band_rows in plan {
            let (data, tail) = rest.split_at_mut(band_rows * row_stride);
            rest = tail;
            let band_luma = luma_ref.map(|s| &s[top * width..(top + band_rows) * width]);
            bands.push((data, band_rows, top, band_luma));
            top += band_rows;
        }
        let mut worker_error: Option<String> = None;
        let mut spawned_workers: usize = 0;
        let mut total_stats = disc_os_ffi::simd_kernels::HalftoneBandStats::default();
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(bands.len());
            for (band_index, (data, band_rows, band_top, band_luma)) in bands.into_iter().enumerate()
            {
                match std::thread::Builder::new().spawn_scoped(scope, move || {
                    disc_os_ffi::simd_kernels::halftone_screen_band_rgba8(
                        data, width, band_rows, band_top, &params, band_luma, allow_simd,
                    )
                }) {
                    Ok(handle) => {
                        spawned_workers += 1;
                        handles.push((band_index, handle));
                    }
                    Err(err) => {
                        if worker_error.is_none() {
                            worker_error = Some(format!(
                                "Halftone screen worker band {} could not start: {err}",
                                band_index + 1,
                            ));
                        }
                        break;
                    }
                }
            }
            for (band_index, handle) in handles {
                match handle.join() {
                    Ok((band_stats, _)) => total_stats.merge(&band_stats),
                    Err(payload) => {
                        if worker_error.is_none() {
                            worker_error = Some(format!(
                                "Halftone screen worker band {} panicked: {}",
                                band_index + 1,
                                panic_message(payload.as_ref()),
                            ));
                        }
                    }
                }
            }
        });
        if let Some(err) = worker_error {
            return Err(err);
        }
        if total_stats.pixels != expected_pixels as u64 {
            return Err(format!(
                "Halftone screen covered {} of {} pixels; refusing partial output",
                total_stats.pixels, expected_pixels
            ));
        }
        report.pixels = total_stats.pixels;
        report.ink_pixels = total_stats.ink_pixels;
        report.coverage = total_stats.coverage;
        report.workers = spawned_workers.max(1);
    }

    let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
    report.elapsed_ms = started.elapsed().as_millis();
    if let Some(dev) = device_luma {
        let (_, discovered) = discover_accelerators_snapshot();
        report.execution = ExecutionReceipt {
            requested: settings.accelerator.key().to_owned(),
            selected: dev.backend.clone(),
            device_name: dev.device_name,
            device_class: dev.backend,
            cpu_isa: disc_os_ffi::simd_kernels::detected_cpu_isa()
                .into_iter()
                .map(str::to_owned)
                .collect(),
            workers: report.workers,
            unified_memory: dev.unified,
            resident_bytes: (expected_bytes as u64).saturating_add(dev.resident_bytes),
            transfer_bytes: dev.transfer_bytes,
            memory_mode: memory_mode_label(policy),
            precision: "rgba8_f64".to_owned(),
            elapsed_us,
            fallback: None,
            discovered_accelerators: discovered,
        };
    } else {
        report.execution = build_cpu_receipt(
            settings,
            report.workers,
            expected_bytes as u64,
            "rgba8_f64",
            elapsed_us,
            allow_simd,
            fallback,
            policy,
        );
    }
    Ok(report)
}

/// A picture of sixteen bit pixels.
struct Samples<'a> {
    /// The pixels of the picture.
    data: &'a mut [crate::video_filters::Sample16],
    /// The width of the picture, in pixels.
    width: usize,
    /// The height of the picture, in pixels.
    height: usize,
    /// The row of the whole picture the band starts at.
    top: usize,
}

impl ScreenPlane for Samples<'_> {
    fn width(&self) -> usize {
        self.width
    }

    fn height(&self) -> usize {
        self.height
    }

    fn row_offset(&self) -> usize {
        self.top
    }

    fn read(&self, index: usize) -> ([f64; 3], f64) {
        let pixel = self.data[index];
        (
            [
                f64::from(pixel.r) / 65535.0,
                f64::from(pixel.g) / 65535.0,
                f64::from(pixel.b) / 65535.0,
            ],
            f64::from(pixel.a) / 65535.0,
        )
    }

    fn write(&mut self, index: usize, rgb: [f64; 3], alpha: f64) {
        let pixel = &mut self.data[index];
        pixel.r = (rgb[0] * 65535.0).round().clamp(0.0, 65535.0) as u16;
        pixel.g = (rgb[1] * 65535.0).round().clamp(0.0, 65535.0) as u16;
        pixel.b = (rgb[2] * 65535.0).round().clamp(0.0, 65535.0) as u16;
        pixel.a = (alpha * 65535.0).round().clamp(0.0, 65535.0) as u16;
    }
}

/// Screen a picture of sixteen bit pixels and report what the screen
/// measured.
pub fn screen_samples(
    samples: &mut [crate::video_filters::Sample16],
    width: usize,
    height: usize,
    settings: &Settings,
    frame: u64,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<Report> {
    let started = Instant::now();
    let (inks, lattices) = screen_setup(settings, frame);
    let mut report = Report {
        inks: inks.len(),
        ..Report::default()
    };
    if width == 0 || height == 0 {
        let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        report.elapsed_ms = started.elapsed().as_millis();
        report.execution = build_cpu_receipt(
            settings,
            0,
            0,
            "rgba16_f64",
            elapsed_us,
            false,
            None,
            policy,
        );
        return Ok(report);
    }
    let expected_pixels = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow")?;
    if samples.len() < expected_pixels {
        return Err(format!(
            "Halftone 16-bit sample buffer is short: expected {expected_pixels} pixels, got {}",
            samples.len()
        ));
    }
    let samples = &mut samples[..expected_pixels];
    let sample_bytes = (expected_pixels
        .saturating_mul(std::mem::size_of::<crate::video_filters::Sample16>()))
        as u64;
    if settings.dither == DitherMode::ErrorDiffusion {
        report.workers = 1;
        let mut plane = Samples {
            data: samples,
            width,
            height,
            top: 0,
        };
        screen_band(&mut plane, settings, &inks, &lattices, &mut report, policy)?;
        let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        report.elapsed_ms = started.elapsed().as_millis();
        let fallback = if settings.accelerator != AcceleratorMode::Cpu {
            Some((
                settings.accelerator.key().to_owned(),
                "Floyd-Steinberg error diffusion is inherently sequential across pixel rows; running deterministic CPU scalar path".to_owned(),
            ))
        } else {
            None
        };
        let diffusion_bytes = (width.saturating_mul(inks.len()).saturating_mul(16)) as u64;
        report.execution = build_cpu_receipt(
            settings,
            1,
            sample_bytes.saturating_add(diffusion_bytes),
            "rgba16_f64",
            elapsed_us,
            false,
            fallback,
            policy,
        );
        return Ok(report);
    }

    let allow_simd = settings.accelerator != AcceleratorMode::Cpu;
    let params = build_kernel_params(settings, &inks, &lattices);
    let mut device_luma: Option<DeviceLumaResult> = None;
    let mut fallback: Option<(String, String)> = None;
    if matches!(
        settings.accelerator,
        AcceleratorMode::Auto | AcceleratorMode::Gpu | AcceleratorMode::Npu
    ) {
        match try_gpu_npu_luma(
            settings,
            width,
            height,
            policy,
            |buf| {
                for px in 0..expected_pixels {
                    let s = samples[px];
                    buf[px] = f32::from(s.r) / 65535.0;
                    buf[expected_pixels + px] = f32::from(s.g) / 65535.0;
                    buf[expected_pixels * 2 + px] = f32::from(s.b) / 65535.0;
                }
            },
            |idx| {
                let s = samples[idx];
                0.2126 * (f32::from(s.r) / 65535.0)
                    + 0.7152 * (f32::from(s.g) / 65535.0)
                    + 0.0722 * (f32::from(s.b) / 65535.0)
            },
        ) {
            Ok(res) => device_luma = Some(res),
            Err(reason) => {
                if matches!(settings.accelerator, AcceleratorMode::Gpu | AcceleratorMode::Npu) {
                    fallback = Some((settings.accelerator.key().to_owned(), reason));
                }
            }
        }
    }

    let luma_ref = device_luma.as_ref().map(|d| d.luma.as_slice());
    let plan = band_plan(height, settings.workers, policy);
    if plan.len() == 1 {
        report.workers = 1;
        let (stats, _) = screen_samples_band_simd(
            samples, width, height, 0, &params, luma_ref, allow_simd,
        );
        report.pixels = stats.pixels;
        report.ink_pixels = stats.ink_pixels;
        report.coverage = stats.coverage;
    } else {
        let mut rest = samples;
        let mut top = 0usize;
        let mut bands = Vec::with_capacity(plan.len());
        for band_rows in plan {
            let (data, tail) = rest.split_at_mut(band_rows * width);
            rest = tail;
            let band_luma = luma_ref.map(|s| &s[top * width..(top + band_rows) * width]);
            bands.push((data, band_rows, top, band_luma));
            top += band_rows;
        }
        let mut worker_error: Option<String> = None;
        let mut spawned_workers: usize = 0;
        let mut total_stats = disc_os_ffi::simd_kernels::HalftoneBandStats::default();
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(bands.len());
            for (band_index, (data, band_rows, band_top, band_luma)) in bands.into_iter().enumerate()
            {
                match std::thread::Builder::new().spawn_scoped(scope, move || {
                    screen_samples_band_simd(
                        data, width, band_rows, band_top, &params, band_luma, allow_simd,
                    )
                }) {
                    Ok(handle) => {
                        spawned_workers += 1;
                        handles.push((band_index, handle));
                    }
                    Err(err) => {
                        if worker_error.is_none() {
                            worker_error = Some(format!(
                                "Halftone screen worker band {} could not start: {err}",
                                band_index + 1,
                            ));
                        }
                        break;
                    }
                }
            }
            for (band_index, handle) in handles {
                match handle.join() {
                    Ok((band_stats, _)) => total_stats.merge(&band_stats),
                    Err(payload) => {
                        if worker_error.is_none() {
                            worker_error = Some(format!(
                                "Halftone screen worker band {} panicked: {}",
                                band_index + 1,
                                panic_message(payload.as_ref()),
                            ));
                        }
                    }
                }
            }
        });
        if let Some(err) = worker_error {
            return Err(err);
        }
        if total_stats.pixels != expected_pixels as u64 {
            return Err(format!(
                "Halftone screen covered {} of {} pixels; refusing partial output",
                total_stats.pixels, expected_pixels
            ));
        }
        report.pixels = total_stats.pixels;
        report.ink_pixels = total_stats.ink_pixels;
        report.coverage = total_stats.coverage;
        report.workers = spawned_workers.max(1);
    }

    let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
    report.elapsed_ms = started.elapsed().as_millis();
    if let Some(dev) = device_luma {
        let (_, discovered) = discover_accelerators_snapshot();
        report.execution = ExecutionReceipt {
            requested: settings.accelerator.key().to_owned(),
            selected: dev.backend.clone(),
            device_name: dev.device_name,
            device_class: dev.backend,
            cpu_isa: disc_os_ffi::simd_kernels::detected_cpu_isa()
                .into_iter()
                .map(str::to_owned)
                .collect(),
            workers: report.workers,
            unified_memory: dev.unified,
            resident_bytes: sample_bytes.saturating_add(dev.resident_bytes),
            transfer_bytes: dev.transfer_bytes,
            memory_mode: memory_mode_label(policy),
            precision: "rgba16_f64".to_owned(),
            elapsed_us,
            fallback: None,
            discovered_accelerators: discovered,
        };
    } else {
        report.execution = build_cpu_receipt(
            settings,
            report.workers,
            sample_bytes,
            "rgba16_f64",
            elapsed_us,
            allow_simd,
            fallback,
            policy,
        );
    }
    Ok(report)
}

