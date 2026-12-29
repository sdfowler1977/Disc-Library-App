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
        settings.dither_strength =
            number_field(request, "dither_strength", settings.dither_strength)?;
        settings.intensity = number_field(request, "intensity", settings.intensity)?;
        settings.black_generation =
            number_field(request, "black_generation", settings.black_generation)?;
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
            let black = (cyan.min(magenta).min(yellow) * settings.black_generation).clamp(0.0, 1.0);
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
        if let Self::Diffusion {
            errors, carries, ..
        } = self
        {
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
            Self::Diffusion {
                width,
                errors,
                carries,
            } => (tone + errors.data[index * width + x][0] + carries[index]).clamp(0.0, 1.0),
        }
    }

    /// The tone the screen missed at a pixel, spread over the pixels around.
    fn residual(&mut self, index: usize, x: usize, value: f64, coverage: f64) {
        let Self::Diffusion {
            width,
            errors,
            carries,
        } = self
        else {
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
                screen_band(
                    &mut plane,
                    settings,
                    inks,
                    lattices,
                    &mut band_report,
                    policy,
                )?;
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
    std::env::var_os("CUDA_VISIBLE_DEVICES").is_some_and(|value| value.is_empty() || value == "-1")
}

/// Snapshot of discovered non-CPU accelerators without probing masked GPUs.
fn discover_accelerators_snapshot() -> (Vec<disc_os_ffi::accel::Accelerator>, Vec<Value>) {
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
    if matches!(
        settings.accelerator,
        AcceleratorMode::Cpu | AcceleratorMode::Simd
    ) {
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
    let transfer_bytes =
        (input_len.saturating_add(output_len)).saturating_mul(std::mem::size_of::<f32>()) as u64;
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
        report.execution =
            build_cpu_receipt(settings, 0, 0, "rgba8_f64", elapsed_us, false, None, policy);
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
                if matches!(
                    settings.accelerator,
                    AcceleratorMode::Gpu | AcceleratorMode::Npu
                ) {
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
            for (band_index, (data, band_rows, band_top, band_luma)) in
                bands.into_iter().enumerate()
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
                if matches!(
                    settings.accelerator,
                    AcceleratorMode::Gpu | AcceleratorMode::Npu
                ) {
                    fallback = Some((settings.accelerator.key().to_owned(), reason));
                }
            }
        }
    }

    let luma_ref = device_luma.as_ref().map(|d| d.luma.as_slice());
    let plan = band_plan(height, settings.workers, policy);
    if plan.len() == 1 {
        report.workers = 1;
        let (stats, _) =
            screen_samples_band_simd(samples, width, height, 0, &params, luma_ref, allow_simd);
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
            for (band_index, (data, band_rows, band_top, band_luma)) in
                bands.into_iter().enumerate()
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A picture of one flat grey, as red, green, blue and alpha bytes.
    fn flat_picture(width: usize, height: usize, level: u8) -> Vec<u8> {
        let mut out = Vec::with_capacity(width * height * 4);
        for _ in 0..width * height {
            out.extend_from_slice(&[level, level, level, 255]);
        }
        out
    }

    /// The share of the ink a screen laid down over the pixels it covered.
    fn coverage(report: &Report, ink: usize) -> f64 {
        report.coverage[ink] / report.pixels.max(1) as f64
    }

    /// The resource policy the screen reads its worker bound from.
    fn policy() -> crate::memory_budget::BudgetPolicy {
        crate::memory_budget::shared_system_policy()
    }

    #[test]
    fn the_ink_share_follows_the_tone() {
        for level in [0u8, 64, 128, 191, 255] {
            let expected_ink = 1.0 - f64::from(level) / 255.0;
            let settings = Settings::from_json(&json!({"cell_size": 4})).expect("settings");
            let mut picture = flat_picture(32, 32, level);
            let report =
                screen_bytes(&mut picture, 32, 32, &settings, 0, &policy()).expect("screen");
            let share = coverage(&report, 0);
            assert!(
                (share - expected_ink).abs() < 0.06,
                "level {level} laid down {share} of ink for an expected ink share of {expected_ink}"
            );
        }
    }

    #[test]
    fn every_dot_shape_covers_its_share_of_the_cell() {
        for shape in DOT_SHAPES {
            let settings =
                Settings::from_json(&json!({"cell_size": 8, "shape": shape})).expect("settings");
            let mut picture = flat_picture(32, 32, 128);
            let report =
                screen_bytes(&mut picture, 32, 32, &settings, 0, &policy()).expect("screen");
            let share = coverage(&report, 0);
            assert!(
                (share - 0.5).abs() < 0.08,
                "the {shape} screen laid down {share} of ink for a tone of one half"
            );
        }
    }

    #[test]
    fn a_full_tone_inks_the_whole_cell_and_an_empty_tone_inks_none() {
        for shape in DOT_SHAPES {
            let settings =
                Settings::from_json(&json!({"cell_size": 6, "shape": shape})).expect("settings");
            let mut black = flat_picture(24, 24, 0);
            let report = screen_bytes(&mut black, 24, 24, &settings, 0, &policy()).expect("screen");
            assert_eq!(
                report.ink_pixels, report.pixels,
                "the {shape} screen left paper on black"
            );
            assert!(
                black.chunks_exact(4).all(|px| px == [0, 0, 0, 255]),
                "the {shape} screen did not render black as solid black ink"
            );
            let mut white = flat_picture(24, 24, 255);
            let report = screen_bytes(&mut white, 24, 24, &settings, 0, &policy()).expect("screen");
            assert_eq!(report.ink_pixels, 0, "the {shape} screen laid ink on white");
            assert!(
                white.chunks_exact(4).all(|px| px == [255, 255, 255, 255]),
                "the {shape} screen did not render white as clean paper"
            );
        }
    }

    #[test]
    fn monochrome_preserves_black_and_white_without_inversion() {
        let settings = Settings::from_json(&json!({"cell_size": 4})).expect("settings");
        let mut dark = flat_picture(32, 32, 64);
        let mut light = flat_picture(32, 32, 191);
        let dark_report = screen_bytes(&mut dark, 32, 32, &settings, 0, &policy()).expect("dark");
        let light_report =
            screen_bytes(&mut light, 32, 32, &settings, 0, &policy()).expect("light");
        assert!(
            dark_report.ink_pixels > light_report.ink_pixels,
            "dark grey must receive more black ink than light grey ({} vs {})",
            dark_report.ink_pixels,
            light_report.ink_pixels
        );
        let mean_luma = |rgba: &[u8]| -> f64 {
            let sum: f64 = rgba
                .chunks_exact(4)
                .map(|px| f64::from(px[0]) / 255.0)
                .sum();
            sum / (rgba.len() / 4) as f64
        };
        assert!(
            mean_luma(&dark) < mean_luma(&light),
            "dark grey output must remain darker than light grey output"
        );
    }

    #[test]
    fn cmyk_black_generation_reproduces_mixed_colors_accurately() {
        let cases = [
            [0.2, 0.4, 0.6],
            [0.15, 0.55, 0.35],
            [0.8, 0.3, 0.2],
            [0.5, 0.5, 0.5],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        ];
        for bg in [0.0, 0.5, 1.0] {
            let settings = Settings::from_json(&json!({
                "mode": "cmyk",
                "black_generation": bg,
                "cell_size": 8,
                "angle": 10.0,
            }))
            .expect("settings");
            let inks = settings.inks(0);
            for rgb in cases {
                let separated = tones(&settings, rgb);
                let reproduced = compose(&settings, &inks, &separated);
                for ch in 0..3 {
                    assert!(
                        (reproduced[ch] - rgb[ch]).abs() < 1e-9,
                        "CMYK continuous model mismatch for rgb={rgb:?} bg={bg} ch={ch}: got {} expected {}",
                        reproduced[ch],
                        rgb[ch]
                    );
                }
            }

            // Spatial average of a real screened picture of RGB (0.2, 0.4, 0.6)
            // must reproduce (0.2, 0.4, 0.6) rather than shifting toward (0.36, 0.48, 0.6).
            let width = 96usize;
            let height = 96usize;
            let mut picture = Vec::with_capacity(width * height * 4);
            for _ in 0..width * height {
                picture.extend_from_slice(&[51, 102, 153, 255]);
            }
            screen_bytes(&mut picture, width, height, &settings, 0, &policy())
                .expect("cmyk screen");
            let count = (width * height) as f64;
            let mut mean = [0.0f64; 3];
            for px in picture.chunks_exact(4) {
                mean[0] += f64::from(px[0]) / 255.0;
                mean[1] += f64::from(px[1]) / 255.0;
                mean[2] += f64::from(px[2]) / 255.0;
            }
            for ch in 0..3 {
                mean[ch] /= count;
            }
            let target = [0.2, 0.4, 0.6];
            for ch in 0..3 {
                assert!(
                    (mean[ch] - target[ch]).abs() < 0.04,
                    "CMYK screened average shifted for bg={bg} ch={ch}: got {:.4} expected {:.4}",
                    mean[ch],
                    target[ch]
                );
            }
        }
    }

    #[test]
    fn straight_alpha_applies_partial_alpha_once() {
        let settings = Settings::from_json(&json!({
            "cell_size": 4,
            "angle": 0.0,
            "shape": "circle",
            "mode": "monochrome",
            "dither": "none",
            "ink": "#000000",
            "paper": "#ffffff",
        }))
        .expect("settings");

        // 8-bit straight-alpha black pixel with alpha=128 stays solid black ink
        // [0, 0, 0] with alpha=128 preserved verbatim, so compositing over white
        // applies alpha once (127) rather than twice (191).
        let mut rgba = vec![0, 0, 0, 128, 255, 255, 255, 128];
        screen_bytes(&mut rgba, 2, 1, &settings, 0, &policy()).expect("screen 8-bit alpha");
        assert_eq!(&rgba[0..4], &[0, 0, 0, 128]);
        assert_eq!(&rgba[4..8], &[255, 255, 255, 128]);
        let a8 = f64::from(rgba[3]) / 255.0;
        let composited_over_white = (a8 * f64::from(rgba[0]) + (1.0 - a8) * 255.0).round() as u8;
        assert_eq!(composited_over_white, 127);

        // 16-bit straight-alpha preserves verbatim alpha=40123 and writes unblended
        // straight-alpha RGB so compositing over white applies alpha once (25412).
        let alpha16 = 40123u16;
        let mut samples = vec![
            crate::video_filters::Sample16 {
                r: 0,
                g: 0,
                b: 0,
                a: alpha16,
            },
            crate::video_filters::Sample16 {
                r: 65535,
                g: 65535,
                b: 65535,
                a: alpha16,
            },
        ];
        screen_samples(&mut samples, 2, 1, &settings, 0, &policy()).expect("screen 16-bit alpha");
        assert_eq!(
            [samples[0].r, samples[0].g, samples[0].b, samples[0].a],
            [0, 0, 0, alpha16]
        );
        assert_eq!(
            [samples[1].r, samples[1].g, samples[1].b, samples[1].a],
            [65535, 65535, 65535, alpha16]
        );
        let a16 = f64::from(samples[0].a) / 65535.0;
        let comp16 = (a16 * f64::from(samples[0].r) + (1.0 - a16) * 65535.0).round() as u16;
        assert_eq!(comp16, 65535 - alpha16);
    }

    #[test]
    fn band_plan_distributes_rows_evenly_across_requested_workers() {
        let yolo = crate::memory_budget::BudgetPolicy::new(
            crate::memory_budget::ResourceMode::Yolo,
            crate::memory_budget::measure_cached(),
        );
        let plan = band_plan(128, 96, &yolo);
        assert_eq!(plan.len(), 96);
        assert_eq!(plan.iter().sum::<usize>(), 128);
        assert_eq!(plan.iter().filter(|&&rows| rows == 2).count(), 32);
        assert_eq!(plan.iter().filter(|&&rows| rows == 1).count(), 64);

        assert_eq!(band_plan(29, 4, &yolo), vec![8, 7, 7, 7]);
        assert_eq!(band_plan(4, 96, &yolo), vec![1, 1, 1, 1]);
        assert!(band_plan(0, 96, &yolo).is_empty());
    }

    #[test]
    fn diffusion_respects_the_supplied_policy_before_changing_pixels() {
        let mut limited = policy();
        limited.mode = crate::memory_budget::ResourceMode::Standard;
        // Just short of two rows of four f64 separations.
        limited.ceiling = crate::memory_budget::Ceiling::Bytes(64 * 4 * 2 * 8 - 1);
        let mut settings = Settings {
            mode: ColorMode::Cmyk,
            dither: DitherMode::ErrorDiffusion,
            workers: 1,
            ..Settings::default()
        };
        let original = flat_picture(64, 2, 128);
        let mut rgba = original.clone();
        let err = screen_bytes(&mut rgba, 64, 2, &settings, 0, &limited)
            .expect_err("diffusion rows must fit the caller's policy");
        assert!(err.contains("diffusion") && err.contains("4096"), "{err}");
        assert_eq!(rgba, original);

        let pixel = crate::video_filters::Sample16::default();
        let mut samples = vec![pixel; 128];
        let err = screen_samples(&mut samples, 64, 2, &settings, 0, &limited)
            .expect_err("the same budget applies at 16 bits");
        assert!(err.contains("diffusion"), "{err}");
        assert_eq!(samples, vec![pixel; 128]);

        for mode in [DitherMode::None, DitherMode::Ordered] {
            settings.dither = mode;
            let report = screen_bytes(&mut rgba, 64, 2, &settings, 0, &limited).unwrap();
            assert_eq!(report.pixels, 128);
        }
    }

    #[test]
    fn oversized_buffers_fail_locally_and_stateless_screens_need_no_rows() {
        let active = policy();
        let mut settings = Settings::default();
        for mode in [DitherMode::None, DitherMode::Ordered] {
            settings.dither = mode;
            Dither::new(&settings, 4, usize::MAX, &active).unwrap();
        }
        settings.dither = DitherMode::ErrorDiffusion;
        let err = Dither::new(&settings, 4, usize::MAX, &active)
            .err()
            .unwrap();
        assert!(
            err.contains("diffusion") && err.contains("overflows"),
            "{err}"
        );
        let err = ScreenBuffer::<crate::video_filters::Sample16>::allocate(
            usize::MAX,
            &active,
            "preview samples",
        )
        .err()
        .unwrap();
        assert!(
            err.contains("preview samples") && err.contains("overflows"),
            "{err}"
        );
    }

    #[test]
    fn explicit_workers_override_automatic_policy_in_every_mode() {
        use crate::memory_budget::ResourceMode;
        let mut active = policy();
        let cores = active.runtime_limits().cpu_cores;
        for mode in [
            ResourceMode::Standard,
            ResourceMode::Performance,
            ResourceMode::Yolo,
        ] {
            active.mode = mode;
            assert_eq!(effective_workers(cores + 10, cores + 1, &active), cores + 1);
        }
        assert_eq!(effective_workers(cores + 10, 0, &active), cores);
    }

    #[test]
    fn the_colour_mode_separates_the_picture() {
        let settings = Settings::from_json(&json!({"mode": "monochrome"})).expect("settings");
        let mut picture = flat_picture(16, 16, 128);
        let report = screen_bytes(&mut picture, 16, 16, &settings, 0, &policy()).expect("screen");
        assert_eq!(report.inks, 1);
        assert_eq!(settings.mode.inks(), &["ink"]);
        assert_eq!(report.to_json(&settings)["inks"][0]["name"], "ink");

        let settings = Settings::from_json(&json!({"mode": "cmyk"})).expect("settings");
        let mut picture = flat_picture(16, 16, 128);
        let report = screen_bytes(&mut picture, 16, 16, &settings, 0, &policy()).expect("screen");
        assert_eq!(report.inks, 4);
        assert_eq!(
            settings.mode.inks(),
            &["cyan", "magenta", "yellow", "black"]
        );
        let receipt = report.to_json(&settings);
        for (index, name) in ["cyan", "magenta", "yellow", "black"].iter().enumerate() {
            assert_eq!(receipt["inks"][index]["name"], *name);
        }
    }

    #[test]
    fn the_process_inks_sit_at_their_own_angles() {
        let settings =
            Settings::from_json(&json!({"mode": "cmyk", "angle": 0.0})).expect("settings");
        let inks = settings.inks(0);
        let angles: Vec<f64> = inks.iter().map(|ink| ink.angle).collect();
        assert_eq!(angles, vec![15.0, 75.0, 0.0, 45.0]);
    }

    #[test]
    fn every_dither_mode_inks_the_picture() {
        for dither in DITHER_MODES {
            let settings =
                Settings::from_json(&json!({"cell_size": 4, "dither": dither})).expect("settings");
            let mut picture = flat_picture(32, 32, 128);
            let report =
                screen_bytes(&mut picture, 32, 32, &settings, 0, &policy()).expect("screen");
            assert!(report.ink_pixels > 0, "the {dither} screen laid no ink");
            let share = coverage(&report, 0);
            assert!(
                (share - 0.5).abs() < 0.12,
                "the {dither} screen laid down {share} of ink for a tone of one half"
            );
        }
    }

    #[test]
    fn the_error_diffusion_screen_reads_the_picture_in_one_run() {
        let settings = Settings::from_json(&json!({
            "cell_size": 4,
            "dither": "error_diffusion",
            "workers": 8,
        }))
        .expect("settings");
        let mut picture = flat_picture(32, 32, 128);
        let report = screen_bytes(&mut picture, 32, 32, &settings, 0, &policy()).expect("screen");
        assert_eq!(report.workers, 1);
    }

    #[test]
    fn the_screen_turns_with_the_frame() {
        let settings =
            Settings::from_json(&json!({"cell_size": 6, "angle_step": 5.0})).expect("settings");
        let mut first = flat_picture(24, 24, 128);
        let mut second = flat_picture(24, 24, 128);
        screen_bytes(&mut first, 24, 24, &settings, 0, &policy()).expect("screen");
        screen_bytes(&mut second, 24, 24, &settings, 1, &policy()).expect("screen");
        assert_ne!(first, second, "the screen stood still on the second frame");
    }

    #[test]
    fn a_still_screen_keeps_the_picture_the_same() {
        let settings = Settings::from_json(&json!({"cell_size": 6})).expect("settings");
        let mut first = flat_picture(24, 24, 128);
        let mut second = flat_picture(24, 24, 128);
        screen_bytes(&mut first, 24, 24, &settings, 3, &policy()).expect("screen");
        screen_bytes(&mut second, 24, 24, &settings, 3, &policy()).expect("screen");
        assert_eq!(first, second);
    }

    #[test]
    fn the_workers_do_not_change_the_picture() {
        let one = Settings::from_json(&json!({"cell_size": 5, "workers": 1})).expect("settings");
        let many = Settings::from_json(&json!({"cell_size": 5, "workers": 4})).expect("settings");
        let mut first = flat_picture(37, 29, 128);
        let mut second = flat_picture(37, 29, 128);
        let one_report = screen_bytes(&mut first, 37, 29, &one, 0, &policy()).expect("screen");
        let many_report = screen_bytes(&mut second, 37, 29, &many, 0, &policy()).expect("screen");
        assert_eq!(
            first, second,
            "the bands did not read the picture the same way"
        );
        assert_eq!(one_report.ink_pixels, many_report.ink_pixels);
        assert!(
            many_report.workers > 1,
            "the picture was not read on several workers"
        );
    }

    #[test]
    fn a_worker_panic_returns_a_scoped_error_instead_of_a_partial_report() {
        struct PanicBandPlane {
            width: usize,
            height: usize,
            top: usize,
            should_panic: bool,
            pixels: Vec<([f64; 3], f64)>,
        }

        impl ScreenPlane for PanicBandPlane {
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
                if self.should_panic {
                    panic!("injected halftone band panic");
                }
                self.pixels[index]
            }
            fn write(&mut self, index: usize, rgb: [f64; 3], alpha: f64) {
                self.pixels[index] = (rgb, alpha);
            }
        }

        let settings = Settings::from_json(&json!({"cell_size": 4})).expect("settings");
        let (inks, lattices) = screen_setup(&settings, 0);
        let planes = vec![
            PanicBandPlane {
                width: 8,
                height: 4,
                top: 0,
                should_panic: false,
                pixels: vec![([0.5, 0.5, 0.5], 1.0); 32],
            },
            PanicBandPlane {
                width: 8,
                height: 4,
                top: 4,
                should_panic: true,
                pixels: vec![([0.5, 0.5, 0.5], 1.0); 32],
            },
        ];

        let err = screen_planes(planes, &settings, &inks, &lattices, &policy())
            .expect_err("a panicked worker band must not return a partial report");
        assert!(
            err.contains("panicked") && err.contains("injected halftone band panic"),
            "unexpected worker panic error: {err}"
        );

        // Subsequent screening remains healthy after the scoped failure.
        let mut picture = flat_picture(16, 16, 128);
        let ok = screen_bytes(&mut picture, 16, 16, &settings, 0, &policy())
            .expect("subsequent screen succeeds after scoped worker failure");
        assert_eq!(ok.pixels, 256);
    }

    #[test]
    fn cell_size_and_workers_above_64_are_accepted() {
        let settings = Settings::from_json(&json!({
            "cell_size": 128,
            "workers": 96,
        }))
        .expect("cell_size and workers above 64 must be accepted");
        assert_eq!(settings.cell_size, 128);
        assert_eq!(settings.workers, 96);
        validate_defaults(&json!({"cell_size": 256, "workers": 128}))
            .expect("defaults above 64 must validate");

        let yolo = crate::memory_budget::BudgetPolicy::new(
            crate::memory_budget::ResourceMode::Yolo,
            crate::memory_budget::measure_cached(),
        );
        assert_eq!(effective_workers(128, 96, &yolo), 96);
        let plan = band_plan(128, 96, &yolo);
        assert_eq!(plan.len(), 96);
        assert_eq!(plan.iter().sum::<usize>(), 128);

        let one = Settings::from_json(&json!({"cell_size": 96, "workers": 1})).expect("settings");
        let many = Settings::from_json(&json!({"cell_size": 96, "workers": 96})).expect("settings");
        let mut single = flat_picture(16, 128, 128);
        let mut parallel = flat_picture(16, 128, 128);
        let one_report = screen_bytes(&mut single, 16, 128, &one, 0, &yolo).expect("single");
        let many_report = screen_bytes(&mut parallel, 16, 128, &many, 0, &yolo).expect("parallel");
        assert_eq!(single, parallel);
        assert_eq!(one_report.pixels, 16 * 128);
        assert_eq!(many_report.pixels, 16 * 128);
        assert_eq!(one_report.ink_pixels, many_report.ink_pixels);
        assert_eq!(many_report.workers, 96);

        let mut single_s16 = vec![
            crate::video_filters::Sample16 {
                r: 32768,
                g: 32768,
                b: 32768,
                a: 65535,
            };
            16 * 128
        ];
        let mut parallel_s16 = single_s16.clone();
        let s16_one = screen_samples(&mut single_s16, 16, 128, &one, 0, &yolo).expect("single s16");
        let s16_many =
            screen_samples(&mut parallel_s16, 16, 128, &many, 0, &yolo).expect("parallel s16");
        assert_eq!(single_s16, parallel_s16);
        assert_eq!(s16_one.ink_pixels, s16_many.ink_pixels);
        assert_eq!(s16_many.workers, 96);
    }

    #[test]
    fn short_buffers_return_scoped_errors() {
        let settings = Settings::from_json(&json!({"cell_size": 4})).expect("settings");
        let mut bytes = vec![0u8; 8];
        let err = screen_bytes(&mut bytes, 4, 4, &settings, 0, &policy())
            .expect_err("short RGBA buffer must return a scoped error");
        assert!(err.contains("short"), "{err}");

        let mut samples = vec![
            crate::video_filters::Sample16 {
                r: 0,
                g: 0,
                b: 0,
                a: 65535,
            };
            4
        ];
        let err = screen_samples(&mut samples, 4, 4, &settings, 0, &policy())
            .expect_err("short 16-bit sample buffer must return a scoped error");
        assert!(err.contains("short"), "{err}");
    }

    #[test]
    fn an_unknown_field_is_refused() {
        let fields = json!({"cell_size_typo": 4});
        let error = validate_request_object(fields.as_object().expect("object"))
            .expect_err("the unknown field was accepted");
        assert!(error.contains("cell_size_typo"), "{error}");
    }

    #[test]
    fn a_control_outside_its_range_is_refused() {
        let error =
            Settings::from_json(&json!({"cell_size": 0})).expect_err("the cell width was accepted");
        assert!(error.contains("cell_size"), "{error}");
        let error =
            Settings::from_json(&json!({"angle": 200.0})).expect_err("the angle was accepted");
        assert!(error.contains("angle"), "{error}");
        let error =
            Settings::from_json(&json!({"shape": "hexagon"})).expect_err("the shape was accepted");
        assert!(error.contains("hexagon"), "{error}");
        let error =
            Settings::from_json(&json!({"mode": "duotone"})).expect_err("the mode was accepted");
        assert!(error.contains("duotone"), "{error}");
        let error =
            Settings::from_json(&json!({"dither": "noise"})).expect_err("the dither was accepted");
        assert!(error.contains("noise"), "{error}");
    }

    #[test]
    fn the_saved_defaults_refuse_a_source_and_an_output() {
        let error = validate_defaults(&json!({"source": "/tmp/picture.png"}))
            .expect_err("the saved source was accepted");
        assert!(error.contains("source"), "{error}");
        let error = validate_defaults(&json!({"output": "/tmp/out.png"}))
            .expect_err("the saved output was accepted");
        assert!(error.contains("output"), "{error}");
        validate_defaults(&json!({"cell_size": 8, "shape": "square", "accelerator": "simd"}))
            .expect("the defaults");
        let error = Settings::from_json(&json!({"accelerator": "quantum"}))
            .expect_err("unknown accelerator must be refused");
        assert!(error.contains("quantum"), "{error}");
    }

    #[test]
    fn simd_and_scalar_dispatch_match_bit_for_bit_and_report_truthful_receipts() {
        let active = policy();
        let expected_simd_backend = disc_os_ffi::simd_kernels::halftone_vector_backend(true);
        for mode in COLOR_MODES {
            for shape in DOT_SHAPES {
                for dither in ["none", "ordered"] {
                    let simd_settings = Settings::from_json(&json!({
                        "cell_size": 7,
                        "angle": 27.5,
                        "shape": shape,
                        "mode": mode,
                        "dither": dither,
                        "dither_strength": 0.8,
                        "intensity": 1.1,
                        "ink": "#804020",
                        "paper": "#c0a080",
                        "black_generation": 0.65,
                        "workers": 4,
                        "accelerator": "simd",
                    }))
                    .expect("simd settings");
                    let mut cpu_settings = simd_settings;
                    cpu_settings.accelerator = AcceleratorMode::Cpu;

                    let width = 37usize;
                    let height = 19usize;
                    let mut rgba_simd = Vec::with_capacity(width * height * 4);
                    for i in 0..(width * height) {
                        rgba_simd.extend_from_slice(&[
                            ((i * 53 + 11) % 256) as u8,
                            ((i * 97 + 29) % 256) as u8,
                            ((i * 131 + 61) % 256) as u8,
                            200u8,
                        ]);
                    }
                    let mut rgba_cpu = rgba_simd.clone();
                    let r_simd =
                        screen_bytes(&mut rgba_simd, width, height, &simd_settings, 2, &active)
                            .expect("simd rgba8");
                    let r_cpu =
                        screen_bytes(&mut rgba_cpu, width, height, &cpu_settings, 2, &active)
                            .expect("cpu rgba8");
                    assert_eq!(rgba_simd, rgba_cpu);
                    assert_eq!(r_simd.ink_pixels, r_cpu.ink_pixels);
                    assert_eq!(r_simd.execution.selected, expected_simd_backend);
                    assert_eq!(r_cpu.execution.selected, "cpu_scalar");
                    assert_eq!(r_cpu.execution.device_class, "cpu");
                    assert_eq!(r_simd.execution.precision, "rgba8_f64");
                    if expected_simd_backend != "cpu_scalar" {
                        assert_eq!(r_simd.execution.device_class, "cpu_vector");
                    }

                    let mut s16_simd: Vec<crate::video_filters::Sample16> = (0..(width * height))
                        .map(|i| crate::video_filters::Sample16 {
                            r: ((i * 1021 + 137) % 65536) as u16,
                            g: ((i * 2039 + 523) % 65536) as u16,
                            b: ((i * 3067 + 911) % 65536) as u16,
                            a: 40123u16,
                        })
                        .collect();
                    let mut s16_cpu = s16_simd.clone();
                    let rs_simd =
                        screen_samples(&mut s16_simd, width, height, &simd_settings, 2, &active)
                            .expect("simd s16");
                    let rs_cpu =
                        screen_samples(&mut s16_cpu, width, height, &cpu_settings, 2, &active)
                            .expect("cpu s16");
                    assert_eq!(s16_simd, s16_cpu);
                    assert_eq!(rs_simd.ink_pixels, rs_cpu.ink_pixels);
                    assert_eq!(rs_simd.execution.selected, expected_simd_backend);
                    assert_eq!(rs_simd.execution.precision, "rgba16_f64");
                    assert_eq!(rs_cpu.execution.selected, "cpu_scalar");
                    assert!(s16_simd.iter().all(|s| s.a == 40123));
                }
            }
        }
    }

    #[test]
    fn gpu_and_diffusion_fallbacks_are_truthfully_reported() {
        let active = policy();
        let gpu_settings = Settings::from_json(&json!({
            "cell_size": 4,
            "mode": "cmyk",
            "dither": "none",
            "workers": 2,
            "accelerator": "gpu",
        }))
        .expect("gpu settings");
        let mut rgba = flat_picture(24, 16, 128);
        let report = screen_bytes(&mut rgba, 24, 16, &gpu_settings, 0, &active).expect("screen");
        assert_eq!(report.execution.requested, "gpu");
        assert!(
            report.execution.fallback.is_some(),
            "CMYK GPU request must record truthful fallback to CPU SIMD"
        );
        let receipt = report.to_json(&gpu_settings);
        assert_eq!(receipt["accelerator"], json!("gpu"));
        assert_eq!(receipt["execution"]["requested"], json!("gpu"));
        assert!(receipt["execution"]["cpu_isa"].is_array());
        assert!(receipt["execution"]["fallback"]["reason"].is_string());

        let diff_settings = Settings::from_json(&json!({
            "cell_size": 4,
            "dither": "error_diffusion",
            "accelerator": "simd",
        }))
        .expect("diff settings");
        let mut rgba2 = flat_picture(16, 16, 128);
        let diff_report =
            screen_bytes(&mut rgba2, 16, 16, &diff_settings, 0, &active).expect("diff screen");
        assert_eq!(diff_report.workers, 1);
        assert_eq!(diff_report.execution.selected, "cpu_scalar");
        assert_eq!(diff_report.execution.device_class, "cpu");
        assert!(diff_report
            .execution
            .fallback
            .as_ref()
            .is_some_and(|(from, reason)| from == "simd" && reason.contains("sequential")));
    }
}
