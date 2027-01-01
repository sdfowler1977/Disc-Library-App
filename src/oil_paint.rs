//!
//! The engine paints a picture with multi-scale directional brush strokes,
//! palette-guided recolorization, and physical impasto brush relief.
//!
//! A picture is analysed in perceptual OKLab colour space to derive a coherent
//! oil palette, and its structure tensor is read for the direction and
//! strength of local contours. Coarse-to-fine multi-scale brush layers lay
//! broad tangent-aligned underpainting strokes followed by progressively finer
//! error- and contour-guided refinement strokes. Each stroke deposits both
//! pigment and a bristle-grooved impasto heightfield over an organic linen
//! canvas weave, illuminated by directional raking gallery light, and the
//! result is mixed back with the picture it came from. The palette, stroke
//! field, brush marks, relief and canvas are all fixed by the request, so one
//! picture and one request always paint the same way, and a clip holds its
//! palette and stroke field from one frame to the next.
//!
//! Each brush layer's pigment and impasto height are counted in whole numbers,
//! so the picture a run paints does not depend on how many workers laid the
//! strokes down.

use crate::memory_budget::{reserve_dispatch, BudgetPolicy, DispatchLease};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

type R<T> = Result<T, String>;

/// The name the operation surface uses.
pub const OPERATION: &str = "oil_paint_effect";

/// Default minimum image edge (in pixels) eligible for GPU/NPU accelerator
/// dispatch. Exact reference: `0` pixels (the natural floor, disabling any
/// small-image cutoff by default); any positive value sets an explicit user
/// cutoff via `accelerator_min_edge`.
pub const DEFAULT_ACCELERATOR_MIN_EDGE: u32 = 0;

/// The compute accelerator preferences a painting carries.
pub const ACCELERATOR_MODES: &[&str] = &["auto", "gpu", "npu", "simd", "cpu"];

/// The fields one oil painting request carries.
pub const REQUEST_FIELDS: &[&str] = &[
    "source",
    "output",
    "brush_size",
    "stroke_length",
    "brush_layers",
    "palette_colors",
    "palette_strength",
    "paint_relief",
    "light_angle",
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
    "jpeg_quality",
    "jpeg_subsampling",
    "bitrate_kbps",
];

/// Exact reference: `2^12 = 4096` (12-bit fractional fixed-point unit).
/// Counting brush mark weights in whole numbers guarantees worker-count-
/// independent deterministic painting.
const WEIGHT_SCALE: u64 = 4096;

/// Exact reference: `2^12 = 4096` (12-bit fractional fixed-point unit) for
/// accumulated impasto brush relief height.
const HEIGHT_SCALE: u64 = 4096;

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
    /// The weighted impasto brush relief height (scaled by `HEIGHT_SCALE`).
    height: u64,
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
    /// The width of the coarsest brush layer, in pixels.
    pub brush_size: u32,
    /// The length of one coarsest stroke along a contour, in pixels.
    pub stroke_length: u32,
    /// The number of coarse-to-fine brush layers (`>= 1`).
    pub brush_layers: u32,
    /// The number of perceptual OKLab palette colours extracted (`>= 2`).
    pub palette_colors: u32,
    /// The share of palette-guided recolorization applied in OKLab (`0..=1`).
    pub palette_strength: f64,
    /// The strength of physical impasto brush height/relief shading (`0..=1`).
    pub paint_relief: f64,
    /// Azimuth direction of the raking light over impasto relief, in degrees.
    pub light_angle: f64,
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
            brush_layers: 3,
            palette_colors: 16,
            palette_strength: 0.35,
            paint_relief: 0.45,
            light_angle: 45.0,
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
            "brush_layers",
            "palette_colors",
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
                "brush_layers" => settings.brush_layers = number,
                "palette_colors" => settings.palette_colors = number,
                "canvas_grain" => settings.canvas_grain = number,
                "directions" => settings.directions = number,
                "accelerator_min_edge" => settings.accelerator_min_edge = number,
                _ => settings.seed = number,
            }
        }
        settings.palette_strength =
            number_field(request, "palette_strength", settings.palette_strength)?;
        settings.paint_relief = number_field(request, "paint_relief", settings.paint_relief)?;
        settings.light_angle = number_field(request, "light_angle", settings.light_angle)?;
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
    ///
    /// Every control bound and its exact reference value (the same table is
    /// kept in `docs/oil-paint-effect.md`):
    /// - `brush_size`, `stroke_length` at least 1: one pixel is the smallest
    ///   brush and stroke the discrete picture grid can represent.
    /// - `brush_layers` at least 1: a painting carries at least one brush
    ///   layer.
    /// - `palette_colors` at least 2: a multi-colour palette needs at least
    ///   two distinct swatches.
    /// - `canvas_grain` at least 1: one pixel per grain cell is the smallest
    ///   weave cell on the pixel grid.
    /// - `directions` at least 1: `TAU / directions` requires at least one
    ///   angular partition.
    /// - share controls (`palette_strength`, `paint_relief`, `detail`,
    ///   `canvas_texture`, `blend`, `anisotropy`, `temporal_smoothing`) within
    ///   0 to 1: the unit interval `[0, 1]` (0 = none, 1 = full).
    /// - `light_angle`: any IEEE 754 finite angle in degrees.
    /// - `spacing` at least 0.25: exact reference value 0.25 (half of the 0.5
    ///   smallest demonstrated grid-spacing factor; see Research references in
    ///   `docs/oil-paint-effect.md`). No operational ceiling is imposed above
    ///   the floor because the 1-pixel lattice floor in `layer_schedule`
    ///   bounds the densest packing.
    pub fn validate(&self) -> R<()> {
        // Exact reference: 1 pixel (discrete image-grid unit).
        if self.brush_size == 0 {
            return Err("brush_size must be at least 1 pixel".into());
        }
        // Exact reference: 1 pixel (discrete image-grid unit).
        if self.stroke_length == 0 {
            return Err("stroke_length must be at least 1 pixel".into());
        }
        // Exact reference: 1 layer (minimum single painting pass).
        if self.brush_layers == 0 {
            return Err("brush_layers must be at least 1".into());
        }
        // Exact reference: 2 swatches (minimum distinct colours in a palette).
        if self.palette_colors < 2 {
            return Err("palette_colors must be at least 2".into());
        }
        // Exact reference: 1 pixel (discrete image-grid unit).
        if self.canvas_grain == 0 {
            return Err("canvas_grain must be at least 1 pixel".into());
        }
        // Exact reference: 1 direction (minimum angular partition).
        if self.directions == 0 {
            return Err("directions must be at least 1".into());
        }
        // Exact reference: [0, 1] unit interval (0 = none, 1 = full).
        for (name, value) in [
            ("palette_strength", self.palette_strength),
            ("paint_relief", self.paint_relief),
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
        if !self.light_angle.is_finite() {
            return Err(format!(
                "light_angle carries {}, which must be a finite angle in degrees",
                self.light_angle
            ));
        }
        // Exact reference: 0.25 (half of the 0.5 smallest demonstrated grid-
        // spacing factor; see Research references in `docs/oil-paint-effect.md`).
        // The 1-pixel image-grid floor in `layer_schedule` bounds the densest
        // possible packing, so no upper ceiling is imposed.
        if !(self.spacing >= 0.25) {
            return Err(format!(
                "spacing carries {}, which is below the 0.25 minimum share of the brush width",
                self.spacing
            ));
        }
        validate_worker_capacity(self.workers)?;
        Ok(())
    }

    /// Build the coarse-to-fine brush layer schedule.
    ///
    /// Layer 0 lays broad underpainting strokes at `(brush_size, stroke_length)`.
    /// Each subsequent layer halves brush width and stroke length (exact
    /// dyadic scale factor `0.5`) down to the 1-pixel image-resolution floor,
    /// stopping once the 1-pixel floor is reached so large `brush_layers`
    /// requests never repeat identical 1 px layers.
    ///
    /// Every `.max(1.0)` below cites the exact reference value `1` pixel: the
    /// smallest brush, stroke, and lattice spacing the discrete pixel grid can
    /// represent.
    fn layer_schedule(&self) -> Vec<LayerSpec> {
        let mut layers = Vec::new();
        let base_brush = f64::from(self.brush_size);
        let base_stroke = f64::from(self.stroke_length);
        for index in 0..self.brush_layers {
            // Exact reference: 0.5 (dyadic halving scale per layer; see
            // Research references in `docs/oil-paint-effect.md`).
            let factor = 0.5_f64.powi(i32::try_from(index).unwrap_or(i32::MAX));
            // Exact reference: 1 pixel (discrete image-grid floor).
            let brush_size = (base_brush * factor).max(1.0);
            let stroke_length = (base_stroke * factor).max(1.0);
            let spacing = (self.spacing * brush_size).max(1.0);
            if let Some(prev) = layers.last() {
                let prev: &LayerSpec = prev;
                if prev.brush_size <= 1.0 && prev.stroke_length <= 1.0 {
                    break;
                }
            }
            layers.push(LayerSpec {
                index,
                brush_size,
                stroke_length,
                spacing,
                scale_factor: factor,
            });
        }
        layers
    }

    /// The width of the angle one direction of a contour covers, in radians.
    fn direction_width(&self) -> f64 {
        std::f64::consts::TAU / f64::from(self.directions)
    }
}

/// Geometry of one coarse-to-fine brush layer.
#[derive(Clone, Copy, Debug)]
struct LayerSpec {
    /// Zero-based layer index (`0` = coarsest underpainting foundation).
    index: u32,
    /// Brush width for this layer, in pixels.
    brush_size: f64,
    /// Stroke length for this layer, in pixels.
    stroke_length: f64,
    /// Lattice spacing for this layer, in pixels.
    spacing: f64,
    /// Geometric scale relative to layer 0 (`0.5^index`).
    scale_factor: f64,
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
    if let Some(value) = fields.get("jpeg_quality") {
        let quality = value
            .as_u64()
            .ok_or("jpeg_quality must be an integer from 1 through 100")?;
        if !(1..=100).contains(&quality) {
            return Err("jpeg_quality must be an integer from 1 through 100".into());
        }
    }
    if let Some(value) = fields.get("jpeg_subsampling") {
        let subsampling = value
            .as_str()
            .ok_or("jpeg_subsampling must be 444, 422, or 420")?;
        if !matches!(subsampling, "444" | "422" | "420") {
            return Err("jpeg_subsampling must be 444, 422, or 420".into());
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
        [
            u32::from(sample.r),
            u32::from(sample.g),
            u32::from(sample.b),
        ]
    }

    fn read_row(&self, row: usize, out: &mut Vec<[u32; 3]>) {
        out.clear();
        out.reserve(self.width);
        let base = row * self.width;
        for x in 0..self.width {
            let sample = self.data[base + x];
            out.push([
                u32::from(sample.r),
                u32::from(sample.g),
                u32::from(sample.b),
            ]);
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

/// The contour direction and clip palette kept between frames of a clip so
/// strokes and pigment harmony hold steady from frame to frame.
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
    contour_bytes: u64,
    /// Keeps the resident memory budget reservation for contour history alive.
    _lease: DispatchLease,
    /// Derived clip palette held across frames when palette guidance is active.
    palette: Option<OilPalette>,
    /// The `palette_colors` count that produced `palette`.
    palette_requested: u32,
    /// Resident bytes reserved for the clip palette.
    palette_bytes: u64,
    /// Keeps the resident memory budget reservation for the clip palette alive.
    _palette_lease: Option<DispatchLease>,
}

impl FrameMemory {
    /// Allocate and budget an empty contour memory for a picture of the given size.
    pub fn new(width: usize, height: usize, policy: &BudgetPolicy) -> R<Self> {
        let count = width
            .checked_mul(height)
            .ok_or("Picture dimensions overflow")?;
        let bytes_per_pixel =
            std::mem::size_of::<f32>() + std::mem::size_of::<u32>() + std::mem::size_of::<u8>();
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
            contour_bytes: bytes,
            _lease: lease,
            palette: None,
            palette_requested: 0,
            palette_bytes: 0,
            _palette_lease: None,
        })
    }

    /// Resident bytes held by this persistent contour and clip-palette history.
    pub fn resident_bytes(&self) -> u64 {
        self.contour_bytes.saturating_add(self.palette_bytes)
    }

    /// Store a clip palette under the active memory budget so subsequent frames
    /// share the same pigment swatches.
    fn store_palette(
        &mut self,
        palette: OilPalette,
        requested_colors: u32,
        policy: &BudgetPolicy,
    ) -> R<()> {
        let bytes = (palette.colours.len() * std::mem::size_of::<[f64; 3]>()) as u64;
        let lease = if bytes > 0 {
            Some(
                reserve_dispatch(policy, bytes, None)
                    .map_err(|err| format!("Oil paint clip palette ({bytes} bytes): {err}"))?,
            )
        } else {
            None
        };
        self.palette = Some(palette);
        self.palette_requested = requested_colors;
        self.palette_bytes = bytes;
        self._palette_lease = lease;
        Ok(())
    }

    /// Whether the memory holds the direction of a frame already.
    fn holds(&self, width: usize, height: usize) -> bool {
        self.width == width && self.height == height && !self.angles.is_empty()
    }
}

/// Extracted perceptual OKLab colour palette used for palette-guided
/// recolorization.
#[derive(Clone, Debug)]
struct OilPalette {
    /// Dominant palette colours in perceptual OKLab coordinates `(L, a, b)`.
    colours: Vec<[f64; 3]>,
}

/// Exact reference: `2^4 = 16` bins (4-bit uniform quantization per OKLab
/// axis over the picture's measured `[min, max]` extent, yielding `16^3 = 4096`
/// cells) so extraction is deterministic and worker-count independent without
/// any fixed gamut clamp.
const PALETTE_HIST_BINS: usize = 16;
const PALETTE_HIST_LEN: usize = PALETTE_HIST_BINS * PALETTE_HIST_BINS * PALETTE_HIST_BINS;

/// Exact reference: IEC 61966-2-1 sRGB transfer constants (0.04045, 12.92,
/// 0.055, 1.055, 2.4).
fn srgb_to_linear_f64(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// Exact reference: IEC 61966-2-1 sRGB inverse transfer constants (0.0031308,
/// 12.92, 0.055, 1.055, 2.4).
fn linear_to_srgb_f64(v: f64) -> f64 {
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.max(0.0).powf(1.0 / 2.4) - 0.055
    }
}

fn srgb_to_oklab(rgb: [f64; 3]) -> [f64; 3] {
    // Exact reference: [0, 1] is the IEC 61966-2-1 normalized sRGB domain.
    let r = srgb_to_linear_f64(rgb[0].clamp(0.0, 1.0));
    let g = srgb_to_linear_f64(rgb[1].clamp(0.0, 1.0));
    let b = srgb_to_linear_f64(rgb[2].clamp(0.0, 1.0));
    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();
    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

fn oklab_to_srgb(lab: [f64; 3]) -> [f64; 3] {
    let l_ = lab[0] + 0.3963377774 * lab[1] + 0.2158037573 * lab[2];
    let m_ = lab[0] - 0.1055613458 * lab[1] - 0.0638541728 * lab[2];
    let s_ = lab[0] - 0.0894841775 * lab[1] - 1.2914855480 * lab[2];
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    let r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    let g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    let b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
    // Exact reference: [0, 1] is the IEC 61966-2-1 normalized sRGB domain.
    [
        linear_to_srgb_f64(r).clamp(0.0, 1.0),
        linear_to_srgb_f64(g).clamp(0.0, 1.0),
        linear_to_srgb_f64(b).clamp(0.0, 1.0),
    ]
}

/// Exact Euclidean squared distance in perceptual OKLab space (unit weights
/// on L, a, and b).
fn oklab_sq_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    dl * dl + da * da + db * db
}

impl OilPalette {
    /// Extract a deterministic perceptual OKLab palette from `picture` using
    /// band-parallel histogramming over the picture's measured OKLab extent
    /// and weighted farthest-point k-means.
    fn extract<P: Picture + ?Sized>(
        picture: &P,
        width: usize,
        height: usize,
        requested_colors: u32,
        exec: &BandExecution,
        plan: &[(usize, usize)],
        policy: &BudgetPolicy,
    ) -> R<(Self, usize)> {
        let scale = f64::from(picture.scale());
        let band_count = plan.len();

        // Pass 1: measure the exact [min, max] OKLab bounding box of the
        // picture across bands so histogram binning needs no fixed gamut clamp.
        let mut bounds_slots: Vec<std::sync::Mutex<([f64; 3], [f64; 3])>> = Vec::new();
        bounds_slots
            .try_reserve_exact(band_count)
            .map_err(|err| format!("Oil paint could not allocate palette bounds slots: {err}"))?;
        for _ in 0..band_count {
            bounds_slots.push(std::sync::Mutex::new((
                [f64::INFINITY; 3],
                [f64::NEG_INFINITY; 3],
            )));
        }
        let mut bound_items = Vec::new();
        bound_items
            .try_reserve_exact(band_count)
            .map_err(|err| format!("Oil paint could not allocate palette bounds queue: {err}"))?;
        for (idx, &(top, bottom)) in plan.iter().enumerate() {
            bound_items.push((top, bottom, idx));
        }
        let bounds_ref = &bounds_slots;
        let used_bounds = run_bands(exec, bound_items, |top, bottom, idx| {
            let mut row = Vec::new();
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for y in top..bottom {
                picture.read_row(y, &mut row);
                for colour in &row {
                    let lab = srgb_to_oklab([
                        f64::from(colour[0]) / scale,
                        f64::from(colour[1]) / scale,
                        f64::from(colour[2]) / scale,
                    ]);
                    for c in 0..3 {
                        if lab[c] < lo[c] {
                            lo[c] = lab[c];
                        }
                        if lab[c] > hi[c] {
                            hi[c] = lab[c];
                        }
                    }
                }
            }
            let mut guard = bounds_ref[idx]
                .lock()
                .map_err(|_| "Oil paint palette bounds slot was poisoned".to_owned())?;
            *guard = (lo, hi);
            Ok(())
        })?;
        let mut min_lab = [f64::INFINITY; 3];
        let mut max_lab = [f64::NEG_INFINITY; 3];
        for slot_mutex in &bounds_slots {
            let guard = slot_mutex
                .lock()
                .map_err(|_| "Oil paint palette bounds slot was poisoned".to_owned())?;
            for c in 0..3 {
                if guard.0[c] < min_lab[c] {
                    min_lab[c] = guard.0[c];
                }
                if guard.1[c] > max_lab[c] {
                    max_lab[c] = guard.1[c];
                }
            }
        }
        let span_lab = [
            max_lab[0] - min_lab[0],
            max_lab[1] - min_lab[1],
            max_lab[2] - min_lab[2],
        ];

        // Pass 2: band-parallel 4-bit-per-axis OKLab histogramming.
        let hist_bytes = (band_count
            .saturating_mul(PALETTE_HIST_LEN)
            .saturating_mul(std::mem::size_of::<u64>() + 3 * std::mem::size_of::<f64>()))
            as u64;
        let _hist_lease = reserve_dispatch(policy, hist_bytes, None)
            .map_err(|err| format!("Oil paint palette histogram ({hist_bytes} bytes): {err}"))?;
        let mut partials: Vec<std::sync::Mutex<(Vec<u64>, Vec<[f64; 3]>)>> = Vec::new();
        partials
            .try_reserve_exact(band_count)
            .map_err(|err| format!("Oil paint could not allocate palette band slots: {err}"))?;
        for _ in 0..band_count {
            partials.push(std::sync::Mutex::new((
                vec![0u64; PALETTE_HIST_LEN],
                vec![[0.0f64; 3]; PALETTE_HIST_LEN],
            )));
        }
        let mut items = Vec::new();
        items
            .try_reserve_exact(band_count)
            .map_err(|err| format!("Oil paint could not allocate palette queue: {err}"))?;
        for (idx, &(top, bottom)) in plan.iter().enumerate() {
            items.push((top, bottom, idx));
        }
        let partials_ref = &partials;
        let used_hist = run_bands(exec, items, |top, bottom, idx| {
            let mut row = Vec::new();
            let mut counts = vec![0u64; PALETTE_HIST_LEN];
            let mut sums = vec![[0.0f64; 3]; PALETTE_HIST_LEN];
            let max_bin = (PALETTE_HIST_BINS - 1) as f64;
            for y in top..bottom {
                picture.read_row(y, &mut row);
                for colour in &row {
                    let lab = srgb_to_oklab([
                        f64::from(colour[0]) / scale,
                        f64::from(colour[1]) / scale,
                        f64::from(colour[2]) / scale,
                    ]);
                    // Exact reference: IEEE 754 f64::EPSILON guards zero-span
                    // axes; [0, 15] is the 4-bit bin index domain (0..2^4).
                    let bin_of = |c: usize| -> usize {
                        if span_lab[c] > f64::EPSILON {
                            (((lab[c] - min_lab[c]) / span_lab[c]) * max_bin)
                                .round()
                                .clamp(0.0, max_bin) as usize
                        } else {
                            0
                        }
                    };
                    let li = bin_of(0);
                    let ai = bin_of(1);
                    let bi = bin_of(2);
                    let slot = (li * PALETTE_HIST_BINS + ai) * PALETTE_HIST_BINS + bi;
                    counts[slot] += 1;
                    sums[slot][0] += lab[0];
                    sums[slot][1] += lab[1];
                    sums[slot][2] += lab[2];
                }
            }
            let mut guard = partials_ref[idx]
                .lock()
                .map_err(|_| "Oil paint palette histogram slot was poisoned".to_owned())?;
            guard.0 = counts;
            guard.1 = sums;
            Ok(())
        })?;
        let used_workers = used_bounds.max(used_hist);

        let mut total_counts = vec![0u64; PALETTE_HIST_LEN];
        let mut total_sums = vec![[0.0f64; 3]; PALETTE_HIST_LEN];
        for slot_mutex in &partials {
            let guard = slot_mutex
                .lock()
                .map_err(|_| "Oil paint palette histogram slot was poisoned".to_owned())?;
            for bin in 0..PALETTE_HIST_LEN {
                total_counts[bin] += guard.0[bin];
                total_sums[bin][0] += guard.1[bin][0];
                total_sums[bin][1] += guard.1[bin][1];
                total_sums[bin][2] += guard.1[bin][2];
            }
        }

        let mut bins: Vec<([f64; 3], u64)> = Vec::new();
        for bin in 0..PALETTE_HIST_LEN {
            let count = total_counts[bin];
            if count == 0 {
                continue;
            }
            let inv = 1.0 / count as f64;
            bins.push((
                [
                    total_sums[bin][0] * inv,
                    total_sums[bin][1] * inv,
                    total_sums[bin][2] * inv,
                ],
                count,
            ));
        }
        if bins.is_empty() {
            return Ok((
                OilPalette {
                    colours: vec![[0.0, 0.0, 0.0]],
                },
                used_workers,
            ));
        }
        // Sort deterministically by descending count then OKLab coordinates so
        // ties break identically across runs and worker counts.
        bins.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| a.0[0].total_cmp(&b.0[0]))
                .then_with(|| a.0[1].total_cmp(&b.0[1]))
                .then_with(|| a.0[2].total_cmp(&b.0[2]))
        });

        let target_k = (requested_colors as usize).min(bins.len()).max(1);
        let mut centroids: Vec<[f64; 3]> = Vec::new();
        centroids.try_reserve_exact(target_k).map_err(|err| {
            format!("Oil paint could not reserve {target_k} palette swatches: {err}")
        })?;
        centroids.push(bins[0].0);

        // Deterministic weighted farthest-point seeding ensures vivid accent
        // hues are represented alongside dominant background tones.
        let mut min_dist = vec![f64::MAX; bins.len()];
        for (i, (lab, _)) in bins.iter().enumerate() {
            min_dist[i] = oklab_sq_dist(*lab, centroids[0]);
        }
        while centroids.len() < target_k {
            let mut best_idx = 0usize;
            let mut best_score = -1.0f64;
            for (i, &(_, count)) in bins.iter().enumerate() {
                let score = min_dist[i] * (count as f64).sqrt();
                if score > best_score {
                    best_score = score;
                    best_idx = i;
                }
            }
            if best_score <= 0.0 {
                break;
            }
            let chosen = bins[best_idx].0;
            centroids.push(chosen);
            for (i, (lab, _)) in bins.iter().enumerate() {
                let d = oklab_sq_dist(*lab, chosen);
                if d < min_dist[i] {
                    min_dist[i] = d;
                }
            }
        }

        // Weighted k-means centroid refinement in perceptual OKLab space,
        // converging to the exact fixed point when no bin changes cluster.
        let k = centroids.len();
        let mut sums = vec![[0.0f64; 3]; k];
        let mut weights = vec![0.0f64; k];
        let mut assignments = vec![usize::MAX; bins.len()];
        loop {
            for s in &mut sums {
                *s = [0.0, 0.0, 0.0];
            }
            for w in &mut weights {
                *w = 0.0;
            }
            let mut changed = false;
            for (bin_idx, &(lab, count)) in bins.iter().enumerate() {
                let mut nearest = 0usize;
                let mut nearest_d = f64::MAX;
                for (ci, &c) in centroids.iter().enumerate() {
                    let d = oklab_sq_dist(lab, c);
                    if d < nearest_d {
                        nearest_d = d;
                        nearest = ci;
                    }
                }
                if assignments[bin_idx] != nearest {
                    assignments[bin_idx] = nearest;
                    changed = true;
                }
                let w = count as f64;
                sums[nearest][0] += lab[0] * w;
                sums[nearest][1] += lab[1] * w;
                sums[nearest][2] += lab[2] * w;
                weights[nearest] += w;
            }
            if !changed {
                break;
            }
            for ci in 0..k {
                if weights[ci] <= 0.0 {
                    continue;
                }
                centroids[ci] = [
                    sums[ci][0] / weights[ci],
                    sums[ci][1] / weights[ci],
                    sums[ci][2] / weights[ci],
                ];
            }
        }

        let _ = (width, height);
        Ok((OilPalette { colours: centroids }, used_workers))
    }

    /// Number of swatches extracted into this palette.
    fn len(&self) -> usize {
        self.colours.len()
    }

    /// Perceptual OKLab distance from `lab` to the nearest swatch in this palette.
    #[cfg(test)]
    fn nearest_distance(&self, lab: [f64; 3]) -> f64 {
        self.colours
            .iter()
            .map(|&c| oklab_sq_dist(lab, c))
            .fold(f64::MAX, f64::min)
            .sqrt()
    }

    /// Smoothly recolorize a stroke colour toward this palette in perceptual
    /// OKLab space.
    fn recolorize(&self, colour: [u32; 3], scale: f64, strength: f64) -> [u32; 3] {
        if strength <= 0.0 || self.colours.is_empty() {
            return colour;
        }
        let lab = srgb_to_oklab([
            f64::from(colour[0]) / scale,
            f64::from(colour[1]) / scale,
            f64::from(colour[2]) / scale,
        ]);
        let mut d_min = f64::MAX;
        let mut nearest = self.colours[0];
        for &swatch in &self.colours {
            let d = oklab_sq_dist(lab, swatch);
            if d < d_min {
                d_min = d;
                nearest = swatch;
            }
        }
        // When the pixel already sits on a swatch (within IEEE 754 binary64
        // machine epsilon), the target is that swatch directly. Otherwise use
        // the exact Gaussian kernel exp(-(d - d_min) / (2 * d_min)) whose
        // variance is the squared distance to the nearest swatch itself.
        let target = if d_min <= f64::EPSILON {
            nearest
        } else {
            let inv_two_sigma2 = 0.5 / d_min;
            let mut w_sum = 0.0f64;
            let mut acc = [0.0f64; 3];
            for &swatch in &self.colours {
                let d = oklab_sq_dist(lab, swatch);
                let w = (-(d - d_min) * inv_two_sigma2).exp();
                w_sum += w;
                acc[0] += swatch[0] * w;
                acc[1] += swatch[1] * w;
                acc[2] += swatch[2] * w;
            }
            if w_sum > 0.0 {
                [acc[0] / w_sum, acc[1] / w_sum, acc[2] / w_sum]
            } else {
                nearest
            }
        };
        // Exact reference: [0, 1] unit share interval applied uniformly across
        // all three perceptual OKLab axes (L, a, b).
        let s = strength.clamp(0.0, 1.0);
        let blended = [
            lab[0] * (1.0 - s) + target[0] * s,
            lab[1] * (1.0 - s) + target[1] * s,
            lab[2] * (1.0 - s) + target[2] * s,
        ];
        let rgb = oklab_to_srgb(blended);
        // Exact reference: [0, scale] is the output integer sample domain.
        [
            (rgb[0] * scale).round().clamp(0.0, scale) as u32,
            (rgb[1] * scale).round().clamp(0.0, scale) as u32,
            (rgb[2] * scale).round().clamp(0.0, scale) as u32,
        ]
    }
}

/// The contour direction of one frame.
struct Contours {
    /// The direction the strokes take, per pixel.
    bins: Vec<u32>,
    /// How firmly the picture shows a contour, per pixel, in parts of 256.
    strength: Vec<u8>,
}

/// One brush mark, laid along a contour with procedural bristle parameters.
#[derive(Clone, Copy, Debug, Default)]
struct Dab {
    /// Whether this lattice cell emitted a stroke in this layer.
    active: bool,
    /// The centre of the mark, in pixels.
    x: f64,
    /// The centre of the mark, in pixels.
    y: f64,
    /// The direction the mark runs in, in radians.
    angle: f64,
    /// The colour the mark carries.
    colour: [u32; 3],
    /// Procedural bristle phase offset in `[0, 1)`.
    bristle_phase: f64,
    /// Procedural bristle groove count across the brush width.
    bristle_freq: f64,
}

/// The strokes one brush layer lays down.
struct Strokes {
    /// The brush marks, in the order of the lattice.
    dabs: Vec<Dab>,
    /// The number of active marks placed in this layer.
    active_count: u64,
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

/// The measured geometry of one executed coarse-to-fine brush layer.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerGeometry {
    /// Zero-based layer index (`0` = coarsest foundation layer).
    pub index: u32,
    /// The brush width this layer executed, in pixels.
    pub brush_size: f64,
    /// The stroke length this layer executed, in pixels.
    pub stroke_length: f64,
    /// The lattice spacing this layer executed, in pixels.
    pub spacing: f64,
    /// The geometric scale of this layer relative to layer 0.
    pub scale_factor: f64,
    /// The brush marks this layer laid down.
    pub strokes: u64,
}

/// What one painting run measured.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// The brush marks laid down across all brush layers.
    pub strokes: u64,
    /// The brush marks laid down per coarse-to-fine layer.
    pub layer_strokes: Vec<u64>,
    /// The measured geometry of each executed coarse-to-fine layer.
    pub layer_geometry: Vec<LayerGeometry>,
    /// The number of coarse-to-fine brush layers executed.
    pub layers_executed: u32,
    /// The number of perceptual OKLab palette swatches extracted.
    pub palette_colors_extracted: usize,
    /// The extracted OKLab palette swatches `(L, a, b)` the recolorization
    /// guided the paint with, as measured at execution.
    pub palette_oklab: Vec<[f64; 3]>,
    /// Mean accumulated impasto brush relief height across painted pixels.
    pub mean_relief: f64,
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
        let total_painted = self.painted_pixels + other.painted_pixels;
        if total_painted > 0 {
            self.mean_relief = (self.mean_relief * self.painted_pixels as f64
                + other.mean_relief * other.painted_pixels as f64)
                / total_painted as f64;
        }
        self.strokes += other.strokes;
        if self.layer_strokes.len() < other.layer_strokes.len() {
            self.layer_strokes.resize(other.layer_strokes.len(), 0);
        }
        for (dst, &src) in self.layer_strokes.iter_mut().zip(&other.layer_strokes) {
            *dst += src;
        }
        // The layer geometry derives from the resolved settings and is
        // identical for every frame of a clip, so the last measured frame's
        // geometry represents the whole run.
        if !other.layer_geometry.is_empty() {
            self.layer_geometry = other.layer_geometry.clone();
        }
        // A clip keeps one palette across frames; the first frame that
        // measured one carries it for the whole run.
        if self.palette_oklab.is_empty() && !other.palette_oklab.is_empty() {
            self.palette_oklab = other.palette_oklab.clone();
        }
        self.layers_executed = self.layers_executed.max(other.layers_executed);
        self.palette_colors_extracted = self
            .palette_colors_extracted
            .max(other.palette_colors_extracted);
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
            "brush_layers": settings.brush_layers,
            "layers_executed": self.layers_executed,
            "layer_strokes": self.layer_strokes,
            "layer_geometry": self
                .layer_geometry
                .iter()
                .map(|g| {
                    json!({
                        "index": g.index,
                        "brush_size": g.brush_size,
                        "stroke_length": g.stroke_length,
                        "spacing": g.spacing,
                        "scale_factor": g.scale_factor,
                        "strokes": g.strokes,
                    })
                })
                .collect::<Vec<_>>(),
            "palette_colors": settings.palette_colors,
            "palette_colors_extracted": self.palette_colors_extracted,
            "palette_oklab": self
                .palette_oklab
                .iter()
                .map(|c| json!([c[0], c[1], c[2]]))
                .collect::<Vec<_>>(),
            "palette_strength": settings.palette_strength,
            "paint_relief": settings.paint_relief,
            "light_angle": settings.light_angle,
            "mean_relief": self.mean_relief,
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

/// Exact reference: 2 MiB (2,097,152 bytes) is the Rust standard library
/// `std::thread` default thread stack size (overridden by `RUST_MIN_STACK`
/// when set), used to reject physically impossible worker counts with a scoped
/// error without imposing an arbitrary fixed cap on valid explicit requests.
const DEFAULT_WORKER_STACK_BYTES: u64 = 2 * 1024 * 1024;

fn worker_stack_bytes() -> u64 {
    std::env::var("RUST_MIN_STACK")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|&bytes| bytes > 0)
        .unwrap_or(DEFAULT_WORKER_STACK_BYTES)
}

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
        .and_then(|count| count.checked_mul(worker_stack_bytes()))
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
            .checked_mul(worker_stack_bytes())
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
        lease
            .resize(policy, bytes)
            .map_err(|err| format!("Oil paint {purpose}: {err}"))?;
        data.resize(length, T::default());
        Ok(Self {
            data,
            _lease: lease,
        })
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

/// Check that the accelerator reproduced the deterministic luma measurement.
///
/// The measurement has to match the reference exactly. The painting turns the
/// luma into brush decisions, so a measurement that is merely close would
/// paint a different picture than the host measurement does.
fn validate_luma_readback<P: Picture + ?Sized>(picture: &P, output: &[f32], plane: usize) -> R<()> {
    if output.len() != plane {
        return Err(format!(
            "the accelerator returned {} luma values for {plane} pixels",
            output.len()
        ));
    }
    let scale = picture.scale() as f32;
    for (index, &value) in output.iter().enumerate() {
        let reference = disc_os_ffi::simd_kernels::oil_paint_luma(picture.colour(index), scale);
        if !value.is_finite() || !reference.is_finite() || value.to_bits() != reference.to_bits() {
            return Err(format!(
                "the accelerator luma differs from the reference at pixel {index}"
            ));
        }
    }
    Ok(())
}

/// Split a plane of rows into the rows of every band, for a plane that is
/// only read.
fn plane_chunks<'a, T>(plane: &'a [T], width: usize, plan: &[(usize, usize)]) -> R<Vec<&'a [T]>> {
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
    let transfer_bytes =
        (input_len.saturating_add(output_len)).saturating_mul(std::mem::size_of::<f32>()) as u64;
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
    for index in 0..plane {
        let colour = picture.colour(index);
        input.data[index] = colour[0] as f32;
        input.data[plane + index] = colour[1] as f32;
        input.data[2 * plane + index] = colour[2] as f32;
    }
    // A one by one kernel with only the centre tap filled, which measures
    // the Rec. 709 luma of the picture. The weights are whole numbers in
    // units of one ten-thousandth, so the device measures the weighted
    // colour sum exactly and the host divides it by the weight units and
    // the picture scale, the same division the host kernels make.
    let mut weights = [0.0f32; 27];
    weights[4] = disc_os_ffi::simd_kernels::OIL_PAINT_LUMA_WEIGHT_RED;
    weights[9 + 4] = disc_os_ffi::simd_kernels::OIL_PAINT_LUMA_WEIGHT_GREEN;
    weights[18 + 4] = disc_os_ffi::simd_kernels::OIL_PAINT_LUMA_WEIGHT_BLUE;
    let id = format!("{}:{}", device.backend, device.id);
    struct RestoreDevice(Option<String>);
    impl Drop for RestoreDevice {
        fn drop(&mut self) {
            disc_os_ffi::compute::JOB_DEVICE.set(self.0.take());
        }
    }
    let _restore = RestoreDevice(disc_os_ffi::compute::JOB_DEVICE.replace(Some(id.clone())));
    let mut output = disc_os_ffi::compute::convolve(
        device.backend == "npu",
        &input.data,
        width,
        height,
        3,
        1,
        &weights,
    )?;
    drop(input);
    // The device measures the weighted colour sum, so the host divides it by
    // the weight units and the picture scale. That is the same division the
    // host kernels make, so the device measures the same luma as the host.
    let divisor = disc_os_ffi::simd_kernels::OIL_PAINT_LUMA_WEIGHT_UNITS * picture.scale() as f32;
    for value in output.iter_mut() {
        *value /= divisor;
    }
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
        (6 * std::mem::size_of::<f32>() + std::mem::size_of::<u32>() + std::mem::size_of::<u8>())
            as u64,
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
            let spread = ((jxx.data[index] - jyy.data[index]).powi(2)
                + 4.0 * jxy.data[index].powi(2))
            .max(0.0)
            .sqrt();
            let largest = 0.5 * (trace + spread);
            gradient_total += (largest.max(0.0) as f64).sqrt();
        }
        let mean_gradient = gradient_total / count.max(1) as f64;
        let mean_grad_f32 = mean_gradient as f32;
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
                            mean_grad_f32,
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
            // 4 px is the exact reference: one 128-bit SSE register of f32
            // lanes, the narrowest vector every supported backend (SSE2
            // through AVX-512, NEON and SVE) is dispatched at.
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
#[allow(clippy::too_many_arguments)]
fn direction_at(
    index: usize,
    jxx: f32,
    jxy: f32,
    jyy: f32,
    mean_gradient: f32,
    width_of_direction: f64,
    hold: f32,
    directions: u32,
    previous: Option<(&[f32], &[u32], &[u8])>,
) -> (f32, u32, u8) {
    let trace = jxx + jyy;
    let spread = ((jxx - jyy).powi(2) + 4.0 * jxy * jxy).max(0.0).sqrt();
    let largest = 0.5 * (trace + spread);
    let gradient = (largest.max(0.0) as f64).sqrt() as f32;
    // Exact reference: IEEE 754 binary32 machine epsilon (`f32::EPSILON`)
    // guards zero-trace tensors; [0, 1] is the mathematical range of the
    // eigenvalue coherence ratio (λ1 - λ2) / (λ1 + λ2) for a positive
    // semi-definite 2x2 tensor.
    let coherence = if trace > f32::EPSILON {
        (spread / trace).clamp(0.0, 1.0)
    } else {
        0.0
    };
    // Exact reference: [0, 1] unit interval for normalized gradient magnitude
    // relative to the picture's measured mean gradient, guarded by IEEE 754
    // `f32::EPSILON` on flat pictures.
    let ramp = if mean_gradient > f32::EPSILON {
        (gradient / mean_gradient).clamp(0.0, 1.0)
    } else {
        0.0
    };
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
                    + (1.0 - hold) * wrap_angle(contour as f64 - held_angles[index] as f64) as f32;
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
            // Commit to an adjacent direction bin only after the angle crosses
            // the midpoint (0.75 of a bin) between the bin boundary (0.5) and
            // the neighbouring bin centre (1.0), preventing direction chatter.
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

/// The colour one brush mark carries, sampled along a stroke of `stroke_length`
/// pixels and optionally guided toward the extracted perceptual oil palette.
#[allow(clippy::too_many_arguments)]
fn dab_colour_scaled<P: Picture + ?Sized>(
    picture: &P,
    width: usize,
    height: usize,
    x: f64,
    y: f64,
    angle: f64,
    stroke_length: f64,
    detail: f64,
    palette: Option<&OilPalette>,
    palette_strength: f64,
) -> [u32; 3] {
    // Sample along the stroke tangent; exact reference for the minimum sample
    // count is 1 sample when the arc half-length is shorter than half a pixel.
    let half_length = stroke_length * 0.25 * (1.0 - detail);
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
    if let Some(pal) = palette {
        pal.recolorize(carried, scale, palette_strength)
    } else {
        carried
    }
}

/// The colour one brush mark carries along the base stroke length.
#[cfg(test)]
fn dab_colour<P: Picture + ?Sized>(
    picture: &P,
    width: usize,
    height: usize,
    x: f64,
    y: f64,
    angle: f64,
    settings: &Settings,
) -> [u32; 3] {
    dab_colour_scaled(
        picture,
        width,
        height,
        x,
        y,
        angle,
        f64::from(settings.stroke_length),
        settings.detail,
        None,
        0.0,
    )
}

/// Running multi-scale painterly canvas shared across coarse-to-fine brush
/// layers.
struct Canvas {
    /// Accumulated paint colour per pixel in picture scale units.
    rgb: PaintBuffer<[f64; 3]>,
    /// Accumulated physical impasto height per pixel (`0.0` = bare canvas).
    height: PaintBuffer<f64>,
    /// Whether any brush layer has deposited paint at this pixel (`0` or `1`).
    covered: PaintBuffer<u8>,
}

impl Canvas {
    fn allocate(count: usize, policy: &BudgetPolicy) -> R<Self> {
        let rgb = PaintBuffer::<[f64; 3]>::allocate(count, policy, "canvas colour plane")?;
        let height = PaintBuffer::<f64>::allocate(count, policy, "canvas relief height plane")?;
        let covered = PaintBuffer::<u8>::allocate(count, policy, "canvas coverage plane")?;
        Ok(Self {
            rgb,
            height,
            covered,
        })
    }

    fn resident_bytes(count: usize) -> u64 {
        (count as u64).saturating_mul(
            (std::mem::size_of::<[f64; 3]>()
                + std::mem::size_of::<f64>()
                + std::mem::size_of::<u8>()) as u64,
        )
    }
}

/// The brush marks one coarse-to-fine layer lays down.
///
/// Layer 0 lays full-coverage foundation underpainting strokes. Finer layers
/// (`layer.index >= 1`) selectively place tangent-aligned refinement strokes
/// where the running canvas diverges from the palette-guided target picture or
/// along high-confidence contours.
#[allow(clippy::too_many_arguments)]
fn layer_strokes<P: Picture + ?Sized>(
    picture: &P,
    width: usize,
    height: usize,
    settings: &Settings,
    layer: LayerSpec,
    contours: &Contours,
    palette: Option<&OilPalette>,
    canvas: Option<&Canvas>,
    policy: &BudgetPolicy,
    exec: &BandExecution,
    workers: usize,
) -> R<(Strokes, usize)> {
    let spacing = layer.spacing;
    let cells_x = ((width as f64) / spacing).ceil().max(1.0) as usize;
    let cells_y = ((height as f64) / spacing).ceil().max(1.0) as usize;
    let count = cells_x
        .checked_mul(cells_y)
        .ok_or("The stroke lattice size overflows")?;
    let mut dabs = PaintBuffer::<Dab>::allocate(count, policy, "brush marks")?;
    let width_of_direction = settings.direction_width();
    let scale = f64::from(picture.scale());
    // Odd coprime salt multiplier so each coarse-to-fine layer draws an
    // independent deterministic placement sequence from the same seed.
    let layer_salt = u64::from(layer.index).wrapping_mul(17);
    // Detail-driven refinement thresholds derived directly from the [0, 1]
    // `detail` share and the dyadic layer scale factor without fixed clamps.
    let refine_error_threshold = (1.0 - settings.detail) * 0.25 * layer.scale_factor;
    let refine_contour_threshold = 0.5 * (1.0 - settings.detail);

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
                let offset_x = cell_hash(settings.seed, gx as u64, gy as u64, 1 + layer_salt);
                let offset_y = cell_hash(settings.seed, gx as u64, gy as u64, 2 + layer_salt);
                let bearing = cell_hash(settings.seed, gx as u64, gy as u64, 3 + layer_salt);
                let bristle_p = cell_hash(settings.seed, gx as u64, gy as u64, 4 + layer_salt);
                let bristle_f = cell_hash(settings.seed, gx as u64, gy as u64, 5 + layer_salt);
                // Sub-cell jitter keeps each stroke centre strictly inside its
                // own lattice cell (±0.45 cells around the cell midpoint).
                let x = (gx as f64 + 0.5) * spacing + (hash_unit(offset_x) - 0.5) * 0.9 * spacing;
                let y = (gy as f64 + 0.5) * spacing + (hash_unit(offset_y) - 0.5) * 0.9 * spacing;
                let column = (x.round().max(0.0) as usize).min(width - 1);
                let row = (y.round().max(0.0) as usize).min(height - 1);
                let index = row * width + column;
                let raw_strength = f64::from(contours.strength[index]) / 255.0;

                // Finer layers focus detail strokes where colour error against
                // the target or contour strength justifies refinement, keeping
                // broad expressive foundation strokes visible in smooth areas.
                if let Some(prev_canvas) = canvas {
                    if prev_canvas.covered.data[index] != 0 {
                        let target_raw = picture.colour(index);
                        let target = if let Some(pal) = palette {
                            pal.recolorize(target_raw, scale, settings.palette_strength)
                        } else {
                            target_raw
                        };
                        let current = prev_canvas.rgb.data[index];
                        let dr = (f64::from(target[0]) - current[0]) / scale;
                        let dg = (f64::from(target[1]) - current[1]) / scale;
                        let db = (f64::from(target[2]) - current[2]) / scale;
                        let color_error = ((dr * dr + dg * dg + db * db) / 3.0).sqrt();
                        if color_error < refine_error_threshold
                            && raw_strength < refine_contour_threshold
                        {
                            continue;
                        }
                    }
                }

                let base = std::f64::consts::TAU * hash_unit(bearing);
                let firm = raw_strength * settings.anisotropy;
                let held = (contours.bins[index] as f64 + 0.5) * width_of_direction;
                let (base_sine, base_cosine) = base.sin_cos();
                let (held_sine, held_cosine) = held.sin_cos();
                let mut direction_x = (1.0 - firm) * base_cosine + firm * held_cosine;
                let mut direction_y = (1.0 - firm) * base_sine + firm * held_sine;
                let length = (direction_x * direction_x + direction_y * direction_y).sqrt();
                // Exact reference: IEEE 754 binary64 machine epsilon guards
                // near-zero resultant direction vectors.
                let angle = if length > f64::EPSILON {
                    direction_x /= length;
                    direction_y /= length;
                    direction_y.atan2(direction_x)
                } else {
                    base
                };
                let colour = dab_colour_scaled(
                    picture,
                    width,
                    height,
                    x,
                    y,
                    angle,
                    layer.stroke_length,
                    settings.detail,
                    palette,
                    settings.palette_strength,
                );
                let slot = &mut part[(gy - top) * cells_x + gx];
                slot.active = true;
                slot.x = x;
                slot.y = y;
                slot.angle = angle;
                slot.colour = colour;
                slot.bristle_phase = hash_unit(bristle_p);
                // 2.5 to 5.5 procedural bristle ridges across the brush width.
                slot.bristle_freq = 2.5 + 3.0 * hash_unit(bristle_f);
            }
        }
        Ok(())
    })?;
    let active_count = dabs.data.iter().filter(|d| d.active).count() as u64;
    Ok((
        Strokes {
            dabs: dabs.data,
            active_count,
            cells_x,
            cells_y,
            spacing,
        },
        used_workers,
    ))
}

/// The pigment and impasto brush-relief height that one brush layer leaves on
/// one horizontal band of pixels.
fn accumulate_layer(
    strokes: &Strokes,
    layer: LayerSpec,
    width: usize,
    top: usize,
    bottom: usize,
    paint: &mut [Paint],
) {
    let rows = bottom.saturating_sub(top);
    if rows == 0 {
        return;
    }
    // `layer_schedule` enforces the 1-pixel image-resolution floor, so both
    // half-extents are at least 0.5 pixels.
    let half_length = layer.stroke_length * 0.5;
    let half_width = layer.brush_size * 0.5;
    let reach = half_length + half_width;
    let spacing = strokes.spacing;
    let first_row = ((top as f64 - reach) / spacing).floor().max(0.0) as usize;
    let last_row = (((bottom as f64 + reach) / spacing).ceil() as usize)
        .min(strokes.cells_y)
        .max(first_row);
    for gy in first_row..last_row {
        for gx in 0..strokes.cells_x {
            let dab = &strokes.dabs[gy * strokes.cells_x + gx];
            if !dab.active {
                continue;
            }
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
                    let u = along / half_length;
                    let v = across / half_width;
                    let base_r2 = u * u + v * v;
                    if base_r2 >= 1.0 {
                        continue;
                    }
                    // Multi-frequency hog-bristle height grooves running along
                    // the stroke tangent, with feathered dry-brush tail reach.
                    let groove1 =
                        (std::f64::consts::TAU * (dab.bristle_freq * v + dab.bristle_phase)).cos();
                    let groove2 = (std::f64::consts::TAU
                        * (dab.bristle_freq * 2.13 * v - dab.bristle_phase * 0.7))
                        .sin();
                    // Multi-frequency bristle grooves along the stroke tangent:
                    // since cos and sin lie in [-1, 1], 0.72 + 0.18*g1 + 0.10*g2
                    // is mathematically in [0.44, 1.0] with no clamp required.
                    let bristles = 0.72 + 0.18 * groove1 + 0.10 * groove2;
                    let tip_feather = if u > 0.25 {
                        (u - 0.25) * 0.18 * (1.0 - bristles)
                    } else {
                        0.0
                    };
                    let radius = base_r2 + tip_feather;
                    if radius >= 1.0 {
                        continue;
                    }
                    let falloff = (1.0 - radius) * (1.0 - radius);
                    let weight = (falloff * (0.78 + 0.22 * bristles) * WEIGHT_SCALE as f64).round();
                    if weight < 1.0 {
                        continue;
                    }
                    // Physical impasto profile: paint beads along lateral brush
                    // edges and tapers toward the dry tail. Because u^2 + v^2 < 1,
                    // load_taper lies in (0.75, 1.0) and ridge lies in [0.0, 1.0]
                    // with no clamp required.
                    let envelope = (1.0 - radius).sqrt();
                    let rim_bead = 1.0 + 0.45 * (v * v) * (1.0 - 0.4 * u.max(0.0));
                    let load_taper = 1.0 - 0.25 * (u + 1.0) * 0.5;
                    let ridge = (0.55 + 0.45 * bristles) * rim_bead * load_taper * envelope;
                    let height_fixed = (ridge * HEIGHT_SCALE as f64).round() as u64;
                    let weight = weight as u64;
                    let slot = &mut paint[row + x];
                    slot.weight += weight;
                    slot.red += u64::from(dab.colour[0]) * weight;
                    slot.green += u64::from(dab.colour[1]) * weight;
                    slot.blue += u64::from(dab.colour[2]) * weight;
                    slot.height += height_fixed * weight;
                }
            }
        }
    }
}

/// Composite one accumulated brush layer onto the running multi-scale canvas
/// in deterministic row bands.
fn composite_layer(
    paint: &[Paint],
    canvas: &mut Canvas,
    layer: LayerSpec,
    width: usize,
    exec: &BandExecution,
    plan: &[(usize, usize)],
) -> R<usize> {
    let paint_parts = plane_chunks(paint, width, plan)?;
    let rgb_parts = split_plane(&mut canvas.rgb.data, width, plan)?;
    let height_parts = split_plane(&mut canvas.height.data, width, plan)?;
    let cov_parts = split_plane(&mut canvas.covered.data, width, plan)?;
    let mut items = Vec::new();
    items
        .try_reserve_exact(plan.len())
        .map_err(|err| format!("Oil paint could not allocate canvas composite queue: {err}"))?;
    for ((top, bottom), (((p, rgb), h), cov)) in plan.iter().copied().zip(
        paint_parts
            .into_iter()
            .zip(rgb_parts)
            .zip(height_parts)
            .zip(cov_parts),
    ) {
        items.push((top, bottom, (p, rgb, h, cov)));
    }
    let is_foundation = layer.index == 0;
    run_bands(exec, items, |_top, _bottom, (p, rgb, h, cov)| {
        for i in 0..p.len() {
            let slot = &p[i];
            if slot.weight == 0 {
                continue;
            }
            let w = slot.weight as f64;
            let lr = slot.red as f64 / w;
            let lg = slot.green as f64 / w;
            let lb = slot.blue as f64 / w;
            let lh = (slot.height as f64 / w) / HEIGHT_SCALE as f64;
            if is_foundation || cov[i] == 0 {
                rgb[i] = [lr, lg, lb];
                h[i] = lh;
                cov[i] = 1;
            } else {
                // Exact reference: [0, 1] unit opacity share normalized against
                // one full fixed-point brush deposit (`WEIGHT_SCALE`). Finer
                // layers deposit additional relief proportional to their dyadic
                // scale factor directly onto the existing underpainting stack.
                let opacity = (w / WEIGHT_SCALE as f64).clamp(0.0, 1.0);
                rgb[i][0] = rgb[i][0] * (1.0 - opacity) + lr * opacity;
                rgb[i][1] = rgb[i][1] * (1.0 - opacity) + lg * opacity;
                rgb[i][2] = rgb[i][2] * (1.0 - opacity) + lb * opacity;
                h[i] += lh * layer.scale_factor * opacity;
                cov[i] = 1;
            }
        }
        Ok(())
    })
}

/// Two-scale organic linen canvas weave height in `[0.0, 1.0]`.
fn weave(x: usize, y: usize, settings: &Settings) -> f64 {
    let period = f64::from(settings.canvas_grain);
    let phase = (settings.seed % 360) as f64 / 360.0 * period;
    let xf = x as f64 + phase;
    let yf = y as f64 + phase;
    let across = std::f64::consts::TAU * xf / period;
    let down = std::f64::consts::TAU * yf / period;
    // Plain-weave over-under interlacing with subtle secondary yarn texture.
    let warp = 0.5 + 0.5 * across.sin();
    let weft = 0.5 + 0.5 * down.sin();
    let sub_thread = 0.5 + 0.5 * (across * 2.0 + down).sin() * (down * 2.0 - across).cos();
    let cell_x = (x as u64) / u64::from(settings.canvas_grain).max(1);
    let cell_y = (y as u64) / u64::from(settings.canvas_grain).max(1);
    let slub = hash_unit(cell_hash(settings.seed, cell_x, cell_y, 991));
    (0.76 * (warp * weft) + 0.14 * sub_thread + 0.10 * slub).clamp(0.0, 1.0)
}

/// Compute the combined physical surface height (impasto brush relief + canvas
/// weave tooth) and apply directional half-vector raking light before mixing
/// the finished oil painting back onto `picture`.
fn compose<P: Picture + ?Sized>(
    picture: &mut P,
    canvas: &Canvas,
    settings: &Settings,
    width: usize,
    height: usize,
    policy: &BudgetPolicy,
    exec: &BandExecution,
    plan: &[(usize, usize)],
) -> R<(u64, u64, f64, usize)> {
    let count = width * height;
    let scale = f64::from(picture.scale());
    let blend = settings.blend;
    let relief = settings.paint_relief;
    let canvas_tex = settings.canvas_texture;

    // Build combined physical surface heightfield so surface normals reflect
    // both impasto brush ridges and uncovered canvas weave.
    let mut surface = if relief > 0.0 {
        let mut buf = PaintBuffer::<f64>::allocate(count, policy, "impasto surface heightfield")?;
        let h_parts = plane_chunks(&canvas.height.data, width, plan)?;
        let out_parts = split_plane(&mut buf.data, width, plan)?;
        let mut items = Vec::new();
        items
            .try_reserve_exact(plan.len())
            .map_err(|err| format!("Oil paint could not allocate relief height queue: {err}"))?;
        for ((top, bottom), (hp, out)) in
            plan.iter().copied().zip(h_parts.into_iter().zip(out_parts))
        {
            items.push((top, bottom, (hp, out)));
        }
        run_bands(exec, items, |top, bottom, (hp, out)| {
            for y in top..bottom {
                let row_off = (y - top) * width;
                for x in 0..width {
                    let paint_h = hp[row_off + x];
                    let canvas_h = if canvas_tex > 0.0 {
                        weave(x, y, settings)
                    } else {
                        0.0
                    };
                    // Thick impasto paint smoothly fills canvas valleys via
                    // the unclamped rational coat fraction `h / (1 + h)` in [0, 1).
                    let coat = paint_h / (1.0 + paint_h);
                    let canvas_show = (1.0 - 0.5 * coat) * canvas_tex;
                    out[row_off + x] = paint_h * relief + canvas_h * canvas_show;
                }
            }
            Ok(())
        })?;
        Some(buf)
    } else {
        None
    };

    // Precompute directional raking gallery light vector (elevation 35 deg,
    // azimuth `settings.light_angle` degrees) and viewing half-vector.
    let azimuth = settings.light_angle.to_radians();
    let elevation = 35.0_f64.to_radians();
    let (sin_e, cos_e) = elevation.sin_cos();
    let (sin_a, cos_a) = azimuth.sin_cos();
    let lx = cos_e * cos_a;
    let ly = cos_e * sin_a;
    let lz = sin_e;
    let hx = lx;
    let hy = ly;
    let hz = lz + 1.0;
    // `lz = sin(35 deg) > 0`, so `hz > 1` and `h_len > 1` always.
    let h_len = (hx * hx + hy * hy + hz * hz).sqrt();
    let (hx, hy, hz) = (hx / h_len, hy / h_len, hz / h_len);
    let slope_gain = 1.65 * relief;

    let mut pixels = 0u64;
    let mut painted = 0u64;
    let mut relief_sum = 0.0f64;
    let mut source = Vec::new();
    let mut result = Vec::new();
    let surface_slice = surface.as_ref().map(|b| b.data.as_slice());

    for y in 0..height {
        picture.read_row(y, &mut source);
        result.clear();
        result.reserve(source.len());
        let y_up = y.saturating_sub(1);
        let y_dn = (y + 1).min(height - 1);
        for x in 0..width {
            let idx = y * width + x;
            let is_painted = canvas.covered.data[idx] != 0;
            let paint_h = canvas.height.data[idx];
            let coat = paint_h / (1.0 + paint_h);
            let carried = if is_painted {
                painted += 1;
                relief_sum += paint_h;
                canvas.rgb.data[idx]
            } else {
                [
                    f64::from(source[x][0]),
                    f64::from(source[x][1]),
                    f64::from(source[x][2]),
                ]
            };

            let grain = if canvas_tex > 0.0 {
                let fill = 1.0 - 0.5 * coat;
                1.0 - canvas_tex * (1.0 - weave(x, y, settings)) * fill
            } else {
                1.0
            };

            let (diffuse_mod, specular) = if let Some(surf) = surface_slice {
                let x_lt = x.saturating_sub(1);
                let x_rt = (x + 1).min(width - 1);
                let dh_dx = (surf[y * width + x_rt] - surf[y * width + x_lt]) * 0.5;
                let dh_dy = (surf[y_dn * width + x] - surf[y_up * width + x]) * 0.5;
                let nx = -dh_dx * slope_gain;
                let ny = -dh_dy * slope_gain;
                let nz = 1.0;
                let inv_n = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
                let (nx, ny, nz) = (nx * inv_n, ny * inv_n, nz * inv_n);
                // Exact reference: cosine-weighted diffuse dot product in
                // [0, 1] and half-vector specular dot product in [0, 1]; a
                // flat surface yields `ndotl == lz` => `diff == 1.0`.
                let ndotl = (nx * lx + ny * ly + nz * lz).max(0.0);
                let diff = 1.0 + relief * (ndotl - lz);
                let ndoth = (nx * hx + ny * hy + nz * hz).max(0.0);
                let spec = ndoth.powf(28.0) * relief * 0.16 * coat * scale;
                (diff, spec)
            } else {
                (1.0, 0.0)
            };

            let mut colour = [0u32; 3];
            for channel in 0..3 {
                let from = f64::from(source[x][channel]);
                // Exact reference: [0, scale] is the output integer sample domain.
                let lit = (carried[channel] * grain * diffuse_mod + specular).clamp(0.0, scale);
                let value = from * (1.0 - blend) + lit * blend;
                colour[channel] = value.round().clamp(0.0, scale) as u32;
            }
            result.push(colour);
            pixels += 1;
        }
        picture.write_row(y, &result);
    }
    let _ = surface.take();
    let mean_relief = if painted > 0 {
        relief_sum / painted as f64
    } else {
        0.0
    };
    let compose_workers = if relief > 0.0 {
        plan.len().min(exec.workers).max(1)
    } else {
        1
    };
    Ok((pixels, painted, mean_relief, compose_workers))
}

/// Paint one picture and report what the painting measured.
///
/// The memory carries the contour direction and clip palette of previous
/// frames, so a clip keeps stable strokes and pigment harmony from one frame
/// to the next. A picture that is painted on its own starts fresh.
pub fn paint<P: Picture + ?Sized>(
    picture: &mut P,
    settings: &Settings,
    mut memory: Option<&mut FrameMemory>,
    policy: &BudgetPolicy,
) -> R<Report> {
    let started = Instant::now();
    settings.validate()?;
    let width = picture.width();
    let height = picture.height();
    let mut report = Report::default();
    if width == 0 || height == 0 {
        let frame_memory_bytes = memory.as_deref().map_or(0, FrameMemory::resident_bytes);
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

    // Stage 1: Perceptual OKLab palette extraction (reused across frames of a
    // clip via FrameMemory when present).
    let mut palette_workers = 1usize;
    let owned_palette: Option<OilPalette> = if settings.palette_strength > 0.0 {
        let cached = memory.as_deref().and_then(|mem| {
            if mem.palette_requested == settings.palette_colors {
                mem.palette.clone()
            } else {
                None
            }
        });
        if let Some(existing) = cached {
            Some(existing)
        } else {
            let (derived, used) = OilPalette::extract(
                picture,
                width,
                height,
                settings.palette_colors,
                &exec,
                &plan,
                policy,
            )?;
            palette_workers = used;
            if let Some(mem) = memory.as_deref_mut() {
                mem.store_palette(derived.clone(), settings.palette_colors, policy)?;
            }
            Some(derived)
        }
    } else {
        None
    };
    let palette_ref = owned_palette.as_ref();
    report.palette_colors_extracted = palette_ref.map_or(0, OilPalette::len);
    report.palette_oklab = palette_ref.map_or_else(Vec::new, |palette| palette.colours.clone());

    // Stage 2: Structure-tensor contour direction & coherence analysis.
    let (contours, device, cpu_backend, fallback, contours_peak_bytes, contour_workers) = contours(
        picture,
        width,
        height,
        settings,
        memory.as_deref_mut(),
        policy,
        &exec,
        &plan,
    )?;
    let frame_memory_bytes = memory.as_deref().map_or(0, FrameMemory::resident_bytes);
    let count = width * height;
    let contours_out_bytes =
        (count as u64) * (std::mem::size_of::<u32>() + std::mem::size_of::<u8>()) as u64;

    // Stage 3: Coarse-to-fine multi-scale brush layers with procedural bristle
    // height accumulation and deterministic whole-number compositing.
    let layers = settings.layer_schedule();
    let mut canvas = Canvas::allocate(count, policy)?;
    let canvas_bytes = Canvas::resident_bytes(count);
    let mut paint_buf = PaintBuffer::<Paint>::allocate(count, policy, "paint accumulator")?;
    let paint_bytes = (count * std::mem::size_of::<Paint>()) as u64;

    let mut total_strokes = 0u64;
    let mut layer_strokes_counts = Vec::with_capacity(layers.len());
    let mut peak_strokes_bytes = 0u64;
    let mut stroke_workers = 1usize;
    let mut accumulate_workers = 1usize;

    for &layer in &layers {
        let prev_canvas = if layer.index == 0 {
            None
        } else {
            Some(&canvas)
        };
        let (layer_dabs, s_workers) = layer_strokes(
            picture,
            width,
            height,
            settings,
            layer,
            &contours,
            palette_ref,
            prev_canvas,
            policy,
            &exec,
            workers,
        )?;
        stroke_workers = stroke_workers.max(s_workers);
        peak_strokes_bytes =
            peak_strokes_bytes.max((layer_dabs.dabs.len() * std::mem::size_of::<Dab>()) as u64);
        total_strokes = total_strokes.saturating_add(layer_dabs.active_count);
        layer_strokes_counts.push(layer_dabs.active_count);

        if layer_dabs.active_count == 0 {
            continue;
        }
        paint_buf.data.fill(Paint::default());
        let acc_used = {
            let chunks = split_plane(&mut paint_buf.data, width, &plan)?;
            let mut items = Vec::new();
            items
                .try_reserve_exact(plan.len())
                .map_err(|err| format!("Oil paint could not allocate paint band queue: {err}"))?;
            for ((top, bottom), chunk) in plan.iter().copied().zip(chunks) {
                items.push((top, bottom, chunk));
            }
            run_bands(&exec, items, |top, bottom, chunk| {
                accumulate_layer(&layer_dabs, layer, width, top, bottom, chunk);
                Ok(())
            })?
        };
        accumulate_workers = accumulate_workers.max(acc_used);
        let comp_used = composite_layer(&paint_buf.data, &mut canvas, layer, width, &exec, &plan)?;
        accumulate_workers = accumulate_workers.max(comp_used);
    }

    drop(contours);
    drop(paint_buf);

    // Stage 4: Canvas weave interaction + impasto relief normal-map lighting.
    let (pixels, covered, mean_relief, compose_workers) = compose(
        picture, &canvas, settings, width, height, policy, &exec, &plan,
    )?;
    let surface_bytes = if settings.paint_relief > 0.0 {
        (count * std::mem::size_of::<f64>()) as u64
    } else {
        0
    };
    let measured_workers = palette_workers
        .max(contour_workers)
        .max(stroke_workers)
        .max(accumulate_workers)
        .max(compose_workers)
        .max(1);
    let peak_working_bytes = contours_peak_bytes
        .max(
            contours_out_bytes
                .saturating_add(canvas_bytes)
                .saturating_add(paint_bytes)
                .saturating_add(peak_strokes_bytes),
        )
        .max(canvas_bytes.saturating_add(surface_bytes));
    let resident_bytes = peak_working_bytes.saturating_add(frame_memory_bytes);
    report.strokes = total_strokes;
    report.layer_geometry = layers
        .iter()
        .enumerate()
        .map(|(position, layer)| LayerGeometry {
            index: layer.index,
            brush_size: layer.brush_size,
            stroke_length: layer.stroke_length,
            spacing: layer.spacing,
            scale_factor: layer.scale_factor,
            strokes: layer_strokes_counts.get(position).copied().unwrap_or(0),
        })
        .collect();
    report.layer_strokes = layer_strokes_counts;
    report.layers_executed = layers.len() as u32;
    report.mean_relief = mean_relief;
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
            .map(|index| disc_os_ffi::simd_kernels::oil_paint_luma(picture.colour(index), 255.0))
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

    /// A picture whose colours use every luma weight.
    fn varied(width: usize, height: usize) -> Vec<u8> {
        let mut rgba = vec![0u8; width * height * 4];
        for index in 0..width * height {
            let offset = index * 4;
            rgba[offset] = (index * 37 % 256) as u8;
            rgba[offset + 1] = (index * 91 % 256) as u8;
            rgba[offset + 2] = (index * 53 % 256) as u8;
            rgba[offset + 3] = 255;
        }
        rgba
    }

    /// The luma an accelerator measures, in the form the accelerator path
    /// asks for: the device accumulates the weighted colour sum with fused
    /// multiply-add and the host divides it by the weight units and the
    /// picture scale.
    fn accelerator_luma(colour: [u32; 3], scale: f32) -> f32 {
        let mut sum = 0.0f32;
        for (weight, channel) in [
            (
                disc_os_ffi::simd_kernels::OIL_PAINT_LUMA_WEIGHT_RED,
                colour[0],
            ),
            (
                disc_os_ffi::simd_kernels::OIL_PAINT_LUMA_WEIGHT_GREEN,
                colour[1],
            ),
            (
                disc_os_ffi::simd_kernels::OIL_PAINT_LUMA_WEIGHT_BLUE,
                colour[2],
            ),
        ] {
            sum = weight.mul_add(channel as f32, sum);
        }
        sum / (disc_os_ffi::simd_kernels::OIL_PAINT_LUMA_WEIGHT_UNITS * scale)
    }

    #[test]
    fn an_accelerator_measurement_reproduces_the_host_measurement_bit_for_bit() {
        let (width, height) = (32, 24);
        let mut data = varied(width, height);
        let picture = Bytes8 {
            data: &mut data,
            width,
            height,
        };
        let size = width * height;
        let settings = settings_for(1);
        let budget = policy();
        let plan = band_plan(height, 1, &budget).unwrap();
        let exec = BandExecution::new(&settings, 1, &budget);
        let (scalar_plane, _) = cpu_luma_plane(
            &picture,
            width,
            height,
            &budget,
            &exec,
            &plan,
            false,
            &AtomicU8::new(0),
        )
        .unwrap();
        let (vector_plane, _) = cpu_luma_plane(
            &picture,
            width,
            height,
            &budget,
            &exec,
            &plan,
            true,
            &AtomicU8::new(0),
        )
        .unwrap();
        let device: Vec<f32> = (0..size)
            .map(|index| accelerator_luma(picture.colour(index), 255.0))
            .collect();
        validate_luma_readback(&picture, &device, size)
            .expect("the accelerator measurement must be accepted");
        for index in 0..size {
            let reference = disc_os_ffi::simd_kernels::oil_paint_luma(picture.colour(index), 255.0);
            assert_eq!(
                device[index].to_bits(),
                reference.to_bits(),
                "the accelerator measurement differs from the reference at pixel {index}"
            );
            assert_eq!(
                scalar_plane.data[index].to_bits(),
                reference.to_bits(),
                "the scalar measurement differs from the reference at pixel {index}"
            );
            assert_eq!(
                vector_plane.data[index].to_bits(),
                reference.to_bits(),
                "the vector measurement differs from the reference at pixel {index}"
            );
        }
    }

    #[test]
    fn a_measurement_inside_the_old_rounding_tolerance_is_still_refused() {
        let (width, height) = (32, 24);
        let mut data = varied(width, height);
        let picture = Bytes8 {
            data: &mut data,
            width,
            height,
        };
        let size = width * height;
        let mut output: Vec<f32> = (0..size)
            .map(|index| disc_os_ffi::simd_kernels::oil_paint_luma(picture.colour(index), 255.0))
            .collect();
        let reference = output[0];
        output[0] = reference + 1e-5;
        assert!(
            (output[0] - reference).abs() < 1e-4,
            "the change must stay inside the tolerance the old check accepted"
        );
        assert!(
            validate_luma_readback(&picture, &output, size).is_err(),
            "a measurement that is merely close must not be accepted"
        );
    }

    #[test]
    fn large_brushes_shrink_to_the_one_pixel_floor_without_repeating_a_layer() {
        let settings = Settings {
            brush_size: u32::MAX,
            stroke_length: u32::MAX,
            brush_layers: 64,
            ..Settings::default()
        };
        let layers = settings.layer_schedule();
        assert!(
            !layers.is_empty(),
            "a large brush still lays its underpainting layers"
        );
        assert_eq!(
            layers[0].brush_size,
            f64::from(u32::MAX),
            "the first layer must use the whole brush the caller asked for"
        );
        for pair in layers.windows(2) {
            assert!(
                pair[1].brush_size < pair[0].brush_size,
                "layer {} repeats the brush of layer {}",
                pair[1].index,
                pair[0].index
            );
            assert!(
                pair[1].stroke_length < pair[0].stroke_length,
                "layer {} repeats the stroke of layer {}",
                pair[1].index,
                pair[0].index
            );
        }
        let last = layers.last().unwrap();
        assert_eq!(
            last.brush_size, 1.0,
            "the schedule must reach the one pixel floor"
        );
        assert_eq!(
            last.stroke_length, 1.0,
            "the schedule must reach the one pixel floor"
        );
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
        let (read, _device, _cpu_backend, _fallback, _peak, _used_workers) = contours(
            &picture, width, height, &settings, None, &budget, &exec, &plan,
        )
        .unwrap();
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
        let simd_report = paint_bytes(
            &mut simd_buf,
            width,
            height,
            &simd_settings,
            None,
            &policy(),
        )
        .unwrap();
        let auto_report = paint_bytes(
            &mut auto_buf,
            width,
            height,
            &auto_settings,
            None,
            &policy(),
        )
        .unwrap();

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
            * (std::mem::size_of::<f32>() + std::mem::size_of::<u32>() + std::mem::size_of::<u8>()))
            as u64;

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
        let yolo_cfg =
            crate::memory_budget::BudgetConfig::new(crate::memory_budget::ResourceMode::Yolo);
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
        let expected_total_mem = expected_frame_mem
            + (with.palette_colors_extracted * std::mem::size_of::<[f64; 3]>()) as u64;
        assert_eq!(
            memory.resident_bytes(),
            expected_total_mem,
            "FrameMemory resident_bytes must account for both contour history and clip palette"
        );
        assert_eq!(
            with.execution.resident_bytes,
            without.execution.resident_bytes + memory.resident_bytes(),
            "execution receipt resident_bytes must include persistent FrameMemory"
        );
    }

    #[test]
    fn accelerator_min_edge_is_runtime_configurable_and_controls_dispatch_cutoff() {
        assert_eq!(DEFAULT_ACCELERATOR_MIN_EDGE, 0);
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
        let report_raised = paint_bytes(&mut buf, width, height, &raised, None, &policy()).unwrap();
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
            reason, "hardware accelerators are disabled by active policy",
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
        let std_cfg =
            crate::memory_budget::BudgetConfig::new(crate::memory_budget::ResourceMode::Standard);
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
                handle
                    .join()
                    .expect("concurrent default oil paint band job completes");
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
        let yolo_cfg =
            crate::memory_budget::BudgetConfig::new(crate::memory_budget::ResourceMode::Yolo);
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

    /// Rich multi-hue scene with smooth background, curved shape, and fine
    /// detail stripes for visual-quality benchmarks.
    fn rich_scene(width: usize, height: usize) -> Vec<u8> {
        let mut rgba = vec![0u8; width * height * 4];
        let cx = width as f64 * 0.55;
        let cy = height as f64 * 0.52;
        let r_outer = (width.min(height) as f64) * 0.28;
        let r_inner = r_outer * 0.48;
        for y in 0..height {
            for x in 0..width {
                let offset = (y * width + x) * 4;
                let fx = x as f64 / width.max(1) as f64;
                let fy = y as f64 / height.max(1) as f64;
                let dx = x as f64 - cx;
                let dy = y as f64 - cy;
                let dist = (dx * dx + dy * dy).sqrt();
                let jitter = ((x * 37 + y * 91) % 19) as i32 - 9;
                let (mut r, mut g, mut b) = if dist < r_inner {
                    // Warm ochre / gold core with thin radial detail spokes.
                    let angle = dy.atan2(dx);
                    let spoke = if (angle * 6.0).sin() > 0.65 { 36 } else { 0 };
                    (224 + spoke, 172 + spoke / 2, 48)
                } else if dist < r_outer {
                    // Deep crimson ring.
                    (184, 42, 52)
                } else if y > height * 3 / 4 && (x / 2) % 2 == 0 {
                    // Fine vertical detail bars along the bottom horizon.
                    (36, 98, 62)
                } else if y > height * 3 / 4 {
                    (218, 206, 176)
                } else {
                    // Smooth sky-blue gradient with subtle noise.
                    (
                        (44.0 + 36.0 * fx) as i32,
                        (96.0 + 52.0 * fy) as i32,
                        (168.0 + 48.0 * (1.0 - fy)) as i32,
                    )
                };
                r = (r + jitter).clamp(0, 255);
                g = (g + jitter / 2).clamp(0, 255);
                b = (b - jitter / 2).clamp(0, 255);
                rgba[offset] = r as u8;
                rgba[offset + 1] = g as u8;
                rgba[offset + 2] = b as u8;
                rgba[offset + 3] = 255;
            }
        }
        rgba
    }

    #[test]
    fn palette_extraction_and_recolorization_harmonize_colours_in_oklab() {
        let width = 96;
        let height = 72;
        let source = rich_scene(width, height);
        let budget = policy();

        let mut source_copy = source.clone();
        let picture = Bytes8 {
            data: &mut source_copy,
            width,
            height,
        };
        let settings = Settings {
            brush_size: 8,
            stroke_length: 20,
            palette_colors: 6,
            palette_strength: 0.9,
            paint_relief: 0.0,
            canvas_texture: 0.0,
            blend: 1.0,
            workers: 2,
            ..Settings::default()
        };
        let plan = band_plan(height, 2, &budget).unwrap();
        let exec = BandExecution::new(&settings, 2, &budget);
        let (palette, _) = OilPalette::extract(
            &picture,
            width,
            height,
            settings.palette_colors,
            &exec,
            &plan,
            &budget,
        )
        .unwrap();
        assert_eq!(palette.len(), 6);

        let mut unguided = source.clone();
        let mut unguided_settings = settings;
        unguided_settings.palette_strength = 0.0;
        let unguided_report = paint_bytes(
            &mut unguided,
            width,
            height,
            &unguided_settings,
            None,
            &budget,
        )
        .unwrap();
        assert_eq!(unguided_report.palette_colors_extracted, 0);

        let mut guided = source.clone();
        let guided_report =
            paint_bytes(&mut guided, width, height, &settings, None, &budget).unwrap();
        assert_eq!(guided_report.palette_colors_extracted, 6);

        let mean_palette_dist = |buf: &[u8]| -> f64 {
            let mut total = 0.0;
            let n = width * height;
            for px in buf.chunks_exact(4).take(n) {
                let lab = srgb_to_oklab([
                    f64::from(px[0]) / 255.0,
                    f64::from(px[1]) / 255.0,
                    f64::from(px[2]) / 255.0,
                ]);
                total += palette.nearest_distance(lab);
            }
            total / n as f64
        };
        let dist_unguided = mean_palette_dist(&unguided);
        let dist_guided = mean_palette_dist(&guided);
        assert!(
            dist_guided < dist_unguided * 0.70,
            "palette-guided recolorization must pull painted pixels measurably closer to extracted OKLab palette (guided={dist_guided:.4} vs unguided={dist_unguided:.4})"
        );

        // Worker-count invariance holds with palette guidance enabled.
        let mut one_worker = source.clone();
        let mut one_settings = settings;
        one_settings.workers = 1;
        paint_bytes(&mut one_worker, width, height, &one_settings, None, &budget).unwrap();
        assert_eq!(
            guided, one_worker,
            "palette-guided oil painting must be bit-identical across worker counts"
        );
    }

    #[test]
    fn multiscale_coarse_to_fine_layers_improve_structural_fidelity_over_single_scale() {
        let width = 96;
        let height = 72;
        let source = rich_scene(width, height);
        let budget = policy();

        let base = Settings {
            brush_size: 12,
            stroke_length: 28,
            detail: 0.45,
            palette_strength: 0.25,
            paint_relief: 0.0,
            canvas_texture: 0.0,
            blend: 1.0,
            workers: 2,
            ..Settings::default()
        };
        let mut single_settings = base;
        single_settings.brush_layers = 1;
        let mut multi_settings = base;
        multi_settings.brush_layers = 3;

        let mut single_buf = source.clone();
        let mut multi_buf = source.clone();
        let single_rep = paint_bytes(
            &mut single_buf,
            width,
            height,
            &single_settings,
            None,
            &budget,
        )
        .unwrap();
        let multi_rep = paint_bytes(
            &mut multi_buf,
            width,
            height,
            &multi_settings,
            None,
            &budget,
        )
        .unwrap();

        assert_eq!(single_rep.layers_executed, 1);
        assert_eq!(single_rep.layer_strokes.len(), 1);
        assert_eq!(multi_rep.layers_executed, 3);
        assert_eq!(multi_rep.layer_strokes.len(), 3);
        assert!(
            multi_rep.layer_strokes[1] > 0 && multi_rep.layer_strokes[2] > 0,
            "finer layers must lay targeted refinement strokes: {:?}",
            multi_rep.layer_strokes
        );
        assert!(multi_rep.strokes > single_rep.strokes);

        let rmse = |buf: &[u8]| -> f64 {
            let mut sum = 0.0;
            let n = width * height * 3;
            for (a, b) in buf.chunks_exact(4).zip(source.chunks_exact(4)) {
                for c in 0..3 {
                    let d = f64::from(a[c]) - f64::from(b[c]);
                    sum += d * d;
                }
            }
            (sum / n as f64).sqrt()
        };
        let single_rmse = rmse(&single_buf);
        let multi_rmse = rmse(&multi_buf);
        assert!(
            multi_rmse < single_rmse * 0.90,
            "coarse-to-fine multi-scale layers must preserve finer scene structure better than single-scale coarse strokes (multi_rmse={multi_rmse:.2} vs single_rmse={single_rmse:.2})"
        );
    }

    #[test]
    fn impasto_brush_relief_produces_directional_lighting_and_reverses_under_opposite_light() {
        let width = 80;
        let height = 64;
        let source = rich_scene(width, height);
        let budget = policy();

        let base = Settings {
            brush_size: 10,
            stroke_length: 24,
            brush_layers: 3,
            palette_strength: 0.3,
            canvas_texture: 0.0,
            blend: 1.0,
            workers: 2,
            ..Settings::default()
        };
        let mut flat_settings = base;
        flat_settings.paint_relief = 0.0;
        let mut lit_east_settings = base;
        lit_east_settings.paint_relief = 0.8;
        lit_east_settings.light_angle = 0.0;
        let mut lit_west_settings = base;
        lit_west_settings.paint_relief = 0.8;
        lit_west_settings.light_angle = 180.0;

        let mut flat = source.clone();
        let mut east = source.clone();
        let mut west = source.clone();
        let flat_rep =
            paint_bytes(&mut flat, width, height, &flat_settings, None, &budget).unwrap();
        let east_rep =
            paint_bytes(&mut east, width, height, &lit_east_settings, None, &budget).unwrap();
        let west_rep =
            paint_bytes(&mut west, width, height, &lit_west_settings, None, &budget).unwrap();

        assert!(
            east_rep.mean_relief > 0.15,
            "impasto heightfield must accumulate real non-zero relief: {}",
            east_rep.mean_relief
        );
        assert_ne!(
            east, flat,
            "paint_relief > 0 must shade impasto bristle ridges"
        );
        assert_ne!(
            east, west,
            "rotating light_angle by 180 degrees must change impasto directional shading"
        );
        assert_eq!(flat_rep.strokes, east_rep.strokes);
        assert_eq!(east_rep.strokes, west_rep.strokes);

        // Signed luminance delta from flat paint under 0 deg vs 180 deg raking
        // light must be strongly negatively correlated (bright side flips to shadow).
        let mut dot = 0.0f64;
        let mut norm_e = 0.0f64;
        let mut norm_w = 0.0f64;
        let luma = |px: &[u8]| {
            0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2])
        };
        for ((f, e), w) in flat
            .chunks_exact(4)
            .zip(east.chunks_exact(4))
            .zip(west.chunks_exact(4))
        {
            let lf = luma(f);
            let de = luma(e) - lf;
            let dw = luma(w) - lf;
            dot += de * dw;
            norm_e += de * de;
            norm_w += dw * dw;
        }
        let corr = dot / (norm_e.sqrt() * norm_w.sqrt()).max(1e-9);
        assert!(
            corr < -0.35,
            "opposite raking light angles must invert diffuse impasto shading polarity (corr={corr:.3})"
        );
    }

    #[test]
    fn new_controls_validate_floors_with_no_artificial_ceilings() {
        let parsed = Settings::from_json(&json!({
            "brush_layers": 12,
            "palette_colors": 512,
            "palette_strength": 0.6,
            "paint_relief": 0.75,
            "light_angle": -135.0,
            "spacing": 8.0,
        }))
        .expect(
            "large brush_layers, palette_colors, spacing above the former 4.0 ceiling, and \
             negative finite light_angle must be accepted",
        );
        assert_eq!(parsed.brush_layers, 12);
        assert_eq!(parsed.palette_colors, 512);
        assert_eq!(parsed.palette_strength, 0.6);
        assert_eq!(parsed.paint_relief, 0.75);
        assert_eq!(parsed.light_angle, -135.0);
        assert_eq!(parsed.spacing, 8.0);

        // The 0.25 floor is the smallest accepted share of the brush width.
        let floored = Settings::from_json(&json!({"spacing": 0.25}))
            .expect("spacing at the 0.25 floor must be accepted");
        assert_eq!(floored.spacing, 0.25);
        floored.validate().expect("the floor itself must validate");

        for bad in [
            json!({"brush_layers": 0}),
            json!({"palette_colors": 1}),
            json!({"palette_strength": 1.2}),
            json!({"paint_relief": -0.1}),
            json!({"spacing": 0.1}),
            json!({"spacing": -1.0}),
            json!({"spacing": 0.0}),
        ] {
            assert!(
                Settings::from_json(&bad).is_err(),
                "expected invalid control {bad} to be refused"
            );
        }
    }

    #[test]
    fn the_receipt_reports_the_measured_multiscale_geometry_and_extracted_palette() {
        let (width, height) = (96, 72);
        let mut source = rich_scene(width, height);
        let budget = policy();
        let settings = Settings {
            brush_size: 12,
            stroke_length: 28,
            brush_layers: 3,
            palette_strength: 0.5,
            palette_colors: 6,
            canvas_texture: 0.0,
            paint_relief: 0.0,
            blend: 1.0,
            workers: 2,
            ..Settings::default()
        };
        let report = paint_bytes(&mut source, width, height, &settings, None, &budget).unwrap();

        // Multi-size coarse-to-fine schedule as executed: every layer paints
        // at a distinct, strictly smaller dyadic geometric scale.
        assert_eq!(report.layer_geometry.len(), 3);
        for (position, layer) in report.layer_geometry.iter().enumerate() {
            assert_eq!(layer.index, position as u32);
            let expected = 0.5_f64.powi(position as i32);
            assert!(
                (layer.scale_factor - expected).abs() < 1e-9,
                "layer {position} scale {} must be the halved dyadic factor {expected}",
                layer.scale_factor
            );
            assert!(
                layer.brush_size > 1.0 && layer.stroke_length > 1.0,
                "layer {position} must paint above the one-pixel resolution floor"
            );
            assert!(
                (layer.spacing - settings.spacing * layer.brush_size).abs() < 1e-9,
                "layer {position} spacing {} must follow the requested share of its brush width",
                layer.spacing
            );
        }
        for pair in report.layer_geometry.windows(2) {
            assert!(
                pair[0].brush_size > pair[1].brush_size,
                "coarse-to-fine layers must strictly shrink: {:?} then {:?}",
                pair[0],
                pair[1]
            );
            assert!(
                pair[0].stroke_length > pair[1].stroke_length,
                "coarse-to-fine strokes must strictly shrink: {:?} then {:?}",
                pair[0],
                pair[1]
            );
        }
        assert_eq!(
            report.strokes,
            report.layer_geometry.iter().map(|l| l.strokes).sum::<u64>()
        );

        // Palette filtering: the extracted swatches the recolorization used
        // are reported alongside the extraction count.
        assert_eq!(report.palette_oklab.len(), report.palette_colors_extracted);
        assert!(report.palette_colors_extracted >= 2);
        assert_eq!(
            report.palette_oklab.len(),
            settings.palette_colors as usize,
            "the requested palette must extract end to end"
        );
    }
}
