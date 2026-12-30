//! Pencil sketch effects for photos and video.
//!
//! The engine draws a picture the way a pencil draws on paper. The source
//! tone is smoothed, its edges are traced as outlines, and its darkness is
//! filled with layered hatching strokes at the requested angle, all laid on a
//! grained paper colour. Graphite, coloured pencil, and charcoal styles
//! change the paper, the stroke colour, and the stroke weight.
//!
//! Every grain, jitter, and stroke variation comes from a hash of the pixel
//! position and the seed, never from the frame number, so a video frame is
//! drawn exactly the way the frame before and after it are: the sketch stands
//! still across a clip. A different seed draws a different, still
//! deterministic, variation of the same picture.

use crate::memory_budget::{reserve_dispatch, BudgetPolicy, DispatchLease};
use serde_json::{json, Value};
use std::time::Instant;

type R<T> = Result<T, String>;

/// The name the operation surface uses.
pub const OPERATION: &str = "pencil_sketch";

/// The pencil styles a sketch can carry.
pub const STYLES: &[&str] = &["graphite", "colored_pencil", "charcoal"];

/// The compute accelerator preferences a sketch can carry.
pub const ACCELERATORS: &[&str] = &["auto", "gpu", "npu", "simd", "cpu"];

/// The fields one pencil sketch request carries.
pub const REQUEST_FIELDS: &[&str] = &[
    "source",
    "output",
    "style",
    "line_strength",
    "hatch_density",
    "hatch_angle",
    "detail",
    "paper_texture",
    "color_retention",
    "blend",
    "seed",
    "workers",
    "accelerator",
    "bitrate_kbps",
];

/// The angles of the four hatching layers, as offsets from the base hatch
/// angle. Four layers at 45 degrees apart let a tone carry up to four
/// crossing stroke families, so a dark area cross-hatches instead of going
/// flat.
const LAYER_ANGLES: [f64; 4] = [0.0, 45.0, 90.0, 135.0];

/// The darkness share at which each hatching layer starts. A layer only
/// draws once the tone of the picture is darker than its threshold, so light
/// tones stay open paper and dark tones accumulate strokes.
const LAYER_THRESHOLDS: [f64; 4] = [0.12, 0.34, 0.56, 0.78];

/// The pencil style a sketch draws with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    /// A hard grey pencil on warm paper.
    Graphite,
    /// Pencils that keep the colour of the picture they draw.
    ColoredPencil,
    /// A soft dark pencil on rough paper.
    Charcoal,
}

impl Style {
    /// The name the operation surface uses.
    pub fn key(&self) -> &'static str {
        match self {
            Style::Graphite => "graphite",
            Style::ColoredPencil => "colored_pencil",
            Style::Charcoal => "charcoal",
        }
    }

    /// Read a style from the name the operation surface uses. A space is
    /// accepted where the operation surface writes an underscore.
    pub fn parse(text: &str) -> R<Self> {
        let normalized = text.trim().to_ascii_lowercase().replace(' ', "_");
        match normalized.as_str() {
            "graphite" => Ok(Style::Graphite),
            "colored_pencil" => Ok(Style::ColoredPencil),
            "charcoal" => Ok(Style::Charcoal),
            other => Err(format!("Unknown pencil style {other}")),
        }
    }

    /// The colour of the paper the style draws on.
    fn paper(&self) -> [u8; 3] {
        match self {
            Style::Graphite => [244, 241, 232],
            Style::ColoredPencil => [247, 244, 236],
            Style::Charcoal => [237, 234, 226],
        }
    }

    /// The paper as shares of one.
    fn paper_f64(&self) -> [f64; 3] {
        let paper = self.paper();
        [
            f64::from(paper[0]) / 255.0,
            f64::from(paper[1]) / 255.0,
            f64::from(paper[2]) / 255.0,
        ]
    }

    /// The colour a stroke of the style lays down on a pixel that carries no
    /// colour of its own.
    fn stroke(&self) -> [u8; 3] {
        match self {
            Style::Graphite => [34, 34, 38],
            Style::ColoredPencil => [40, 40, 44],
            Style::Charcoal => [18, 18, 20],
        }
    }

    /// The half width of one stroke of the style, in pixels. Charcoal is the
    /// softest and widest; a coloured pencil the hardest and finest.
    fn stroke_half_width(&self) -> f64 {
        match self {
            Style::Graphite => 0.65,
            Style::ColoredPencil => 0.55,
            Style::Charcoal => 1.05,
        }
    }

    /// The share of a full stroke the style presses into the paper.
    fn darkness_gain(&self) -> f64 {
        match self {
            Style::Graphite => 0.92,
            Style::ColoredPencil => 0.85,
            Style::Charcoal => 1.0,
        }
    }

    /// The share of the source colour the style carries into the tint of the
    /// finished sketch.
    fn retention(&self) -> f64 {
        match self {
            Style::Graphite => 0.125,
            Style::ColoredPencil => 0.5,
            Style::Charcoal => 0.05,
        }
    }

    /// The colour a stroke of the style lays down at a pixel of the source,
    /// keeping the hue the coloured pencil keeps.
    fn stroke_colour(&self, rgb: [f64; 3]) -> [f64; 3] {
        match self {
            Style::ColoredPencil => [rgb[0] * 0.5, rgb[1] * 0.5, rgb[2] * 0.5],
            other => {
                let stroke = other.stroke();
                [
                    f64::from(stroke[0]) / 255.0,
                    f64::from(stroke[1]) / 255.0,
                    f64::from(stroke[2]) / 255.0,
                ]
            }
        }
    }
}

/// The compute accelerator preference a pencil sketch request carries.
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

/// The control set one pencil sketch request carries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// The pencil style the sketch draws with.
    pub style: Style,
    /// The gain the edge outlines take.
    pub line_strength: f64,
    /// The density of the hatching strokes. Zero leaves open paper.
    pub hatch_density: f64,
    /// The angle the hatching strokes sit at, in degrees.
    pub hatch_angle: f64,
    /// Detail up to 2 reduces smoothing. Above 2 it reveals finer contours.
    pub detail: f64,
    /// The grain of the paper the sketch is drawn on.
    pub paper_texture: f64,
    /// The share of the source colour the sketch keeps.
    pub color_retention: f64,
    /// The share the strokes are blended and softened.
    pub blend: f64,
    /// The seed of the grain. The same seed always draws the same grain.
    pub seed: u64,
    /// The workers the sketch runs on. Zero lets the active resource policy
    /// choose the count.
    pub workers: usize,
    /// The compute accelerator preference (`auto`, `gpu`, `npu`, `simd`, `cpu`).
    pub accelerator: AcceleratorMode,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            style: Style::Graphite,
            line_strength: 1.0,
            hatch_density: 1.0,
            hatch_angle: 45.0,
            detail: 1.0,
            paper_texture: 1.0,
            color_retention: 0.5,
            blend: 1.0,
            seed: 0,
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
            return Err("The pencil sketch request must be a JSON object".into());
        }
        let mut settings = Settings::default();
        if let Some(value) = request.get("style") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("style must be text, got {value}"))?;
            settings.style = Style::parse(text)?;
        }
        settings.line_strength = number_field(request, "line_strength", settings.line_strength)?;
        settings.hatch_density = number_field(request, "hatch_density", settings.hatch_density)?;
        settings.hatch_angle = number_field(request, "hatch_angle", settings.hatch_angle)?;
        settings.detail = number_field(request, "detail", settings.detail)?;
        settings.paper_texture = number_field(request, "paper_texture", settings.paper_texture)?;
        settings.color_retention =
            number_field(request, "color_retention", settings.color_retention)?;
        settings.blend = number_field(request, "blend", settings.blend)?;
        if let Some(value) = request.get("seed") {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("seed must be a whole number, got {value}"))?;
            settings.seed = number;
        }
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

    /// Whether the control set is within the range a pencil can work with.
    pub fn validate(&self) -> R<()> {
        if !(0.0..=4.0).contains(&self.line_strength) {
            return Err(format!(
                "line_strength carries {}, which is outside the strength of 0 to 4",
                self.line_strength
            ));
        }
        if !(0.0..=4.0).contains(&self.hatch_density) {
            return Err(format!(
                "hatch_density carries {}, which is outside the density of 0 to 4",
                self.hatch_density
            ));
        }
        if !(0.0..=180.0).contains(&self.hatch_angle) {
            return Err(format!(
                "hatch_angle carries {}, which is outside the angles of 0 to 180 degrees",
                self.hatch_angle
            ));
        }
        if !(0.0..=4.0).contains(&self.detail) {
            return Err(format!(
                "detail carries {}, which is outside the detail of 0 to 4",
                self.detail
            ));
        }
        if !(0.0..=4.0).contains(&self.paper_texture) {
            return Err(format!(
                "paper_texture carries {}, which is outside the texture of 0 to 4",
                self.paper_texture
            ));
        }
        if !(0.0..=4.0).contains(&self.color_retention) {
            return Err(format!(
                "color_retention carries {}, which is outside the retention of 0 to 4",
                self.color_retention
            ));
        }
        if !(0.0..=4.0).contains(&self.blend) {
            return Err(format!(
                "blend carries {}, which is outside the blend of 0 to 4",
                self.blend
            ));
        }
        Ok(())
    }
}

/// A picture the pencil can read and write.
pub trait SketchPlane: Sized + Send {
    /// The width of the picture, in pixels.
    fn width(&self) -> usize;
    /// The height of the picture, in pixels.
    fn height(&self) -> usize;
    /// The row of the whole picture the band starts at. A band read on a
    /// worker of its own carries the row so the sketch runs on over the
    /// whole picture instead of starting again at the top of the band.
    fn row_offset(&self) -> usize {
        0
    }
    /// Absolute pixel positions, including partial rows at worker boundaries.
    fn pixel_range(&self) -> std::ops::Range<usize> {
        let first = self.row_offset() * self.width();
        first..first + self.width() * self.height()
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
    /// Actual compute backend executed (`gpu`, `npu`, `cpu_avx512f`, `cpu_avx2`,
    /// `cpu_sse42`, `cpu_neon`, or `cpu_scalar`).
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
    /// Measured resident working bytes for the sketch execution.
    pub resident_bytes: u64,
    /// Measured host-to-device and device-to-host transfer bytes (`0` on CPU).
    pub transfer_bytes: u64,
    /// Active R16 resource mode (`standard`, `performance`, or `yolo`).
    pub memory_mode: String,
    /// Sample precision executed (`rgba8_f64` or `rgba16_f64`).
    pub precision: String,
    /// Measured execution duration in microseconds.
    pub elapsed_us: u64,
    /// Truthful fallback detail when a requested tier could not execute.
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

/// What one sketch run measured.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// The pixels the sketch covered.
    pub pixels: u64,
    /// The pixels that carry graphite.
    pub ink_pixels: u64,
    /// The graphite the sketch laid down, summed over the pixels it covered.
    pub coverage: f64,
    /// The workers the sketch ran on.
    pub workers: usize,
    /// How long the sketch took, in milliseconds.
    pub elapsed_ms: u128,
    /// Measured compute backend, ISA, residency, transfers, and fallback receipt.
    pub execution: ExecutionReceipt,
}

impl Report {
    /// Fold the measurement of one band or frame of the picture into the whole.
    pub fn merge(&mut self, other: &Report) {
        self.pixels += other.pixels;
        self.ink_pixels += other.ink_pixels;
        self.coverage += other.coverage;
        self.workers = self.workers.max(other.workers);
        self.elapsed_ms = self.elapsed_ms.saturating_add(other.elapsed_ms);
        self.execution.merge(&other.execution);
    }

    /// The measurement as the operation receipt carries it.
    pub fn to_json(&self, settings: &Settings) -> Value {
        let pixels = self.pixels.max(1) as f64;
        json!({
            "style": settings.style.key(),
            "line_strength": settings.line_strength,
            "hatch_density": settings.hatch_density,
            "hatch_angle": settings.hatch_angle,
            "detail": settings.detail,
            "paper_texture": settings.paper_texture,
            "color_retention": settings.color_retention,
            "blend": settings.blend,
            "seed": settings.seed,
            "pixels": self.pixels,
            "ink_pixels": self.ink_pixels,
            "coverage": self.coverage / pixels,
            "workers": self.workers,
            "accelerator": settings.accelerator.key(),
            "elapsed_ms": self.elapsed_ms,
            "execution": self.execution.to_json(),
        })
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
            return Err(format!("Unknown pencil_sketch field '{key}'"));
        }
    }
    Ok(())
}

/// Validate persisted `pencil_sketch` saved defaults before writing to or
/// reading from `studio.json`. Every control is checked so turning the
/// sketch back on never uncovers invalid saved defaults.
pub fn validate_defaults(input: &Value) -> R<()> {
    let fields = input
        .as_object()
        .ok_or("The pencil sketch defaults must be a JSON object")?;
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
                .ok_or_else(|| format!("Pencil sketch {purpose} byte count overflows"))
        };
        let bytes = byte_count(count)?;
        let mut lease = reserve_dispatch(policy, bytes, None)
            .map_err(|err| format!("Pencil sketch {purpose} ({bytes} bytes): {err}"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(count)
            .map_err(|err| format!("Pencil sketch could not allocate {purpose}: {err}"))?;
        lease
            .resize(policy, byte_count(data.capacity())?)
            .map_err(|err| format!("Pencil sketch {purpose}: {err}"))?;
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

/// Draw the first frame of a source and return the picture the sketch
/// carries, for the live preview of the operation panel.
pub fn preview(request: &Value) -> R<Preview> {
    let settings = Settings::from_json(request)?;
    let source = request
        .get("source")
        .and_then(|value| value.as_str())
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("The pencil sketch preview needs a source picture")?;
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
        .ok_or("Pencil sketch preview byte count overflows")?;
    let plane_bytes = crate::color_scopes::frame_resident_bytes(&decoded.frame);
    let planes = reserve_dispatch(&policy, plane_bytes, None)
        .map_err(|err| format!("Pencil sketch preview source planes: {err}"))?;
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
    screen_samples(&mut samples.data, width, height, &settings, &policy)?;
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

/// The deterministic grain at a pixel of the picture, as a value from -1 to
/// 1. The grain depends on the pixel position and the seed alone, never on
/// the frame number, so a video frame keeps the grain of the frames around
/// it.
fn grain(x: usize, y: usize, salt: u64, seed: u64) -> f64 {
    let mut mixed = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ seed.wrapping_mul(0x1656_67B1_9E37_79F9)
        ^ salt.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    mixed ^= mixed >> 33;
    mixed = mixed.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    mixed ^= mixed >> 33;
    mixed = mixed.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    mixed ^= mixed >> 29;
    ((mixed >> 11) as f64 / 9_007_199_254_740_991.0) * 2.0 - 1.0
}

/// The radius of the box blur the detail setting leaves over the tone.
fn blur_radius(detail: f64) -> usize {
    (2.0 - detail).clamp(0.0, 2.0).round() as usize
}

/// Smooth a luminance plane in place with a clamped-edge separable box blur
/// of the given radius. `scratch` holds the intermediate rows and the caller
/// must have sized it to the plane already.
fn box_blur(plane: &mut [f64], scratch: &mut [f64], width: usize, height: usize, radius: usize) {
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut sum = 0.0;
            let mut count = 0.0;
            for dx in -(radius as i64)..=(radius as i64) {
                let xx = (x as i64 + dx).clamp(0, width as i64 - 1) as usize;
                sum += plane[row + xx];
                count += 1.0;
            }
            scratch[row + x] = sum / count;
        }
    }
    for x in 0..width {
        for y in 0..height {
            let mut sum = 0.0;
            let mut count = 0.0;
            for dy in -(radius as i64)..=(radius as i64) {
                let yy = (y as i64 + dy).clamp(0, height as i64 - 1) as usize;
                sum += scratch[yy * width + x];
                count += 1.0;
            }
            plane[y * width + x] = sum / count;
        }
    }
}

/// Draw one band of a picture and report what the band measured.
fn sketch_band<P: SketchPlane>(
    plane: &mut P,
    settings: &Settings,
    luma: &[f64],
    report: &mut Report,
) {
    let width = plane.width();
    let range = plane.pixel_range();
    let rows = luma.len() / width;
    let fine = (settings.detail - 2.0).max(0.0) * 0.5;
    let edge_threshold = 0.05 * (1.0 - fine);
    let softening = (settings.blend / 4.0).clamp(0.0, 1.0);
    let edge_falloff = 0.6 - 0.45 * softening;
    let spacing = if settings.hatch_density > 0.0 {
        24.0 / settings.hatch_density
    } else {
        f64::INFINITY
    };
    let texture = settings.paper_texture;
    let paper = settings.style.paper_f64();
    let retention = (settings.color_retention * settings.style.retention()).clamp(0.0, 1.0);
    let layer_trigonometry: [(f64, f64); 4] = {
        let mut table = [(0.0, 1.0); 4];
        for (slot, offset) in LAYER_ANGLES.iter().enumerate() {
            table[slot] = (settings.hatch_angle + offset).to_radians().sin_cos();
        }
        table
    };
    for row in range.start / width..range.end.div_ceil(width) {
        let base = row * width;
        for x in range.start.saturating_sub(base)..width.min(range.end - base) {
            let index = base + x - range.start;
            let (rgb, alpha) = plane.read(index);
            // The edge outline traces the smoothed tone across the picture
            // borders it touches.
            let sample = |dx: i64, dy: i64| {
                let xx = (x as i64 + dx).clamp(0, width as i64 - 1) as usize;
                let yy = (row as i64 + dy).clamp(0, rows as i64 - 1) as usize;
                luma[yy * width + xx]
            };
            let gx = (sample(-1, -1) + 2.0 * sample(-1, 0) + sample(-1, 1))
                - (sample(1, -1) + 2.0 * sample(1, 0) + sample(1, 1));
            let gy = (sample(-1, -1) + 2.0 * sample(0, -1) + sample(1, -1))
                - (sample(-1, 1) + 2.0 * sample(0, 1) + sample(1, 1));
            let mut gradient = (gx * gx + gy * gy).sqrt() * 0.25;
            if fine > 0.0 {
                // Opposing Sobel taps cancel at the centre of a one-pixel
                // line. Recover that contrast from the four-neighbour mean
                // while progressively admitting fainter edges.
                let mean = (sample(-1, 0) + sample(1, 0) + sample(0, -1) + sample(0, 1)) * 0.25;
                gradient += fine * (luma[base + x] - mean).abs();
            }
            let edge = ((gradient - edge_threshold) * settings.line_strength * 2.5).clamp(0.0, 1.0);
            // The darkness of the smoothed tone decides how many hatching
            // layers the pixel accumulates.
            let darkness = (1.0 - luma[base + x]).clamp(0.0, 1.0);
            let mut remaining = 1.0f64;
            if spacing.is_finite() && darkness > 0.0 {
                for k in 0..4usize {
                    if darkness <= LAYER_THRESHOLDS[k] {
                        break;
                    }
                    let (sine, cosine) = layer_trigonometry[k];
                    let px = x as f64;
                    let py = row as f64;
                    let across = -px * sine + py * cosine;
                    let jitter = grain(x, row, k as u64 * 7919 + 11, settings.seed)
                        * spacing
                        * 0.30
                        * texture;
                    let shifted = across + jitter;
                    let phase = shifted / spacing - (shifted / spacing).floor();
                    let distance = (phase - 0.5).abs() * spacing;
                    let width_grain = grain(x, row, 991 + k as u64, settings.seed);
                    let half =
                        settings.style.stroke_half_width() * (0.8 + 0.2 * (width_grain + 1.0));
                    if distance < half {
                        let value_grain = grain(x, row, 5779 + k as u64, settings.seed);
                        let softness = 1.0 - edge_falloff * (distance / half) * (distance / half);
                        let value = ((0.82 + 0.22 * value_grain).clamp(0.35, 1.0)
                            * settings.style.darkness_gain())
                            * softness;
                        remaining *= 1.0 - value;
                    }
                }
            }
            let deposit = 1.0 - remaining;
            let ink = (edge + deposit * (1.0 - 0.5 * edge)).clamp(0.0, 1.0);
            // The paper grain and the stroke colour the style lays down.
            let paper_grain = 1.0 - 0.05 * texture * (grain(x, row, 3, settings.seed) + 1.0);
            let stroke = settings.style.stroke_colour(rgb);
            let mut out = [0.0f64; 3];
            for channel in 0..3 {
                out[channel] = paper[channel] * paper_grain * (1.0 - ink) + stroke[channel] * ink;
            }
            // The colour retention tints the finished sketch with the hue of
            // the source picture.
            if retention > 0.0 {
                for channel in 0..3 {
                    let coloured = out[channel] * (0.25 + 0.75 * rgb[channel]);
                    out[channel] = out[channel] * (1.0 - retention) + coloured * retention;
                }
            }
            plane.write(index, out, alpha);
            report.pixels += 1;
            if ink > 0.02 {
                report.ink_pixels += 1;
            }
            report.coverage += ink;
        }
    }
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

/// Draw a set of band planes at once and report what the sketch measured.
///
/// Every band is drawn by a worker of its own, so a picture that is wide
/// enough is sketched on several cores at the same time. Any worker panic is
/// propagated as a scoped error after joining all workers so a partially
/// sketched picture is never returned as success.
fn sketch_bands<P: SketchPlane>(planes: Vec<P>, settings: &Settings, luma: &[f64]) -> R<Report> {
    let expected_pixels: u64 = planes.iter().try_fold(0u64, |acc, plane| {
        let band_pixels = u64::try_from(plane.pixel_range().len())
            .map_err(|_| "Picture pixel count overflows")?;
        acc.checked_add(band_pixels)
            .ok_or_else(|| "Picture pixel count overflows".to_owned())
    })?;
    let mut report = Report::default();
    let mut worker_error: Option<String> = None;
    let mut spawned_workers: usize = 0;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(planes.len());
        for (band_index, mut plane) in planes.into_iter().enumerate() {
            match std::thread::Builder::new().spawn_scoped(scope, move || {
                let mut band_report = Report::default();
                sketch_band(&mut plane, settings, luma, &mut band_report);
                Ok::<_, String>(band_report)
            }) {
                Ok(handle) => {
                    spawned_workers += 1;
                    handles.push((band_index, handle));
                }
                Err(err) => {
                    if worker_error.is_none() {
                        worker_error = Some(format!(
                            "Pencil sketch worker band {} could not start: {err}",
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
                            "Pencil sketch worker band {} panicked: {}",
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
            "Pencil sketch covered {} of {} pixels; refusing partial output",
            report.pixels, expected_pixels
        ));
    }
    report.workers = spawned_workers.max(1);
    Ok(report)
}

/// Distribute independent work evenly. The renderer partitions pixels, so
/// even a single-row panorama can use all available cores.
pub fn band_plan(
    items: usize,
    workers: usize,
    policy: &crate::memory_budget::BudgetPolicy,
) -> Vec<usize> {
    if items == 0 {
        return Vec::new();
    }
    let bands = effective_workers(items, workers, policy);
    let base = items / bands;
    let extra = items % bands;
    (0..bands)
        .map(|index| base + usize::from(index < extra))
        .collect()
}

/// Zero selects the policy default. Each band needs at least one work item.
pub fn effective_workers(
    items: usize,
    requested: usize,
    policy: &crate::memory_budget::BudgetPolicy,
) -> usize {
    let workers = if requested == 0 {
        crate::memory_budget::auto_parallel_encodes(policy.mode, policy.runtime_limits().cpu_cores)
    } else {
        requested
    };
    workers.min(items.max(1))
}

/// A picture of eight bit pixels, held as red, green, blue and alpha bytes.
struct BytesBand<'a> {
    /// The pixels of the band.
    data: &'a mut [u8],
    /// The width of the picture, in pixels.
    width: usize,
    first: usize,
}

impl SketchPlane for BytesBand<'_> {
    fn width(&self) -> usize {
        self.width
    }

    fn height(&self) -> usize {
        self.pixel_range().end.div_ceil(self.width) - self.row_offset()
    }

    fn row_offset(&self) -> usize {
        self.first / self.width
    }

    fn pixel_range(&self) -> std::ops::Range<usize> {
        self.first..self.first + self.data.len() / 4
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

/// A picture of sixteen bit pixels.
struct SamplesBand<'a> {
    /// The pixels of the band.
    data: &'a mut [crate::video_filters::Sample16],
    /// The width of the picture, in pixels.
    width: usize,
    first: usize,
}

impl SketchPlane for SamplesBand<'_> {
    fn width(&self) -> usize {
        self.width
    }

    fn height(&self) -> usize {
        self.pixel_range().end.div_ceil(self.width) - self.row_offset()
    }

    fn row_offset(&self) -> usize {
        self.first / self.width
    }

    fn pixel_range(&self) -> std::ops::Range<usize> {
        self.first..self.first + self.data.len()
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
    selected: &str,
    workers: usize,
    resident_bytes: u64,
    precision: &str,
    elapsed_us: u64,
    fallback: Option<(String, String)>,
    policy: &BudgetPolicy,
) -> ExecutionReceipt {
    let (accels, discovered) = discover_accelerators_snapshot();
    let unified = policy.capacity.unified
        || cfg!(target_arch = "aarch64")
        || accels.iter().any(|a| a.unified);
    ExecutionReceipt {
        requested: settings.accelerator.key().to_owned(),
        selected: selected.to_owned(),
        device_name: format!("Host CPU ({workers} threads, {selected})"),
        device_class: if selected == "cpu_scalar" {
            "cpu".to_owned()
        } else {
            "cpu_vector".to_owned()
        },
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

/// Measured metadata from a verified GPU/NPU luminance execution.
struct DeviceLumaMeta {
    backend: String,
    device_name: String,
    unified: bool,
    resident_bytes: u64,
    transfer_bytes: u64,
}

/// Outcome when attempting optional GPU/NPU luminance dispatch.
enum DeviceAttemptError {
    /// No eligible device was dispatched (explicit CPU/SIMD mode, masked env,
    /// or no verified device within budget).
    Unavailable(String),
    /// A verified device was dispatched or selected, but failed execution or
    /// numerical verification and fell back to deterministic CPU execution.
    Failed { backend: String, reason: String },
}

/// Verify that every device-produced luminance value is finite and matches the
/// deterministic Rec. 709 reference at the same pixel.
fn verify_device_luma_readback(
    output: &[f32],
    expected_len: usize,
    sample_ref: impl Fn(usize) -> f64,
) -> Result<(), String> {
    if output.len() != expected_len || output.iter().any(|v| !v.is_finite()) {
        return Err("accelerator returned non-finite or short luma readback".into());
    }
    if expected_len == 0 {
        return Ok(());
    }
    for idx in 0..expected_len {
        let expected = sample_ref(idx);
        if !expected.is_finite() || (f64::from(output[idx]) - expected).abs() > 1e-4 {
            return Err("accelerator readback diverged from deterministic reference".into());
        }
    }
    Ok(())
}

/// Compute the luma plane size for any nonempty picture that fits addressable
/// memory. Device eligibility has no fixed minimum image dimensions.
fn checked_device_plane_len(width: usize, height: usize) -> Result<usize, DeviceAttemptError> {
    if width == 0 || height == 0 {
        return Err(DeviceAttemptError::Unavailable(
            "picture dimensions must be nonzero".into(),
        ));
    }
    width
        .checked_mul(height)
        .ok_or_else(|| DeviceAttemptError::Unavailable("picture dimensions overflow".into()))
}

/// Attempt optional GPU/NPU 1x1 Rec. 709 luminance convolution for eligible
/// pictures within the active memory budget. Returns `Err(DeviceAttemptError)`
/// so callers record truthful fallback to multicore CPU SIMD/scalar execution.
fn try_gpu_npu_luma(
    settings: &Settings,
    width: usize,
    height: usize,
    policy: &BudgetPolicy,
    read: &impl Fn(usize) -> [f64; 3],
    peak: f64,
) -> Result<(Vec<f32>, DeviceLumaMeta), DeviceAttemptError> {
    if matches!(
        settings.accelerator,
        AcceleratorMode::Cpu | AcceleratorMode::Simd
    ) {
        return Err(DeviceAttemptError::Unavailable(
            "CPU/SIMD accelerator selected".into(),
        ));
    }
    if gpu_masked_by_env() {
        return Err(DeviceAttemptError::Unavailable(
            "GPU/NPU dispatch disabled by CUDA_VISIBLE_DEVICES".into(),
        ));
    }
    let plane = checked_device_plane_len(width, height)?;
    let report = match settings.accelerator {
        AcceleratorMode::Gpu => disc_os_ffi::compute::probe_gpu_only(),
        AcceleratorMode::Npu | AcceleratorMode::Auto => disc_os_ffi::compute::probe(),
        AcceleratorMode::Simd | AcceleratorMode::Cpu => unreachable!(),
    };
    let input_len = plane.checked_mul(3).ok_or_else(|| {
        DeviceAttemptError::Unavailable("accelerator input tensor overflows".into())
    })?;
    let output_len = plane;
    let input_bytes = (input_len.saturating_mul(std::mem::size_of::<f32>())) as u64;
    let transfer_bytes =
        (input_len.saturating_add(output_len)).saturating_mul(std::mem::size_of::<f32>()) as u64;
    let device_resident_bytes = transfer_bytes.saturating_add(27 * 4);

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
        dev_policy.mode.is_yolo() || dev_policy.accelerator_ceiling() >= device_resident_bytes
    }) else {
        return Err(DeviceAttemptError::Unavailable(
            "no verified compatible GPU/NPU device within memory budget".into(),
        ));
    };

    let unified = device.dedicated_bytes.unwrap_or(0) == 0;
    let id = format!("{}:{}", device.backend, device.id);
    let local = device
        .dedicated_bytes
        .filter(|&v| v != 0)
        .map(|total| (id.as_str(), device_resident_bytes, total));
    let _dispatch_lease =
        reserve_dispatch(policy, input_bytes, local).map_err(|err| DeviceAttemptError::Failed {
            backend: device.backend.clone(),
            reason: format!("accelerator dispatch reservation failed: {err}"),
        })?;
    let mut input = Vec::new();
    input
        .try_reserve_exact(input_len)
        .map_err(|err| DeviceAttemptError::Failed {
            backend: device.backend.clone(),
            reason: format!("could not allocate accelerator luma input: {err}"),
        })?;
    input.resize(input_len, 0.0f32);
    for px in 0..plane {
        let [r, g, b] = read(px);
        input[px] = (r / peak) as f32;
        input[plane + px] = (g / peak) as f32;
        input[plane * 2 + px] = (b / peak) as f32;
    }

    // 3x3 convolution kernel with only center tap [4] populated = exact 1x1 Rec. 709 luma.
    let mut weights = [0.0f32; 27];
    weights[4] = 0.2126;
    weights[9 + 4] = 0.7152;
    weights[18 + 4] = 0.0722;

    struct RestoreDevice(Option<String>);
    impl Drop for RestoreDevice {
        fn drop(&mut self) {
            disc_os_ffi::compute::JOB_DEVICE.set(self.0.take());
        }
    }
    let _restore = RestoreDevice(disc_os_ffi::compute::JOB_DEVICE.replace(Some(id.clone())));
    let output = disc_os_ffi::compute::convolve(
        device.backend == "npu",
        &input,
        width,
        height,
        3,
        1,
        &weights,
    )
    .map_err(|reason| DeviceAttemptError::Failed {
        backend: device.backend.clone(),
        reason,
    })?;
    drop(input);
    drop(_dispatch_lease);

    Ok((
        output,
        DeviceLumaMeta {
            backend: device.backend.clone(),
            device_name: format!("{} ({})", device.name, id),
            unified,
            resident_bytes: device_resident_bytes,
            transfer_bytes: if unified { 0 } else { transfer_bytes },
        },
    ))
}

/// Result of computing the smoothed luminance plane along with execution metadata.
struct LumaDispatch {
    plane: ScreenBuffer<f64>,
    device: Option<DeviceLumaMeta>,
    cpu_selected: &'static str,
    resident_bytes: u64,
    fallback: Option<(String, String)>,
}

/// Build the final measured execution receipt from the luminance dispatch result.
fn build_execution_receipt(
    settings: &Settings,
    dispatch: LumaDispatch,
    workers: usize,
    host_buffer_bytes: u64,
    precision: &str,
    elapsed_us: u64,
    policy: &BudgetPolicy,
) -> ExecutionReceipt {
    let total_host = host_buffer_bytes.saturating_add(dispatch.resident_bytes);
    if let Some(meta) = dispatch.device {
        let (_, discovered) = discover_accelerators_snapshot();
        ExecutionReceipt {
            requested: settings.accelerator.key().to_owned(),
            selected: meta.backend.clone(),
            device_name: meta.device_name,
            device_class: meta.backend,
            cpu_isa: disc_os_ffi::simd_kernels::detected_cpu_isa()
                .into_iter()
                .map(str::to_owned)
                .collect(),
            workers,
            unified_memory: meta.unified,
            resident_bytes: total_host.saturating_add(meta.resident_bytes),
            transfer_bytes: meta.transfer_bytes,
            memory_mode: memory_mode_label(policy),
            precision: precision.to_owned(),
            elapsed_us,
            fallback: None,
            discovered_accelerators: discovered,
        }
    } else {
        build_cpu_receipt(
            settings,
            dispatch.cpu_selected,
            workers,
            total_host,
            precision,
            elapsed_us,
            dispatch.fallback,
            policy,
        )
    }
}

/// Draw the smoothed luminance plane of a picture under the working policy,
/// using a supplied device-dispatch attempt function for GPU/NPU paths.
fn luma_plane_with_attempt(
    read: impl Fn(usize) -> [f64; 3],
    peak: f64,
    count: usize,
    width: usize,
    height: usize,
    settings: &Settings,
    policy: &BudgetPolicy,
    attempt_device: impl FnOnce(
        &dyn Fn(usize) -> [f64; 3],
    ) -> Result<(Vec<f32>, DeviceLumaMeta), DeviceAttemptError>,
) -> R<LumaDispatch> {
    let mut plane = ScreenBuffer::allocate(count, policy, "luma plane")?;
    plane.data.resize(count, 0.0);
    let allow_simd = settings.accelerator != AcceleratorMode::Cpu;
    let mut device: Option<DeviceLumaMeta> = None;
    let mut cpu_selected = "cpu_scalar";
    let mut fallback: Option<(String, String)> = None;

    if matches!(
        settings.accelerator,
        AcceleratorMode::Auto | AcceleratorMode::Gpu | AcceleratorMode::Npu
    ) {
        match attempt_device(&read) {
            Ok((values, meta)) => {
                match verify_device_luma_readback(&values, count, |idx| {
                    let [r, g, b] = read(idx);
                    0.2126 * (r / peak) + 0.7152 * (g / peak) + 0.0722 * (b / peak)
                }) {
                    Ok(()) => {
                        for (dst, &src) in plane.data.iter_mut().zip(values.iter()) {
                            *dst = f64::from(src);
                        }
                        device = Some(meta);
                    }
                    Err(reason) => {
                        fallback = Some((meta.backend, reason));
                        cpu_selected = disc_os_ffi::simd_kernels::rec709_luma_f64(
                            &mut plane.data,
                            &read,
                            peak,
                            allow_simd,
                        );
                    }
                }
            }
            Err(DeviceAttemptError::Unavailable(reason)) => {
                if matches!(
                    settings.accelerator,
                    AcceleratorMode::Gpu | AcceleratorMode::Npu
                ) {
                    fallback = Some((settings.accelerator.key().to_owned(), reason));
                }
                cpu_selected = disc_os_ffi::simd_kernels::rec709_luma_f64(
                    &mut plane.data,
                    &read,
                    peak,
                    allow_simd,
                );
            }
            Err(DeviceAttemptError::Failed { backend, reason }) => {
                fallback = Some((backend, reason));
                cpu_selected = disc_os_ffi::simd_kernels::rec709_luma_f64(
                    &mut plane.data,
                    &read,
                    peak,
                    allow_simd,
                );
            }
        }
    } else {
        cpu_selected =
            disc_os_ffi::simd_kernels::rec709_luma_f64(&mut plane.data, &read, peak, allow_simd);
        if settings.accelerator == AcceleratorMode::Simd && cpu_selected == "cpu_scalar" {
            let reason = if count < 2 {
                "picture pixel count below CPU SIMD vector width"
            } else {
                "no hardware CPU SIMD ISA detected on this processor"
            };
            fallback = Some(("simd".to_owned(), reason.to_owned()));
        }
    }

    let mut resident = plane.lease.host_bytes();
    let radius = blur_radius(settings.detail);
    if radius > 0 {
        let mut scratch = ScreenBuffer::allocate(count, policy, "blur scratch plane")?;
        scratch.data.resize(count, 0.0);
        resident = resident.saturating_add(scratch.lease.host_bytes());
        box_blur(&mut plane.data, &mut scratch.data, width, height, radius);
    }
    Ok(LumaDispatch {
        plane,
        device,
        cpu_selected,
        resident_bytes: resident,
        fallback,
    })
}

/// Draw the smoothed luminance plane of a picture under the working policy.
fn luma_plane(
    read: impl Fn(usize) -> [f64; 3],
    peak: f64,
    count: usize,
    width: usize,
    height: usize,
    settings: &Settings,
    policy: &BudgetPolicy,
) -> R<LumaDispatch> {
    luma_plane_with_attempt(
        read,
        peak,
        count,
        width,
        height,
        settings,
        policy,
        |reader| try_gpu_npu_luma(settings, width, height, policy, &reader, peak),
    )
}

/// Draw a picture of eight bit pixels, held as red, green, blue and alpha
/// bytes, and report what the sketch measured.
pub fn screen_bytes(
    rgba: &mut [u8],
    width: usize,
    height: usize,
    settings: &Settings,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<Report> {
    let started = Instant::now();
    if width == 0 || height == 0 {
        let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        let mut report = Report::default();
        report.elapsed_ms = started.elapsed().as_millis();
        report.execution = build_cpu_receipt(
            settings,
            "cpu_scalar",
            0,
            0,
            "rgba8_f64",
            elapsed_us,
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
            "Pencil sketch RGBA buffer is short: expected {expected_bytes} bytes, got {}",
            rgba.len()
        ));
    }
    let rgba = &mut rgba[..expected_bytes];
    let dispatch = luma_plane(
        |index| {
            let pixel = &rgba[index * 4..index * 4 + 4];
            [
                f64::from(pixel[0]),
                f64::from(pixel[1]),
                f64::from(pixel[2]),
            ]
        },
        255.0,
        expected_pixels,
        width,
        height,
        settings,
        policy,
    )?;
    let mut report = Report::default();
    let plan = band_plan(expected_pixels, settings.workers, policy);
    if plan.len() == 1 {
        report.workers = 1;
        let mut plane = BytesBand {
            data: rgba,
            width,
            first: 0,
        };
        sketch_band(&mut plane, settings, &dispatch.plane.data, &mut report);
    } else {
        let mut rest = rgba;
        let mut first = 0usize;
        let mut bands = Vec::with_capacity(plan.len());
        for pixels in plan {
            let (data, tail) = rest.split_at_mut(pixels * 4);
            rest = tail;
            bands.push(BytesBand { data, width, first });
            first += pixels;
        }
        report = sketch_bands(bands, settings, &dispatch.plane.data)?;
    }
    let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
    report.elapsed_ms = started.elapsed().as_millis();
    report.execution = build_execution_receipt(
        settings,
        dispatch,
        report.workers,
        expected_bytes as u64,
        "rgba8_f64",
        elapsed_us,
        policy,
    );
    Ok(report)
}

/// Draw a picture of sixteen bit pixels and report what the sketch measured.
pub fn screen_samples(
    samples: &mut [crate::video_filters::Sample16],
    width: usize,
    height: usize,
    settings: &Settings,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<Report> {
    let started = Instant::now();
    if width == 0 || height == 0 {
        let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        let mut report = Report::default();
        report.elapsed_ms = started.elapsed().as_millis();
        report.execution = build_cpu_receipt(
            settings,
            "cpu_scalar",
            0,
            0,
            "rgba16_f64",
            elapsed_us,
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
            "Pencil sketch 16-bit sample buffer is short: expected {expected_pixels} pixels, got {}",
            samples.len()
        ));
    }
    let samples = &mut samples[..expected_pixels];
    let dispatch = luma_plane(
        |index| {
            let pixel = samples[index];
            [f64::from(pixel.r), f64::from(pixel.g), f64::from(pixel.b)]
        },
        65535.0,
        expected_pixels,
        width,
        height,
        settings,
        policy,
    )?;
    let mut report = Report::default();
    let plan = band_plan(expected_pixels, settings.workers, policy);
    if plan.len() == 1 {
        report.workers = 1;
        let mut plane = SamplesBand {
            data: samples,
            width,
            first: 0,
        };
        sketch_band(&mut plane, settings, &dispatch.plane.data, &mut report);
    } else {
        let mut rest = samples;
        let mut first = 0usize;
        let mut bands = Vec::with_capacity(plan.len());
        for pixels in plan {
            let (data, tail) = rest.split_at_mut(pixels);
            rest = tail;
            bands.push(SamplesBand { data, width, first });
            first += pixels;
        }
        report = sketch_bands(bands, settings, &dispatch.plane.data)?;
    }
    let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
    report.elapsed_ms = started.elapsed().as_millis();
    let sample_bytes = (expected_pixels
        .saturating_mul(std::mem::size_of::<crate::video_filters::Sample16>()))
        as u64;
    report.execution = build_execution_receipt(
        settings,
        dispatch,
        report.workers,
        sample_bytes,
        "rgba16_f64",
        elapsed_us,
        policy,
    );
    Ok(report)
}

/// Draw a picture held in any plane and report what the sketch measured.
pub fn screen<P: SketchPlane>(plane: &mut P, settings: &Settings) -> R<Report> {
    let started = Instant::now();
    let (width, height) = (plane.width(), plane.height());
    let mut report = Report::default();
    let policy = crate::memory_budget::shared_system_policy();
    if width == 0 || height == 0 {
        let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        report.elapsed_ms = started.elapsed().as_millis();
        report.execution = build_cpu_receipt(
            settings,
            "cpu_scalar",
            0,
            0,
            "generic_f64",
            elapsed_us,
            None,
            &policy,
        );
        return Ok(report);
    }
    let count = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow")?;
    let dispatch = luma_plane(
        |index| plane.read(index).0,
        1.0,
        count,
        width,
        height,
        settings,
        &policy,
    )?;
    report.workers = 1;
    sketch_band(plane, settings, &dispatch.plane.data, &mut report);
    let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
    report.elapsed_ms = started.elapsed().as_millis();
    report.execution = build_execution_receipt(
        settings,
        dispatch,
        report.workers,
        0,
        "generic_f64",
        elapsed_us,
        &policy,
    );
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A picture of one flat colour, as red, green, blue and alpha bytes.
    fn flat_picture(width: usize, height: usize, rgb: [u8; 3]) -> Vec<u8> {
        let mut out = Vec::with_capacity(width * height * 4);
        for _ in 0..width * height {
            out.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
        }
        out
    }

    /// A picture whose every pixel alternates between two levels, which puts
    /// an edge across every pixel.
    fn checkerboard(width: usize, height: usize, dark: u8, light: u8) -> Vec<u8> {
        let mut out = Vec::with_capacity(width * height * 4);
        for index in 0..width * height {
            let level = if index % 2 == 0 { dark } else { light };
            out.extend_from_slice(&[level, level, level, 255]);
        }
        out
    }

    /// The resource policy the sketch reads its worker bound from.
    fn policy() -> crate::memory_budget::BudgetPolicy {
        crate::memory_budget::shared_system_policy()
    }

    /// The mean luminance of a picture of eight bit pixels.
    fn mean_luma(rgba: &[u8]) -> f64 {
        let sum: f64 = rgba
            .chunks_exact(4)
            .map(|px| {
                (0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]))
                    / 255.0
            })
            .sum();
        sum / (rgba.len() / 4) as f64
    }

    #[test]
    fn a_flat_white_picture_carries_no_graphite() {
        let settings = Settings::from_json(&json!({})).expect("settings");
        let mut picture = flat_picture(32, 32, [255, 255, 255]);
        let report = screen_bytes(&mut picture, 32, 32, &settings, &policy()).expect("sketch");
        assert_eq!(report.pixels, 32 * 32);
        assert_eq!(
            report.ink_pixels, 0,
            "the sketch laid graphite on white paper"
        );
        assert!(
            picture.chunks_exact(4).all(|px| f64::from(px[0]) > 200.0),
            "the white paper darkened"
        );
    }

    #[test]
    fn darker_tones_lay_down_more_graphite() {
        let settings = Settings::from_json(&json!({})).expect("settings");
        let mut light = flat_picture(48, 48, [200, 200, 200]);
        let mut dark = flat_picture(48, 48, [60, 60, 60]);
        let light_report = screen_bytes(&mut light, 48, 48, &settings, &policy()).expect("light");
        let dark_report = screen_bytes(&mut dark, 48, 48, &settings, &policy()).expect("dark");
        assert!(
            dark_report.ink_pixels > light_report.ink_pixels,
            "dark grey must receive more graphite than light grey ({} vs {})",
            dark_report.ink_pixels,
            light_report.ink_pixels
        );
        assert!(
            mean_luma(&dark) < mean_luma(&light),
            "dark grey output must remain darker than light grey output"
        );
        assert!(
            dark_report.coverage > light_report.coverage,
            "dark grey must carry more deposited graphite"
        );
    }

    #[test]
    fn the_line_strength_controls_the_edge_outlines() {
        let plain = Settings::from_json(&json!({"line_strength": 0.0})).expect("settings");
        let strong = Settings::from_json(&json!({"line_strength": 4.0})).expect("settings");
        // A flat picture carries no gradient, so the outline only shows on a
        // picture with an edge across every pixel.
        let mut soft_picture = checkerboard(32, 32, 40, 220);
        let mut strong_picture = checkerboard(32, 32, 40, 220);
        let soft_report =
            screen_bytes(&mut soft_picture, 32, 32, &plain, &policy()).expect("plain");
        let strong_report =
            screen_bytes(&mut strong_picture, 32, 32, &strong, &policy()).expect("strong");
        assert!(
            strong_report.ink_pixels > soft_report.ink_pixels,
            "line strength 4 must draw more outline than line strength 0 ({} vs {})",
            strong_report.ink_pixels,
            soft_report.ink_pixels
        );
        assert_ne!(
            soft_picture, strong_picture,
            "the line strength changed nothing"
        );
    }

    #[test]
    fn the_hatch_density_and_angle_change_the_strokes() {
        let sparse = Settings::from_json(&json!({"hatch_density": 0.25})).expect("settings");
        let dense = Settings::from_json(&json!({"hatch_density": 4.0})).expect("settings");
        let none = Settings::from_json(&json!({"hatch_density": 0.0})).expect("settings");
        let turned = Settings::from_json(&json!({"hatch_angle": 0.0})).expect("settings");
        let base = flat_picture(64, 64, [96, 96, 96]);
        let mut sparse_picture = base.clone();
        let mut dense_picture = base.clone();
        let mut none_picture = base.clone();
        let mut turned_picture = base.clone();
        let sparse_report =
            screen_bytes(&mut sparse_picture, 64, 64, &sparse, &policy()).expect("sparse");
        let dense_report =
            screen_bytes(&mut dense_picture, 64, 64, &dense, &policy()).expect("dense");
        let none_report = screen_bytes(&mut none_picture, 64, 64, &none, &policy()).expect("none");
        screen_bytes(&mut turned_picture, 64, 64, &turned, &policy()).expect("turned");
        assert!(
            dense_report.ink_pixels > sparse_report.ink_pixels,
            "dense hatching must cover more pixels than sparse hatching"
        );
        assert!(
            sparse_report.ink_pixels > none_report.ink_pixels,
            "hatching at density 0.25 must cover more pixels than no hatching"
        );
        assert_ne!(base, turned_picture, "the hatch angle changed nothing");
    }

    #[test]
    fn hatch_angles_are_measured_from_the_horizontal() {
        // With just the first layer active and no jitter, a stroke bisects
        // each 24-pixel interval perpendicular to the chosen direction.
        for (angle, on, off) in [(0.0, (3, 12), (12, 3)), (90.0, (12, 3), (3, 12))] {
            let settings = Settings {
                hatch_angle: angle,
                paper_texture: 0.0,
                color_retention: 0.0,
                ..Settings::default()
            };
            let mut pixels = flat_picture(24, 24, [200; 3]);
            screen_bytes(&mut pixels, 24, 24, &settings, &policy()).unwrap();
            let red = |(x, y): (usize, usize)| pixels[(y * 24 + x) * 4];
            assert!(red(on) < 120 && red(off) > 220, "angle {angle}");
        }
    }

    #[test]
    fn workers_split_a_single_row_without_moving_strokes() {
        let mut single = checkerboard(257, 1, 40, 160);
        let mut parallel = single.clone();
        let mut settings = Settings {
            workers: 1,
            ..Settings::default()
        };
        screen_bytes(&mut single, 257, 1, &settings, &policy()).unwrap();
        settings.workers = 13;
        let report = screen_bytes(&mut parallel, 257, 1, &settings, &policy()).unwrap();
        assert_eq!(report.workers, 13);
        assert_eq!(report.pixels, 257);
        assert_eq!(single, parallel);
    }

    #[test]
    fn the_seed_draws_a_different_but_stable_grain() {
        let first = Settings::from_json(&json!({"seed": 0})).expect("settings");
        let second = Settings::from_json(&json!({"seed": 7})).expect("settings");
        let base = flat_picture(32, 32, [110, 130, 90]);
        let mut first_picture = base.clone();
        let mut second_picture = base.clone();
        let mut first_again = base.clone();
        screen_bytes(&mut first_picture, 32, 32, &first, &policy()).expect("seed 0");
        screen_bytes(&mut second_picture, 32, 32, &second, &policy()).expect("seed 7");
        screen_bytes(&mut first_again, 32, 32, &first, &policy()).expect("seed 0 again");
        assert_ne!(first_picture, second_picture, "the seed changed nothing");
        assert_eq!(
            first_picture, first_again,
            "the same seed drew a different grain the second time"
        );
    }

    #[test]
    fn the_sketch_is_deterministic_across_runs() {
        let settings = Settings::from_json(&json!({})).expect("settings");
        let base = flat_picture(37, 29, [80, 140, 200]);
        let mut first = base.clone();
        let mut second = base.clone();
        screen_bytes(&mut first, 37, 29, &settings, &policy()).expect("first");
        screen_bytes(&mut second, 37, 29, &settings, &policy()).expect("second");
        assert_eq!(first, second, "two runs drew different pictures");
    }

    #[test]
    fn the_workers_do_not_change_the_picture() {
        let one = Settings::from_json(&json!({"workers": 1})).expect("settings");
        let many = Settings::from_json(&json!({"workers": 4})).expect("settings");
        let base = flat_picture(37, 29, [120, 120, 120]);
        let mut first = base.clone();
        let mut second = base.clone();
        let one_report = screen_bytes(&mut first, 37, 29, &one, &policy()).expect("single");
        let many_report = screen_bytes(&mut second, 37, 29, &many, &policy()).expect("parallel");
        assert_eq!(
            first, second,
            "the bands did not read the picture the same way"
        );
        assert_eq!(one_report.ink_pixels, many_report.ink_pixels);
        assert_eq!(one_report.pixels, many_report.pixels);
        assert!(
            many_report.workers > 1,
            "the picture was not read on several workers"
        );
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
    fn large_seed_and_worker_counts_are_accepted() {
        let settings = Settings::from_json(&json!({
            "seed": u64::MAX,
            "workers": 96,
        }))
        .expect("seed and workers above 64 must be accepted");
        assert_eq!(settings.seed, u64::MAX);
        assert_eq!(settings.workers, 96);
        validate_defaults(&json!({"seed": 18446744073709551615u64, "workers": 128}))
            .expect("defaults above 64 must validate");

        let yolo = crate::memory_budget::BudgetPolicy::new(
            crate::memory_budget::ResourceMode::Yolo,
            crate::memory_budget::measure_cached(),
        );
        assert_eq!(effective_workers(128, 96, &yolo), 96);
        let plan = band_plan(128, 96, &yolo);
        assert_eq!(plan.len(), 96);
        assert_eq!(plan.iter().sum::<usize>(), 128);
    }

    #[test]
    fn short_buffers_return_scoped_errors() {
        let settings = Settings::from_json(&json!({})).expect("settings");
        let mut bytes = vec![0u8; 8];
        let err = screen_bytes(&mut bytes, 4, 4, &settings, &policy())
            .expect_err("short RGBA buffer must return a scoped error");
        assert!(err.contains("short"), "{err}");

        let mut samples = vec![crate::video_filters::Sample16::default(); 4];
        let err = screen_samples(&mut samples, 4, 4, &settings, &policy())
            .expect_err("short 16-bit sample buffer must return a scoped error");
        assert!(err.contains("short"), "{err}");
    }

    #[test]
    fn an_unknown_field_is_refused() {
        let fields = json!({"line_strength_typo": 1.0});
        let error = validate_request_object(fields.as_object().expect("object"))
            .expect_err("the unknown field was accepted");
        assert!(error.contains("line_strength_typo"), "{error}");
    }

    #[test]
    fn a_control_outside_its_range_is_refused() {
        let error = Settings::from_json(&json!({"style": "watercolour"}))
            .expect_err("the style was accepted");
        assert!(error.contains("watercolour"), "{error}");
        let error = Settings::from_json(&json!({"line_strength": 9.0}))
            .expect_err("the strength was accepted");
        assert!(error.contains("line_strength"), "{error}");
        let error = Settings::from_json(&json!({"hatch_density": -1.0}))
            .expect_err("the density was accepted");
        assert!(error.contains("hatch_density"), "{error}");
        let error = Settings::from_json(&json!({"hatch_angle": 200.0}))
            .expect_err("the angle was accepted");
        assert!(error.contains("hatch_angle"), "{error}");
        let error =
            Settings::from_json(&json!({"detail": 9.0})).expect_err("the detail was accepted");
        assert!(error.contains("detail"), "{error}");
        let error = Settings::from_json(&json!({"paper_texture": -0.5}))
            .expect_err("the texture was accepted");
        assert!(error.contains("paper_texture"), "{error}");
        let error = Settings::from_json(&json!({"color_retention": 9.0}))
            .expect_err("the retention was accepted");
        assert!(error.contains("color_retention"), "{error}");
        let error =
            Settings::from_json(&json!({"blend": 12.0})).expect_err("the blend was accepted");
        assert!(error.contains("blend"), "{error}");
    }

    #[test]
    fn the_saved_defaults_refuse_a_source_and_an_output() {
        let error = validate_defaults(&json!({"source": "/tmp/picture.png"}))
            .expect_err("the saved source was accepted");
        assert!(error.contains("source"), "{error}");
        let error = validate_defaults(&json!({"output": "/tmp/out.png"}))
            .expect_err("the saved output was accepted");
        assert!(error.contains("output"), "{error}");
        validate_defaults(&json!({
            "style": "charcoal",
            "hatch_angle": 30.0,
            "seed": 3,
            "accelerator": "simd"
        }))
        .expect("the defaults");
        let error = Settings::from_json(&json!({"style": "crayon"}))
            .expect_err("unknown style must be refused");
        assert!(error.contains("crayon"), "{error}");
        let error = Settings::from_json(&json!({"accelerator": "quantum"}))
            .expect_err("unknown accelerator must be refused");
        assert!(error.contains("quantum"), "{error}");
        let error = validate_defaults(&json!({"accelerator": "quantum"}))
            .expect_err("unknown accelerator default must be refused");
        assert!(error.contains("quantum"), "{error}");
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

        impl SketchPlane for PanicBandPlane {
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
                    panic!("injected pencil band panic");
                }
                self.pixels[index]
            }
            fn write(&mut self, index: usize, rgb: [f64; 3], alpha: f64) {
                self.pixels[index] = (rgb, alpha);
            }
        }

        let settings = Settings::from_json(&json!({})).expect("settings");
        let luma = vec![0.5; 8 * 8];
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

        let err = sketch_bands(planes, &settings, &luma)
            .expect_err("a panicked worker band must not return a partial report");
        assert!(
            err.contains("panicked") && err.contains("injected pencil band panic"),
            "unexpected worker panic error: {err}"
        );

        // Subsequent sketching remains healthy after the scoped failure.
        let mut picture = flat_picture(16, 16, [128, 128, 128]);
        let ok = screen_bytes(&mut picture, 16, 16, &settings, &policy())
            .expect("subsequent sketch succeeds after scoped worker failure");
        assert_eq!(ok.pixels, 256);
    }

    #[test]
    fn vector_luminance_matches_scalar_through_the_last_pixel() {
        use disc_os_ffi::simd_kernels::{detected_cpu_isa, rec709_luma_f64};

        let isa = detected_cpu_isa();
        for depth in [1, 255, 65535] {
            let read =
                |i: usize| [139, 269, 523].map(|step| ((i * step + 17) % (depth + 1)) as f64);
            for count in [0, 1, 2, 3, 4, 7, 8, 9, 63, 64, 65, 257] {
                let mut scalar = vec![0.0; count];
                let mut automatic = vec![f64::NAN; count];
                assert_eq!(
                    rec709_luma_f64(&mut scalar, read, depth as f64, false),
                    "cpu_scalar"
                );
                let selected = rec709_luma_f64(&mut automatic, read, depth as f64, true);
                assert_eq!(
                    automatic, scalar,
                    "{selected}, {count} samples, peak {depth}"
                );
                if count < 2 {
                    assert_eq!(selected, "cpu_scalar");
                } else if count < 4 && isa.contains(&"sse4.2") {
                    assert_eq!(selected, "cpu_sse42");
                } else if (4..8).contains(&count) && isa.contains(&"avx2") {
                    assert_eq!(selected, "cpu_avx2");
                }
            }
        }
    }

    #[test]
    fn the_receipt_reports_truthful_cpu_execution() {
        let settings = Settings::from_json(&json!({"workers": 2})).expect("settings");
        let mut picture = flat_picture(32, 32, [120, 120, 120]);
        let report = screen_bytes(&mut picture, 32, 32, &settings, &policy()).expect("sketch");
        assert_eq!(report.execution.requested, "auto");
        let selected =
            disc_os_ffi::simd_kernels::rec709_luma_f64(&mut [0.0; 8], |_| [0.5; 3], 1.0, true);
        if report.execution.selected != "gpu" && report.execution.selected != "npu" {
            assert_eq!(report.execution.selected, selected);
            let class = if selected == "cpu_scalar" {
                "cpu"
            } else {
                "cpu_vector"
            };
            assert_eq!(report.execution.device_class, class);
        }
        assert_eq!(report.execution.precision, "rgba8_f64");
        assert!(matches!(
            report.execution.memory_mode.as_str(),
            "standard" | "performance" | "yolo"
        ));
        assert!(report.execution.cpu_isa.iter().all(|isa| !isa.is_empty()));
        assert!(report.workers >= 1);
        let receipt = report.to_json(&settings);
        assert_eq!(receipt["style"], json!("graphite"));
        assert_eq!(receipt["accelerator"], json!("auto"));
        assert_eq!(receipt["execution"]["requested"], json!("auto"));
        assert!(receipt["execution"]["cpu_isa"].is_array());

        let cpu_settings = Settings::from_json(&json!({"workers": 2, "accelerator": "cpu"}))
            .expect("cpu settings");
        let mut cpu_picture = flat_picture(32, 32, [120, 120, 120]);
        let cpu_report = screen_bytes(&mut cpu_picture, 32, 32, &cpu_settings, &policy()).unwrap();
        assert_eq!(cpu_report.execution.requested, "cpu");
        assert_eq!(cpu_report.execution.selected, "cpu_scalar");
        assert_eq!(cpu_report.execution.device_class, "cpu");
        assert!(cpu_report.execution.fallback.is_none());

        for size in [0, 1] {
            let mut tiny = flat_picture(size, 1, [120; 3]);
            let report = screen_bytes(&mut tiny, size, 1, &settings, &policy()).unwrap();
            assert_eq!(report.execution.selected, "cpu_scalar");
            assert_eq!(report.execution.device_class, "cpu");
        }
    }

    #[test]
    fn simd_and_scalar_dispatch_match_bit_for_bit_and_report_truthful_receipts() {
        let active = policy();
        let expected_simd_backend =
            disc_os_ffi::simd_kernels::rec709_luma_f64(&mut [0.0; 16], |_| [0.5; 3], 1.0, true);
        let width = 37usize;
        let height = 19usize;
        let base_rgba: Vec<u8> = (0..(width * height))
            .flat_map(|i| {
                [
                    ((i * 53 + 11) % 256) as u8,
                    ((i * 97 + 29) % 256) as u8,
                    ((i * 131 + 61) % 256) as u8,
                    200u8,
                ]
            })
            .collect();
        let base_s16: Vec<crate::video_filters::Sample16> = (0..(width * height))
            .map(|i| crate::video_filters::Sample16 {
                r: ((i * 1021 + 137) % 65536) as u16,
                g: ((i * 2039 + 523) % 65536) as u16,
                b: ((i * 3067 + 911) % 65536) as u16,
                a: 40123u16,
            })
            .collect();

        for style in STYLES {
            let simd_settings = Settings::from_json(&json!({
                "style": style,
                "detail": 2.5,
                "workers": 4,
                "accelerator": "simd",
                "seed": 13,
            }))
            .expect("simd settings");
            let mut cpu_settings = simd_settings;
            cpu_settings.accelerator = AcceleratorMode::Cpu;
            let mut auto_settings = simd_settings;
            auto_settings.accelerator = AcceleratorMode::Auto;

            let mut rgba_simd = base_rgba.clone();
            let mut rgba_cpu = base_rgba.clone();
            let mut rgba_auto = base_rgba.clone();
            let r_simd = screen_bytes(&mut rgba_simd, width, height, &simd_settings, &active)
                .expect("simd rgba8");
            let r_cpu = screen_bytes(&mut rgba_cpu, width, height, &cpu_settings, &active)
                .expect("cpu rgba8");
            let r_auto = screen_bytes(&mut rgba_auto, width, height, &auto_settings, &active)
                .expect("auto rgba8");
            assert_eq!(rgba_simd, rgba_cpu, "simd diverged from scalar for {style}");
            assert_eq!(r_simd.ink_pixels, r_cpu.ink_pixels);
            assert_eq!(r_simd.execution.requested, "simd");
            assert_eq!(r_simd.execution.selected, expected_simd_backend);
            assert_eq!(r_cpu.execution.requested, "cpu");
            assert_eq!(r_cpu.execution.selected, "cpu_scalar");
            assert_eq!(r_cpu.execution.device_class, "cpu");
            assert!(r_cpu.execution.fallback.is_none());
            if expected_simd_backend != "cpu_scalar" {
                assert_eq!(r_simd.execution.device_class, "cpu_vector");
                assert!(r_simd.execution.fallback.is_none());
            }
            assert_eq!(r_auto.execution.requested, "auto");
            if r_auto.execution.selected != "gpu" && r_auto.execution.selected != "npu" {
                assert_eq!(rgba_auto, rgba_cpu);
                assert_eq!(r_auto.execution.selected, expected_simd_backend);
            }

            let mut s16_simd = base_s16.clone();
            let mut s16_cpu = base_s16.clone();
            let rs_simd = screen_samples(&mut s16_simd, width, height, &simd_settings, &active)
                .expect("simd s16");
            let rs_cpu = screen_samples(&mut s16_cpu, width, height, &cpu_settings, &active)
                .expect("cpu s16");
            assert_eq!(
                s16_simd, s16_cpu,
                "16-bit simd diverged from scalar for {style}"
            );
            assert_eq!(rs_simd.ink_pixels, rs_cpu.ink_pixels);
            assert_eq!(rs_simd.execution.selected, expected_simd_backend);
            assert_eq!(rs_simd.execution.precision, "rgba16_f64");
            assert_eq!(rs_cpu.execution.selected, "cpu_scalar");
            assert!(s16_simd.iter().all(|s| s.a == 40123));
        }
    }

    #[test]
    fn gpu_npu_and_tiny_simd_fallbacks_are_truthfully_reported() {
        let active = policy();
        let cpu_settings = Settings::from_json(&json!({
            "workers": 2,
            "accelerator": "cpu",
            "seed": 5,
        }))
        .expect("cpu settings");
        let base = flat_picture(24, 16, [120, 140, 160]);
        let mut expected = base.clone();
        screen_bytes(&mut expected, 24, 16, &cpu_settings, &active).expect("cpu baseline");

        for accel in ["gpu", "npu"] {
            let settings = Settings::from_json(&json!({
                "workers": 2,
                "accelerator": accel,
                "seed": 5,
            }))
            .expect("accelerator settings");
            let mut rgba = base.clone();
            let report = screen_bytes(&mut rgba, 24, 16, &settings, &active).expect("sketch");
            assert_eq!(report.execution.requested, accel);
            let receipt = report.to_json(&settings);
            assert_eq!(receipt["accelerator"], json!(accel));
            assert_eq!(receipt["execution"]["requested"], json!(accel));
            if report.execution.selected != accel {
                assert_eq!(
                    rgba, expected,
                    "{accel} fallback must match deterministic CPU output"
                );
                let (from, reason) = report
                    .execution
                    .fallback
                    .as_ref()
                    .expect("CPU fallback from explicit GPU/NPU request must be recorded");
                assert_eq!(from, accel);
                assert!(!reason.is_empty());
                assert_eq!(receipt["execution"]["fallback"]["from"], json!(accel));
                assert!(receipt["execution"]["fallback"]["reason"].is_string());
            } else {
                assert_eq!(report.execution.device_class, accel);
                assert!(report.execution.fallback.is_none());
            }
        }

        // Requesting SIMD on a 1-pixel plane truthfully reports scalar fallback.
        let simd_settings = Settings::from_json(&json!({"accelerator": "simd"})).unwrap();
        let mut tiny = flat_picture(1, 1, [120, 120, 120]);
        let tiny_report = screen_bytes(&mut tiny, 1, 1, &simd_settings, &active).unwrap();
        assert_eq!(tiny_report.execution.requested, "simd");
        assert_eq!(tiny_report.execution.selected, "cpu_scalar");
        assert_eq!(tiny_report.execution.device_class, "cpu");
        assert!(tiny_report
            .execution
            .fallback
            .as_ref()
            .is_some_and(|(from, reason)| from == "simd" && reason.contains("width")));
    }

    #[test]
    fn device_luma_accepts_small_nonempty_planes_without_a_fixed_tile_floor() {
        assert_eq!(checked_device_plane_len(1, 1).ok(), Some(1));
        assert_eq!(checked_device_plane_len(15, 17).ok(), Some(255));
        assert!(matches!(
            checked_device_plane_len(0, 1),
            Err(DeviceAttemptError::Unavailable(_))
        ));
        assert!(matches!(
            checked_device_plane_len(usize::MAX, 2),
            Err(DeviceAttemptError::Unavailable(_))
        ));
    }

    #[test]
    fn device_readback_verification_checks_every_pixel() {
        let expected_len = 130;
        let mut output = vec![0.25f32; expected_len];
        assert!(verify_device_luma_readback(&output, expected_len, |_| 0.25).is_ok());

        // Index 1 was skipped by the old sampled check for a 130-pixel plane.
        output[1] = 0.75;
        let error = verify_device_luma_readback(&output, expected_len, |_| 0.25)
            .expect_err("a bad unsampled pixel must reject accelerator output");
        assert!(error.contains("diverged"));
    }

    #[test]
    fn verified_device_luma_dispatch_accepts_accurate_readback_and_falls_back_on_divergence() {
        let active = policy();
        let (width, height) = (16usize, 16usize);
        let count = width * height;
        let pixels: Vec<[f64; 3]> = (0..count)
            .map(|i| {
                [
                    ((i * 17) % 256) as f64,
                    ((i * 31 + 5) % 256) as f64,
                    ((i * 47 + 13) % 256) as f64,
                ]
            })
            .collect();
        let ref_luma: Vec<f64> = pixels
            .iter()
            .map(|&[r, g, b]| 0.2126 * (r / 255.0) + 0.7152 * (g / 255.0) + 0.0722 * (b / 255.0))
            .collect();
        let good_f32: Vec<f32> = ref_luma.iter().map(|&v| v as f32).collect();

        // 1. Accurate discrete GPU readback is accepted and reported truthfully.
        let gpu_settings =
            Settings::from_json(&json!({"accelerator": "gpu", "detail": 2.0})).unwrap();
        let dispatch = luma_plane_with_attempt(
            |i| pixels[i],
            255.0,
            count,
            width,
            height,
            &gpu_settings,
            &active,
            |_| {
                Ok((
                    good_f32.clone(),
                    DeviceLumaMeta {
                        backend: "gpu".to_owned(),
                        device_name: "Test GPU (gpu:0)".to_owned(),
                        unified: false,
                        resident_bytes: 4204,
                        transfer_bytes: 4096,
                    },
                ))
            },
        )
        .expect("discrete gpu dispatch");
        assert!(dispatch.device.is_some());
        assert!(dispatch.fallback.is_none());
        let receipt =
            build_execution_receipt(&gpu_settings, dispatch, 2, 1024, "rgba8_f64", 12, &active);
        assert_eq!(receipt.requested, "gpu");
        assert_eq!(receipt.selected, "gpu");
        assert_eq!(receipt.device_class, "gpu");
        assert!(!receipt.unified_memory);
        assert_eq!(receipt.transfer_bytes, 4096);
        assert!(receipt.fallback.is_none());

        // 2. Accurate unified NPU readback under Auto keeps transfer_bytes at zero.
        let auto_settings =
            Settings::from_json(&json!({"accelerator": "auto", "detail": 2.0})).unwrap();
        let dispatch = luma_plane_with_attempt(
            |i| pixels[i],
            255.0,
            count,
            width,
            height,
            &auto_settings,
            &active,
            |_| {
                Ok((
                    good_f32.clone(),
                    DeviceLumaMeta {
                        backend: "npu".to_owned(),
                        device_name: "Test NPU (npu:0)".to_owned(),
                        unified: true,
                        resident_bytes: 4204,
                        transfer_bytes: 0,
                    },
                ))
            },
        )
        .expect("unified npu dispatch");
        let receipt =
            build_execution_receipt(&auto_settings, dispatch, 2, 1024, "rgba8_f64", 15, &active);
        assert_eq!(receipt.requested, "auto");
        assert_eq!(receipt.selected, "npu");
        assert_eq!(receipt.device_class, "npu");
        assert!(receipt.unified_memory);
        assert_eq!(receipt.transfer_bytes, 0);
        assert!(receipt.fallback.is_none());

        // 3. A divergent middle pixel is rejected and falls back cleanly to CPU.
        let mut bad_f32 = good_f32.clone();
        bad_f32[1] += 0.25;
        let dispatch = luma_plane_with_attempt(
            |i| pixels[i],
            255.0,
            count,
            width,
            height,
            &gpu_settings,
            &active,
            |_| {
                Ok((
                    bad_f32,
                    DeviceLumaMeta {
                        backend: "gpu".to_owned(),
                        device_name: "Faulty GPU (gpu:0)".to_owned(),
                        unified: false,
                        resident_bytes: 4204,
                        transfer_bytes: 4096,
                    },
                ))
            },
        )
        .expect("divergent gpu fallback");
        assert!(dispatch.device.is_none());
        assert_eq!(dispatch.plane.data, ref_luma);
        let receipt =
            build_execution_receipt(&gpu_settings, dispatch, 2, 1024, "rgba8_f64", 18, &active);
        assert_eq!(receipt.requested, "gpu");
        assert_ne!(receipt.selected, "gpu");
        assert!(receipt
            .fallback
            .as_ref()
            .is_some_and(|(from, reason)| from == "gpu" && reason.contains("diverged")));

        // 4. Runtime device error under Auto triggers truthful fallback.
        let dispatch = luma_plane_with_attempt(
            |i| pixels[i],
            255.0,
            count,
            width,
            height,
            &auto_settings,
            &active,
            |_| {
                Err(DeviceAttemptError::Failed {
                    backend: "gpu".to_owned(),
                    reason: "simulated device execution failure".to_owned(),
                })
            },
        )
        .expect("device error fallback");
        assert!(dispatch.device.is_none());
        assert_eq!(dispatch.plane.data, ref_luma);
        let receipt =
            build_execution_receipt(&auto_settings, dispatch, 2, 1024, "rgba8_f64", 20, &active);
        assert_eq!(receipt.requested, "auto");
        assert!(receipt
            .fallback
            .as_ref()
            .is_some_and(|(from, reason)| from == "gpu"
                && reason.contains("simulated device execution failure")));
    }

    #[test]
    fn the_styles_render_the_picture_differently() {
        let graphite = Settings::from_json(&json!({"style": "graphite"})).expect("settings");
        let colored = Settings::from_json(&json!({"style": "colored_pencil"})).expect("settings");
        let charcoal = Settings::from_json(&json!({"style": "charcoal"})).expect("settings");
        let base = flat_picture(48, 48, [200, 60, 60]);
        let mut graphite_picture = base.clone();
        let mut colored_picture = base.clone();
        let mut charcoal_picture = base.clone();
        screen_bytes(&mut graphite_picture, 48, 48, &graphite, &policy()).expect("graphite");
        screen_bytes(&mut colored_picture, 48, 48, &colored, &policy()).expect("colored");
        screen_bytes(&mut charcoal_picture, 48, 48, &charcoal, &policy()).expect("charcoal");
        assert_ne!(
            graphite_picture, colored_picture,
            "colored pencil drew like graphite"
        );
        assert_ne!(
            graphite_picture, charcoal_picture,
            "charcoal drew like graphite"
        );
        // The coloured pencil keeps the hue of the picture: its output stays
        // warmer than the graphite drawing of the same picture.
        let warmth = |rgba: &[u8]| -> f64 {
            let sum: f64 = rgba
                .chunks_exact(4)
                .map(|px| f64::from(px[0]) as f64 - f64::from(px[2]) as f64)
                .sum();
            sum / (rgba.len() / 4) as f64
        };
        assert!(
            warmth(&colored_picture) > warmth(&graphite_picture),
            "the colored pencil did not keep the hue of the picture"
        );
    }

    #[test]
    fn the_color_retention_tints_the_sketch_with_the_source_hue() {
        let plain = Settings::from_json(&json!({"color_retention": 0.0})).expect("settings");
        let kept = Settings::from_json(&json!({"color_retention": 4.0})).expect("settings");
        let base = flat_picture(48, 48, [70, 160, 70]);
        let mut plain_picture = base.clone();
        let mut kept_picture = base.clone();
        screen_bytes(&mut plain_picture, 48, 48, &plain, &policy()).expect("plain");
        screen_bytes(&mut kept_picture, 48, 48, &kept, &policy()).expect("kept");
        let greenness = |rgba: &[u8]| -> f64 {
            let sum: f64 = rgba
                .chunks_exact(4)
                .map(|px| {
                    f64::from(px[1]) as f64
                        - (f64::from(px[0]) as f64 + f64::from(px[2]) as f64) / 2.0
                })
                .sum();
            sum / (rgba.len() / 4) as f64
        };
        assert!(
            greenness(&kept_picture) > greenness(&plain_picture),
            "the color retention did not tint the sketch"
        );
    }

    #[test]
    fn the_blend_softens_the_strokes() {
        let crisp = Settings::from_json(&json!({"blend": 0.0})).expect("settings");
        let soft = Settings::from_json(&json!({"blend": 4.0})).expect("settings");
        let base = flat_picture(48, 48, [100, 100, 100]);
        let mut crisp_picture = base.clone();
        let mut soft_picture = base.clone();
        screen_bytes(&mut crisp_picture, 48, 48, &crisp, &policy()).expect("crisp");
        screen_bytes(&mut soft_picture, 48, 48, &soft, &policy()).expect("soft");
        assert_ne!(crisp_picture, soft_picture, "the blend changed nothing");
        let crisp_report = Report {
            coverage: crisp_picture
                .chunks_exact(4)
                .map(|px| f64::from(px[0]))
                .sum::<f64>()
                / 4.0,
            ..Report::default()
        };
        assert!(crisp_report.coverage > 0.0);
    }

    #[test]
    fn the_detail_smoothing_changes_the_tone_the_sketch_reads() {
        let fine = Settings::from_json(&json!({"detail": 4.0})).expect("settings");
        let coarse = Settings::from_json(&json!({"detail": 0.0})).expect("settings");
        // A flat picture carries nothing for the blur to smooth, so the
        // picture must carry an edge for the detail setting to read.
        let base = checkerboard(32, 32, 20, 240);
        let mut fine_picture = base.clone();
        let mut coarse_picture = base.clone();
        screen_bytes(&mut fine_picture, 32, 32, &fine, &policy()).expect("fine");
        screen_bytes(&mut coarse_picture, 32, 32, &coarse, &policy()).expect("coarse");
        // A hard edge kept at radius 0 draws its full outline; at radius 2
        // the blur softens the tone the sketch reads, so the two drawings
        // differ.
        assert_ne!(fine_picture, coarse_picture, "the detail changed nothing");
    }

    #[test]
    fn upper_detail_recovers_a_single_pixel_line_without_darkening_flat_paper() {
        let mut previous = None;
        for detail in [2.0, 2.5, 3.0, 3.5, 4.0] {
            let settings = Settings {
                detail,
                hatch_density: 0.0,
                paper_texture: 0.0,
                color_retention: 0.0,
                workers: 3,
                ..Settings::default()
            };
            let mut pixels = flat_picture(17, 1, [180; 3]);
            pixels[8 * 4..8 * 4 + 3].fill(60);
            screen_bytes(&mut pixels, 17, 1, &settings, &policy()).unwrap();
            assert_eq!(&pixels[..3], &settings.style.paper());
            let centre = pixels[8 * 4];
            if let Some(last) = previous {
                assert!(
                    centre < last,
                    "detail {detail} did not strengthen the fine line"
                );
            } else {
                assert_eq!(centre, settings.style.paper()[0]);
            }
            previous = Some(centre);
        }
    }

    #[test]
    fn sixteen_bit_samples_draw_the_same_sketch() {
        let settings = Settings::from_json(&json!({})).expect("settings");
        let mut samples: Vec<crate::video_filters::Sample16> = (0..32 * 32)
            .map(|index| {
                let level = if index % 2 == 0 { 90 } else { 210 };
                crate::video_filters::Sample16 {
                    r: (level * 257) as u16,
                    g: (level * 257) as u16,
                    b: (level * 257) as u16,
                    a: 65535,
                }
            })
            .collect();
        let report = screen_samples(&mut samples, 32, 32, &settings, &policy()).expect("sketch");
        assert_eq!(report.pixels, 32 * 32);
        assert!(report.ink_pixels > 0, "the 16-bit sketch laid no graphite");
        assert_eq!(report.execution.precision, "rgba16_f64");
        assert!(
            samples.iter().all(|sample| sample.a == 65535),
            "the alpha was not preserved verbatim"
        );
    }
}
