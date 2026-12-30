//! Kaleidoscope polar-mirror effect for photos and video.
//!
//! Each output pixel is mapped into polar coordinates around the configurable
//! center, folded across `segments` mirrored dihedral sectors with optional
//! rotation and zoom, smoothly resampled from the source picture in
//! premultiplied-alpha space, and blended back onto the original picture.
//! Video clips may keyframe center position, rotation, and zoom across time.

use crate::memory_budget::{reserve_dispatch, BudgetPolicy, DispatchLease};
use serde_json::{json, Number, Value};
use std::f64::consts::{PI, TAU};
use std::time::Instant;

type R<T> = Result<T, String>;

/// The name the operation surface uses.
pub const OPERATION: &str = "kaleidoscope";

/// Supported edge handling policies when mapped coordinates fall outside source bounds.
pub const EDGE_MODES: &[&str] = &["mirror", "clamp", "wrap", "transparent", "color"];

/// Supported smooth resampling filters.
pub const SAMPLING_MODES: &[&str] = &["bicubic", "bilinear", "lanczos"];

/// Supported keyframe easing curves.
pub const EASING_MODES: &[&str] = &["linear", "hold", "ease_in", "ease_out", "ease_in_out"];

/// Allowed top-level request fields for the kaleidoscope operation.
pub const REQUEST_FIELDS: &[&str] = &[
    "source",
    "output",
    "segments",
    "center_x",
    "center_y",
    "rotation",
    "source_rotation",
    "zoom",
    "blend",
    "edge_mode",
    "edge_color",
    "sampling",
    "keyframes",
    "workers",
    "bitrate_kbps",
];

/// Allowed fields inside one keyframe object.
const KEYFRAME_FIELDS: &[&str] = &[
    "time_ms",
    "frame",
    "center_x",
    "center_y",
    "rotation",
    "zoom",
    "easing",
];

/// Edge handling when a transformed coordinate falls outside the source image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeMode {
    /// Reflect seamlessly at the image boundaries.
    Mirror,
    /// Repeat the nearest edge pixel.
    Clamp,
    /// Wrap periodically modulo image width and height.
    Wrap,
    /// Treat out-of-bounds samples as fully transparent (`rgba = 0`).
    Transparent,
    /// Fill out-of-bounds samples with `edge_color` at full opacity.
    Color,
}

impl EdgeMode {
    /// Wire key for this edge mode.
    pub fn key(&self) -> &'static str {
        match self {
            EdgeMode::Mirror => "mirror",
            EdgeMode::Clamp => "clamp",
            EdgeMode::Wrap => "wrap",
            EdgeMode::Transparent => "transparent",
            EdgeMode::Color => "color",
        }
    }

    /// Parse an edge mode from text.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "mirror" => Ok(EdgeMode::Mirror),
            "clamp" => Ok(EdgeMode::Clamp),
            "wrap" => Ok(EdgeMode::Wrap),
            "transparent" => Ok(EdgeMode::Transparent),
            "color" => Ok(EdgeMode::Color),
            other => Err(format!(
                "Unknown edge_mode {other:?}; expected one of mirror, clamp, wrap, transparent, color"
            )),
        }
    }
}

/// Smooth interpolation filter used when sampling the source picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingMode {
    /// 4x4 Catmull-Rom cubic interpolation.
    Bicubic,
    /// 2x2 bilinear interpolation.
    Bilinear,
    /// 6x6 normalized Lanczos-3 windowed sinc interpolation.
    Lanczos,
}

impl SamplingMode {
    /// Wire key for this sampling mode.
    pub fn key(&self) -> &'static str {
        match self {
            SamplingMode::Bicubic => "bicubic",
            SamplingMode::Bilinear => "bilinear",
            SamplingMode::Lanczos => "lanczos",
        }
    }

    /// Parse a sampling filter name.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "bicubic" => Ok(SamplingMode::Bicubic),
            "bilinear" => Ok(SamplingMode::Bilinear),
            "lanczos" => Ok(SamplingMode::Lanczos),
            other => Err(format!(
                "Unknown sampling {other:?}; expected one of bicubic, bilinear, lanczos"
            )),
        }
    }
}

/// Keyframe interpolation easing curve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Easing {
    Linear,
    Hold,
    EaseIn,
    EaseOut,
    EaseInOut,
}

impl Easing {
    /// Wire key for this easing curve.
    pub fn key(&self) -> &'static str {
        match self {
            Easing::Linear => "linear",
            Easing::Hold => "hold",
            Easing::EaseIn => "ease_in",
            Easing::EaseOut => "ease_out",
            Easing::EaseInOut => "ease_in_out",
        }
    }

    /// Parse an easing curve name.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "" | "linear" => Ok(Easing::Linear),
            "hold" => Ok(Easing::Hold),
            "ease_in" => Ok(Easing::EaseIn),
            "ease_out" => Ok(Easing::EaseOut),
            "ease_in_out" => Ok(Easing::EaseInOut),
            other => Err(format!(
                "Unknown keyframe easing {other:?}; expected one of linear, hold, ease_in, ease_out, ease_in_out"
            )),
        }
    }

    /// Evaluate the easing curve for `t` in `[0.0, 1.0]`.
    pub fn apply(&self, t: f64) -> f64 {
        let u = t.clamp(0.0, 1.0);
        match self {
            Easing::Linear => u,
            Easing::Hold => {
                if u >= 1.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Easing::EaseIn => u * u * u,
            Easing::EaseOut => {
                let inv = 1.0 - u;
                1.0 - inv * inv * inv
            }
            Easing::EaseInOut => u * u * (3.0 - 2.0 * u),
        }
    }
}

/// One video keyframe controlling center position, rotation, and/or zoom at a timestamp.
#[derive(Clone, Debug, PartialEq)]
pub struct Keyframe {
    /// Timestamp in milliseconds (mutually exclusive with `frame`).
    pub time_ms: Option<u64>,
    /// Zero-based frame index (mutually exclusive with `time_ms`).
    pub frame: Option<u64>,
    /// Optional animated normalized horizontal center.
    pub center_x: Option<f64>,
    /// Optional animated normalized vertical center.
    pub center_y: Option<f64>,
    /// Optional animated rotation in degrees.
    pub rotation: Option<f64>,
    /// Optional animated positive zoom factor.
    pub zoom: Option<f64>,
    /// Outgoing interpolation curve toward the next keyframe.
    pub easing: Easing,
}

impl Keyframe {
    /// Parse a single keyframe object from JSON.
    pub fn from_json(value: &Value) -> R<Self> {
        let map = value
            .as_object()
            .ok_or("Each kaleidoscope keyframe must be a JSON object")?;
        for key in map.keys() {
            if !KEYFRAME_FIELDS.contains(&key.as_str()) {
                return Err(format!("Unknown kaleidoscope keyframe field '{key}'"));
            }
        }
        let time_ms = match map.get("time_ms") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_u64()
                    .ok_or_else(|| format!("keyframe.time_ms must be a non-negative integer, got {v}"))?,
            ),
        };
        let frame = match map.get("frame") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_u64()
                    .ok_or_else(|| format!("keyframe.frame must be a non-negative integer, got {v}"))?,
            ),
        };
        match (time_ms, frame) {
            (None, None) => {
                return Err("Each kaleidoscope keyframe must specify time_ms or frame".into());
            }
            (Some(_), Some(_)) => {
                return Err("Specify either time_ms or frame on a kaleidoscope keyframe, not both".into());
            }
            _ => {}
        }
        let center_x = optional_finite_f64(map, "center_x")?;
        let center_y = optional_finite_f64(map, "center_y")?;
        let rotation = optional_finite_f64(map, "rotation")?;
        let zoom = optional_finite_f64(map, "zoom")?;
        if let Some(z) = zoom {
            if z <= 0.0 {
                return Err(format!("keyframe.zoom must be greater than 0, got {z}"));
            }
        }
        if center_x.is_none() && center_y.is_none() && rotation.is_none() && zoom.is_none() {
            return Err(
                "Each kaleidoscope keyframe must set at least one of center_x, center_y, rotation, or zoom"
                    .into(),
            );
        }
        let easing = match map.get("easing") {
            None | Some(Value::Null) => Easing::Linear,
            Some(Value::String(s)) => Easing::parse(s)?,
            Some(other) => return Err(format!("keyframe.easing must be text, got {other}")),
        };
        Ok(Keyframe {
            time_ms,
            frame,
            center_x,
            center_y,
            rotation,
            zoom,
            easing,
        })
    }

    /// Resolve this keyframe's timestamp in milliseconds for a clip frame rate.
    pub fn resolved_time_ms(&self, fps: (u32, u32)) -> f64 {
        if let Some(ms) = self.time_ms {
            ms as f64
        } else if let Some(frame) = self.frame {
            frame_time_ms(frame, fps)
        } else {
            0.0
        }
    }

    /// Serialize this keyframe to JSON.
    pub fn to_json(&self) -> Value {
        let mut obj = serde_json::Map::new();
        if let Some(ms) = self.time_ms {
            obj.insert("time_ms".into(), json!(ms));
        }
        if let Some(frame) = self.frame {
            obj.insert("frame".into(), json!(frame));
        }
        if let Some(cx) = self.center_x {
            obj.insert("center_x".into(), json!(cx));
        }
        if let Some(cy) = self.center_y {
            obj.insert("center_y".into(), json!(cy));
        }
        if let Some(rot) = self.rotation {
            obj.insert("rotation".into(), json!(rot));
        }
        if let Some(z) = self.zoom {
            obj.insert("zoom".into(), json!(z));
        }
        obj.insert("easing".into(), json!(self.easing.key()));
        Value::Object(obj)
    }
}

/// Resolved per-frame geometric parameters after evaluating keyframes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameParams {
    pub center_x: f64,
    pub center_y: f64,
    pub rotation: f64,
    pub source_rotation: f64,
    pub zoom: f64,
}

impl FrameParams {
    pub fn to_json(&self) -> Value {
        json!({
            "center_x": self.center_x,
            "center_y": self.center_y,
            "rotation": self.rotation,
            "source_rotation": self.source_rotation,
            "zoom": self.zoom,
        })
    }
}

/// Only positive integer tokens are counts. Keep the digits intact even when
/// the value exceeds every machine integer type.
pub fn is_segment_count(number: &Number) -> bool {
    let digits = number.as_str();
    matches!(digits.as_bytes().first(), Some(b'1'..=b'9'))
        && digits.bytes().all(|digit| digit.is_ascii_digit())
}

/// Full runtime-configurable parameter set for one kaleidoscope request.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// Number of mirrored dihedral segments around 360 degrees (`>= 1`).
    pub segments: Number,
    /// Base normalized horizontal center (`0.5` = image center).
    pub center_x: f64,
    /// Base normalized vertical center (`0.5` = image center).
    pub center_y: f64,
    /// Base pattern rotation in degrees.
    pub rotation: f64,
    /// Optional source sampling angular offset in degrees.
    pub source_rotation: f64,
    /// Base zoom multiplier (`> 0.0`; `> 1` zooms in, `< 1` zooms out).
    pub zoom: f64,
    /// Blend strength between original (`0.0`) and kaleidoscope (`1.0`).
    pub blend: f64,
    /// Out-of-bounds sampling edge policy.
    pub edge_mode: EdgeMode,
    /// Solid fill color used when `edge_mode == EdgeMode::Color`.
    pub edge_color: [u8; 3],
    /// Smooth interpolation filter.
    pub sampling: SamplingMode,
    /// Optional video keyframes for center, rotation, and zoom.
    pub keyframes: Vec<Keyframe>,
    /// Worker thread count (`0` = automatic multicore per active resource policy).
    pub workers: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            segments: 6.into(),
            center_x: 0.5,
            center_y: 0.5,
            rotation: 0.0,
            source_rotation: 0.0,
            zoom: 1.0,
            blend: 1.0,
            edge_mode: EdgeMode::Mirror,
            edge_color: [0, 0, 0],
            sampling: SamplingMode::Bicubic,
            keyframes: Vec::new(),
            workers: 0,
        }
    }
}

impl Settings {
    /// Parse settings from a kaleidoscope operation request object.
    pub fn from_json(request: &Value) -> R<Self> {
        let map = request
            .as_object()
            .ok_or("The kaleidoscope request must be a JSON object")?;
        let mut settings = Settings::default();
        if let Some(value) = map.get("segments") {
            settings.segments = value
                .as_number()
                .cloned()
                .ok_or_else(|| format!("segments must be a positive whole number, got {value}"))?;
        }
        settings.center_x = number_field(request, "center_x", settings.center_x)?;
        settings.center_y = number_field(request, "center_y", settings.center_y)?;
        settings.rotation = number_field(request, "rotation", settings.rotation)?;
        settings.source_rotation =
            number_field(request, "source_rotation", settings.source_rotation)?;
        settings.zoom = number_field(request, "zoom", settings.zoom)?;
        settings.blend = number_field(request, "blend", settings.blend)?;
        if let Some(value) = map.get("edge_mode") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("edge_mode must be text, got {value}"))?;
            settings.edge_mode = EdgeMode::parse(text)?;
        }
        if let Some(value) = map.get("edge_color") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("edge_color must be text, got {value}"))?;
            settings.edge_color = parse_color(text)?;
        }
        if let Some(value) = map.get("sampling") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("sampling must be text, got {value}"))?;
            settings.sampling = SamplingMode::parse(text)?;
        }
        if let Some(value) = map.get("workers") {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("workers must be a whole number, got {value}"))?;
            settings.workers = usize::try_from(number)
                .map_err(|_| format!("workers carries {number}, which is out of range"))?;
        }
        if let Some(raw) = map.get("keyframes") {
            if !raw.is_null() {
                let list = raw
                    .as_array()
                    .ok_or("keyframes must be an array of keyframe objects")?;
                let mut keyframes = Vec::with_capacity(list.len());
                for item in list {
                    keyframes.push(Keyframe::from_json(item)?);
                }
                settings.keyframes = keyframes;
            }
        }
        settings.validate()?;
        Ok(settings)
    }

    /// Validate all parameter invariants without artificial upper caps.
    pub fn validate(&self) -> R<()> {
        if !is_segment_count(&self.segments) {
            return Err("segments must be a positive whole number".into());
        }
        if !self.center_x.is_finite() {
            return Err("center_x must be a finite number".into());
        }
        if !self.center_y.is_finite() {
            return Err("center_y must be a finite number".into());
        }
        if !self.rotation.is_finite() {
            return Err("rotation must be a finite number".into());
        }
        if !self.source_rotation.is_finite() {
            return Err("source_rotation must be a finite number".into());
        }
        if !self.zoom.is_finite() || self.zoom <= 0.0 {
            return Err(format!("zoom must be greater than 0, got {}", self.zoom));
        }
        if !self.blend.is_finite() || !(0.0..=1.0).contains(&self.blend) {
            return Err(format!(
                "blend carries {}, which is outside 0 to 1",
                self.blend
            ));
        }
        // Check for duplicate explicit timestamps or frame numbers.
        let mut seen_ms = std::collections::BTreeSet::new();
        let mut seen_frames = std::collections::BTreeSet::new();
        for kf in &self.keyframes {
            if let Some(ms) = kf.time_ms {
                if !seen_ms.insert(ms) {
                    return Err(format!("Duplicate kaleidoscope keyframe at time_ms {ms}"));
                }
            }
            if let Some(frame) = kf.frame {
                if !seen_frames.insert(frame) {
                    return Err(format!("Duplicate kaleidoscope keyframe at frame {frame}"));
                }
            }
            if let Some(z) = kf.zoom {
                if !z.is_finite() || z <= 0.0 {
                    return Err(format!("keyframe.zoom must be greater than 0, got {z}"));
                }
            }
        }
        Ok(())
    }

    /// Evaluate animated center, rotation, and zoom at `frame_index` given clip `fps`.
    pub fn evaluate_at(&self, frame_index: u64, fps: (u32, u32)) -> FrameParams {
        let t_ms = frame_time_ms(frame_index, fps);
        let center_x = interpolate_channel(&self.keyframes, t_ms, fps, self.center_x, |k| k.center_x);
        let center_y = interpolate_channel(&self.keyframes, t_ms, fps, self.center_y, |k| k.center_y);
        let rotation = interpolate_channel(&self.keyframes, t_ms, fps, self.rotation, |k| k.rotation);
        let zoom = interpolate_channel(&self.keyframes, t_ms, fps, self.zoom, |k| k.zoom).max(1e-9);
        FrameParams {
            center_x,
            center_y,
            rotation,
            source_rotation: self.source_rotation,
            zoom,
        }
    }
}

/// Convert a zero-based frame index and rational FPS `(num, den)` to milliseconds.
pub fn frame_time_ms(frame_index: u64, fps: (u32, u32)) -> f64 {
    let num = u64::from(fps.0);
    let den = u64::from(fps.1.max(1));
    if num == 0 {
        0.0
    } else {
        (frame_index as f64) * 1000.0 * (den as f64) / (num as f64)
    }
}

/// Interpolate a single optional keyframe channel at `t_ms`.
fn interpolate_channel(
    keyframes: &[Keyframe],
    t_ms: f64,
    fps: (u32, u32),
    default_value: f64,
    extract: impl Fn(&Keyframe) -> Option<f64>,
) -> f64 {
    let mut track: Vec<(f64, f64, Easing)> = keyframes
        .iter()
        .filter_map(|k| extract(k).map(|val| (k.resolved_time_ms(fps), val, k.easing)))
        .collect();
    if track.is_empty() {
        return default_value;
    }
    track.sort_by(|a, b| a.0.total_cmp(&b.0));
    if t_ms <= track[0].0 {
        return track[0].1;
    }
    let last = track.len() - 1;
    if t_ms >= track[last].0 {
        return track[last].1;
    }
    for window in track.windows(2) {
        let (t0, v0, easing) = window[0];
        let (t1, v1, _) = window[1];
        if t_ms >= t0 && t_ms <= t1 {
            let span = t1 - t0;
            if span <= f64::EPSILON {
                return v1;
            }
            let u = ((t_ms - t0) / span).clamp(0.0, 1.0);
            let factor = easing.apply(u);
            return v0 + (v1 - v0) * factor;
        }
    }
    track[last].1
}

/// Format an RGB color triple as `#rrggbb`.
fn color_text(color: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", color[0], color[1], color[2])
}

/// Parse a 6-digit hexadecimal color with optional leading `#`.
fn parse_color(text: &str) -> R<[u8; 3]> {
    let trimmed = text.trim();
    let digits = trimmed.strip_prefix('#').unwrap_or(trimmed);
    if digits.len() != 6 || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "{text:?} is not a color written as six hexadecimal digits"
        ));
    }
    let packed = u32::from_str_radix(digits, 16).map_err(|e| e.to_string())?;
    Ok([
        ((packed >> 16) & 0xff) as u8,
        ((packed >> 8) & 0xff) as u8,
        (packed & 0xff) as u8,
    ])
}

fn number_field(request: &Value, key: &str, current: f64) -> R<f64> {
    match request.get(key) {
        None | Some(Value::Null) => Ok(current),
        Some(value) => value
            .as_f64()
            .filter(|n| n.is_finite())
            .ok_or_else(|| format!("{key} must be a finite number, got {value}")),
    }
}

fn optional_finite_f64(map: &serde_json::Map<String, Value>, key: &str) -> R<Option<f64>> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .filter(|n| n.is_finite())
            .map(Some)
            .ok_or_else(|| format!("keyframe.{key} must be a finite number, got {value}")),
    }
}

/// Refuse any request carrying unknown fields.
pub fn validate_request_object(fields: &serde_json::Map<String, Value>) -> R<()> {
    for key in fields.keys() {
        if !REQUEST_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown kaleidoscope field '{key}'"));
        }
    }
    Ok(())
}

/// Validate saved defaults before writing to or loading from `studio.json`.
pub fn validate_defaults(input: &Value) -> R<()> {
    let fields = input
        .as_object()
        .ok_or("The kaleidoscope defaults must be a JSON object")?;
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

/// Budget-reserved buffer that releases its lease when dropped.
struct ReservedBuffer<T> {
    data: Vec<T>,
    lease: DispatchLease,
}

impl<T> ReservedBuffer<T> {
    fn allocate(count: usize, policy: &BudgetPolicy, purpose: &str) -> R<Self> {
        let byte_count = |len: usize| {
            len.checked_mul(std::mem::size_of::<T>())
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or_else(|| format!("Kaleidoscope {purpose} byte count overflows"))
        };
        let bytes = byte_count(count)?;
        let mut lease = reserve_dispatch(policy, bytes, None)
            .map_err(|err| format!("Kaleidoscope {purpose} ({bytes} bytes): {err}"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(count)
            .map_err(|err| format!("Kaleidoscope could not allocate {purpose}: {err}"))?;
        lease
            .resize(policy, byte_count(data.capacity())?)
            .map_err(|err| format!("Kaleidoscope {purpose}: {err}"))?;
        Ok(Self { data, lease })
    }
}

/// Measured report produced by one kaleidoscope run (single image or multi-frame clip).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// Total output pixels rendered across all frames.
    pub pixels: u64,
    /// Total frames rendered.
    pub frames: u64,
    /// Pixels whose mapped source sample fell outside `[0, width-1] x [0, height-1]`.
    pub out_of_bounds_pixels: u64,
    /// Peak worker threads used across frames.
    pub workers: usize,
    /// Total elapsed compute time in milliseconds.
    pub elapsed_ms: u128,
    /// Active memory budget mode label.
    pub memory_mode: String,
    /// Working sample precision (`rgba8_f64` or `rgba16_f64`).
    pub precision: String,
    /// First evaluated frame geometry.
    pub first_frame: Option<FrameParams>,
    /// Last evaluated frame geometry.
    pub last_frame: Option<FrameParams>,
}

impl Report {
    /// Fold a per-frame report into a clip-level summary.
    pub fn merge(&mut self, other: &Report) {
        self.pixels = self.pixels.saturating_add(other.pixels);
        self.frames = self.frames.saturating_add(other.frames);
        self.out_of_bounds_pixels = self
            .out_of_bounds_pixels
            .saturating_add(other.out_of_bounds_pixels);
        self.workers = self.workers.max(other.workers);
        self.elapsed_ms = self.elapsed_ms.saturating_add(other.elapsed_ms);
        if self.memory_mode.is_empty() {
            self.memory_mode = other.memory_mode.clone();
        }
        if self.precision.is_empty() {
            self.precision = other.precision.clone();
        }
        if self.first_frame.is_none() {
            self.first_frame = other.first_frame;
        }
        if other.last_frame.is_some() {
            self.last_frame = other.last_frame;
        }
    }

    /// Serialize the report alongside the requested settings.
    pub fn to_json(&self, settings: &Settings) -> Value {
        json!({
            "segments": settings.segments,
            "center_x": settings.center_x,
            "center_y": settings.center_y,
            "rotation": settings.rotation,
            "source_rotation": settings.source_rotation,
            "zoom": settings.zoom,
            "blend": settings.blend,
            "edge_mode": settings.edge_mode.key(),
            "edge_color": color_text(settings.edge_color),
            "sampling": settings.sampling.key(),
            "keyframed": !settings.keyframes.is_empty(),
            "keyframe_count": settings.keyframes.len(),
            "first_frame": self.first_frame.map(|f| f.to_json()),
            "last_frame": self.last_frame.map(|f| f.to_json()),
            "pixels": self.pixels,
            "frames": self.frames,
            "out_of_bounds_pixels": self.out_of_bounds_pixels,
            "workers": self.workers,
            "elapsed_ms": self.elapsed_ms,
            "memory_mode": self.memory_mode,
            "precision": self.precision,
        })
    }
}

/// Live RGBA8 preview frame for the operations UI.
pub struct Preview {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
    pub(crate) _lease: DispatchLease,
}

/// Render the first frame of a source through the kaleidoscope engine for live UI preview.
pub fn preview(request: &Value) -> R<Preview> {
    let settings = Settings::from_json(request)?;
    let source = request
        .get("source")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("The kaleidoscope preview needs a source picture")?;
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
        .ok_or("Kaleidoscope preview byte count overflows")?;
    let plane_bytes = crate::color_scopes::frame_resident_bytes(&decoded.frame);
    let planes = reserve_dispatch(&policy, plane_bytes, None)
        .map_err(|err| format!("Kaleidoscope preview source planes: {err}"))?;
    let frame = decoded.frame;
    let mut samples = ReservedBuffer::allocate(count, &policy, "preview samples")?;
    for i in 0..count {
        samples.data.push(crate::video_filters::Sample16 {
            r: frame.red[i],
            g: frame.green[i],
            b: frame.blue[i],
            a: frame.alpha.as_ref().map_or(65535, |plane| plane[i]),
        });
    }
    drop(frame);
    drop(planes);
    let params = settings.evaluate_at(0, (30, 1));
    transform_samples(&mut samples.data, width, height, &settings, params, &policy)?;
    let mut rgba = ReservedBuffer::allocate(rgba_bytes, &policy, "preview RGBA")?;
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

/// Resolve the number of CPU worker threads to run for `height` rows.
///
/// `requested == 0` uses automatic multicore scaling under `policy` (at least 2
/// cores on multicore machines in Standard mode, all available cores in
/// Performance and YOLO modes). Any explicit `requested > 0` is honored
/// verbatim without artificial caps, bounded only by `height.max(1)`.
pub fn effective_workers(height: usize, requested: usize, policy: &BudgetPolicy) -> usize {
    let workers = if requested == 0 {
        crate::memory_budget::auto_parallel_encodes(policy.mode, policy.runtime_limits().cpu_cores)
    } else {
        requested
    };
    workers.min(height.max(1))
}

/// Partition `height` rows evenly across the effective worker count.
pub fn band_plan(height: usize, workers: usize, policy: &BudgetPolicy) -> Vec<usize> {
    if height == 0 {
        return Vec::new();
    }
    let bands = effective_workers(height, workers, policy);
    let base = height / bands;
    let extra = height % bands;
    (0..bands)
        .map(|i| base + usize::from(i < extra))
        .collect()
}

fn memory_mode_label(policy: &BudgetPolicy) -> String {
    match policy.mode {
        crate::memory_budget::ResourceMode::Yolo => "yolo".to_owned(),
        crate::memory_budget::ResourceMode::Performance => "performance".to_owned(),
        crate::memory_budget::ResourceMode::Standard => "standard".to_owned(),
    }
}

// A binary64 turn is an integer divided by at most 2^1074, including
// subnormals. Higher bits of the count contribute only whole turns.
const TURN_BITS: usize = (f64::MANTISSA_DIGITS as i32 - f64::MIN_EXP) as usize;

struct Sectors {
    width: f64,
    words: [u64; TURN_BITS.div_ceil(64)],
}

impl Sectors {
    fn new(count: &Number) -> Self {
        let digits = count.as_str();
        // Only the angular width needs a floating point approximation.
        // Divide in two stages so a count above f64::MAX can still yield
        // a nonzero subnormal width. All digits participate in the phase.
        let (leading, scale) = digits.split_at(digits.len().min(f64::MAX_10_EXP as usize));
        let mut width = TAU / leading.parse::<f64>().expect("validated segment digits");
        if !scale.is_empty() {
            width /= 10f64.powf(scale.len() as f64);
        }
        let mut words = [0u64; TURN_BITS.div_ceil(64)];
        if let Some(n) = count.as_u64() {
            words[0] = n;
        } else if width != 0.0 {
            for digit in digits.bytes() {
                let mut carry = u128::from(digit - b'0');
                for word in &mut words {
                    let product = u128::from(*word) * 10 + carry;
                    *word = product as u64;
                    carry = product >> 64;
                }
            }
        }
        Self { width, words }
    }

    #[inline]
    fn fold(&self, angle: f64) -> f64 {
        if !angle.is_finite() {
            return angle;
        }
        if self.width == 0.0 {
            return 0.0;
        }
        if angle <= self.width * 0.5 {
            return angle;
        }
        // Compute the fractional part of turns * count by integer
        // multiplication modulo the turn's power-of-two denominator.
        // Rounding the count first would lose even/odd symmetry above 2^53.
        let bits = (angle / TAU).to_bits();
        let exponent = (bits >> 52) as usize;
        let implicit = 1u64 << 52;
        let mantissa = (bits & (implicit - 1)) | if exponent == 0 { 0 } else { implicit };
        let shift = TURN_BITS + 1 - exponent.max(1);
        let top = (shift - 1) / 64;
        let top_bits = shift - top * 64;
        let mask = u64::MAX >> (64 - top_bits);
        let mut carry = 0u64;
        let mut tail = 0.0;
        for &word in &self.words[..top] {
            let product = u128::from(word) * u128::from(mantissa) + u128::from(carry);
            carry = (product >> 64) as u64;
            tail = (product as u64 as f64 + tail) / (1u128 << 64) as f64;
        }
        let phase = self.words[top].wrapping_mul(mantissa).wrapping_add(carry) & mask;
        let distance = if phase <= mask / 2 {
            phase as f64 + tail
        } else {
            (mask - phase) as f64 + (1.0 - tail)
        };
        self.width * (distance / (1u128 << top_bits) as f64)
    }
}

/// Map an output pixel center `(x + 0.5, y + 0.5)` into continuous source pixel
/// coordinates `(sx, sy)` where pixel `0` sits at `0.0`.
#[inline]
pub fn map_pixel(
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    segments: impl Into<Number>,
    params: FrameParams,
) -> (f64, f64) {
    let mut count = segments.into();
    if !is_segment_count(&count) {
        count = 1.into();
    }
    map_in_sectors(x, y, width, height, &Sectors::new(&count), params)
}

#[inline]
fn map_in_sectors(
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    sectors: &Sectors,
    params: FrameParams,
) -> (f64, f64) {
    let cx = params.center_x * width as f64;
    let cy = params.center_y * height as f64;
    let dx = (x as f64 + 0.5) - cx;
    let dy = (y as f64 + 0.5) - cy;
    let r = dx.hypot(dy);
    if r == 0.0 {
        return (cx - 0.5, cy - 0.5);
    }
    let rot_rad = params.rotation.to_radians();
    let src_rot_rad = params.source_rotation.to_radians();
    let theta = dy.atan2(dx);
    // Folding is even. Keep tiny negative offsets instead of rounding
    // them to a full turn when adding TAU.
    let theta_local = ((theta - rot_rad) % TAU).abs();
    let folded = sectors.fold(theta_local);
    let src_angle = folded + rot_rad + src_rot_rad;
    let r_src = r / params.zoom;
    let (sin_a, cos_a) = src_angle.sin_cos();
    let sx = cx + r_src * cos_a - 0.5;
    let sy = cy + r_src * sin_a - 0.5;
    (sx, sy)
}

#[inline]
fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = (2 * (len - 1)) as isize;
    let m = idx.rem_euclid(period) as usize;
    if m < len {
        m
    } else {
        (period as usize) - m
    }
}

#[inline]
fn resolve_coord(idx: isize, len: usize, edge_mode: EdgeMode) -> Option<usize> {
    if idx >= 0 && (idx as usize) < len {
        return Some(idx as usize);
    }
    match edge_mode {
        EdgeMode::Mirror => Some(reflect_index(idx, len)),
        EdgeMode::Clamp => Some(idx.clamp(0, (len.saturating_sub(1)) as isize) as usize),
        EdgeMode::Wrap => Some(idx.rem_euclid(len as isize) as usize),
        EdgeMode::Transparent | EdgeMode::Color => None,
    }
}

#[inline]
fn catmull_rom(x: f64) -> f64 {
    let a = x.abs();
    if a <= 1.0 {
        (1.5 * a - 2.5) * a * a + 1.0
    } else if a < 2.0 {
        ((-0.5 * a + 2.5) * a - 4.0) * a + 2.0
    } else {
        0.0
    }
}

#[inline]
fn lanczos3(x: f64) -> f64 {
    let a = x.abs();
    if a < 1e-12 {
        1.0
    } else if a >= 3.0 {
        0.0
    } else {
        let px = PI * a;
        let px3 = px / 3.0;
        (px.sin() / px) * (px3.sin() / px3)
    }
}

/// Premultiplied-alpha smooth sampler over a generic source reader.
#[inline]
fn sample_smooth<F>(
    sx: f64,
    sy: f64,
    width: usize,
    height: usize,
    sampling: SamplingMode,
    edge_mode: EdgeMode,
    edge_rgb: [f64; 3],
    read_pixel: &F,
) -> [f64; 4]
where
    F: Fn(usize, usize) -> [f64; 4],
{
    let tap = |ix: isize, iy: isize| -> [f64; 4] {
        match (
            resolve_coord(ix, width, edge_mode),
            resolve_coord(iy, height, edge_mode),
        ) {
            (Some(px), Some(py)) => read_pixel(px, py),
            _ => match edge_mode {
                EdgeMode::Transparent => [0.0, 0.0, 0.0, 0.0],
                EdgeMode::Color => [edge_rgb[0], edge_rgb[1], edge_rgb[2], 1.0],
                _ => [0.0, 0.0, 0.0, 0.0],
            },
        }
    };

    let mut pr = 0.0f64;
    let mut pg = 0.0f64;
    let mut pb = 0.0f64;
    let mut pa = 0.0f64;

    match sampling {
        SamplingMode::Bilinear => {
            let x0 = sx.floor() as isize;
            let y0 = sy.floor() as isize;
            let fx = sx - x0 as f64;
            let fy = sy - y0 as f64;
            let wx = [1.0 - fx, fx];
            let wy = [1.0 - fy, fy];
            for (dy, &wy_val) in wy.iter().enumerate() {
                for (dx, &wx_val) in wx.iter().enumerate() {
                    let w = wx_val * wy_val;
                    let p = tap(x0 + dx as isize, y0 + dy as isize);
                    let a = p[3];
                    pr += w * p[0] * a;
                    pg += w * p[1] * a;
                    pb += w * p[2] * a;
                    pa += w * a;
                }
            }
        }
        SamplingMode::Bicubic => {
            let x0 = sx.floor() as isize;
            let y0 = sy.floor() as isize;
            let fx = sx - x0 as f64;
            let fy = sy - y0 as f64;
            let wx = [
                catmull_rom(fx + 1.0),
                catmull_rom(fx),
                catmull_rom(1.0 - fx),
                catmull_rom(2.0 - fx),
            ];
            let wy = [
                catmull_rom(fy + 1.0),
                catmull_rom(fy),
                catmull_rom(1.0 - fy),
                catmull_rom(2.0 - fy),
            ];
            for (j, &wy_val) in wy.iter().enumerate() {
                let iy = y0 + j as isize - 1;
                for (i, &wx_val) in wx.iter().enumerate() {
                    let w = wx_val * wy_val;
                    let p = tap(x0 + i as isize - 1, iy);
                    let a = p[3];
                    pr += w * p[0] * a;
                    pg += w * p[1] * a;
                    pb += w * p[2] * a;
                    pa += w * a;
                }
            }
        }
        SamplingMode::Lanczos => {
            let x0 = sx.floor() as isize;
            let y0 = sy.floor() as isize;
            let fx = sx - x0 as f64;
            let fy = sy - y0 as f64;
            let mut wx = [0.0f64; 6];
            let mut wy = [0.0f64; 6];
            let mut sum_x = 0.0f64;
            let mut sum_y = 0.0f64;
            for k in 0..6 {
                let offset = k as isize - 2;
                let lx = lanczos3(fx - offset as f64);
                let ly = lanczos3(fy - offset as f64);
                wx[k] = lx;
                wy[k] = ly;
                sum_x += lx;
                sum_y += ly;
            }
            let inv_x = if sum_x.abs() > 1e-12 { 1.0 / sum_x } else { 1.0 };
            let inv_y = if sum_y.abs() > 1e-12 { 1.0 / sum_y } else { 1.0 };
            for w in &mut wx {
                *w *= inv_x;
            }
            for w in &mut wy {
                *w *= inv_y;
            }
            for (j, &wy_val) in wy.iter().enumerate() {
                let iy = y0 + j as isize - 2;
                for (i, &wx_val) in wx.iter().enumerate() {
                    let w = wx_val * wy_val;
                    let p = tap(x0 + i as isize - 2, iy);
                    let a = p[3];
                    pr += w * p[0] * a;
                    pg += w * p[1] * a;
                    pb += w * p[2] * a;
                    pa += w * a;
                }
            }
        }
    }

    let a_out = pa.clamp(0.0, 1.0);
    if a_out > 1e-7 {
        [
            (pr / a_out).clamp(0.0, 1.0),
            (pg / a_out).clamp(0.0, 1.0),
            (pb / a_out).clamp(0.0, 1.0),
            a_out,
        ]
    } else {
        [0.0, 0.0, 0.0, 0.0]
    }
}

/// Premultiplied-alpha blend between original pixel `orig` and kaleidoscope pixel `kal`.
#[inline]
fn blend_straight_alpha(orig: [f64; 4], kal: [f64; 4], blend: f64) -> [f64; 4] {
    if blend <= 0.0 {
        return orig;
    }
    if blend >= 1.0 {
        return kal;
    }
    let inv = 1.0 - blend;
    let a_out = (orig[3] * inv + kal[3] * blend).clamp(0.0, 1.0);
    if a_out > 1e-7 {
        let r = (orig[0] * orig[3] * inv + kal[0] * kal[3] * blend) / a_out;
        let g = (orig[1] * orig[3] * inv + kal[1] * kal[3] * blend) / a_out;
        let b = (orig[2] * orig[3] * inv + kal[2] * kal[3] * blend) / a_out;
        [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), a_out]
    } else {
        [0.0, 0.0, 0.0, 0.0]
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(msg) = payload.downcast_ref::<&str>() {
        (*msg).to_owned()
    } else if let Some(msg) = payload.downcast_ref::<String>() {
        msg.clone()
    } else {
        "worker thread aborted unexpectedly".to_owned()
    }
}

#[derive(Default)]
struct BandStats {
    pixels: u64,
    out_of_bounds_pixels: u64,
}

fn render_band_rgba8(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    top: usize,
    band_rows: usize,
    settings: &Settings,
    params: FrameParams,
) -> BandStats {
    let sectors = Sectors::new(&settings.segments);
    let edge_rgb = [
        f64::from(settings.edge_color[0]) / 255.0,
        f64::from(settings.edge_color[1]) / 255.0,
        f64::from(settings.edge_color[2]) / 255.0,
    ];
    let read_pixel = |px: usize, py: usize| -> [f64; 4] {
        let off = (py * width + px) * 4;
        [
            f64::from(src[off]) / 255.0,
            f64::from(src[off + 1]) / 255.0,
            f64::from(src[off + 2]) / 255.0,
            f64::from(src[off + 3]) / 255.0,
        ]
    };
    let max_x = (width.saturating_sub(1)) as f64;
    let max_y = (height.saturating_sub(1)) as f64;
    let mut stats = BandStats::default();
    for local_y in 0..band_rows {
        let y = top + local_y;
        for x in 0..width {
            let (sx, sy) = map_in_sectors(x, y, width, height, &sectors, params);
            if sx < 0.0 || sx > max_x || sy < 0.0 || sy > max_y {
                stats.out_of_bounds_pixels += 1;
            }
            let out_rgba = if settings.blend <= 0.0 {
                read_pixel(x, y)
            } else {
                let kal = sample_smooth(
                    sx,
                    sy,
                    width,
                    height,
                    settings.sampling,
                    settings.edge_mode,
                    edge_rgb,
                    &read_pixel,
                );
                if settings.blend >= 1.0 {
                    kal
                } else {
                    blend_straight_alpha(read_pixel(x, y), kal, settings.blend)
                }
            };
            let dst_off = (local_y * width + x) * 4;
            dst[dst_off] = (out_rgba[0] * 255.0).round().clamp(0.0, 255.0) as u8;
            dst[dst_off + 1] = (out_rgba[1] * 255.0).round().clamp(0.0, 255.0) as u8;
            dst[dst_off + 2] = (out_rgba[2] * 255.0).round().clamp(0.0, 255.0) as u8;
            dst[dst_off + 3] = (out_rgba[3] * 255.0).round().clamp(0.0, 255.0) as u8;
            stats.pixels += 1;
        }
    }
    stats
}

fn render_band_samples16(
    src: &[crate::video_filters::Sample16],
    dst: &mut [crate::video_filters::Sample16],
    width: usize,
    height: usize,
    top: usize,
    band_rows: usize,
    settings: &Settings,
    params: FrameParams,
) -> BandStats {
    let sectors = Sectors::new(&settings.segments);
    let edge_rgb = [
        f64::from(settings.edge_color[0]) / 255.0,
        f64::from(settings.edge_color[1]) / 255.0,
        f64::from(settings.edge_color[2]) / 255.0,
    ];
    let read_pixel = |px: usize, py: usize| -> [f64; 4] {
        let p = src[py * width + px];
        [
            f64::from(p.r) / 65535.0,
            f64::from(p.g) / 65535.0,
            f64::from(p.b) / 65535.0,
            f64::from(p.a) / 65535.0,
        ]
    };
    let max_x = (width.saturating_sub(1)) as f64;
    let max_y = (height.saturating_sub(1)) as f64;
    let mut stats = BandStats::default();
    for local_y in 0..band_rows {
        let y = top + local_y;
        for x in 0..width {
            let (sx, sy) = map_in_sectors(x, y, width, height, &sectors, params);
            if sx < 0.0 || sx > max_x || sy < 0.0 || sy > max_y {
                stats.out_of_bounds_pixels += 1;
            }
            let out_rgba = if settings.blend <= 0.0 {
                read_pixel(x, y)
            } else {
                let kal = sample_smooth(
                    sx,
                    sy,
                    width,
                    height,
                    settings.sampling,
                    settings.edge_mode,
                    edge_rgb,
                    &read_pixel,
                );
                if settings.blend >= 1.0 {
                    kal
                } else {
                    blend_straight_alpha(read_pixel(x, y), kal, settings.blend)
                }
            };
            dst[local_y * width + x] = crate::video_filters::Sample16 {
                r: (out_rgba[0] * 65535.0).round().clamp(0.0, 65535.0) as u16,
                g: (out_rgba[1] * 65535.0).round().clamp(0.0, 65535.0) as u16,
                b: (out_rgba[2] * 65535.0).round().clamp(0.0, 65535.0) as u16,
                a: (out_rgba[3] * 65535.0).round().clamp(0.0, 65535.0) as u16,
            };
            stats.pixels += 1;
        }
    }
    stats
}

/// Apply the kaleidoscope transform to an 8-bit straight-alpha RGBA image buffer.
pub fn transform_bytes(
    rgba: &mut [u8],
    width: usize,
    height: usize,
    settings: &Settings,
    params: FrameParams,
    policy: &BudgetPolicy,
) -> R<Report> {
    settings.validate()?;
    let started = Instant::now();
    if width == 0 || height == 0 {
        return Err(format!(
            "Kaleidoscope requires non-zero image dimensions, got {width}x{height}"
        ));
    }
    let expected_pixels = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow")?;
    let expected_bytes = expected_pixels
        .checked_mul(4)
        .ok_or("RGBA8 picture byte count overflows")?;
    if rgba.len() < expected_bytes {
        return Err(format!(
            "Kaleidoscope RGBA8 buffer is short: expected {expected_bytes} bytes, got {}",
            rgba.len()
        ));
    }
    let rgba = &mut rgba[..expected_bytes];

    // Reserve and clone the immutable source plane under the active memory policy.
    let mut source_buf = ReservedBuffer::<u8>::allocate(expected_bytes, policy, "source RGBA8 plane")?;
    source_buf.data.extend_from_slice(rgba);
    let src: &[u8] = &source_buf.data;

    let plan = band_plan(height, settings.workers, policy);
    let (stats, used_workers) = if plan.len() == 1 {
        (
            render_band_rgba8(src, rgba, width, height, 0, height, settings, params),
            1usize,
        )
    } else {
        let row_stride = width * 4;
        let mut rest = rgba;
        let mut top = 0usize;
        let mut bands = Vec::with_capacity(plan.len());
        for band_rows in plan {
            let (dst_band, tail) = rest.split_at_mut(band_rows * row_stride);
            rest = tail;
            bands.push((dst_band, band_rows, top));
            top += band_rows;
        }
        let mut worker_error: Option<String> = None;
        let mut spawned = 0usize;
        let mut total = BandStats::default();
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(bands.len());
            for (band_idx, (dst_band, band_rows, band_top)) in bands.into_iter().enumerate() {
                match std::thread::Builder::new().spawn_scoped(scope, move || {
                    render_band_rgba8(
                        src, dst_band, width, height, band_top, band_rows, settings, params,
                    )
                }) {
                    Ok(handle) => {
                        spawned += 1;
                        handles.push((band_idx, handle));
                    }
                    Err(err) => {
                        if worker_error.is_none() {
                            worker_error = Some(format!(
                                "Kaleidoscope worker band {} could not start: {err}",
                                band_idx + 1
                            ));
                        }
                        break;
                    }
                }
            }
            for (band_idx, handle) in handles {
                match handle.join() {
                    Ok(band_stats) => {
                        total.pixels += band_stats.pixels;
                        total.out_of_bounds_pixels += band_stats.out_of_bounds_pixels;
                    }
                    Err(payload) => {
                        if worker_error.is_none() {
                            worker_error = Some(format!(
                                "Kaleidoscope worker band {} panicked: {}",
                                band_idx + 1,
                                panic_message(payload.as_ref())
                            ));
                        }
                    }
                }
            }
        });
        if let Some(err) = worker_error {
            return Err(err);
        }
        (total, spawned.max(1))
    };

    if stats.pixels != expected_pixels as u64 {
        return Err(format!(
            "Kaleidoscope covered {} of {} pixels; refusing partial output",
            stats.pixels, expected_pixels
        ));
    }

    Ok(Report {
        pixels: stats.pixels,
        frames: 1,
        out_of_bounds_pixels: stats.out_of_bounds_pixels,
        workers: used_workers,
        elapsed_ms: started.elapsed().as_millis(),
        memory_mode: memory_mode_label(policy),
        precision: "rgba8_f64".to_owned(),
        first_frame: Some(params),
        last_frame: Some(params),
    })
}

/// Apply the kaleidoscope transform to a 16-bit straight-alpha `Sample16` image buffer.
pub fn transform_samples(
    samples: &mut [crate::video_filters::Sample16],
    width: usize,
    height: usize,
    settings: &Settings,
    params: FrameParams,
    policy: &BudgetPolicy,
) -> R<Report> {
    settings.validate()?;
    let started = Instant::now();
    if width == 0 || height == 0 {
        return Err(format!(
            "Kaleidoscope requires non-zero image dimensions, got {width}x{height}"
        ));
    }
    let expected_pixels = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow")?;
    if samples.len() < expected_pixels {
        return Err(format!(
            "Kaleidoscope 16-bit sample buffer is short: expected {expected_pixels} pixels, got {}",
            samples.len()
        ));
    }
    let samples = &mut samples[..expected_pixels];

    let mut source_buf = ReservedBuffer::<crate::video_filters::Sample16>::allocate(
        expected_pixels,
        policy,
        "source RGBA16 plane",
    )?;
    source_buf.data.extend_from_slice(samples);
    let src: &[crate::video_filters::Sample16] = &source_buf.data;

    let plan = band_plan(height, settings.workers, policy);
    let (stats, used_workers) = if plan.len() == 1 {
        (
            render_band_samples16(src, samples, width, height, 0, height, settings, params),
            1usize,
        )
    } else {
        let mut rest = samples;
        let mut top = 0usize;
        let mut bands = Vec::with_capacity(plan.len());
        for band_rows in plan {
            let (dst_band, tail) = rest.split_at_mut(band_rows * width);
            rest = tail;
            bands.push((dst_band, band_rows, top));
            top += band_rows;
        }
        let mut worker_error: Option<String> = None;
        let mut spawned = 0usize;
        let mut total = BandStats::default();
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(bands.len());
            for (band_idx, (dst_band, band_rows, band_top)) in bands.into_iter().enumerate() {
                match std::thread::Builder::new().spawn_scoped(scope, move || {
                    render_band_samples16(
                        src, dst_band, width, height, band_top, band_rows, settings, params,
                    )
                }) {
                    Ok(handle) => {
                        spawned += 1;
                        handles.push((band_idx, handle));
                    }
                    Err(err) => {
                        if worker_error.is_none() {
                            worker_error = Some(format!(
                                "Kaleidoscope worker band {} could not start: {err}",
                                band_idx + 1
                            ));
                        }
                        break;
                    }
                }
            }
            for (band_idx, handle) in handles {
                match handle.join() {
                    Ok(band_stats) => {
                        total.pixels += band_stats.pixels;
                        total.out_of_bounds_pixels += band_stats.out_of_bounds_pixels;
                    }
                    Err(payload) => {
                        if worker_error.is_none() {
                            worker_error = Some(format!(
                                "Kaleidoscope worker band {} panicked: {}",
                                band_idx + 1,
                                panic_message(payload.as_ref())
                            ));
                        }
                    }
                }
            }
        });
        if let Some(err) = worker_error {
            return Err(err);
        }
        (total, spawned.max(1))
    };

    if stats.pixels != expected_pixels as u64 {
        return Err(format!(
            "Kaleidoscope covered {} of {} pixels; refusing partial output",
            stats.pixels, expected_pixels
        ));
    }

    Ok(Report {
        pixels: stats.pixels,
        frames: 1,
        out_of_bounds_pixels: stats.out_of_bounds_pixels,
        workers: used_workers,
        elapsed_ms: started.elapsed().as_millis(),
        memory_mode: memory_mode_label(policy),
        precision: "rgba16_f64".to_owned(),
        first_frame: Some(params),
        last_frame: Some(params),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video_filters::Sample16;

    fn policy() -> BudgetPolicy {
        crate::memory_budget::shared_system_policy()
    }

    fn gradient_rgba8(width: usize, height: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                let r = ((x * 255) / width.max(1)) as u8;
                let g = ((y * 255) / height.max(1)) as u8;
                let b = (((x + y) * 127) / (width + height).max(1)) as u8;
                out.extend_from_slice(&[r, g, b, 255]);
            }
        }
        out
    }

    #[test]
    fn segment_counts_preserve_integer_tokens_and_reject_other_values() {
        for digits in [
            "1",
            "4294967296",
            "9007199254740993",
            "18446744073709551617",
            "340282366920938463463374607431768211457",
        ] {
            let request = json!({"segments": digits.parse::<Number>().unwrap()});
            validate_defaults(&request).unwrap();
            let settings = Settings::from_json(&request).unwrap();
            assert_eq!(settings.segments.as_str(), digits);
            assert_eq!(
                Report::default().to_json(&settings)["segments"].to_string(),
                digits
            );
        }
        for bad in ["0", "-1", "1.5", "1e2", "true", "null", r#""4294967296""#] {
            let request = json!({"segments": serde_json::from_str::<Value>(bad).unwrap()});
            assert!(Settings::from_json(&request).is_err(), "{bad}");
            assert!(validate_defaults(&request).is_err(), "{bad}");
        }
    }

    #[test]
    fn exact_segment_phase_distinguishes_adjacent_counts() {
        for (digits, half_turn, quarter_turn) in [
            ("4294967296", 0.0, 0.0),
            ("9007199254740993", 0.5, 0.25),
            ("9007199254740994", 0.0, 0.5),
            ("18446744073709551617", 0.5, 0.25),
            ("340282366920938463463374607431768211457", 0.5, 0.25),
        ] {
            let sectors = Sectors::new(&digits.parse().unwrap());
            assert!(sectors.width > 0.0);
            assert_eq!(sectors.fold(PI), half_turn * sectors.width, "{digits}");
            assert_eq!(
                sectors.fold(PI / 2.0),
                quarter_turn * sectors.width,
                "{digits}"
            );
        }
        // For 2^128 + 1 sectors, 3 * 2^-129 turns reach a mirrored tip.
        let wide = Sectors::new(&"340282366920938463463374607431768211457".parse().unwrap());
        assert_eq!(wide.fold(3.0 * TAU * 2f64.powi(-129)), wide.width * 0.5);
        let tiny = Sectors::new(&format!("1{}1", "0".repeat(309)).parse().unwrap());
        assert!(tiny.width.is_subnormal());
        assert_eq!(tiny.fold(PI), tiny.width * 0.5);

        // At the left-hand pixel, only the odd count maps off the axis.
        let params = Settings::from_json(&json!({"zoom": 1e-9}))
            .unwrap()
            .evaluate_at(0, (30, 1));
        let even = "18446744073709551616".parse::<Number>().unwrap();
        let odd = "18446744073709551617".parse::<Number>().unwrap();
        assert_eq!(map_pixel(0, 0, 3, 1, even, params).1, 0.0);
        let y = map_pixel(0, 0, 3, 1, odd, params).1;
        assert!((y - PI * 2f64.powi(-64) / params.zoom).abs() < 1e-15);
    }

    #[test]
    fn dihedral_symmetry_holds_for_even_and_odd_segments() {
        let size = 64usize;
        for segments in [1u32, 2, 3, 4, 5, 6, 7, 12, 80] {
            let settings = Settings::from_json(&json!({
                "segments": segments,
                "center_x": 0.5,
                "center_y": 0.5,
                "rotation": 0.0,
                "zoom": 1.0,
                "blend": 1.0,
                "edge_mode": "mirror",
                "sampling": "bicubic",
                "workers": 2,
            }))
            .expect("settings");
            let mut img = gradient_rgba8(size, size);
            let params = settings.evaluate_at(0, (30, 1));
            let report = transform_bytes(&mut img, size, size, &settings, params, &policy())
                .expect("transform");
            assert_eq!(report.pixels, (size * size) as u64);

            // Mirror symmetry across the horizontal center axis (y <-> size - 1 - y)
            // holds for EVERY integer segment count >= 1 when rotation == 0 and center == (0.5, 0.5).
            let mut max_diff = 0i32;
            for y in 0..size / 2 {
                for x in 0..size {
                    let top = (y * size + x) * 4;
                    let bot = ((size - 1 - y) * size + x) * 4;
                    for c in 0..4 {
                        max_diff = max_diff.max((i32::from(img[top + c]) - i32::from(img[bot + c])).abs());
                    }
                }
            }
            assert!(
                max_diff <= 1,
                "segments={segments} broke horizontal mirror symmetry (max channel diff={max_diff})"
            );

            // Even segment counts also preserve exact vertical mirror symmetry (x <-> size - 1 - x).
            if segments % 2 == 0 {
                let mut v_diff = 0i32;
                for y in 0..size {
                    for x in 0..size / 2 {
                        let left = (y * size + x) * 4;
                        let right = (y * size + (size - 1 - x)) * 4;
                        for c in 0..4 {
                            v_diff = v_diff.max((i32::from(img[left + c]) - i32::from(img[right + c])).abs());
                        }
                    }
                }
                assert!(
                    v_diff <= 1,
                    "even segments={segments} broke vertical mirror symmetry (max diff={v_diff})"
                );
            }
        }
    }

    #[test]
    fn blend_zero_is_exact_identity_and_half_is_midpoint() {
        let w = 32usize;
        let h = 24usize;
        let src = gradient_rgba8(w, h);

        let s0 = Settings::from_json(&json!({"segments": 6, "blend": 0.0, "workers": 1})).unwrap();
        let mut out0 = src.clone();
        transform_bytes(&mut out0, w, h, &s0, s0.evaluate_at(0, (30, 1)), &policy()).unwrap();
        assert_eq!(out0, src, "blend=0 must preserve original picture verbatim");

        let s1 = Settings::from_json(&json!({"segments": 6, "blend": 1.0, "workers": 1})).unwrap();
        let mut out1 = src.clone();
        transform_bytes(&mut out1, w, h, &s1, s1.evaluate_at(0, (30, 1)), &policy()).unwrap();
        assert_ne!(out1, src, "blend=1 must transform a non-symmetric gradient");

        let sh = Settings::from_json(&json!({"segments": 6, "blend": 0.5, "workers": 1})).unwrap();
        let mut outh = src.clone();
        transform_bytes(&mut outh, w, h, &sh, sh.evaluate_at(0, (30, 1)), &policy()).unwrap();
        for i in 0..src.len() {
            let expected = ((i32::from(src[i]) + i32::from(out1[i])) as f64 * 0.5).round() as i32;
            assert!(
                (i32::from(outh[i]) - expected).abs() <= 1,
                "blend=0.5 diverged at byte {i}: got {}, expected {expected}",
                outh[i]
            );
        }
    }

    #[test]
    fn edge_modes_behave_distinctly_when_zoomed_out() {
        let w = 32usize;
        let h = 32usize;
        // Solid red opaque source.
        let mut src = Vec::with_capacity(w * h * 4);
        for _ in 0..w * h {
            src.extend_from_slice(&[240, 20, 40, 255]);
        }

        // With zoom=0.25, corners map far outside the source bounds.
        let run = |mode: &str, color: &str| -> ([u8; 4], Report) {
            let settings = Settings::from_json(&json!({
                "segments": 4,
                "zoom": 0.25,
                "edge_mode": mode,
                "edge_color": color,
                "sampling": "bilinear",
                "workers": 1,
            }))
            .unwrap();
            let mut img = src.clone();
            let report = transform_bytes(
                &mut img,
                w,
                h,
                &settings,
                settings.evaluate_at(0, (30, 1)),
                &policy(),
            )
            .unwrap();
            ([img[0], img[1], img[2], img[3]], report)
        };

        let (px_trans, rep_trans) = run("transparent", "#000000");
        assert!(rep_trans.out_of_bounds_pixels > 0);
        assert_eq!(px_trans, [0, 0, 0, 0], "transparent edge must emit alpha=0");

        let (px_color, _) = run("color", "#123456");
        assert_eq!(px_color, [0x12, 0x34, 0x56, 255], "color edge must emit edge_color");

        let (px_mirror, _) = run("mirror", "#000000");
        assert_eq!(px_mirror, [240, 20, 40, 255], "mirror edge must sample reflected source");

        let (px_clamp, _) = run("clamp", "#000000");
        assert_eq!(px_clamp, [240, 20, 40, 255], "clamp edge must repeat boundary pixel");

        let (px_wrap, _) = run("wrap", "#000000");
        assert_eq!(px_wrap, [240, 20, 40, 255], "wrap edge must wrap periodically");
    }

    #[test]
    fn premultiplied_sampling_preserves_alpha_without_dark_fringes() {
        let w = 16usize;
        let h = 16usize;
        // Left half transparent black, right half opaque pure red.
        let mut src = Vec::with_capacity(w * h * 4);
        for _y in 0..h {
            for x in 0..w {
                if x < w / 2 {
                    src.extend_from_slice(&[0, 0, 0, 0]);
                } else {
                    src.extend_from_slice(&[255, 0, 0, 255]);
                }
            }
        }
        for sampling in SAMPLING_MODES {
            let settings = Settings::from_json(&json!({
                "segments": 6,
                "rotation": 17.5,
                "zoom": 1.15,
                "sampling": sampling,
                "edge_mode": "transparent",
                "workers": 1,
            }))
            .unwrap();
            let mut img = src.clone();
            transform_bytes(&mut img, w, h, &settings, settings.evaluate_at(0, (30, 1)), &policy())
                .unwrap();
            // Every partially visible pixel (alpha > 10) must stay pure red (R >= 250, G == 0, B == 0)
            // rather than bleeding dark RGB from the transparent black region.
            let mut saw_partial = false;
            for px in img.chunks_exact(4) {
                if px[3] > 10 && px[3] < 245 {
                    saw_partial = true;
                    assert!(
                        px[0] >= 250 && px[1] == 0 && px[2] == 0,
                        "sampling={sampling} introduced dark fringe on semi-transparent edge: {px:?}"
                    );
                }
            }
            assert!(
                saw_partial,
                "sampling={sampling} expected smooth anti-aliased alpha transition"
            );
        }
    }

    #[test]
    fn sixteen_bit_straight_alpha_preserved_accurately() {
        let w = 8usize;
        let h = 8usize;
        let alpha16 = 40123u16;
        let mut samples = vec![
            Sample16 {
                r: 50000,
                g: 20000,
                b: 10000,
                a: alpha16,
            };
            w * h
        ];
        let settings = Settings::from_json(&json!({
            "segments": 5,
            "rotation": 33.0,
            "zoom": 1.2,
            "sampling": "lanczos",
            "edge_mode": "mirror",
            "workers": 2,
        }))
        .unwrap();
        transform_samples(
            &mut samples,
            w,
            h,
            &settings,
            settings.evaluate_at(0, (30, 1)),
            &policy(),
        )
        .unwrap();
        for s in &samples {
            assert!((i32::from(s.r) - 50000).abs() <= 1, "r drifted: {}", s.r);
            assert!((i32::from(s.g) - 20000).abs() <= 1, "g drifted: {}", s.g);
            assert!((i32::from(s.b) - 10000).abs() <= 1, "b drifted: {}", s.b);
            assert!((i32::from(s.a) - i32::from(alpha16)).abs() <= 1, "a drifted: {}", s.a);
        }
    }

    #[test]
    fn keyframes_interpolate_center_rotation_and_zoom_with_easings() {
        let settings = Settings::from_json(&json!({
            "segments": 6,
            "center_x": 0.5,
            "center_y": 0.5,
            "rotation": 0.0,
            "zoom": 1.0,
            "keyframes": [
                {"time_ms": 1000, "center_x": 0.75, "center_y": 0.25, "rotation": 90.0, "zoom": 2.0, "easing": "hold"},
                {"time_ms": 0, "center_x": 0.25, "center_y": 0.75, "rotation": 0.0, "zoom": 1.0, "easing": "linear"},
                {"time_ms": 2000, "rotation": 180.0, "zoom": 4.0}
            ]
        }))
        .expect("keyframe settings");

        // At 20 fps, 1 frame = 50 ms. Frame 10 = 500 ms (midpoint between 0 and 1000, linear).
        let p0 = settings.evaluate_at(0, (20, 1));
        assert!((p0.center_x - 0.25).abs() < 1e-9);
        assert!((p0.center_y - 0.75).abs() < 1e-9);
        assert!((p0.rotation - 0.0).abs() < 1e-9);
        assert!((p0.zoom - 1.0).abs() < 1e-9);

        let p_mid = settings.evaluate_at(10, (20, 1));
        assert!((p_mid.center_x - 0.5).abs() < 1e-9);
        assert!((p_mid.center_y - 0.5).abs() < 1e-9);
        assert!((p_mid.rotation - 45.0).abs() < 1e-9);
        assert!((p_mid.zoom - 1.5).abs() < 1e-9);

        // Frame 30 = 1500 ms (between 1000 with hold easing and 2000): holds 1000 ms value!
        let p_hold = settings.evaluate_at(30, (20, 1));
        assert!((p_hold.center_x - 0.75).abs() < 1e-9);
        assert!((p_hold.rotation - 90.0).abs() < 1e-9);
        assert!((p_hold.zoom - 2.0).abs() < 1e-9);

        // Frame 40 = 2000 ms: reaches final keyframe.
        let p_end = settings.evaluate_at(40, (20, 1));
        assert!((p_end.rotation - 180.0).abs() < 1e-9);
        assert!((p_end.zoom - 4.0).abs() < 1e-9);
    }

    #[test]
    fn multicore_workers_produce_bit_identical_output_and_honor_explicit_counts() {
        let w = 48usize;
        let h = 96usize;
        let src = gradient_rgba8(w, h);
        let yolo = BudgetPolicy::new(
            crate::memory_budget::ResourceMode::Yolo,
            crate::memory_budget::measure_cached(),
        );
        let plan = band_plan(128, 96, &yolo);
        assert_eq!(plan.len(), 96);
        assert_eq!(plan.iter().sum::<usize>(), 128);

        let mut results = Vec::new();
        for workers in [1usize, 4, 16, 72] {
            let settings = Settings::from_json(&json!({
                "segments": 7,
                "center_x": 0.42,
                "center_y": 0.61,
                "rotation": 23.5,
                "zoom": 1.35,
                "blend": 0.85,
                "edge_mode": "mirror",
                "sampling": "bicubic",
                "workers": workers,
            }))
            .unwrap();
            let mut img = src.clone();
            let report = transform_bytes(
                &mut img,
                w,
                h,
                &settings,
                settings.evaluate_at(0, (30, 1)),
                &yolo,
            )
            .unwrap();
            assert_eq!(report.workers, workers);
            results.push(img);
        }
        for other in &results[1..] {
            assert_eq!(&results[0], other, "multicore workers must produce bit-identical pixels");
        }
    }

    #[test]
    fn invalid_settings_and_tight_memory_budget_are_refused() {
        assert!(Settings::from_json(&json!({"segments": 0})).is_err());
        assert!(Settings::from_json(&json!({"zoom": 0.0})).is_err());
        assert!(Settings::from_json(&json!({"zoom": -1.5})).is_err());
        assert!(Settings::from_json(&json!({"blend": 1.2})).is_err());
        assert!(Settings::from_json(&json!({"edge_mode": "invalid"})).is_err());
        assert!(Settings::from_json(&json!({"sampling": "nearest"})).is_err());
        assert!(Settings::from_json(&json!({"edge_color": "nope"})).is_err());
        assert!(Settings::from_json(&json!({"keyframes": [{"time_ms": 0}]})).is_err());
        assert!(Settings::from_json(&json!({
            "keyframes": [
                {"time_ms": 0, "zoom": 1.0},
                {"time_ms": 0, "zoom": 2.0}
            ]
        }))
        .is_err());
        assert!(Settings::from_json(&json!({
            "keyframes": [{"time_ms": 0, "frame": 0, "zoom": 1.0}]
        }))
        .is_err());

        // Tight budget refuses before modifying input buffer.
        let mut limited = policy();
        limited.mode = crate::memory_budget::ResourceMode::Standard;
        limited.ceiling = crate::memory_budget::Ceiling::Bytes(16);
        let original = gradient_rgba8(16, 16);
        let mut img = original.clone();
        let settings = Settings::default();
        let err = transform_bytes(
            &mut img,
            16,
            16,
            &settings,
            settings.evaluate_at(0, (30, 1)),
            &limited,
        )
        .expect_err("tight memory ceiling must refuse");
        assert!(err.contains("Kaleidoscope"), "{err}");
        assert_eq!(img, original, "refusal must not mutate source buffer");
    }

    #[test]
    fn zero_sized_images_return_errors_without_mutating_buffers() {
        let settings = Settings::default();
        let params = settings.evaluate_at(0, (30, 1));
        let budget = policy();

        for (width, height) in [(0usize, 0usize), (0, 1), (1, 0), (0, 8), (8, 0)] {
            let mut empty_bytes: Vec<u8> = Vec::new();
            let err = transform_bytes(&mut empty_bytes, width, height, &settings, params, &budget)
                .expect_err("transform_bytes must reject zero-sized image");
            assert!(
                err.contains(&format!("{width}x{height}")),
                "expected dimensions {width}x{height} in error: {err}"
            );

            let sentinel_bytes = vec![11u8, 22, 33, 44];
            let mut non_empty_bytes = sentinel_bytes.clone();
            let err =
                transform_bytes(&mut non_empty_bytes, width, height, &settings, params, &budget)
                    .expect_err("transform_bytes must reject zero-sized image with non-empty slice");
            assert!(
                err.contains(&format!("{width}x{height}")),
                "expected dimensions {width}x{height} in error: {err}"
            );
            assert_eq!(
                non_empty_bytes, sentinel_bytes,
                "zero-size refusal must not mutate RGBA8 buffer"
            );

            let mut empty_samples: Vec<Sample16> = Vec::new();
            let err =
                transform_samples(&mut empty_samples, width, height, &settings, params, &budget)
                    .expect_err("transform_samples must reject zero-sized image");
            assert!(
                err.contains(&format!("{width}x{height}")),
                "expected dimensions {width}x{height} in error: {err}"
            );

            let sentinel_samples = vec![Sample16 {
                r: 100,
                g: 200,
                b: 300,
                a: 400,
            }];
            let mut non_empty_samples = sentinel_samples.clone();
            let err = transform_samples(
                &mut non_empty_samples,
                width,
                height,
                &settings,
                params,
                &budget,
            )
            .expect_err("transform_samples must reject zero-sized image with non-empty slice");
            assert!(
                err.contains(&format!("{width}x{height}")),
                "expected dimensions {width}x{height} in error: {err}"
            );
            assert_eq!(
                non_empty_samples, sentinel_samples,
                "zero-size refusal must not mutate Sample16 buffer"
            );
        }
    }
}
