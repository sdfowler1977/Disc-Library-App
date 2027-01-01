//! Motion blur for still pictures and video sequences.
//!
//! Supports directional, radial (rotational spin), and zoom spatial motion
//! blur, optional temporal blur across neighboring video frames, per-frame
//! keyframing of strength, angle, and center coordinates, and full
//! premultiplied-alpha accumulation in both 8-bit and 16-bit pipelines.

use crate::memory_budget::{reserve_dispatch, BudgetPolicy, DispatchLease, ResourceMode};
use crate::video_filters::Sample16;
use serde_json::{json, Value};
use std::time::Instant;

type R<T> = Result<T, String>;

/// Operation identifier across CLI, RPC, settings, and UI surfaces.
pub const OPERATION: &str = "motion_blur";

/// Supported spatial motion blur modes.
pub const BLUR_MODES: &[&str] = &["directional", "radial", "zoom"];

/// Supported sample quality presets.
pub const SAMPLE_QUALITIES: &[&str] = &["draft", "balanced", "high", "ultra", "custom"];

/// Allowed fields on a `motion_blur` request object.
pub const REQUEST_FIELDS: &[&str] = &[
    "source",
    "output",
    "mode",
    "strength",
    "angle",
    "center_x",
    "center_y",
    "sample_quality",
    "samples",
    "shutter_angle",
    "blend",
    "temporal",
    "temporal_frames",
    "temporal_decay",
    "keyframes",
    "workers",
    "max_cached_frames",
    "bitrate_kbps",
];

/// Default reader frame cache capacity in Standard resource mode when
/// `max_cached_frames` is automatic (`0`).
pub const DEFAULT_STANDARD_MAX_CACHED_FRAMES: usize = 2;

/// Default reader frame cache capacity in Performance resource mode when
/// `max_cached_frames` is automatic (`0`).
pub const DEFAULT_PERFORMANCE_MAX_CACHED_FRAMES: usize = 8;

/// Minimum reader frame cache capacity in YOLO resource mode when
/// `max_cached_frames` is automatic (`0`); sources with more frames cache
/// every frame without an artificial software ceiling.
pub const DEFAULT_YOLO_MIN_MAX_CACHED_FRAMES: usize = 32;

/// Resolve `PrecisionVideoReader` `max_cached_frames` from the requested
/// setting, active resource mode, and source frame count.
///
/// A positive configured count is honored directly (floored at 2 because
/// `PrecisionVideoReader` keeps two slots for decode lookback). Zero selects
/// automatically from the active resource mode: Standard uses 2 frames,
/// Performance uses 8 frames, and YOLO scales to hold the full source without
/// an artificial software cap.
pub fn resolve_max_cached_frames(requested: u64, mode: ResourceMode, frame_count: usize) -> usize {
    if requested > 0 {
        usize::try_from(requested).unwrap_or(usize::MAX).max(2)
    } else {
        match mode {
            ResourceMode::Standard => DEFAULT_STANDARD_MAX_CACHED_FRAMES,
            ResourceMode::Performance => DEFAULT_PERFORMANCE_MAX_CACHED_FRAMES,
            ResourceMode::Yolo => frame_count.max(DEFAULT_YOLO_MIN_MAX_CACHED_FRAMES),
        }
    }
}

/// Allowed fields on a single keyframe entry.
const KEYFRAME_FIELDS: &[&str] = &["frame", "strength", "angle", "center_x", "center_y"];

/// Spatial blur trajectory geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlurMode {
    /// Linear blur along `angle` degrees.
    Directional,
    /// Rotational spin blur around `(center_x, center_y)`.
    Radial,
    /// Radial zoom streak toward/from `(center_x, center_y)`.
    Zoom,
}

impl BlurMode {
    /// Wire identifier for this mode.
    pub fn key(&self) -> &'static str {
        match self {
            BlurMode::Directional => "directional",
            BlurMode::Radial => "radial",
            BlurMode::Zoom => "zoom",
        }
    }

    /// Parse a mode name from user input.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "directional" => Ok(BlurMode::Directional),
            "radial" => Ok(BlurMode::Radial),
            "zoom" => Ok(BlurMode::Zoom),
            other => Err(format!("Unknown motion blur mode '{other}'")),
        }
    }
}

/// Sample tap quality preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleQuality {
    /// Fast 5-tap integration.
    Draft,
    /// Balanced 11-tap integration.
    Balanced,
    /// High-quality 21-tap integration.
    High,
    /// Ultra-smooth 33-tap integration.
    Ultra,
    /// Custom tap count controlled by `samples` (falls back to 17 when `samples == 0`).
    Custom,
}

impl SampleQuality {
    /// Wire identifier for this preset.
    pub fn key(&self) -> &'static str {
        match self {
            SampleQuality::Draft => "draft",
            SampleQuality::Balanced => "balanced",
            SampleQuality::High => "high",
            SampleQuality::Ultra => "ultra",
            SampleQuality::Custom => "custom",
        }
    }

    /// Default sample count when explicit `samples == 0`.
    pub fn default_samples(&self) -> usize {
        match self {
            SampleQuality::Draft => 5,
            SampleQuality::Balanced => 11,
            SampleQuality::High => 21,
            SampleQuality::Ultra => 33,
            SampleQuality::Custom => 17,
        }
    }

    /// Parse a sample quality preset name.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "draft" => Ok(SampleQuality::Draft),
            "balanced" => Ok(SampleQuality::Balanced),
            "high" => Ok(SampleQuality::High),
            "ultra" => Ok(SampleQuality::Ultra),
            "custom" => Ok(SampleQuality::Custom),
            other => Err(format!("Unknown sample_quality '{other}'")),
        }
    }
}

/// A per-frame keyframe animating strength, angle, and/or blur center across video.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Keyframe {
    /// Zero-based video frame index.
    pub frame: u64,
    /// Optional strength override at this frame.
    pub strength: Option<f64>,
    /// Optional angle override (degrees) at this frame.
    pub angle: Option<f64>,
    /// Optional normalized horizontal center override (`0.0`..`1.0` or off-frame).
    pub center_x: Option<f64>,
    /// Optional normalized vertical center override (`0.0`..`1.0` or off-frame).
    pub center_y: Option<f64>,
}

/// Resolved animatable parameters for one specific frame index.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameParameters {
    pub strength: f64,
    pub angle: f64,
    pub center_x: f64,
    pub center_y: f64,
}

/// Complete runtime configuration for a motion blur pass.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// Spatial blur mode (`directional`, `radial`, or `zoom`).
    pub mode: BlurMode,
    /// Blur magnitude at a 360-degree shutter: pixels for directional, degrees
    /// for radial spin, and percent of radius for zoom.
    pub strength: f64,
    /// Directional blur angle in degrees (0 = horizontal +X, 90 = vertical +Y).
    pub angle: f64,
    /// Normalized horizontal center coordinate (`0.5` = middle).
    pub center_x: f64,
    /// Normalized vertical center coordinate (`0.5` = middle).
    pub center_y: f64,
    /// Sample tap quality preset.
    pub sample_quality: SampleQuality,
    /// Explicit sample count per pixel (`0` derives from `sample_quality`).
    pub samples: usize,
    /// Virtual rotary shutter angle in degrees (`180` = half-frame, `360` = full-frame).
    pub shutter_angle: f64,
    /// Mix between original frame (`0.0`) and blurred output (`1.0`).
    pub blend: f64,
    /// Enable temporal accumulation across neighboring video frames.
    pub temporal: bool,
    /// Number of neighboring video frames in the temporal window when enabled.
    pub temporal_frames: usize,
    /// Geometric falloff weight per frame offset (`0.0`..=`1.0`).
    pub temporal_decay: f64,
    /// Sorted per-frame keyframes for strength, angle, and center.
    pub keyframes: Vec<Keyframe>,
    /// Requested CPU worker count (`0` selects active resource policy default).
    pub workers: usize,
    /// Requested `PrecisionVideoReader` frame cache capacity (`0` selects active
    /// resource policy default).
    pub max_cached_frames: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            mode: BlurMode::Directional,
            strength: 12.0,
            angle: 0.0,
            center_x: 0.5,
            center_y: 0.5,
            sample_quality: SampleQuality::Balanced,
            samples: 0,
            shutter_angle: 180.0,
            blend: 1.0,
            temporal: false,
            temporal_frames: 3,
            temporal_decay: 0.5,
            keyframes: Vec::new(),
            workers: 0,
            max_cached_frames: 0,
        }
    }
}

impl Settings {
    /// Parse a `motion_blur` configuration from a JSON request object.
    pub fn from_json(request: &Value) -> R<Self> {
        if !request.is_object() {
            return Err("The motion_blur request must be a JSON object".into());
        }
        let mut s = Settings::default();
        if let Some(value) = request.get("mode") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("mode must be text, got {value}"))?;
            s.mode = BlurMode::parse(text)?;
        }
        s.strength = number_field(request, "strength", s.strength)?;
        s.angle = number_field(request, "angle", s.angle)?;
        s.center_x = number_field(request, "center_x", s.center_x)?;
        s.center_y = number_field(request, "center_y", s.center_y)?;
        if let Some(value) = request.get("sample_quality") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("sample_quality must be text, got {value}"))?;
            s.sample_quality = SampleQuality::parse(text)?;
        }
        if let Some(value) = request.get("samples") {
            let n = value
                .as_u64()
                .ok_or_else(|| format!("samples must be a whole number, got {value}"))?;
            s.samples = usize::try_from(n)
                .map_err(|_| format!("samples carries {n}, which is out of range"))?;
        }
        s.shutter_angle = number_field(request, "shutter_angle", s.shutter_angle)?;
        s.blend = number_field(request, "blend", s.blend)?;
        if let Some(value) = request.get("temporal") {
            s.temporal = value
                .as_bool()
                .ok_or_else(|| format!("temporal must be a boolean, got {value}"))?;
        }
        if let Some(value) = request.get("temporal_frames") {
            let n = value
                .as_u64()
                .ok_or_else(|| format!("temporal_frames must be a whole number, got {value}"))?;
            s.temporal_frames = usize::try_from(n)
                .map_err(|_| format!("temporal_frames carries {n}, which is out of range"))?;
        }
        s.temporal_decay = number_field(request, "temporal_decay", s.temporal_decay)?;
        if let Some(value) = request.get("workers") {
            let n = value
                .as_u64()
                .ok_or_else(|| format!("workers must be a whole number, got {value}"))?;
            s.workers = usize::try_from(n)
                .map_err(|_| format!("workers carries {n}, which is out of range"))?;
        }
        if let Some(value) = request.get("max_cached_frames") {
            s.max_cached_frames = value
                .as_u64()
                .ok_or_else(|| format!("max_cached_frames must be a whole number, got {value}"))?;
        }
        if let Some(value) = request.get("keyframes") {
            let list = value
                .as_array()
                .ok_or_else(|| format!("keyframes must be a list, got {value}"))?;
            let mut parsed = Vec::with_capacity(list.len());
            for (idx, item) in list.iter().enumerate() {
                let obj = item
                    .as_object()
                    .ok_or_else(|| format!("keyframes[{idx}] must be an object"))?;
                for key in obj.keys() {
                    if !KEYFRAME_FIELDS.contains(&key.as_str()) {
                        return Err(format!("Unknown keyframes[{idx}] field '{key}'"));
                    }
                }
                let frame = obj
                    .get("frame")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| format!("keyframes[{idx}].frame must be a whole number"))?;
                let strength = optional_number(obj, "strength", idx)?;
                let angle = optional_number(obj, "angle", idx)?;
                let center_x = optional_number(obj, "center_x", idx)?;
                let center_y = optional_number(obj, "center_y", idx)?;
                parsed.push(Keyframe {
                    frame,
                    strength,
                    angle,
                    center_x,
                    center_y,
                });
            }
            parsed.sort_by_key(|k| k.frame);
            s.keyframes = parsed;
        }
        s.validate()?;
        Ok(s)
    }

    /// Validate all fields without artificial upper caps on operational ranges.
    pub fn validate(&self) -> R<()> {
        if !self.strength.is_finite() || self.strength < 0.0 {
            return Err(format!(
                "strength carries {}, which must be a non-negative finite number",
                self.strength
            ));
        }
        if !self.angle.is_finite() {
            return Err("angle must be a finite number".into());
        }
        if !self.center_x.is_finite() || !self.center_y.is_finite() {
            return Err("center_x and center_y must be finite numbers".into());
        }
        if !self.shutter_angle.is_finite() || self.shutter_angle < 0.0 {
            return Err(format!(
                "shutter_angle carries {}, which must be a non-negative finite number",
                self.shutter_angle
            ));
        }
        if !self.blend.is_finite() || !(0.0..=1.0).contains(&self.blend) {
            return Err(format!(
                "blend carries {}, which must be between 0 and 1",
                self.blend
            ));
        }
        if self.temporal_frames == 0 {
            return Err("temporal_frames must be at least 1".into());
        }
        if !self.temporal_decay.is_finite() || !(0.0..=1.0).contains(&self.temporal_decay) {
            return Err(format!(
                "temporal_decay carries {}, which must be between 0 and 1",
                self.temporal_decay
            ));
        }
        let mut prev_frame: Option<u64> = None;
        for (idx, kf) in self.keyframes.iter().enumerate() {
            if let Some(prev) = prev_frame {
                if kf.frame == prev {
                    return Err(format!("Duplicate keyframe at frame {}", kf.frame));
                }
                if kf.frame < prev {
                    return Err("Keyframes must be sorted by frame".into());
                }
            }
            prev_frame = Some(kf.frame);
            if let Some(v) = kf.strength {
                if !v.is_finite() || v < 0.0 {
                    return Err(format!(
                        "keyframes[{idx}].strength carries {v}, which must be non-negative"
                    ));
                }
            }
            if let Some(v) = kf.angle {
                if !v.is_finite() {
                    return Err(format!("keyframes[{idx}].angle must be finite"));
                }
            }
            if let Some(v) = kf.center_x {
                if !v.is_finite() {
                    return Err(format!("keyframes[{idx}].center_x must be finite"));
                }
            }
            if let Some(v) = kf.center_y {
                if !v.is_finite() {
                    return Err(format!("keyframes[{idx}].center_y must be finite"));
                }
            }
        }
        Ok(())
    }

    /// Number of spatial taps sampled per pixel.
    pub fn effective_samples(&self) -> usize {
        if self.samples > 0 {
            self.samples
        } else {
            self.sample_quality.default_samples()
        }
    }

    /// Evaluate keyframed `strength`, `angle`, `center_x`, and `center_y` at `frame`.
    pub fn evaluate_frame(&self, frame: u64) -> FrameParameters {
        FrameParameters {
            strength: eval_channel(&self.keyframes, frame, self.strength, |k| k.strength),
            angle: eval_channel(&self.keyframes, frame, self.angle, |k| k.angle),
            center_x: eval_channel(&self.keyframes, frame, self.center_x, |k| k.center_x),
            center_y: eval_channel(&self.keyframes, frame, self.center_y, |k| k.center_y),
        }
    }
}

fn eval_channel(
    keyframes: &[Keyframe],
    frame: u64,
    default_value: f64,
    extract: impl Fn(&Keyframe) -> Option<f64>,
) -> f64 {
    let mut prev: Option<(u64, f64)> = None;
    for kf in keyframes {
        let Some(val) = extract(kf) else {
            continue;
        };
        if kf.frame == frame {
            return val;
        }
        if kf.frame < frame {
            prev = Some((kf.frame, val));
        } else {
            return match prev {
                None => val,
                Some((f0, v0)) => {
                    let span = (kf.frame - f0) as f64;
                    let t = (frame - f0) as f64 / span;
                    v0 + (val - v0) * t
                }
            };
        }
    }
    prev.map_or(default_value, |(_, v)| v)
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

fn optional_number(obj: &serde_json::Map<String, Value>, key: &str, idx: usize) -> R<Option<f64>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .filter(|n| n.is_finite())
            .map(Some)
            .ok_or_else(|| format!("keyframes[{idx}].{key} must be a finite number, got {value}")),
    }
}

/// Refuse any request carrying an unknown field.
pub fn validate_request_object(fields: &serde_json::Map<String, Value>) -> R<()> {
    for key in fields.keys() {
        if !REQUEST_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown motion_blur field '{key}'"));
        }
    }
    Ok(())
}

/// Validate persisted `motion_blur` saved defaults before saving or applying.
pub fn validate_defaults(input: &Value) -> R<()> {
    let fields = input
        .as_object()
        .ok_or("The motion_blur defaults must be a JSON object")?;
    for field in ["source", "output"] {
        if fields.contains_key(field) {
            return Err(format!(
                "Provide {field} with the operation, not as a saved default"
            ));
        }
    }
    validate_request_object(fields)?;
    if fields.contains_key("bitrate_kbps") {
        crate::chroma_key::parse_bitrate_kbps(input)?;
    }
    let settings = Settings::from_json(input)?;
    settings.validate()
}

/// Compute the worker count for splitting `height` rows into parallel bands.
///
/// Zero follows the active R16 resource policy (multicore by default in
/// Standard, full core count in Performance/YOLO). Explicit positive counts are
/// honored without artificial upper clamping, bounded only by `height.max(1)`
/// so no worker receives an empty band.
pub fn effective_workers(height: usize, requested: usize, policy: &BudgetPolicy) -> usize {
    let workers = if requested == 0 {
        crate::memory_budget::auto_parallel_encodes(policy.mode, policy.runtime_limits().cpu_cores)
    } else {
        requested
    };
    workers.max(1).min(height.max(1))
}

fn band_plan(height: usize, requested: usize, policy: &BudgetPolicy) -> Vec<(usize, usize)> {
    if height == 0 {
        return Vec::new();
    }
    let bands = effective_workers(height, requested, policy);
    let base = height / bands;
    let extra = height % bands;
    let mut plan = Vec::with_capacity(bands);
    let mut top = 0usize;
    for idx in 0..bands {
        let rows = base + usize::from(idx < extra);
        plan.push((top, rows));
        top += rows;
    }
    plan
}

fn memory_mode_label(policy: &BudgetPolicy) -> String {
    match policy.mode {
        ResourceMode::Yolo => "yolo".to_owned(),
        ResourceMode::Performance => "performance".to_owned(),
        ResourceMode::Standard => "standard".to_owned(),
    }
}

/// Compute temporal neighbor frame indices and unnormalized weights for `frame_index`.
pub fn temporal_neighbor_weights(
    frame_index: usize,
    total_frames: usize,
    settings: &Settings,
) -> Vec<(usize, f64)> {
    if !settings.temporal
        || settings.temporal_frames <= 1
        || total_frames <= 1
        || settings.shutter_angle <= 0.0
    {
        return vec![(frame_index, 1.0)];
    }
    let back = settings.temporal_frames / 2;
    let front = settings.temporal_frames - 1 - back;
    let start = frame_index.saturating_sub(back);
    let end = frame_index.saturating_add(front).min(total_frames - 1);
    let shutter_scale = settings.shutter_angle / 360.0;
    let mut weights = Vec::with_capacity(end - start + 1);
    for idx in start..=end {
        let dist = frame_index.abs_diff(idx);
        let w = if dist == 0 {
            1.0
        } else {
            settings.temporal_decay.powf(dist as f64) * shutter_scale
        };
        if w > 0.0 || dist == 0 {
            weights.push((idx, w));
        }
    }
    weights
}

/// Measured runtime report for a motion blur operation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// Total pixels processed across all frames.
    pub pixels: u64,
    /// Number of frames processed.
    pub frames_processed: u64,
    /// Spatial sample taps per pixel.
    pub samples_per_pixel: usize,
    /// Whether temporal frame blending actually blended multiple frames.
    pub temporal_applied: bool,
    /// Largest temporal window actually combined on any frame.
    pub temporal_window: usize,
    /// Number of keyframes configured.
    pub keyframe_count: usize,
    /// Peak number of worker threads used by a pass, zero for a direct copy.
    pub workers: usize,
    /// Explicitly requested worker count (`0` means auto).
    pub requested_workers: usize,
    /// Effective `PrecisionVideoReader` frame cache capacity (`0` when unused).
    pub max_cached_frames: usize,
    /// Sum of per-pixel normalized channel deltas (for mean calculation).
    pub delta_sum: f64,
    /// Maximum normalized channel delta across all pixels.
    pub max_delta: f64,
    /// Total elapsed wall time in milliseconds.
    pub elapsed_ms: u128,
    /// Active memory policy label (`standard`, `performance`, `yolo`).
    pub memory_mode: String,
    /// Peak resident working bytes reserved for this blur pass.
    pub resident_bytes: u64,
    /// Working precision (`rgba8_f64` or `rgba16_f64`).
    pub precision: String,
}

impl Report {
    /// Merge another frame or band report into this aggregate report.
    pub fn merge(&mut self, other: &Report) {
        self.pixels = self.pixels.saturating_add(other.pixels);
        self.frames_processed = self.frames_processed.saturating_add(other.frames_processed);
        self.samples_per_pixel = self.samples_per_pixel.max(other.samples_per_pixel);
        self.temporal_applied |= other.temporal_applied;
        self.temporal_window = self.temporal_window.max(other.temporal_window);
        self.keyframe_count = self.keyframe_count.max(other.keyframe_count);
        self.workers = self.workers.max(other.workers);
        self.requested_workers = self.requested_workers.max(other.requested_workers);
        self.max_cached_frames = self.max_cached_frames.max(other.max_cached_frames);
        self.delta_sum += other.delta_sum;
        self.max_delta = self.max_delta.max(other.max_delta);
        self.elapsed_ms = self.elapsed_ms.saturating_add(other.elapsed_ms);
        self.resident_bytes = self.resident_bytes.max(other.resident_bytes);
        if self.memory_mode.is_empty() {
            self.memory_mode = other.memory_mode.clone();
        }
        if self.precision.is_empty() {
            self.precision = other.precision.clone();
        }
    }

    /// Mean normalized pixel delta across processed pixels.
    pub fn mean_delta(&self) -> f64 {
        if self.pixels == 0 {
            0.0
        } else {
            self.delta_sum / self.pixels as f64
        }
    }

    /// Serialize this report alongside the effective settings.
    pub fn to_json(&self, settings: &Settings) -> Value {
        json!({
            "mode": settings.mode.key(),
            "strength": settings.strength,
            "angle": settings.angle,
            "center_x": settings.center_x,
            "center_y": settings.center_y,
            "sample_quality": settings.sample_quality.key(),
            "samples": self.samples_per_pixel.max(settings.effective_samples()),
            "shutter_angle": settings.shutter_angle,
            "blend": settings.blend,
            "temporal": settings.temporal,
            "temporal_applied": self.temporal_applied,
            "temporal_frames": settings.temporal_frames,
            "temporal_window": self.temporal_window,
            "temporal_decay": settings.temporal_decay,
            "keyframes": settings.keyframes.len(),
            "frames_processed": self.frames_processed,
            "pixels": self.pixels,
            "mean_delta": self.mean_delta(),
            "max_delta": self.max_delta,
            "workers": self.workers,
            "requested_workers": settings.workers,
            "max_cached_frames": self.max_cached_frames,
            "requested_max_cached_frames": settings.max_cached_frames,
            "elapsed_ms": self.elapsed_ms,
            "memory_mode": self.memory_mode,
            "resident_bytes": self.resident_bytes,
            "precision": self.precision,
        })
    }
}

/// Memory-budget-reserved working vector.
struct BlurBuffer<T> {
    data: Vec<T>,
    lease: DispatchLease,
}

impl<T> BlurBuffer<T> {
    fn allocate(count: usize, policy: &BudgetPolicy, purpose: &str) -> R<Self> {
        let byte_count = |len: usize| {
            len.checked_mul(std::mem::size_of::<T>())
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or_else(|| format!("Motion blur {purpose} byte count overflows"))
        };
        let bytes = byte_count(count)?;
        let mut lease = reserve_dispatch(policy, bytes, None)
            .map_err(|err| format!("Motion blur {purpose} ({bytes} bytes): {err}"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(count)
            .map_err(|err| format!("Motion blur could not allocate {purpose}: {err}"))?;
        lease
            .resize(policy, byte_count(data.capacity())?)
            .map_err(|err| format!("Motion blur {purpose}: {err}"))?;
        Ok(Self { data, lease })
    }
}

/// Live preview frame returned to the native Operations UI.
pub struct Preview {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
    pub(crate) _lease: DispatchLease,
}

/// Render a first-frame motion blur preview for the Operations panel.
pub fn preview(request: &Value) -> R<Preview> {
    let settings = Settings::from_json(request)?;
    let source = request
        .get("source")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("The motion blur preview needs a source picture")?;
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
        .ok_or("Motion blur preview byte count overflows")?;
    let plane_bytes = crate::color_scopes::frame_resident_bytes(&decoded.frame);
    let planes = reserve_dispatch(&policy, plane_bytes, None)
        .map_err(|err| format!("Motion blur preview source planes: {err}"))?;
    let frame = decoded.frame;
    let mut src = BlurBuffer::allocate(count, &policy, "preview source samples")?;
    for i in 0..count {
        src.data.push(Sample16 {
            r: frame.red[i],
            g: frame.green[i],
            b: frame.blue[i],
            a: frame.alpha.as_ref().map_or(65535, |plane| plane[i]),
        });
    }
    drop(frame);
    drop(planes);

    let mut dst = BlurBuffer::allocate(count, &policy, "preview output samples")?;
    dst.data.resize(
        count,
        Sample16 {
            r: 0,
            g: 0,
            b: 0,
            a: 0,
        },
    );
    blur_samples16_frame(
        &src.data,
        &mut dst.data,
        width,
        height,
        &settings,
        0,
        &policy,
    )?;
    drop(src);

    let mut rgba = BlurBuffer::allocate(rgba_bytes, &policy, "preview RGBA")?;
    for sample in &dst.data {
        rgba.data.extend_from_slice(&sample.to_rgba8());
    }
    drop(dst);

    Ok(Preview {
        width,
        height,
        rgba: rgba.data,
        _lease: rgba.lease,
    })
}

/// Precomputed per-frame trajectory table avoiding trigonometry inside pixel loops.
enum Trajectory {
    Identity,
    Directional {
        offsets: BlurBuffer<(f64, f64)>,
    },
    Radial {
        cx: f64,
        cy: f64,
        rotations: BlurBuffer<(f64, f64)>, // (sin, cos)
    },
    Zoom {
        cx: f64,
        cy: f64,
        scales: BlurBuffer<f64>,
    },
}

impl Trajectory {
    fn table<T>(n: usize, policy: &BudgetPolicy, sample: impl Fn(f64) -> T) -> R<BlurBuffer<T>> {
        let mut table = BlurBuffer::allocate(n, policy, "trajectory")?;
        let denom = (n - 1) as f64;
        for i in 0..n {
            table.data.push(sample(i as f64 / denom - 0.5));
        }
        Ok(table)
    }

    fn resident_bytes(&self) -> u64 {
        match self {
            Self::Identity => 0,
            Self::Directional { offsets } => offsets.lease.host_bytes(),
            Self::Radial { rotations, .. } => rotations.lease.host_bytes(),
            Self::Zoom { scales, .. } => scales.lease.host_bytes(),
        }
    }

    fn build(
        settings: &Settings,
        frame: u64,
        width: usize,
        height: usize,
        policy: &BudgetPolicy,
    ) -> R<Self> {
        let params = settings.evaluate_frame(frame);
        let n = settings.effective_samples();
        let shutter_scale = settings.shutter_angle / 360.0;
        if width == 0
            || height == 0
            || n <= 1
            || params.strength <= 0.0
            || shutter_scale <= 0.0
            || settings.blend <= 0.0
        {
            return Ok(Self::Identity);
        }
        let cx = params.center_x * width.saturating_sub(1) as f64;
        let cy = params.center_y * height.saturating_sub(1) as f64;
        Ok(match settings.mode {
            BlurMode::Directional => {
                let span = params.strength * shutter_scale;
                let (sin_a, cos_a) = params.angle.to_radians().sin_cos();
                let dx = cos_a * span;
                let dy = sin_a * span;
                let offsets = Self::table(n, policy, |t| (t * dx, t * dy))?;
                Self::Directional { offsets }
            }
            BlurMode::Radial => {
                let sweep_rad = (params.strength * shutter_scale).to_radians();
                let rotations = Self::table(n, policy, |t| (t * sweep_rad).sin_cos())?;
                Self::Radial { cx, cy, rotations }
            }
            BlurMode::Zoom => {
                let zoom_span = (params.strength / 100.0) * shutter_scale;
                let scales = Self::table(n, policy, |t| (1.0 + t * zoom_span).max(0.0))?;
                Self::Zoom { cx, cy, scales }
            }
        })
    }
}

/// Premultiplied RGBA pixel in normalized `f64` precision.
#[inline]
fn premul(r: f64, g: f64, b: f64, a: f64) -> [f64; 4] {
    [r * a, g * a, b * a, a]
}

/// Unpremultiply RGBA back to straight `[0.0, 1.0]` channels.
#[inline]
fn unpremul(p: [f64; 4]) -> [f64; 4] {
    let a = p[3].clamp(0.0, 1.0);
    if a <= 1e-12 {
        [0.0, 0.0, 0.0, 0.0]
    } else {
        [
            (p[0] / a).clamp(0.0, 1.0),
            (p[1] / a).clamp(0.0, 1.0),
            (p[2] / a).clamp(0.0, 1.0),
            a,
        ]
    }
}

#[inline]
fn read_rgba8_norm(buf: &[u8], idx: usize) -> [f64; 4] {
    let off = idx * 4;
    [
        f64::from(buf[off]) / 255.0,
        f64::from(buf[off + 1]) / 255.0,
        f64::from(buf[off + 2]) / 255.0,
        f64::from(buf[off + 3]) / 255.0,
    ]
}

#[inline]
fn write_rgba8_norm(buf: &mut [u8], idx: usize, px: [f64; 4]) {
    let off = idx * 4;
    buf[off] = (px[0] * 255.0).round().clamp(0.0, 255.0) as u8;
    buf[off + 1] = (px[1] * 255.0).round().clamp(0.0, 255.0) as u8;
    buf[off + 2] = (px[2] * 255.0).round().clamp(0.0, 255.0) as u8;
    buf[off + 3] = (px[3] * 255.0).round().clamp(0.0, 255.0) as u8;
}

#[inline]
fn read_sample16_norm(buf: &[Sample16], idx: usize) -> [f64; 4] {
    let s = buf[idx];
    [
        f64::from(s.r) / 65535.0,
        f64::from(s.g) / 65535.0,
        f64::from(s.b) / 65535.0,
        f64::from(s.a) / 65535.0,
    ]
}

#[inline]
fn write_sample16_norm(buf: &mut [Sample16], idx: usize, px: [f64; 4]) {
    buf[idx] = Sample16 {
        r: (px[0] * 65535.0).round().clamp(0.0, 65535.0) as u16,
        g: (px[1] * 65535.0).round().clamp(0.0, 65535.0) as u16,
        b: (px[2] * 65535.0).round().clamp(0.0, 65535.0) as u16,
        a: (px[3] * 65535.0).round().clamp(0.0, 65535.0) as u16,
    };
}

/// Bilinear premultiplied-alpha sampler with edge clamping.
#[inline]
fn sample_bilinear_premul(
    width: usize,
    height: usize,
    sx: f64,
    sy: f64,
    read_px: impl Fn(usize) -> [f64; 4],
) -> [f64; 4] {
    let max_x = (width - 1) as f64;
    let max_y = (height - 1) as f64;
    let cx = sx.clamp(0.0, max_x);
    let cy = sy.clamp(0.0, max_y);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = cx - x0 as f64;
    let fy = cy - y0 as f64;

    let p00 = {
        let q = read_px(y0 * width + x0);
        premul(q[0], q[1], q[2], q[3])
    };
    let p10 = {
        let q = read_px(y0 * width + x1);
        premul(q[0], q[1], q[2], q[3])
    };
    let p01 = {
        let q = read_px(y1 * width + x0);
        premul(q[0], q[1], q[2], q[3])
    };
    let p11 = {
        let q = read_px(y1 * width + x1);
        premul(q[0], q[1], q[2], q[3])
    };

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    [
        p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
        p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
        p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
        p00[3] * w00 + p10[3] * w10 + p01[3] * w01 + p11[3] * w11,
    ]
}

/// Evaluate spatial blur for one pixel `(x, y)` in premultiplied RGBA space.
#[inline]
fn eval_spatial_pixel(
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    trajectory: &Trajectory,
    read_src: impl Fn(usize) -> [f64; 4],
) -> [f64; 4] {
    match trajectory {
        Trajectory::Identity => {
            let q = read_src(y * width + x);
            premul(q[0], q[1], q[2], q[3])
        }
        Trajectory::Directional { offsets } => {
            let xf = x as f64;
            let yf = y as f64;
            let mut acc = [0.0f64; 4];
            for &(ox, oy) in &offsets.data {
                let p = sample_bilinear_premul(width, height, xf + ox, yf + oy, &read_src);
                for c in 0..4 {
                    acc[c] += p[c];
                }
            }
            let inv = 1.0 / offsets.data.len() as f64;
            [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv]
        }
        Trajectory::Radial { cx, cy, rotations } => {
            let rx = x as f64 - *cx;
            let ry = y as f64 - *cy;
            if rx == 0.0 && ry == 0.0 {
                let q = read_src(y * width + x);
                return premul(q[0], q[1], q[2], q[3]);
            }
            let mut acc = [0.0f64; 4];
            for &(st, ct) in &rotations.data {
                let sx = *cx + rx * ct - ry * st;
                let sy = *cy + rx * st + ry * ct;
                let p = sample_bilinear_premul(width, height, sx, sy, &read_src);
                for c in 0..4 {
                    acc[c] += p[c];
                }
            }
            let inv = 1.0 / rotations.data.len() as f64;
            [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv]
        }
        Trajectory::Zoom { cx, cy, scales } => {
            let rx = x as f64 - *cx;
            let ry = y as f64 - *cy;
            if rx == 0.0 && ry == 0.0 {
                let q = read_src(y * width + x);
                return premul(q[0], q[1], q[2], q[3]);
            }
            let mut acc = [0.0f64; 4];
            for &scale in &scales.data {
                let sx = *cx + rx * scale;
                let sy = *cy + ry * scale;
                let p = sample_bilinear_premul(width, height, sx, sy, &read_src);
                for c in 0..4 {
                    acc[c] += p[c];
                }
            }
            let inv = 1.0 / scales.data.len() as f64;
            [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv]
        }
    }
}

#[inline]
fn blend_straight(orig: [f64; 4], blurred_premul: [f64; 4], blend: f64) -> [f64; 4] {
    if blend <= 0.0 {
        return orig;
    }
    if blend >= 1.0 {
        return unpremul(blurred_premul);
    }
    let orig_p = premul(orig[0], orig[1], orig[2], orig[3]);
    let inv = 1.0 - blend;
    unpremul([
        orig_p[0] * inv + blurred_premul[0] * blend,
        orig_p[1] * inv + blurred_premul[1] * blend,
        orig_p[2] * inv + blurred_premul[2] * blend,
        orig_p[3] * inv + blurred_premul[3] * blend,
    ])
}

#[inline]
fn pixel_delta(a: [f64; 4], b: [f64; 4]) -> f64 {
    ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs() + (a[3] - b[3]).abs()) * 0.25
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

/// Apply spatial motion blur to one RGBA8 frame (`width * height * 4` bytes).
pub fn blur_rgba8_frame(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    settings: &Settings,
    frame: u64,
    policy: &BudgetPolicy,
) -> R<Report> {
    blur_rgba8_temporal_frame(
        &[(src, 1.0)],
        0,
        dst,
        width,
        height,
        settings,
        frame,
        policy,
    )
}

/// Apply optional temporal blending across `neighbors` and spatial motion blur
/// for one RGBA8 frame. `neighbors[center_index]` is the current frame.
pub fn blur_rgba8_temporal_frame(
    neighbors: &[(&[u8], f64)],
    center_index: usize,
    dst: &mut [u8],
    width: usize,
    height: usize,
    settings: &Settings,
    frame: u64,
    policy: &BudgetPolicy,
) -> R<Report> {
    settings.validate()?;
    let started = Instant::now();
    let count = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow")?;
    let expected_bytes = count.checked_mul(4).ok_or("RGBA8 byte count overflows")?;
    if neighbors.is_empty() || center_index >= neighbors.len() {
        return Err("Temporal frame list is empty or center index is out of range".into());
    }
    for (idx, (buf, _)) in neighbors.iter().enumerate() {
        if buf.len() != expected_bytes {
            return Err(format!(
                "Motion blur frame {idx} byte count {} does not match {}x{} RGBA8",
                buf.len(),
                width,
                height
            ));
        }
    }
    if dst.len() != expected_bytes {
        return Err(format!(
            "Motion blur destination byte count {} does not match {}x{} RGBA8",
            dst.len(),
            width,
            height
        ));
    }

    let original = neighbors[center_index].0;
    let trajectory = Trajectory::build(settings, frame, width, height, policy)?;
    let temporal_active =
        neighbors.len() > 1 && settings.blend > 0.0 && settings.shutter_angle > 0.0;

    if count == 0 || (matches!(trajectory, Trajectory::Identity) && !temporal_active) {
        dst.copy_from_slice(original);
        return Ok(Report {
            pixels: count as u64,
            frames_processed: 1,
            samples_per_pixel: settings.effective_samples(),
            temporal_applied: false,
            temporal_window: 1,
            keyframe_count: settings.keyframes.len(),
            workers: 0,
            requested_workers: settings.workers,
            max_cached_frames: 0,
            delta_sum: 0.0,
            max_delta: 0.0,
            elapsed_ms: started.elapsed().as_millis(),
            memory_mode: memory_mode_label(policy),
            resident_bytes: 0,
            precision: "rgba8_f64".to_owned(),
        });
    }

    let plan = band_plan(height, settings.workers, policy);
    // If temporal accumulation spans multiple frames, pre-blend the neighbor
    // stack in premultiplied RGBA8 space using a memory-budgeted scratch frame.
    let mut temp_buf: Option<BlurBuffer<u8>> = None;
    let mut resident_bytes = trajectory.resident_bytes();
    let spatial_src: &[u8] = if temporal_active {
        let mut scratch =
            BlurBuffer::<u8>::allocate(expected_bytes, policy, "temporal RGBA8 buffer")?;
        scratch.data.resize(expected_bytes, 0);
        resident_bytes += scratch.lease.host_bytes();
        temporal_blend_rgba8(neighbors, &mut scratch.data, width, &plan)?;
        temp_buf = Some(scratch);
        &temp_buf.as_ref().unwrap().data
    } else {
        original
    };

    let (delta_sum, max_delta, spawned) = run_spatial_rgba8(
        spatial_src,
        original,
        dst,
        width,
        height,
        &trajectory,
        settings.blend,
        &plan,
    )?;
    drop(temp_buf);

    Ok(Report {
        pixels: count as u64,
        frames_processed: 1,
        samples_per_pixel: settings.effective_samples(),
        temporal_applied: temporal_active,
        temporal_window: if temporal_active { neighbors.len() } else { 1 },
        keyframe_count: settings.keyframes.len(),
        workers: spawned,
        requested_workers: settings.workers,
        max_cached_frames: 0,
        delta_sum,
        max_delta,
        elapsed_ms: started.elapsed().as_millis(),
        memory_mode: memory_mode_label(policy),
        resident_bytes,
        precision: "rgba8_f64".to_owned(),
    })
}

fn temporal_blend_rgba8(
    neighbors: &[(&[u8], f64)],
    dst: &mut [u8],
    width: usize,
    plan: &[(usize, usize)],
) -> R<()> {
    let total_weight: f64 = neighbors.iter().map(|(_, w)| *w).sum();
    if total_weight <= 0.0 {
        return Err("Temporal weights sum to zero".into());
    }
    let inv_weight = 1.0 / total_weight;
    let row_bytes = width * 4;
    let mut worker_error: Option<String> = None;

    std::thread::scope(|scope| {
        let mut rest = dst;
        let mut handles = Vec::with_capacity(plan.len());
        for (band_idx, &(top, rows)) in plan.iter().enumerate() {
            let band_len = rows * row_bytes;
            let (band, tail) = rest.split_at_mut(band_len);
            rest = tail;
            match std::thread::Builder::new().spawn_scoped(scope, move || {
                let start_px = top * width;
                let band_pixels = rows * width;
                for local_px in 0..band_pixels {
                    let global_px = start_px + local_px;
                    let mut acc = [0.0f64; 4];
                    for &(buf, weight) in neighbors {
                        let q = read_rgba8_norm(buf, global_px);
                        let p = premul(q[0], q[1], q[2], q[3]);
                        for c in 0..4 {
                            acc[c] += p[c] * weight;
                        }
                    }
                    let blended = unpremul([
                        acc[0] * inv_weight,
                        acc[1] * inv_weight,
                        acc[2] * inv_weight,
                        acc[3] * inv_weight,
                    ]);
                    write_rgba8_norm(band, local_px, blended);
                }
            }) {
                Ok(h) => handles.push((band_idx, h)),
                Err(err) => {
                    worker_error.get_or_insert_with(|| {
                        format!(
                            "Temporal blur worker {} could not start: {err}",
                            band_idx + 1
                        )
                    });
                    break;
                }
            }
        }
        for (band_idx, h) in handles {
            if let Err(payload) = h.join() {
                worker_error.get_or_insert_with(|| {
                    format!(
                        "Temporal blur worker {} panicked: {}",
                        band_idx + 1,
                        panic_message(payload.as_ref())
                    )
                });
            }
        }
    });
    if let Some(err) = worker_error {
        return Err(err);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_spatial_rgba8(
    spatial_src: &[u8],
    original: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    trajectory: &Trajectory,
    blend: f64,
    plan: &[(usize, usize)],
) -> R<(f64, f64, usize)> {
    let row_bytes = width * 4;
    let mut delta_sum = 0.0f64;
    let mut max_delta = 0.0f64;
    let mut spawned = 0usize;
    let mut worker_error: Option<String> = None;

    std::thread::scope(|scope| {
        let mut rest = dst;
        let mut handles = Vec::with_capacity(plan.len());
        for (band_idx, &(top, rows)) in plan.iter().enumerate() {
            let band_len = rows * row_bytes;
            let (band, tail) = rest.split_at_mut(band_len);
            rest = tail;
            match std::thread::Builder::new().spawn_scoped(scope, move || {
                let mut local_sum = 0.0f64;
                let mut local_max = 0.0f64;
                for dy in 0..rows {
                    let y = top + dy;
                    for x in 0..width {
                        let global_idx = y * width + x;
                        let local_idx = dy * width + x;
                        let orig = read_rgba8_norm(original, global_idx);
                        let blurred_p = eval_spatial_pixel(x, y, width, height, trajectory, |i| {
                            read_rgba8_norm(spatial_src, i)
                        });
                        let out = blend_straight(orig, blurred_p, blend);
                        write_rgba8_norm(band, local_idx, out);
                        let d = pixel_delta(orig, out);
                        local_sum += d;
                        if d > local_max {
                            local_max = d;
                        }
                    }
                }
                (local_sum, local_max)
            }) {
                Ok(h) => {
                    spawned += 1;
                    handles.push((band_idx, h));
                }
                Err(err) => {
                    worker_error.get_or_insert_with(|| {
                        format!("Motion blur worker {} could not start: {err}", band_idx + 1)
                    });
                    break;
                }
            }
        }
        for (band_idx, h) in handles {
            match h.join() {
                Ok((s, m)) => {
                    delta_sum += s;
                    if m > max_delta {
                        max_delta = m;
                    }
                }
                Err(payload) => {
                    worker_error.get_or_insert_with(|| {
                        format!(
                            "Motion blur worker {} panicked: {}",
                            band_idx + 1,
                            panic_message(payload.as_ref())
                        )
                    });
                }
            }
        }
    });

    if let Some(err) = worker_error {
        return Err(err);
    }
    Ok((delta_sum, max_delta, spawned))
}

/// Apply spatial motion blur to one 16-bit RGBA `Sample16` frame.
pub fn blur_samples16_frame(
    src: &[Sample16],
    dst: &mut [Sample16],
    width: usize,
    height: usize,
    settings: &Settings,
    frame: u64,
    policy: &BudgetPolicy,
) -> R<Report> {
    blur_samples16_temporal_frame(
        &[(src, 1.0)],
        0,
        dst,
        width,
        height,
        settings,
        frame,
        policy,
    )
}

/// Apply optional temporal blending across 16-bit neighbor frames and spatial
/// motion blur for one 16-bit RGBA frame.
pub fn blur_samples16_temporal_frame(
    neighbors: &[(&[Sample16], f64)],
    center_index: usize,
    dst: &mut [Sample16],
    width: usize,
    height: usize,
    settings: &Settings,
    frame: u64,
    policy: &BudgetPolicy,
) -> R<Report> {
    settings.validate()?;
    let started = Instant::now();
    let count = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow")?;
    if neighbors.is_empty() || center_index >= neighbors.len() {
        return Err("Temporal frame list is empty or center index is out of range".into());
    }
    for (idx, (buf, _)) in neighbors.iter().enumerate() {
        if buf.len() != count {
            return Err(format!(
                "Motion blur 16-bit frame {idx} pixel count {} does not match {}x{}",
                buf.len(),
                width,
                height
            ));
        }
    }
    if dst.len() != count {
        return Err(format!(
            "Motion blur 16-bit destination pixel count {} does not match {}x{}",
            dst.len(),
            width,
            height
        ));
    }

    let original = neighbors[center_index].0;
    let trajectory = Trajectory::build(settings, frame, width, height, policy)?;
    let temporal_active =
        neighbors.len() > 1 && settings.blend > 0.0 && settings.shutter_angle > 0.0;

    if count == 0 || (matches!(trajectory, Trajectory::Identity) && !temporal_active) {
        dst.copy_from_slice(original);
        return Ok(Report {
            pixels: count as u64,
            frames_processed: 1,
            samples_per_pixel: settings.effective_samples(),
            temporal_applied: false,
            temporal_window: 1,
            keyframe_count: settings.keyframes.len(),
            workers: 0,
            requested_workers: settings.workers,
            max_cached_frames: 0,
            delta_sum: 0.0,
            max_delta: 0.0,
            elapsed_ms: started.elapsed().as_millis(),
            memory_mode: memory_mode_label(policy),
            resident_bytes: 0,
            precision: "rgba16_f64".to_owned(),
        });
    }

    let plan = band_plan(height, settings.workers, policy);
    let mut temp_buf: Option<BlurBuffer<Sample16>> = None;
    let mut resident_bytes = trajectory.resident_bytes();
    let spatial_src: &[Sample16] = if temporal_active {
        let mut scratch =
            BlurBuffer::<Sample16>::allocate(count, policy, "temporal 16-bit sample buffer")?;
        scratch.data.resize(
            count,
            Sample16 {
                r: 0,
                g: 0,
                b: 0,
                a: 0,
            },
        );
        resident_bytes += scratch.lease.host_bytes();
        temporal_blend_samples16(neighbors, &mut scratch.data, width, &plan)?;
        temp_buf = Some(scratch);
        &temp_buf.as_ref().unwrap().data
    } else {
        original
    };

    let (delta_sum, max_delta, spawned) = run_spatial_samples16(
        spatial_src,
        original,
        dst,
        width,
        height,
        &trajectory,
        settings.blend,
        &plan,
    )?;
    drop(temp_buf);

    Ok(Report {
        pixels: count as u64,
        frames_processed: 1,
        samples_per_pixel: settings.effective_samples(),
        temporal_applied: temporal_active,
        temporal_window: if temporal_active { neighbors.len() } else { 1 },
        keyframe_count: settings.keyframes.len(),
        workers: spawned,
        requested_workers: settings.workers,
        max_cached_frames: 0,
        delta_sum,
        max_delta,
        elapsed_ms: started.elapsed().as_millis(),
        memory_mode: memory_mode_label(policy),
        resident_bytes,
        precision: "rgba16_f64".to_owned(),
    })
}

fn temporal_blend_samples16(
    neighbors: &[(&[Sample16], f64)],
    dst: &mut [Sample16],
    width: usize,
    plan: &[(usize, usize)],
) -> R<()> {
    let total_weight: f64 = neighbors.iter().map(|(_, w)| *w).sum();
    if total_weight <= 0.0 {
        return Err("Temporal weights sum to zero".into());
    }
    let inv_weight = 1.0 / total_weight;
    let mut worker_error: Option<String> = None;

    std::thread::scope(|scope| {
        let mut rest = dst;
        let mut handles = Vec::with_capacity(plan.len());
        for (band_idx, &(top, rows)) in plan.iter().enumerate() {
            let band_len = rows * width;
            let (band, tail) = rest.split_at_mut(band_len);
            rest = tail;
            match std::thread::Builder::new().spawn_scoped(scope, move || {
                let start_px = top * width;
                for local_px in 0..band_len {
                    let global_px = start_px + local_px;
                    let mut acc = [0.0f64; 4];
                    for &(buf, weight) in neighbors {
                        let q = read_sample16_norm(buf, global_px);
                        let p = premul(q[0], q[1], q[2], q[3]);
                        for c in 0..4 {
                            acc[c] += p[c] * weight;
                        }
                    }
                    let blended = unpremul([
                        acc[0] * inv_weight,
                        acc[1] * inv_weight,
                        acc[2] * inv_weight,
                        acc[3] * inv_weight,
                    ]);
                    write_sample16_norm(band, local_px, blended);
                }
            }) {
                Ok(h) => handles.push((band_idx, h)),
                Err(err) => {
                    worker_error.get_or_insert_with(|| {
                        format!(
                            "Temporal 16-bit blur worker {} could not start: {err}",
                            band_idx + 1
                        )
                    });
                    break;
                }
            }
        }
        for (band_idx, h) in handles {
            if let Err(payload) = h.join() {
                worker_error.get_or_insert_with(|| {
                    format!(
                        "Temporal 16-bit blur worker {} panicked: {}",
                        band_idx + 1,
                        panic_message(payload.as_ref())
                    )
                });
            }
        }
    });
    if let Some(err) = worker_error {
        return Err(err);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_spatial_samples16(
    spatial_src: &[Sample16],
    original: &[Sample16],
    dst: &mut [Sample16],
    width: usize,
    height: usize,
    trajectory: &Trajectory,
    blend: f64,
    plan: &[(usize, usize)],
) -> R<(f64, f64, usize)> {
    let mut delta_sum = 0.0f64;
    let mut max_delta = 0.0f64;
    let mut spawned = 0usize;
    let mut worker_error: Option<String> = None;

    std::thread::scope(|scope| {
        let mut rest = dst;
        let mut handles = Vec::with_capacity(plan.len());
        for (band_idx, &(top, rows)) in plan.iter().enumerate() {
            let band_len = rows * width;
            let (band, tail) = rest.split_at_mut(band_len);
            rest = tail;
            match std::thread::Builder::new().spawn_scoped(scope, move || {
                let mut local_sum = 0.0f64;
                let mut local_max = 0.0f64;
                for dy in 0..rows {
                    let y = top + dy;
                    for x in 0..width {
                        let global_idx = y * width + x;
                        let local_idx = dy * width + x;
                        let orig = read_sample16_norm(original, global_idx);
                        let blurred_p = eval_spatial_pixel(x, y, width, height, trajectory, |i| {
                            read_sample16_norm(spatial_src, i)
                        });
                        let out = blend_straight(orig, blurred_p, blend);
                        write_sample16_norm(band, local_idx, out);
                        let d = pixel_delta(orig, out);
                        local_sum += d;
                        if d > local_max {
                            local_max = d;
                        }
                    }
                }
                (local_sum, local_max)
            }) {
                Ok(h) => {
                    spawned += 1;
                    handles.push((band_idx, h));
                }
                Err(err) => {
                    worker_error.get_or_insert_with(|| {
                        format!(
                            "Motion blur 16-bit worker {} could not start: {err}",
                            band_idx + 1
                        )
                    });
                    break;
                }
            }
        }
        for (band_idx, h) in handles {
            match h.join() {
                Ok((s, m)) => {
                    delta_sum += s;
                    if m > max_delta {
                        max_delta = m;
                    }
                }
                Err(payload) => {
                    worker_error.get_or_insert_with(|| {
                        format!(
                            "Motion blur 16-bit worker {} panicked: {}",
                            band_idx + 1,
                            panic_message(payload.as_ref())
                        )
                    });
                }
            }
        }
    });

    if let Some(err) = worker_error {
        return Err(err);
    }
    Ok((delta_sum, max_delta, spawned))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_budget::{BudgetPolicy, ResourceMode};

    fn test_policy(mode: ResourceMode) -> BudgetPolicy {
        let base = crate::memory_budget::shared_system_policy();
        BudgetPolicy::new(mode, base.capacity)
    }

    fn make_vertical_bar_rgba8(w: usize, h: usize, bar_x: usize) -> Vec<u8> {
        let mut buf = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 4;
                let v = if x == bar_x { 255u8 } else { 0u8 };
                buf[off] = v;
                buf[off + 1] = v;
                buf[off + 2] = v;
                buf[off + 3] = 255;
            }
        }
        buf
    }

    #[test]
    fn directional_horizontal_blur_smears_vertical_bar_and_preserves_rows() {
        let w = 32;
        let h = 16;
        let src = make_vertical_bar_rgba8(w, h, 16);
        let mut dst = vec![0u8; src.len()];
        let settings = Settings {
            mode: BlurMode::Directional,
            strength: 8.0,
            angle: 0.0,
            shutter_angle: 360.0,
            samples: 9,
            blend: 1.0,
            workers: 4,
            ..Settings::default()
        };
        let policy = test_policy(ResourceMode::Standard);
        let report = blur_rgba8_frame(&src, &mut dst, w, h, &settings, 0, &policy).unwrap();
        assert_eq!(report.workers, 4);
        assert!(report.mean_delta() > 0.0);

        // With strength=8, shutter=360, samples=9, offsets are -4, -3, -2, -1, 0, +1, +2, +3, +4.
        // Every pixel within [12..=20] hits the bar at x=16 exactly once -> 255/9 = 28.33 -> 28.
        for x in 12..=20 {
            let px = dst[(8 * w + x) * 4];
            assert_eq!(px, 28, "expected 28 at x={x}, got {px}");
        }
        assert_eq!(dst[(8 * w + 11) * 4], 0);
        assert_eq!(dst[(8 * w + 21) * 4], 0);
        // Every row must be identical (pure horizontal blur).
        for y in 1..h {
            assert_eq!(&dst[y * w * 4..(y + 1) * w * 4], &dst[0..w * 4]);
        }
    }

    #[test]
    fn directional_vertical_blur_rotates_90_degrees() {
        let w = 16;
        let h = 32;
        let mut src = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 4;
                let v = if y == 16 { 255u8 } else { 0u8 };
                src[off] = v;
                src[off + 1] = v;
                src[off + 2] = v;
                src[off + 3] = 255;
            }
        }
        let mut dst = vec![0u8; src.len()];
        let settings = Settings {
            mode: BlurMode::Directional,
            strength: 6.0,
            angle: 90.0,
            shutter_angle: 360.0,
            samples: 7,
            ..Settings::default()
        };
        let policy = test_policy(ResourceMode::Standard);
        blur_rgba8_frame(&src, &mut dst, w, h, &settings, 0, &policy).unwrap();
        // Bar at y=16 smeared over y=13..=19 with value round(255/7)=36.
        for y in 13..=19 {
            assert_eq!(dst[(y * w + 5) * 4], 36, "row {y}");
        }
        assert_eq!(dst[(12 * w + 5) * 4], 0);
        assert_eq!(dst[(20 * w + 5) * 4], 0);
    }

    #[test]
    fn radial_blur_keeps_center_sharp_and_smears_spoke_tangentially() {
        let w = 33;
        let h = 33;
        let mut src = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 4;
                // Bright horizontal spoke along y == 16, x >= 16, plus distinct center pixel.
                if x == 16 && y == 16 {
                    src[off..off + 4].copy_from_slice(&[20, 220, 40, 255]);
                } else if y == 16 && x > 16 {
                    src[off..off + 4].copy_from_slice(&[255, 255, 255, 255]);
                } else {
                    src[off..off + 4].copy_from_slice(&[0, 0, 0, 255]);
                }
            }
        }
        let mut dst = vec![0u8; src.len()];
        let settings = Settings {
            mode: BlurMode::Radial,
            strength: 45.0,
            center_x: 0.5,
            center_y: 0.5,
            shutter_angle: 360.0,
            samples: 15,
            ..Settings::default()
        };
        let policy = test_policy(ResourceMode::Standard);
        blur_rgba8_frame(&src, &mut dst, w, h, &settings, 0, &policy).unwrap();
        // Exact center (16, 16) is invariant under rotation around (16, 16).
        let center_off = (16 * w + 16) * 4;
        assert_eq!(&dst[center_off..center_off + 4], &[20, 220, 40, 255]);
        // Off-spoke tangential neighbor (x=28, y=14) picks up blurred energy from the spoke.
        let off_spoke = (14 * w + 28) * 4;
        assert!(
            dst[off_spoke] > 0,
            "radial blur should smear spoke tangentially"
        );
        // Spoke peak at (28, 16) is attenuated compared to 255.
        let on_spoke = (16 * w + 28) * 4;
        assert!(
            dst[on_spoke] < 200,
            "radial blur should spread spoke energy"
        );
    }

    #[test]
    fn zoom_blur_keeps_center_sharp_and_smears_concentric_ring_radially() {
        let w = 33;
        let h = 33;
        let mut src = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 4;
                let r = ((x as f64 - 16.0).hypot(y as f64 - 16.0)).round() as i32;
                if x == 16 && y == 16 {
                    src[off..off + 4].copy_from_slice(&[10, 40, 240, 255]);
                } else if r == 10 {
                    src[off..off + 4].copy_from_slice(&[255, 255, 255, 255]);
                } else {
                    src[off..off + 4].copy_from_slice(&[0, 0, 0, 255]);
                }
            }
        }
        let mut dst = vec![0u8; src.len()];
        let settings = Settings {
            mode: BlurMode::Zoom,
            strength: 60.0,
            center_x: 0.5,
            center_y: 0.5,
            shutter_angle: 360.0,
            samples: 15,
            ..Settings::default()
        };
        let policy = test_policy(ResourceMode::Standard);
        blur_rgba8_frame(&src, &mut dst, w, h, &settings, 0, &policy).unwrap();
        let center_off = (16 * w + 16) * 4;
        assert_eq!(&dst[center_off..center_off + 4], &[10, 40, 240, 255]);
        // Just inside the ring (r=8 -> x=24, y=16) and outside (r=12 -> x=28, y=16) receive radial streak.
        assert!(
            dst[(16 * w + 24) * 4] > 0,
            "inner ring edge should pick up zoom blur"
        );
        assert!(
            dst[(16 * w + 28) * 4] > 0,
            "outer ring edge should pick up zoom blur"
        );
    }

    #[test]
    fn premultiplied_alpha_prevents_dark_fringing_on_transparent_edges() {
        // Left half: opaque pure red (255, 0, 0, 255). Right half: transparent black (0, 0, 0, 0).
        let w = 16;
        let h = 4;
        let mut src = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 4;
                if x < 8 {
                    src[off..off + 4].copy_from_slice(&[255, 0, 0, 255]);
                } else {
                    src[off..off + 4].copy_from_slice(&[0, 0, 0, 0]);
                }
            }
        }
        let mut dst = vec![0u8; src.len()];
        let settings = Settings {
            mode: BlurMode::Directional,
            strength: 4.0,
            angle: 0.0,
            shutter_angle: 360.0,
            samples: 5,
            ..Settings::default()
        };
        let policy = test_policy(ResourceMode::Standard);
        blur_rgba8_frame(&src, &mut dst, w, h, &settings, 0, &policy).unwrap();
        // At boundary pixels (x=7, 8), alpha must be semi-transparent while unpremultiplied R stays 255!
        for x in 6..=9 {
            let off = (2 * w + x) * 4;
            let [r, g, b, a] = [dst[off], dst[off + 1], dst[off + 2], dst[off + 3]];
            assert!(
                a > 0 && a < 255,
                "expected feathered alpha at x={x}, got {a}"
            );
            assert_eq!(
                r, 255,
                "premultiplied alpha must preserve pure red at x={x}, got {r}"
            );
            assert_eq!(g, 0);
            assert_eq!(b, 0);
        }
        // Far right stays fully transparent.
        assert_eq!(&dst[(2 * w + 15) * 4..(2 * w + 15) * 4 + 4], &[0, 0, 0, 0]);
    }

    #[test]
    fn shutter_angle_zero_and_blend_zero_are_exact_identities() {
        let w = 16;
        let h = 16;
        let src = make_vertical_bar_rgba8(w, h, 8);
        let mut dst = vec![0u8; src.len()];
        let policy = test_policy(ResourceMode::Standard);

        let zero_shutter = Settings {
            strength: 20.0,
            shutter_angle: 0.0,
            ..Settings::default()
        };
        let r1 = blur_rgba8_frame(&src, &mut dst, w, h, &zero_shutter, 0, &policy).unwrap();
        assert_eq!(dst, src);
        assert_eq!(r1.max_delta, 0.0);

        let zero_blend = Settings {
            strength: 20.0,
            shutter_angle: 360.0,
            blend: 0.0,
            ..Settings::default()
        };
        let r2 = blur_rgba8_frame(&src, &mut dst, w, h, &zero_blend, 0, &policy).unwrap();
        assert_eq!(dst, src);
        assert_eq!(r2.max_delta, 0.0);

        // Partial blend interpolates linearly between original and full blur.
        let full = Settings {
            strength: 8.0,
            shutter_angle: 360.0,
            samples: 9,
            blend: 1.0,
            ..Settings::default()
        };
        let mut dst_full = vec![0u8; src.len()];
        blur_rgba8_frame(&src, &mut dst_full, w, h, &full, 0, &policy).unwrap();

        let half = Settings { blend: 0.5, ..full };
        let mut dst_half = vec![0u8; src.len()];
        blur_rgba8_frame(&src, &mut dst_half, w, h, &half, 0, &policy).unwrap();

        let bar_off = (8 * w + 8) * 4;
        // Original = 255, full = 28 -> half ~ 142
        assert!((i32::from(dst_half[bar_off]) - 142).abs() <= 1);
    }

    #[test]
    fn keyframes_interpolate_strength_angle_and_center_across_frames() {
        let settings = Settings::from_json(&json!({
            "mode": "zoom",
            "strength": 5.0,
            "angle": 10.0,
            "center_x": 0.5,
            "center_y": 0.5,
            "keyframes": [
                {"frame": 10, "strength": 40.0, "angle": 90.0, "center_x": 0.8, "center_y": 0.2},
                {"frame": 2, "strength": 0.0, "angle": 10.0, "center_x": 0.2, "center_y": 0.8}
            ]
        }))
        .unwrap();

        // Before first keyframe -> holds first keyframe.
        let p0 = settings.evaluate_frame(0);
        assert!((p0.strength - 0.0).abs() < 1e-9);
        assert!((p0.angle - 10.0).abs() < 1e-9);
        assert!((p0.center_x - 0.2).abs() < 1e-9);
        assert!((p0.center_y - 0.8).abs() < 1e-9);

        // Midpoint frame 6 (halfway between 2 and 10).
        let p6 = settings.evaluate_frame(6);
        assert!((p6.strength - 20.0).abs() < 1e-9);
        assert!((p6.angle - 50.0).abs() < 1e-9);
        assert!((p6.center_x - 0.5).abs() < 1e-9);
        assert!((p6.center_y - 0.5).abs() < 1e-9);

        // After last keyframe -> holds last keyframe.
        let p20 = settings.evaluate_frame(20);
        assert!((p20.strength - 40.0).abs() < 1e-9);
        assert!((p20.angle - 90.0).abs() < 1e-9);
        assert!((p20.center_x - 0.8).abs() < 1e-9);
        assert!((p20.center_y - 0.2).abs() < 1e-9);
    }

    #[test]
    fn temporal_blur_combines_neighboring_frames_with_decay() {
        let w = 8;
        let h = 8;
        let mut f0 = vec![0u8; w * h * 4];
        let mut f1 = vec![0u8; w * h * 4];
        let mut f2 = vec![0u8; w * h * 4];
        for px in f0.chunks_exact_mut(4) {
            px.copy_from_slice(&[240, 0, 0, 255]);
        }
        for px in f1.chunks_exact_mut(4) {
            px.copy_from_slice(&[0, 240, 0, 255]);
        }
        for px in f2.chunks_exact_mut(4) {
            px.copy_from_slice(&[0, 0, 240, 255]);
        }
        let settings = Settings {
            strength: 0.0, // Pure temporal blur
            shutter_angle: 360.0,
            temporal: true,
            temporal_frames: 3,
            temporal_decay: 0.5,
            blend: 1.0,
            ..Settings::default()
        };
        let weights = temporal_neighbor_weights(1, 3, &settings);
        assert_eq!(weights, vec![(0, 0.5), (1, 1.0), (2, 0.5)]);
        let frames = [&f0[..], &f1[..], &f2[..]];
        let neighbors: Vec<(&[u8], f64)> = weights.iter().map(|&(i, w)| (frames[i], w)).collect();
        let mut dst = vec![0u8; w * h * 4];
        let policy = test_policy(ResourceMode::Standard);
        let report =
            blur_rgba8_temporal_frame(&neighbors, 1, &mut dst, w, h, &settings, 1, &policy)
                .unwrap();
        assert!(report.temporal_applied);
        assert_eq!(report.temporal_window, 3);
        // Weights [0.5, 1.0, 0.5] normalized -> [0.25, 0.5, 0.25] => [60, 120, 60, 255].
        assert_eq!(&dst[0..4], &[60, 120, 60, 255]);
    }

    #[test]
    fn trajectory_budget_refusal_leaves_both_destinations_untouched() {
        let mut policy = test_policy(ResourceMode::Standard);
        policy.ceiling = crate::memory_budget::Ceiling::Bytes(64);
        for mode in [BlurMode::Directional, BlurMode::Radial, BlurMode::Zoom] {
            let settings = Settings {
                mode,
                samples: 17,
                ..Settings::default()
            };
            let mut dst8 = [17; 8];
            let mut dst16 = [Sample16::default(); 2];
            let src16 = [Sample16 {
                r: 65535,
                a: 65535,
                ..Sample16::default()
            }; 2];
            let err8 =
                blur_rgba8_frame(&[255; 8], &mut dst8, 2, 1, &settings, 0, &policy).unwrap_err();
            let err16 =
                blur_samples16_frame(&src16, &mut dst16, 2, 1, &settings, 0, &policy).unwrap_err();
            for err in [err8, err16] {
                assert!(
                    err.contains("trajectory") && err.contains("ceiling"),
                    "{mode:?}: {err}"
                );
            }
            assert_eq!(dst8, [17; 8]);
            assert_eq!(dst16, [Sample16::default(); 2]);
        }
    }

    #[test]
    fn trajectory_size_overflow_is_a_scoped_error_even_in_yolo() {
        let policy = test_policy(ResourceMode::Yolo);
        for mode in [BlurMode::Directional, BlurMode::Radial, BlurMode::Zoom] {
            let settings = Settings {
                mode,
                samples: usize::MAX,
                ..Settings::default()
            };
            let err =
                blur_rgba8_frame(&[255; 4], &mut [0; 4], 1, 1, &settings, 0, &policy).unwrap_err();
            assert!(
                err.contains("trajectory") && err.contains("overflow"),
                "{mode:?}: {err}"
            );
        }
    }

    #[test]
    fn trajectory_and_temporal_scratch_share_the_reported_peak() {
        let policy = test_policy(ResourceMode::Performance);
        let settings = Settings {
            mode: BlurMode::Zoom,
            samples: 257,
            temporal: true,
            workers: 2,
            ..Settings::default()
        };
        let src8 = make_vertical_bar_rgba8(2, 2, 0);
        let mut dst8 = [0; 16];
        let src16 = [Sample16::default(); 4];
        let mut dst16 = src16;
        let report8 = blur_rgba8_temporal_frame(
            &[(&src8, 1.0), (&[255; 16], 0.5)],
            0,
            &mut dst8,
            2,
            2,
            &settings,
            0,
            &policy,
        )
        .unwrap();
        let report16 = blur_samples16_temporal_frame(
            &[(&src16, 1.0), (&src16, 0.5)],
            0,
            &mut dst16,
            2,
            2,
            &settings,
            0,
            &policy,
        )
        .unwrap();
        let table_bytes = settings.samples * std::mem::size_of::<f64>();
        for (report, scratch) in [
            (report8, std::mem::size_of_val(&dst8)),
            (report16, std::mem::size_of_val(&dst16)),
        ] {
            assert_eq!(report.resident_bytes, (table_bytes + scratch) as u64);
            assert_eq!(report.workers, 2);
        }
    }

    #[test]
    fn identity_frames_copy_both_precisions_without_workers_or_trajectory() {
        let policy = test_policy(ResourceMode::Standard);
        let settings = Settings {
            strength: 0.0,
            samples: usize::MAX,
            workers: 4,
            ..Settings::default()
        };
        let src8 = make_vertical_bar_rgba8(2, 4, 1);
        let mut dst8 = [0; 32];
        let src16 = [Sample16 {
            r: 12345,
            g: 151,
            b: 60001,
            a: 32767,
        }; 8];
        let mut dst16 = [Sample16::default(); 8];
        let report8 = blur_rgba8_frame(&src8, &mut dst8, 2, 4, &settings, 0, &policy).unwrap();
        let report16 =
            blur_samples16_frame(&src16, &mut dst16, 2, 4, &settings, 0, &policy).unwrap();
        assert_eq!(dst8.as_slice(), src8);
        assert_eq!(dst16, src16);
        for report in [report8, report16] {
            assert_eq!(report.workers, 0);
            assert_eq!(report.requested_workers, 4);
            assert_eq!(report.resident_bytes, 0);
        }
    }

    #[test]
    fn worker_resolution_honors_explicit_unclamped_counts_and_yolo() {
        let standard = test_policy(ResourceMode::Standard);
        let yolo = test_policy(ResourceMode::Yolo);
        let cores = standard.runtime_limits().cpu_cores;
        assert_eq!(
            effective_workers(256, 0, &standard),
            crate::memory_budget::auto_parallel_encodes(ResourceMode::Standard, cores)
        );
        assert_eq!(effective_workers(256, 0, &yolo), cores.max(1));
        // Explicit worker count above 64 is never clamped by an artificial ceiling.
        assert_eq!(effective_workers(256, 96, &standard), 96);
        assert_eq!(effective_workers(256, 96, &yolo), 96);
    }

    #[test]
    fn validation_refuses_invalid_fields_and_duplicate_keyframes() {
        assert!(validate_defaults(&json!({"source": "a.png"})).is_err());
        assert!(validate_defaults(&json!({"output": "b.png"})).is_err());
        assert!(validate_defaults(&json!({"bitrate_kbps": 0})).is_err());
        assert!(validate_defaults(&json!({"unknown_key": 1})).is_err());
        assert!(Settings::from_json(&json!({"strength": -1.0})).is_err());
        assert!(Settings::from_json(&json!({"blend": 1.5})).is_err());
        assert!(Settings::from_json(&json!({"temporal_frames": 0})).is_err());
        assert!(Settings::from_json(&json!({
            "keyframes": [{"frame": 4, "strength": 1.0}, {"frame": 4, "strength": 2.0}]
        }))
        .is_err());
        // High custom sample counts and high strength are allowed without artificial caps.
        let s = Settings::from_json(&json!({
            "strength": 250.0,
            "sample_quality": "custom",
            "samples": 129,
            "shutter_angle": 720.0,
            "workers": 128
        }))
        .unwrap();
        assert_eq!(s.effective_samples(), 129);
        assert_eq!(s.workers, 128);
    }

    #[test]
    fn samples16_preserves_16_bit_precision_and_alpha() {
        let w = 16;
        let h = 4;
        let mut src = vec![
            Sample16 {
                r: 0,
                g: 0,
                b: 0,
                a: 65535,
            };
            w * h
        ];
        for y in 0..h {
            src[y * w + 8] = Sample16 {
                r: 65535,
                g: 32768,
                b: 16384,
                a: 65535,
            };
        }
        let mut dst = vec![
            Sample16 {
                r: 0,
                g: 0,
                b: 0,
                a: 0,
            };
            w * h
        ];
        let settings = Settings {
            mode: BlurMode::Directional,
            strength: 4.0,
            angle: 0.0,
            shutter_angle: 360.0,
            samples: 5,
            ..Settings::default()
        };
        let policy = test_policy(ResourceMode::Standard);
        let report = blur_samples16_frame(&src, &mut dst, w, h, &settings, 0, &policy).unwrap();
        assert_eq!(report.precision, "rgba16_f64");
        // 65535 / 5 = 13107, 32768 / 5 = 6553.6 -> 6554, 16384 / 5 = 3276.8 -> 3277
        let mid = dst[2 * w + 8];
        assert_eq!(mid.r, 13107);
        assert_eq!(mid.g, 6554);
        assert_eq!(mid.b, 3277);
        assert_eq!(mid.a, 65535);
    }

    #[test]
    fn max_cached_frames_resolution_and_validation_honor_resource_modes_without_caps() {
        assert_eq!(
            resolve_max_cached_frames(0, ResourceMode::Standard, 120),
            DEFAULT_STANDARD_MAX_CACHED_FRAMES
        );
        assert_eq!(
            resolve_max_cached_frames(0, ResourceMode::Performance, 120),
            DEFAULT_PERFORMANCE_MAX_CACHED_FRAMES
        );
        assert_eq!(
            resolve_max_cached_frames(0, ResourceMode::Yolo, 12),
            DEFAULT_YOLO_MIN_MAX_CACHED_FRAMES
        );
        assert_eq!(resolve_max_cached_frames(0, ResourceMode::Yolo, 120), 120);
        // Explicit positive values are honored directly (floored at 2 for decode lookback)
        // with no artificial upper ceiling.
        assert_eq!(resolve_max_cached_frames(1, ResourceMode::Standard, 10), 2);
        assert_eq!(resolve_max_cached_frames(6, ResourceMode::Standard, 10), 6);
        assert_eq!(
            resolve_max_cached_frames(256, ResourceMode::Standard, 10),
            256
        );

        let parsed = Settings::from_json(&json!({"max_cached_frames": 24})).unwrap();
        assert_eq!(parsed.max_cached_frames, 24);
        assert!(validate_defaults(&json!({"max_cached_frames": 12})).is_ok());
        assert!(validate_defaults(&json!({"max_cached_frames": -1})).is_err());
        assert!(validate_defaults(&json!({"max_cached_frames": "twelve"})).is_err());
        assert!(Settings::from_json(&json!({"max_cached_frames": -5})).is_err());
        assert!(Settings::from_json(&json!({"max_cached_frames": 3.5})).is_err());

        let mut report = Report::default();
        report.max_cached_frames = 24;
        let serialized = report.to_json(&parsed);
        assert_eq!(serialized["max_cached_frames"], 24);
        assert_eq!(serialized["requested_max_cached_frames"], 24);
    }
}
