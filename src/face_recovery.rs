//! Local face detection, multi-frame tracking, and facial detail recovery for
//! photos and video.
//!
//! Every stage runs locally in pure Rust with no external programs, no
//! downloaded models, no network calls, and no biometric or identity storage.
//! Detected face regions carry ephemeral numeric identifiers scoped strictly to
//! a single run.
//!
//! Processing pipeline per frame:
//! 1. Local multi-scale face detection over integral images (luminance-compensated
//!    skin-likelihood ellipsoid, bilateral eye-band and nose-bridge photometric
//!    features, mouth-band contrast, and left-right structural symmetry, with
//!    automatic grayscale fallback for monochrome pictures).
//! 2. Multi-frame tracking across video frames using IoU + centroid matching,
//!    adaptive box smoothing, brief-miss coasting, and motion-gated temporal
//!    restoration fusion to eliminate flicker without ghosting.
//! 3. Region-scoped recovery inside each selected face bounding box:
//!    - Adaptive degradation measurement (noise sigma, 8x8 blockiness, blur).
//!    - Impulse/speckle outlier repair for damaged pixels.
//!    - Macroblock-grid-aligned directional deblocking (8x8 / 16x16 boundaries).
//!    - Edge-preserving opponent-space (YCbCr) bilateral denoising.
//!    - Regularized iterative Richardson-Lucy deconvolution + structure-aware
//!      facial detail restoration with halo clamping.
//!    - Chromaticity and natural micro-texture preservation to keep the person's
//!      appearance faithful.
//! 4. Raised-cosine elliptical feather blending strictly inside selected regions
//!    so surrounding pixels outside the face mask remain bit-exact unchanged.

use crate::memory_budget::{reserve_dispatch, BudgetPolicy, DispatchLease};
use serde_json::{json, Value};
use std::time::Instant;

type R<T> = Result<T, String>;

/// The operation name across CLI, RPC, settings registry, and UI declarations.
pub const OPERATION: &str = "face_recovery";

/// Supported operation actions.
pub const ACTIONS: &[&str] = &["recover", "inspect"];

/// Supported live preview display modes.
pub const PREVIEW_MODES: &[&str] = &["recovered", "regions", "split"];

/// Supported compute accelerator preferences.
pub const ACCELERATOR_MODES: &[&str] = &["auto", "gpu", "npu", "simd", "cpu"];

/// All accepted JSON request fields for `face_recovery`.
pub const REQUEST_FIELDS: &[&str] = &[
    "action",
    "source",
    "output",
    "strength",
    "denoise",
    "deblock",
    "deblur",
    "skin_preserve",
    "blend_feather",
    "detection_threshold",
    "min_face_size",
    "max_faces",
    "temporal_smoothing",
    "selected_regions",
    "preview_mode",
    "workers",
    "accelerator",
    "bitrate_kbps",
];

/// Maximum longest-edge dimension for the internal detection analysis grid.
/// Detected boxes are mapped back to exact full-resolution coordinates.
const MAX_DETECT_EDGE: usize = 640;

/// Operation mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Detect/track faces and write recovered photo or video output.
    Recover,
    /// Detect/track faces and report bounding boxes and degradation metrics
    /// without requiring an output file (optionally writing an annotated
    /// overlay if `output` is supplied).
    Inspect,
}

impl Action {
    pub fn key(&self) -> &'static str {
        match self {
            Action::Recover => "recover",
            Action::Inspect => "inspect",
        }
    }

    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "recover" => Ok(Action::Recover),
            "inspect" => Ok(Action::Inspect),
            other => Err(format!(
                "Unknown face_recovery action {other}; expected recover or inspect"
            )),
        }
    }
}

/// Live preview rendering mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewMode {
    /// Show the recovered frame with selected faces restored.
    Recovered,
    /// Show the source frame overlaid with crisp boxes and numeric region IDs.
    Regions,
    /// Split view: left half original, right half recovered.
    Split,
}

impl PreviewMode {
    pub fn key(&self) -> &'static str {
        match self {
            PreviewMode::Recovered => "recovered",
            PreviewMode::Regions => "regions",
            PreviewMode::Split => "split",
        }
    }

    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "recovered" => Ok(PreviewMode::Recovered),
            "regions" => Ok(PreviewMode::Regions),
            "split" => Ok(PreviewMode::Split),
            other => Err(format!(
                "Unknown preview_mode {other}; expected recovered, regions, or split"
            )),
        }
    }
}

/// Compute accelerator preference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcceleratorMode {
    Auto,
    Gpu,
    Npu,
    Simd,
    Cpu,
}

impl AcceleratorMode {
    pub fn key(&self) -> &'static str {
        match self {
            AcceleratorMode::Auto => "auto",
            AcceleratorMode::Gpu => "gpu",
            AcceleratorMode::Npu => "npu",
            AcceleratorMode::Simd => "simd",
            AcceleratorMode::Cpu => "cpu",
        }
    }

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

/// An axis-aligned pixel rectangle in full-frame coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaceBox {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl FaceBox {
    pub fn right(&self) -> usize {
        self.x.saturating_add(self.width)
    }

    pub fn bottom(&self) -> usize {
        self.y.saturating_add(self.height)
    }

    pub fn area(&self) -> usize {
        self.width.saturating_mul(self.height)
    }

    pub fn center(&self) -> (f64, f64) {
        (
            self.x as f64 + self.width as f64 * 0.5,
            self.y as f64 + self.height as f64 * 0.5,
        )
    }

    pub fn iou(&self, other: &FaceBox) -> f64 {
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = self.right().min(other.right());
        let y1 = self.bottom().min(other.bottom());
        if x1 <= x0 || y1 <= y0 {
            return 0.0;
        }
        let inter = (x1 - x0) as f64 * (y1 - y0) as f64;
        let union = self.area() as f64 + other.area() as f64 - inter;
        if union <= 0.0 {
            0.0
        } else {
            inter / union
        }
    }

    pub fn clamp_to_frame(&self, frame_w: usize, frame_h: usize) -> Option<FaceBox> {
        if frame_w == 0 || frame_h == 0 || self.width == 0 || self.height == 0 {
            return None;
        }
        let x = self.x.min(frame_w.saturating_sub(1));
        let y = self.y.min(frame_h.saturating_sub(1));
        let w = self.width.min(frame_w - x);
        let h = self.height.min(frame_h - y);
        if w < 4 || h < 4 {
            None
        } else {
            Some(FaceBox {
                x,
                y,
                width: w,
                height: h,
            })
        }
    }

    pub fn to_json(&self, frame_w: usize, frame_h: usize) -> Value {
        let fw = frame_w.max(1) as f64;
        let fh = frame_h.max(1) as f64;
        json!({
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "norm_x": self.x as f64 / fw,
            "norm_y": self.y as f64 / fh,
            "norm_width": self.width as f64 / fw,
            "norm_height": self.height as f64 / fh,
        })
    }
}

/// User selection of which detected regions or explicit boxes to recover.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RegionSelection {
    /// Empty means recover all detected faces (unless `manual_boxes` is non-empty
    /// and `ids` is empty).
    pub ids: Vec<u32>,
    /// Optional explicit user-supplied face boxes (`box:x,y,w,h`).
    pub manual_boxes: Vec<FaceBox>,
}

impl RegionSelection {
    pub fn is_all(&self) -> bool {
        self.ids.is_empty() && self.manual_boxes.is_empty()
    }

    pub fn selects_detected(&self, region_id: u32, track_id: u32) -> bool {
        if self.is_all() {
            return true;
        }
        if self.ids.is_empty() {
            // Only manual boxes were requested.
            return false;
        }
        self.ids.contains(&region_id) || self.ids.contains(&track_id)
    }

    pub fn format_text(&self) -> String {
        let mut parts: Vec<String> = self.ids.iter().map(|id| id.to_string()).collect();
        for b in &self.manual_boxes {
            parts.push(format!("box:{},{},{},{}", b.x, b.y, b.width, b.height));
        }
        parts.join(",")
    }

    pub fn parse_str(raw: &str) -> R<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
            return Ok(Self::default());
        }
        let mut sel = Self::default();
        // Split entries: support both semicolon-separated and comma-separated tokens,
        // keeping `box:x,y,w,h` grouped together.
        let mut rest = trimmed;
        while !rest.is_empty() {
            rest = rest.trim_start_matches(|c: char| c == ',' || c == ';' || c.is_whitespace());
            if rest.is_empty() {
                break;
            }
            if let Some(after) = rest
                .strip_prefix("box:")
                .or_else(|| rest.strip_prefix("BOX:"))
            {
                let mut nums = [0usize; 4];
                let mut cursor = after;
                for (i, slot) in nums.iter_mut().enumerate() {
                    let end = cursor
                        .find(|c: char| c == ',' || c == ';' || c.is_whitespace())
                        .unwrap_or(cursor.len());
                    let tok = &cursor[..end];
                    if tok.is_empty() {
                        return Err(format!(
                            "selected_regions manual box requires 4 coordinates (box:x,y,w,h), got '{raw}'"
                        ));
                    }
                    *slot = tok.parse::<usize>().map_err(|_| {
                        format!(
                            "selected_regions box coordinate '{tok}' is not a non-negative integer"
                        )
                    })?;
                    cursor = &cursor[end..];
                    if i < 3 {
                        cursor = cursor.strip_prefix(',').ok_or_else(|| {
                            format!(
                                "selected_regions manual box requires comma-separated x,y,w,h, got '{raw}'"
                            )
                        })?;
                    }
                }
                if nums[2] < 4 || nums[3] < 4 {
                    return Err(
                        "selected_regions manual box width and height must be at least 4 pixels"
                            .into(),
                    );
                }
                sel.manual_boxes.push(FaceBox {
                    x: nums[0],
                    y: nums[1],
                    width: nums[2],
                    height: nums[3],
                });
                rest = cursor;
            } else {
                let end = rest
                    .find(|c: char| c == ',' || c == ';' || c.is_whitespace())
                    .unwrap_or(rest.len());
                let tok = &rest[..end];
                let id = tok.parse::<u32>().map_err(|_| {
                    format!(
                        "selected_regions entry '{tok}' must be a positive region ID or box:x,y,w,h"
                    )
                })?;
                if id == 0 {
                    return Err("selected_regions IDs are 1-based and must be at least 1".into());
                }
                if !sel.ids.contains(&id) {
                    sel.ids.push(id);
                }
                rest = &rest[end..];
            }
        }
        Ok(sel)
    }

    pub fn from_value(value: &Value) -> R<Self> {
        match value {
            Value::Null => Ok(Self::default()),
            Value::String(s) => Self::parse_str(s),
            Value::Array(items) => {
                let mut sel = Self::default();
                for item in items {
                    if let Some(id) = item.as_u64() {
                        let id = u32::try_from(id).map_err(|_| {
                            format!("selected_regions ID {id} is out of range")
                        })?;
                        if id == 0 {
                            return Err(
                                "selected_regions IDs are 1-based and must be at least 1".into(),
                            );
                        }
                        if !sel.ids.contains(&id) {
                            sel.ids.push(id);
                        }
                    } else if let Some(text) = item.as_str() {
                        let parsed = Self::parse_str(text)?;
                        for id in parsed.ids {
                            if !sel.ids.contains(&id) {
                                sel.ids.push(id);
                            }
                        }
                        sel.manual_boxes.extend(parsed.manual_boxes);
                    } else {
                        return Err(format!(
                            "selected_regions array items must be positive region IDs, got {item}"
                        ));
                    }
                }
                Ok(sel)
            }
            other => Err(format!(
                "selected_regions must be a string or array of region IDs, got {other}"
            )),
        }
    }
}

/// Complete runtime-configurable control set for `face_recovery`.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub action: Action,
    pub strength: f64,
    pub denoise: f64,
    pub deblock: f64,
    pub deblur: f64,
    pub skin_preserve: f64,
    pub blend_feather: f64,
    pub detection_threshold: f64,
    pub min_face_size: u32,
    pub max_faces: u32,
    pub temporal_smoothing: f64,
    pub selected_regions: RegionSelection,
    pub preview_mode: PreviewMode,
    pub workers: usize,
    pub accelerator: AcceleratorMode,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            action: Action::Recover,
            strength: 0.65,
            denoise: 0.55,
            deblock: 0.45,
            deblur: 0.50,
            skin_preserve: 0.70,
            blend_feather: 0.22,
            detection_threshold: 0.50,
            min_face_size: 24,
            max_faces: 0,
            temporal_smoothing: 0.65,
            selected_regions: RegionSelection::default(),
            preview_mode: PreviewMode::Recovered,
            workers: 0,
            accelerator: AcceleratorMode::Auto,
        }
    }
}

impl Settings {
    pub fn from_json(request: &Value) -> R<Self> {
        if !request.is_object() {
            return Err("The face_recovery request must be a JSON object".into());
        }
        let mut settings = Settings::default();
        if let Some(value) = request.get("action") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("action must be text, got {value}"))?;
            settings.action = Action::parse(text)?;
        }
        settings.strength = number_field(request, "strength", settings.strength)?;
        settings.denoise = number_field(request, "denoise", settings.denoise)?;
        settings.deblock = number_field(request, "deblock", settings.deblock)?;
        settings.deblur = number_field(request, "deblur", settings.deblur)?;
        settings.skin_preserve = number_field(request, "skin_preserve", settings.skin_preserve)?;
        settings.blend_feather = number_field(request, "blend_feather", settings.blend_feather)?;
        settings.detection_threshold =
            number_field(request, "detection_threshold", settings.detection_threshold)?;
        settings.temporal_smoothing =
            number_field(request, "temporal_smoothing", settings.temporal_smoothing)?;
        if let Some(value) = request.get("min_face_size") {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("min_face_size must be a whole number, got {value}"))?;
            settings.min_face_size = u32::try_from(number)
                .map_err(|_| format!("min_face_size carries {number}, which is out of range"))?;
        }
        if let Some(value) = request.get("max_faces") {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("max_faces must be a whole number, got {value}"))?;
            settings.max_faces = u32::try_from(number)
                .map_err(|_| format!("max_faces carries {number}, which is out of range"))?;
        }
        if let Some(value) = request.get("selected_regions") {
            settings.selected_regions = RegionSelection::from_value(value)?;
        }
        if let Some(value) = request.get("preview_mode") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("preview_mode must be text, got {value}"))?;
            settings.preview_mode = PreviewMode::parse(text)?;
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

    pub fn validate(&self) -> R<()> {
        for (name, val) in [
            ("strength", self.strength),
            ("denoise", self.denoise),
            ("deblock", self.deblock),
            ("deblur", self.deblur),
            ("skin_preserve", self.skin_preserve),
            ("temporal_smoothing", self.temporal_smoothing),
        ] {
            if !(0.0..=1.0).contains(&val) {
                return Err(format!(
                    "{name} carries {val}, which is outside the range 0.0 to 1.0"
                ));
            }
        }
        if !(0.0..=0.5).contains(&self.blend_feather) {
            return Err(format!(
                "blend_feather carries {}, which is outside the range 0.0 to 0.5",
                self.blend_feather
            ));
        }
        if !(0.05..=0.95).contains(&self.detection_threshold) {
            return Err(format!(
                "detection_threshold carries {}, which is outside the range 0.05 to 0.95",
                self.detection_threshold
            ));
        }
        if self.min_face_size < 8 {
            return Err(format!(
                "min_face_size must be at least 8 pixels, got {}",
                self.min_face_size
            ));
        }
        Ok(())
    }
}

fn number_field(request: &Value, key: &str, current: f64) -> R<f64> {
    match request.get(key) {
        None | Some(Value::Null) => Ok(current),
        Some(value) => value
            .as_f64()
            .filter(|number| number.is_finite())
            .ok_or_else(|| format!("{key} must be a number, got {value}")),
    }
}

/// Refuse any request containing unknown fields.
pub fn validate_request_object(fields: &serde_json::Map<String, Value>) -> R<()> {
    for key in fields.keys() {
        if !REQUEST_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown face_recovery field '{key}'"));
        }
    }
    if let Some(value) = fields.get("bitrate_kbps") {
        let number = value
            .as_u64()
            .ok_or_else(|| format!("bitrate_kbps must be a whole number, got {value}"))?;
        if u32::try_from(number).is_err() {
            return Err(format!("bitrate_kbps carries {number}, which is out of range"));
        }
    }
    Ok(())
}

/// Validate persisted `face_recovery` saved defaults before saving or loading.
pub fn validate_defaults(input: &Value) -> R<()> {
    let fields = input
        .as_object()
        .ok_or("The face_recovery defaults must be a JSON object")?;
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

/// Effective worker count: honors explicit `requested > 0` without artificial
/// capping; when `0`, uses all multicore CPU workers allowed by the active policy.
pub fn effective_workers(work_units: usize, requested: usize, policy: &BudgetPolicy) -> usize {
    let workers = if requested == 0 {
        crate::memory_budget::auto_parallel_encodes(policy.mode, policy.runtime_limits().cpu_cores)
    } else {
        requested
    };
    workers.max(1).min(work_units.max(1))
}

/// Ephemeral structural landmark zones inside a detected face box (used only for
/// feature-aware detail recovery; never stored as identity).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceLandmarks {
    pub left_eye: FaceBox,
    pub right_eye: FaceBox,
    pub nose: FaceBox,
    pub mouth: FaceBox,
}

impl FaceLandmarks {
    pub fn from_box(b: FaceBox) -> Self {
        let sub = |rx: f64, ry: f64, rw: f64, rh: f64| FaceBox {
            x: b.x + ((b.width as f64) * rx).round() as usize,
            y: b.y + ((b.height as f64) * ry).round() as usize,
            width: (((b.width as f64) * rw).round() as usize).max(2),
            height: (((b.height as f64) * rh).round() as usize).max(2),
        };
        Self {
            left_eye: sub(0.16, 0.26, 0.26, 0.17),
            right_eye: sub(0.58, 0.26, 0.26, 0.17),
            nose: sub(0.38, 0.36, 0.24, 0.28),
            mouth: sub(0.26, 0.67, 0.48, 0.17),
        }
    }
}

/// Local degradation measurements inside a face region before and after recovery.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FaceQualityMetrics {
    pub noise_sigma: f64,
    pub blockiness: f64,
    pub sharpness: f64,
}

impl FaceQualityMetrics {
    pub fn to_json(&self) -> Value {
        json!({
            "noise_sigma": self.noise_sigma,
            "blockiness": self.blockiness,
            "sharpness": self.sharpness,
        })
    }
}

/// One detected (or manually selected) face region in a frame.
#[derive(Clone, Debug, PartialEq)]
pub struct DetectedFace {
    /// Ephemeral 1-based region index within this frame.
    pub region_id: u32,
    /// Ephemeral 1-based track ID consistent across frames of this single run.
    pub track_id: u32,
    /// Bounding box in full-frame pixel coordinates.
    pub bounds: FaceBox,
    /// Local detector confidence in `[0.0, 1.0]` (`1.0` for explicit manual boxes).
    pub confidence: f64,
    /// Whether this region was selected for recovery.
    pub selected: bool,
    /// Whether this region came from an explicit manual box rather than local detection.
    pub manual: bool,
    /// Structural landmark zones for detail weighting.
    pub landmarks: FaceLandmarks,
    /// Measured degradation before recovery.
    pub before_metrics: FaceQualityMetrics,
    /// Measured degradation after recovery (matches `before_metrics` when not recovered).
    pub after_metrics: FaceQualityMetrics,
}

impl DetectedFace {
    pub fn to_json(&self, frame_w: usize, frame_h: usize) -> Value {
        json!({
            "region_id": self.region_id,
            "track_id": self.track_id,
            "bounds": self.bounds.to_json(frame_w, frame_h),
            "confidence": self.confidence,
            "selected": self.selected,
            "manual": self.manual,
            "before": self.before_metrics.to_json(),
            "after": self.after_metrics.to_json(),
        })
    }
}

/// Measured compute execution receipt for R4/R16/R20 transparency.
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

/// Aggregate report returned for a single image or across all frames of a video.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    pub frames_processed: u64,
    pub frames_with_faces: u64,
    pub faces_detected_total: u64,
    pub faces_recovered_total: u64,
    pub unique_tracks: u32,
    pub pixels_modified: u64,
    pub total_pixels: u64,
    pub mean_noise_before: f64,
    pub mean_noise_after: f64,
    pub mean_blockiness_before: f64,
    pub mean_blockiness_after: f64,
    pub mean_sharpness_before: f64,
    pub mean_sharpness_after: f64,
    pub metric_samples: u64,
    pub workers: usize,
    pub elapsed_ms: u128,
    pub frame_width: usize,
    pub frame_height: usize,
    /// Detected regions from the primary/representative frame (first frame with
    /// faces, or frame 0 if none) for inspection and UI region selection.
    pub regions: Vec<DetectedFace>,
    pub execution: ExecutionReceipt,
}

impl Report {
    pub fn merge(&mut self, other: &Report) {
        self.frames_processed += other.frames_processed;
        self.frames_with_faces += other.frames_with_faces;
        self.faces_detected_total += other.faces_detected_total;
        self.faces_recovered_total += other.faces_recovered_total;
        self.unique_tracks = self.unique_tracks.max(other.unique_tracks);
        self.pixels_modified += other.pixels_modified;
        self.total_pixels += other.total_pixels;
        let n0 = self.metric_samples as f64;
        let n1 = other.metric_samples as f64;
        let total = n0 + n1;
        if total > 0.0 {
            self.mean_noise_before = (self.mean_noise_before * n0 + other.mean_noise_before * n1) / total;
            self.mean_noise_after = (self.mean_noise_after * n0 + other.mean_noise_after * n1) / total;
            self.mean_blockiness_before =
                (self.mean_blockiness_before * n0 + other.mean_blockiness_before * n1) / total;
            self.mean_blockiness_after =
                (self.mean_blockiness_after * n0 + other.mean_blockiness_after * n1) / total;
            self.mean_sharpness_before =
                (self.mean_sharpness_before * n0 + other.mean_sharpness_before * n1) / total;
            self.mean_sharpness_after =
                (self.mean_sharpness_after * n0 + other.mean_sharpness_after * n1) / total;
            self.metric_samples += other.metric_samples;
        }
        self.workers = self.workers.max(other.workers);
        self.elapsed_ms = self.elapsed_ms.saturating_add(other.elapsed_ms);
        if self.frame_width == 0 {
            self.frame_width = other.frame_width;
            self.frame_height = other.frame_height;
        }
        if self.regions.is_empty() && !other.regions.is_empty() {
            self.regions = other.regions.clone();
        }
        self.execution.merge(&other.execution);
    }

    pub fn to_json(&self, settings: &Settings) -> Value {
        let regions: Vec<Value> = self
            .regions
            .iter()
            .map(|r| r.to_json(self.frame_width, self.frame_height))
            .collect();
        json!({
            "action": settings.action.key(),
            "strength": settings.strength,
            "denoise": settings.denoise,
            "deblock": settings.deblock,
            "deblur": settings.deblur,
            "skin_preserve": settings.skin_preserve,
            "blend_feather": settings.blend_feather,
            "detection_threshold": settings.detection_threshold,
            "min_face_size": settings.min_face_size,
            "max_faces": settings.max_faces,
            "temporal_smoothing": settings.temporal_smoothing,
            "selected_regions": settings.selected_regions.format_text(),
            "preview_mode": settings.preview_mode.key(),
            "accelerator": settings.accelerator.key(),
            "frames_processed": self.frames_processed,
            "frames_with_faces": self.frames_with_faces,
            "faces_detected": self.regions.len(),
            "faces_detected_total": self.faces_detected_total,
            "faces_recovered_total": self.faces_recovered_total,
            "unique_tracks": self.unique_tracks,
            "pixels_modified": self.pixels_modified,
            "total_pixels": self.total_pixels,
            "identity_stored": false,
            "metrics": {
                "noise_before": self.mean_noise_before,
                "noise_after": self.mean_noise_after,
                "blockiness_before": self.mean_blockiness_before,
                "blockiness_after": self.mean_blockiness_after,
                "sharpness_before": self.mean_sharpness_before,
                "sharpness_after": self.mean_sharpness_after,
            },
            "regions": regions,
            "workers": self.workers,
            "elapsed_ms": self.elapsed_ms,
            "execution": self.execution.to_json(),
        })
    }
}

/// Memory-budgeted buffer wrapper releasing its dispatch lease on drop.
struct WorkBuffer<T> {
    data: Vec<T>,
    lease: DispatchLease,
}

impl<T> WorkBuffer<T> {
    fn allocate(count: usize, policy: &BudgetPolicy, purpose: &str) -> R<Self> {
        let byte_count = |len: usize| {
            len.checked_mul(std::mem::size_of::<T>())
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or_else(|| format!("Face recovery {purpose} byte count overflows"))
        };
        let bytes = byte_count(count)?;
        let mut lease = reserve_dispatch(policy, bytes, None)
            .map_err(|err| format!("Face recovery {purpose} ({bytes} bytes): {err}"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(count)
            .map_err(|err| format!("Face recovery could not allocate {purpose}: {err}"))?;
        lease
            .resize(policy, byte_count(data.capacity())?)
            .map_err(|err| format!("Face recovery {purpose}: {err}"))?;
        Ok(Self { data, lease })
    }

    fn zeroed(count: usize, policy: &BudgetPolicy, purpose: &str) -> R<Self>
    where
        T: Default + Clone,
    {
        let mut buf = Self::allocate(count, policy, purpose)?;
        buf.data.resize(count, T::default());
        Ok(buf)
    }
}

/// Live preview payload returned to the native Operations tab.
pub struct Preview {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
    pub regions: Vec<DetectedFace>,
    pub(crate) _lease: DispatchLease,
}

// ============================================================================
// Pixel Abstraction (8-bit RGBA & 16-bit Sample16)
// ============================================================================

/// Read/write normalized `[0.0, 1.0]` RGB pixel plane keeping alpha verbatim.
trait PixelPlane {
    fn width(&self) -> usize;
    fn height(&self) -> usize;
    fn read_rgb(&self, x: usize, y: usize) -> [f64; 3];
    fn write_rgb(&mut self, x: usize, y: usize, rgb: [f64; 3]);
}

struct Rgba8Plane<'a> {
    data: &'a mut [u8],
    width: usize,
    height: usize,
}

impl PixelPlane for Rgba8Plane<'_> {
    fn width(&self) -> usize {
        self.width
    }
    fn height(&self) -> usize {
        self.height
    }
    #[inline]
    fn read_rgb(&self, x: usize, y: usize) -> [f64; 3] {
        let i = (y * self.width + x) * 4;
        [
            f64::from(self.data[i]) / 255.0,
            f64::from(self.data[i + 1]) / 255.0,
            f64::from(self.data[i + 2]) / 255.0,
        ]
    }
    #[inline]
    fn write_rgb(&mut self, x: usize, y: usize, rgb: [f64; 3]) {
        let i = (y * self.width + x) * 4;
        self.data[i] = (rgb[0] * 255.0).round().clamp(0.0, 255.0) as u8;
        self.data[i + 1] = (rgb[1] * 255.0).round().clamp(0.0, 255.0) as u8;
        self.data[i + 2] = (rgb[2] * 255.0).round().clamp(0.0, 255.0) as u8;
    }
}

struct Sample16Plane<'a> {
    data: &'a mut [crate::video_filters::Sample16],
    width: usize,
    height: usize,
}

impl PixelPlane for Sample16Plane<'_> {
    fn width(&self) -> usize {
        self.width
    }
    fn height(&self) -> usize {
        self.height
    }
    #[inline]
    fn read_rgb(&self, x: usize, y: usize) -> [f64; 3] {
        let p = self.data[y * self.width + x];
        [
            f64::from(p.r) / 65535.0,
            f64::from(p.g) / 65535.0,
            f64::from(p.b) / 65535.0,
        ]
    }
    #[inline]
    fn write_rgb(&mut self, x: usize, y: usize, rgb: [f64; 3]) {
        let p = &mut self.data[y * self.width + x];
        p.r = (rgb[0] * 65535.0).round().clamp(0.0, 65535.0) as u16;
        p.g = (rgb[1] * 65535.0).round().clamp(0.0, 65535.0) as u16;
        p.b = (rgb[2] * 65535.0).round().clamp(0.0, 65535.0) as u16;
    }
}

// ============================================================================
// Color Conversions & Inclusive Skin Likelihood
// ============================================================================

/// Convert normalized RGB `[0, 1]` to BT.601 YCbCr with Y in `[0, 1]` and
/// Cb/Cr centered at `0.0` in `[-0.5, 0.5]`.
#[inline]
fn rgb_to_ycbcr(rgb: [f64; 3]) -> [f64; 3] {
    let r = rgb[0];
    let g = rgb[1];
    let b = rgb[2];
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let cb = -0.168736 * r - 0.331264 * g + 0.5 * b;
    let cr = 0.5 * r - 0.418688 * g - 0.081312 * b;
    [y, cb, cr]
}

/// Convert YCbCr (`y in [0,1]`, `cb, cr in [-0.5, 0.5]`) back to normalized RGB.
#[inline]
fn ycbcr_to_rgb(ycc: [f64; 3]) -> [f64; 3] {
    let y = ycc[0];
    let cb = ycc[1];
    let cr = ycc[2];
    let r = (y + 1.402 * cr).clamp(0.0, 1.0);
    let g = (y - 0.344136 * cb - 0.714136 * cr).clamp(0.0, 1.0);
    let b = (y + 1.772 * cb).clamp(0.0, 1.0);
    [r, g, b]
}

/// Luminance-compensated chromatic skin probability in `[0.0, 1.0]`.
///
/// Covers light, medium, olive, brown, and deep skin tones across warm and
/// daylight illumination while assigning near-zero score to sky blue, foliage
/// green, neutral gray, pure white/black, and oversaturated synthetic hues.
#[inline]
fn skin_likelihood(rgb: [f64; 3]) -> f64 {
    let [y, cb, cr] = rgb_to_ycbcr(rgb);
    let y8 = y * 255.0;
    let cb8 = (cb + 0.5) * 255.0;
    let cr8 = (cr + 0.5) * 255.0;

    // Exclude near-black shadows and clipped pure white highlights.
    if y8 < 18.0 || y8 > 250.0 {
        return 0.0;
    }

    // Luminance-compensated center & spread (Hsu et al. ellipsoid model).
    let (cb_center, cb_spread, cr_center, cr_spread) = if y8 < 125.0 {
        let t = (125.0 - y8) / 125.0;
        (
            106.0 + 10.0 * t,
            24.0 - 4.0 * t,
            152.0 - 12.0 * t,
            21.0 - 3.0 * t,
        )
    } else if y8 > 195.0 {
        let t = (y8 - 195.0) / 60.0;
        (
            106.0 + 11.0 * t,
            24.0 - 5.0 * t,
            152.0 - 14.0 * t,
            21.0 - 4.0 * t,
        )
    } else {
        (106.0, 24.0, 152.0, 21.0)
    };

    // Require genuine warm chromaticity (reject achromatic gray walls/shadows).
    let chroma_sq = (cb8 - 128.0) * (cb8 - 128.0) + (cr8 - 128.0) * (cr8 - 128.0);
    if chroma_sq < 36.0 {
        return 0.0;
    }

    let dcb = (cb8 - cb_center) / cb_spread.max(8.0);
    let dcr = (cr8 - cr_center) / cr_spread.max(8.0);
    let dist_sq = dcb * dcb + dcr * dcr;
    if dist_sq > 6.0 {
        return 0.0;
    }
    let mut score = (-0.5 * dist_sq).exp();

    // Soft warm-hue guard: skin has R >= B and R not much darker than G.
    if rgb[0] < rgb[2] * 0.96 || rgb[0] < rgb[1] * 0.90 {
        score *= 0.25;
    }
    // Reject overly saturated magenta/neon red.
    if cr8 > 186.0 || cb8 < 68.0 {
        score *= 0.25;
    }
    score.clamp(0.0, 1.0)
}

// ============================================================================
// Pure-Rust Multi-Scale Local Face Detector
// ============================================================================

/// Summed-area tables (integral images) on the detection analysis grid.
struct IntegralGrid {
    width: usize,
    height: usize,
    scale_x: f64,
    scale_y: f64,
    grayscale: bool,
    sat_y: WorkBuffer<f64>,
    sat_y2: WorkBuffer<f64>,
    sat_skin: WorkBuffer<f64>,
    sat_gx: WorkBuffer<f64>,
    sat_gy: WorkBuffer<f64>,
}

impl IntegralGrid {
    fn build<P: PixelPlane>(plane: &P, policy: &BudgetPolicy) -> R<Self> {
        let src_w = plane.width();
        let src_h = plane.height();
        let longest = src_w.max(src_h).max(1);
        let (gw, gh) = if longest > MAX_DETECT_EDGE {
            let ratio = MAX_DETECT_EDGE as f64 / longest as f64;
            (
                ((src_w as f64 * ratio).round() as usize).max(16),
                ((src_h as f64 * ratio).round() as usize).max(16),
            )
        } else {
            (src_w, src_h)
        };
        let scale_x = src_w as f64 / gw as f64;
        let scale_y = src_h as f64 / gh as f64;

        let pixels = gw
            .checked_mul(gh)
            .ok_or("Face detector grid dimensions overflow")?;
        let mut y_buf = WorkBuffer::<f64>::zeroed(pixels, policy, "detector luma grid")?;
        let mut skin_buf = WorkBuffer::<f64>::zeroed(pixels, policy, "detector skin grid")?;
        let mut chroma_sum = 0.0f64;

        for gy in 0..gh {
            let sy = (((gy as f64 + 0.5) * scale_y) as usize).min(src_h - 1);
            for gx in 0..gw {
                let sx = (((gx as f64 + 0.5) * scale_x) as usize).min(src_w - 1);
                let rgb = plane.read_rgb(sx, sy);
                let [y, cb, cr] = rgb_to_ycbcr(rgb);
                let idx = gy * gw + gx;
                y_buf.data[idx] = y;
                skin_buf.data[idx] = skin_likelihood(rgb);
                chroma_sum += (cb.abs() + cr.abs()) * 255.0;
            }
        }
        let mean_chroma = chroma_sum / (pixels.max(1) as f64);
        let grayscale = mean_chroma < 4.5;

        let stride = gw + 1;
        let sat_len = stride
            .checked_mul(gh + 1)
            .ok_or("Face detector integral image dimensions overflow")?;
        let mut sat_y = WorkBuffer::<f64>::zeroed(sat_len, policy, "integral luma")?;
        let mut sat_y2 = WorkBuffer::<f64>::zeroed(sat_len, policy, "integral luma squared")?;
        let mut sat_skin = WorkBuffer::<f64>::zeroed(sat_len, policy, "integral skin")?;
        let mut sat_gx = WorkBuffer::<f64>::zeroed(sat_len, policy, "integral grad-x")?;
        let mut sat_gy = WorkBuffer::<f64>::zeroed(sat_len, policy, "integral grad-y")?;

        for gy in 0..gh {
            let mut row_y = 0.0;
            let mut row_y2 = 0.0;
            let mut row_s = 0.0;
            let mut row_gx = 0.0;
            let mut row_gy = 0.0;
            let ym1 = gy.saturating_sub(1);
            let yp1 = (gy + 1).min(gh - 1);
            for gx in 0..gw {
                let xm1 = gx.saturating_sub(1);
                let xp1 = (gx + 1).min(gw - 1);
                let idx = gy * gw + gx;
                let yv = y_buf.data[idx];
                let sv = skin_buf.data[idx];
                let gx_v = (y_buf.data[gy * gw + xp1] - y_buf.data[gy * gw + xm1]).abs();
                let gy_v = (y_buf.data[yp1 * gw + gx] - y_buf.data[ym1 * gw + gx]).abs();

                row_y += yv;
                row_y2 += yv * yv;
                row_s += sv;
                row_gx += gx_v;
                row_gy += gy_v;

                let dst = (gy + 1) * stride + (gx + 1);
                let above = gy * stride + (gx + 1);
                sat_y.data[dst] = sat_y.data[above] + row_y;
                sat_y2.data[dst] = sat_y2.data[above] + row_y2;
                sat_skin.data[dst] = sat_skin.data[above] + row_s;
                sat_gx.data[dst] = sat_gx.data[above] + row_gx;
                sat_gy.data[dst] = sat_gy.data[above] + row_gy;
            }
        }

        Ok(Self {
            width: gw,
            height: gh,
            scale_x,
            scale_y,
            grayscale,
            sat_y,
            sat_y2,
            sat_skin,
            sat_gx,
            sat_gy,
        })
    }

    #[inline]
    fn rect_mean(&self, sat: &[f64], x0: usize, y0: usize, x1: usize, y1: usize) -> f64 {
        let x0 = x0.min(self.width);
        let x1 = x1.min(self.width);
        let y0 = y0.min(self.height);
        let y1 = y1.min(self.height);
        if x1 <= x0 || y1 <= y0 {
            return 0.0;
        }
        let stride = self.width + 1;
        let sum = sat[y1 * stride + x1] - sat[y0 * stride + x1] - sat[y1 * stride + x0]
            + sat[y0 * stride + x0];
        sum / ((x1 - x0) * (y1 - y0)) as f64
    }

    #[inline]
    fn sub_mean(&self, sat: &[f64], bx: usize, by: usize, bw: usize, bh: usize, rx0: f64, ry0: f64, rx1: f64, ry1: f64) -> f64 {
        let x0 = bx + ((bw as f64) * rx0).floor() as usize;
        let y0 = by + ((bh as f64) * ry0).floor() as usize;
        let x1 = (bx + ((bw as f64) * rx1).ceil() as usize).max(x0 + 1);
        let y1 = (by + ((bh as f64) * ry1).ceil() as usize).max(y0 + 1);
        self.rect_mean(sat, x0, y0, x1, y1)
    }

    /// Evaluate local facial structure + photometric likelihood for one candidate box.
    fn score_window(&self, bx: usize, by: usize, bw: usize, bh: usize) -> f64 {
        if bw < 8 || bh < 8 || bx + bw > self.width || by + bh > self.height {
            return 0.0;
        }

        // 1. Skin likelihood inside central face oval, forehead, cheeks, and chin (in color mode).
        let skin_center = self.sub_mean(&self.sat_skin.data, bx, by, bw, bh, 0.16, 0.12, 0.84, 0.88);
        let skin_core = self.sub_mean(&self.sat_skin.data, bx, by, bw, bh, 0.22, 0.44, 0.78, 0.64);
        let skin_forehead = self.sub_mean(&self.sat_skin.data, bx, by, bw, bh, 0.25, 0.06, 0.75, 0.22);
        let skin_bridge = self.sub_mean(&self.sat_skin.data, bx, by, bw, bh, 0.42, 0.25, 0.58, 0.46);
        let skin_chin = self.sub_mean(&self.sat_skin.data, bx, by, bw, bh, 0.30, 0.82, 0.70, 0.95);
        if !self.grayscale {
            if skin_center < 0.32
                || skin_core < 0.42
                || skin_forehead < 0.30
                || skin_bridge < 0.35
                || skin_chin < 0.25
            {
                return 0.0;
            }
            // Reject tiny sub-patches embedded completely inside a much larger skin region
            // (e.g. nostrils/lips mistaken for a miniature face inside cheeks).
            let pad_x = (bw / 4).max(2);
            let pad_y = (bh / 4).max(2);
            let ext_left = if bx >= pad_x {
                self.rect_mean(&self.sat_skin.data, bx - pad_x, by + bh / 4, bx, by + (bh * 3) / 4)
            } else {
                0.0
            };
            let ext_right = if bx + bw + pad_x <= self.width {
                self.rect_mean(
                    &self.sat_skin.data,
                    bx + bw,
                    by + bh / 4,
                    bx + bw + pad_x,
                    by + (bh * 3) / 4,
                )
            } else {
                0.0
            };
            let ext_top = if by >= pad_y {
                self.rect_mean(&self.sat_skin.data, bx + bw / 4, by - pad_y, bx + (bw * 3) / 4, by)
            } else {
                0.0
            };
            if ext_top > 0.50 && ext_left > 0.50 && ext_right > 0.50 {
                return 0.0;
            }
            // Also reject boxes that clip only half a face vertically (skin continues heavily above AND below).
            let ext_bot = if by + bh + pad_y <= self.height {
                self.rect_mean(
                    &self.sat_skin.data,
                    bx + bw / 4,
                    by + bh,
                    bx + (bw * 3) / 4,
                    by + bh + pad_y,
                )
            } else {
                0.0
            };
            if ext_top > 0.55 && ext_bot > 0.55 {
                return 0.0;
            }
        }

        // 2. Luminance statistics and variance sanity check.
        let mean_y = self.rect_mean(&self.sat_y.data, bx, by, bx + bw, by + bh);
        let mean_y2 = self.rect_mean(&self.sat_y2.data, bx, by, bx + bw, by + bh);
        let var_y = (mean_y2 - mean_y * mean_y).max(0.0);
        let std_y = var_y.sqrt();
        // Flat regions have no facial structure.
        if std_y < 0.022 {
            return 0.0;
        }
        let norm = std_y.max(0.065);

        // 3. Eye-band vs forehead & upper cheeks photometric structure.
        let forehead = self.sub_mean(&self.sat_y.data, bx, by, bw, bh, 0.22, 0.07, 0.78, 0.22);
        let eye_band = self.sub_mean(&self.sat_y.data, bx, by, bw, bh, 0.14, 0.25, 0.86, 0.43);
        let cheeks = self.sub_mean(&self.sat_y.data, bx, by, bw, bh, 0.18, 0.46, 0.82, 0.62);
        let forehead_drop = (forehead - eye_band) / norm;
        let cheek_drop = (cheeks - eye_band) / norm;
        if forehead_drop < -0.15 && cheek_drop < 0.05 {
            return 0.0;
        }
        let s_eye_band = ((forehead_drop.max(0.0) * 0.45 + cheek_drop.max(0.0) * 0.55) / 0.55)
            .clamp(0.0, 1.0);

        // 4. Bilateral eye pair + brighter nose bridge between eyes.
        let left_eye = self.sub_mean(&self.sat_y.data, bx, by, bw, bh, 0.16, 0.26, 0.41, 0.43);
        let bridge = self.sub_mean(&self.sat_y.data, bx, by, bw, bh, 0.42, 0.25, 0.58, 0.46);
        let right_eye = self.sub_mean(&self.sat_y.data, bx, by, bw, bh, 0.59, 0.26, 0.84, 0.43);
        let left_drop = (bridge - left_eye) / norm;
        let right_drop = (bridge - right_eye) / norm;
        if left_drop < 0.04 || right_drop < 0.04 {
            return 0.0;
        }
        let min_eye_drop = left_drop.min(right_drop);
        let eye_balance = 1.0 - ((left_eye - right_eye).abs() / (norm * 1.1)).clamp(0.0, 1.0);
        let eye_gy = 0.5
            * (self.sub_mean(&self.sat_gy.data, bx, by, bw, bh, 0.16, 0.24, 0.41, 0.44)
                + self.sub_mean(&self.sat_gy.data, bx, by, bw, bh, 0.59, 0.24, 0.84, 0.44));
        let box_gy = self.rect_mean(&self.sat_gy.data, bx, by, bx + bw, by + bh).max(1e-4);
        let eye_edge_ratio = (eye_gy / box_gy).clamp(0.0, 2.5) / 1.4;
        let s_eye_pair = ((min_eye_drop / 0.40).clamp(0.0, 1.0) * 0.50
            + eye_balance * 0.28
            + eye_edge_ratio.clamp(0.0, 1.0) * 0.22)
            .clamp(0.0, 1.0);
        if s_eye_pair < 0.22 {
            return 0.0;
        }

        // 5. Mouth / lower-face structure (darker lip line vs philtrum/chin).
        let philtrum = self.sub_mean(&self.sat_y.data, bx, by, bw, bh, 0.28, 0.55, 0.72, 0.66);
        let mouth = self.sub_mean(&self.sat_y.data, bx, by, bw, bh, 0.26, 0.67, 0.74, 0.83);
        let chin = self.sub_mean(&self.sat_y.data, bx, by, bw, bh, 0.30, 0.84, 0.70, 0.94);
        let mouth_drop = ((philtrum - mouth).max(0.0) * 0.60 + (chin - mouth).max(0.0) * 0.40) / norm;
        let mouth_gy = self.sub_mean(&self.sat_gy.data, bx, by, bw, bh, 0.26, 0.66, 0.74, 0.84);
        let mouth_edge = (mouth_gy / box_gy).clamp(0.0, 2.0) / 1.2;
        let s_mouth = ((mouth_drop / 0.35).clamp(0.0, 1.0) * 0.65
            + mouth_edge.clamp(0.0, 1.0) * 0.35)
            .clamp(0.0, 1.0);

        // 6. Left-right bilateral symmetry over a 6x5 interior grid.
        let mut sym_err = 0.0f64;
        let mut sym_count = 0.0f64;
        for row in 0..5 {
            let ry0 = 0.12 + row as f64 * 0.16;
            let ry1 = ry0 + 0.16;
            for col in 0..3 {
                let lx0 = 0.10 + col as f64 * (0.40 / 3.0);
                let lx1 = lx0 + (0.40 / 3.0);
                let rx1 = 1.0 - lx0;
                let rx0 = 1.0 - lx1;
                let ly = self.sub_mean(&self.sat_y.data, bx, by, bw, bh, lx0, ry0, lx1, ry1);
                let ry = self.sub_mean(&self.sat_y.data, bx, by, bw, bh, rx0, ry0, rx1, ry1);
                sym_err += (ly - ry).abs();
                sym_count += 1.0;
            }
        }
        let s_sym = (1.0 - (sym_err / sym_count) / (norm * 0.95)).clamp(0.0, 1.0);
        if s_sym < 0.35 {
            return 0.0;
        }

        // 7. Reject uniform high-frequency repetitive clutter (checkerboards/static)
        // where cheek interiors have as much edge chaos as the eye/mouth bands.
        let cheek_grad = 0.5
            * (self.sub_mean(&self.sat_gx.data, bx, by, bw, bh, 0.15, 0.48, 0.36, 0.65)
                + self.sub_mean(&self.sat_gx.data, bx, by, bw, bh, 0.64, 0.48, 0.85, 0.65));
        let eye_grad = 0.5
            * (self.sub_mean(&self.sat_gx.data, bx, by, bw, bh, 0.16, 0.25, 0.41, 0.43)
                + self.sub_mean(&self.sat_gx.data, bx, by, bw, bh, 0.59, 0.25, 0.84, 0.43))
            + eye_gy;
        let s_focus = if eye_grad > cheek_grad * 1.15 {
            1.0
        } else {
            (eye_grad / (cheek_grad * 1.15 + 1e-4)).clamp(0.0, 1.0)
        };

        // 8. Oval boundary contrast (corners typically contain hair/background).
        let corner_skin = 0.25
            * (self.sub_mean(&self.sat_skin.data, bx, by, bw, bh, 0.0, 0.0, 0.18, 0.18)
                + self.sub_mean(&self.sat_skin.data, bx, by, bw, bh, 0.82, 0.0, 1.0, 0.18)
                + self.sub_mean(&self.sat_skin.data, bx, by, bw, bh, 0.0, 0.82, 0.18, 1.0)
                + self.sub_mean(&self.sat_skin.data, bx, by, bw, bh, 0.82, 0.82, 1.0, 1.0));
        let corner_y = 0.5
            * (self.sub_mean(&self.sat_y.data, bx, by, bw, bh, 0.0, 0.0, 0.18, 0.18)
                + self.sub_mean(&self.sat_y.data, bx, by, bw, bh, 0.82, 0.0, 1.0, 0.18));

        let structure = s_eye_band * 0.24
            + s_eye_pair * 0.34
            + s_mouth * 0.18
            + s_sym * 0.16
            + s_focus * 0.08;

        if self.grayscale {
            let oval_contrast = ((forehead - corner_y).abs() / norm).clamp(0.0, 1.0);
            let combined = structure * 0.88 + oval_contrast * 0.12;
            if s_eye_band < 0.20 || s_mouth < 0.15 {
                return 0.0;
            }
            combined.clamp(0.0, 1.0)
        } else {
            let skin_fit = (skin_center * 0.35
                + skin_core * 0.30
                + skin_forehead * 0.20
                + skin_chin * 0.15)
                .clamp(0.0, 1.0);
            let oval_bonus = ((skin_core - corner_skin).max(0.0) / 0.55).clamp(0.0, 1.0);
            let combined = structure * 0.56 + skin_fit * 0.28 + oval_bonus * 0.16;
            // Geometric coupling prevents pure-skin blobs without eyes/mouth from passing.
            (combined * (0.35 + 0.65 * structure.sqrt())).clamp(0.0, 1.0)
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct RawCandidate {
    bounds: FaceBox,
    confidence: f64,
}

/// Multi-scale local face detector using multicore CPU across scales.
fn detect_faces_on_plane<P: PixelPlane>(
    plane: &P,
    settings: &Settings,
    policy: &BudgetPolicy,
) -> R<(Vec<RawCandidate>, usize, u64)> {
    let grid = IntegralGrid::build(plane, policy)?;
    let src_w = plane.width();
    let src_h = plane.height();
    let grid_bytes = (grid.sat_y.data.len() * 5 * std::mem::size_of::<f64>()) as u64;

    let min_dim = grid.width.min(grid.height);
    let min_w = ((settings.min_face_size as f64) / grid.scale_x)
        .round()
        .max(12.0) as usize;
    let max_w = ((min_dim as f64) * 0.92).floor() as usize;
    if min_w > max_w || grid.width < 12 || grid.height < 14 {
        return Ok((Vec::new(), 1, grid_bytes));
    }

    // Build geometric scale pyramid (aspect ratio 1.20 height/width).
    let mut scales: Vec<(usize, usize)> = Vec::new();
    let mut cur_w = min_w as f64;
    while (cur_w.round() as usize) <= max_w {
        let bw = cur_w.round() as usize;
        let bh = ((bw as f64) * 1.20).round() as usize;
        if bw <= grid.width && bh <= grid.height {
            if scales.last().copied() != Some((bw, bh)) {
                scales.push((bw, bh));
            }
        }
        cur_w *= 1.16;
    }
    if scales.is_empty() {
        return Ok((Vec::new(), 1, grid_bytes));
    }

    let threshold = settings.detection_threshold;
    let workers = effective_workers(scales.len(), settings.workers, policy);
    let mut raw_hits: Vec<RawCandidate> = Vec::new();

    if workers <= 1 || scales.len() == 1 {
        for &(bw, bh) in &scales {
            scan_scale(&grid, bw, bh, threshold, &mut raw_hits);
        }
    } else {
        let chunk_size = (scales.len() + workers - 1) / workers;
        let grid_ref = &grid;
        let mut per_worker: Vec<Vec<RawCandidate>> = Vec::with_capacity(workers);
        let mut worker_error: Option<String> = None;
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (idx, chunk) in scales.chunks(chunk_size).enumerate() {
                match std::thread::Builder::new().spawn_scoped(scope, move || {
                    let mut local = Vec::new();
                    for &(bw, bh) in chunk {
                        scan_scale(grid_ref, bw, bh, threshold, &mut local);
                    }
                    local
                }) {
                    Ok(h) => handles.push((idx, h)),
                    Err(err) => {
                        worker_error.get_or_insert_with(|| {
                            format!("Face detection worker {} could not start: {err}", idx + 1)
                        });
                        break;
                    }
                }
            }
            for (idx, h) in handles {
                match h.join() {
                    Ok(local) => per_worker.push(local),
                    Err(_) => {
                        worker_error.get_or_insert_with(|| {
                            format!("Face detection worker {} panicked", idx + 1)
                        });
                    }
                }
            }
        });
        if let Some(err) = worker_error {
            return Err(err);
        }
        for local in per_worker {
            raw_hits.extend(local);
        }
    }

    // Refine each coarse hit locally (+/- half step) for crisp alignment.
    for hit in &mut raw_hits {
        let step_x = (hit.bounds.width / 10).max(1);
        let step_y = (hit.bounds.height / 10).max(1);
        let mut best_b = hit.bounds;
        let mut best_s = hit.confidence;
        let y_min = hit.bounds.y.saturating_sub(step_y);
        let y_max = (hit.bounds.y + step_y).min(grid.height - hit.bounds.height);
        let x_min = hit.bounds.x.saturating_sub(step_x);
        let x_max = (hit.bounds.x + step_x).min(grid.width - hit.bounds.width);
        let sub_step = (step_x / 2).max(1);
        let mut y = y_min;
        while y <= y_max {
            let mut x = x_min;
            while x <= x_max {
                let s = grid.score_window(x, y, hit.bounds.width, hit.bounds.height);
                if s > best_s {
                    best_s = s;
                    best_b = FaceBox {
                        x,
                        y,
                        width: hit.bounds.width,
                        height: hit.bounds.height,
                    };
                }
                x += sub_step;
            }
            y += sub_step;
        }
        hit.bounds = best_b;
        hit.confidence = best_s;
    }

    // Deterministic sort: highest confidence first, tie-break by (y, x, width, height).
    raw_hits.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| a.bounds.y.cmp(&b.bounds.y))
            .then_with(|| a.bounds.x.cmp(&b.bounds.x))
            .then_with(|| a.bounds.width.cmp(&b.bounds.width))
            .then_with(|| a.bounds.height.cmp(&b.bounds.height))
    });

    // Non-maximum suppression (IoU >= 0.22, nested containment >= 0.45, or center inside existing box).
    let mut kept_grid: Vec<RawCandidate> = Vec::new();
    for cand in raw_hits {
        let (ccx, ccy) = cand.bounds.center();
        let suppressed = kept_grid.iter().any(|existing| {
            if existing.bounds.iou(&cand.bounds) >= 0.22 {
                return true;
            }
            let center_inside_existing = ccx >= existing.bounds.x as f64
                && ccx <= existing.bounds.right() as f64
                && ccy >= existing.bounds.y as f64
                && ccy <= existing.bounds.bottom() as f64;
            if center_inside_existing {
                return true;
            }
            let (ecx, ecy) = existing.bounds.center();
            let existing_inside_cand = ecx >= cand.bounds.x as f64
                && ecx <= cand.bounds.right() as f64
                && ecy >= cand.bounds.y as f64
                && ecy <= cand.bounds.bottom() as f64;
            if existing_inside_cand {
                return true;
            }
            let x0 = existing.bounds.x.max(cand.bounds.x);
            let y0 = existing.bounds.y.max(cand.bounds.y);
            let x1 = existing.bounds.right().min(cand.bounds.right());
            let y1 = existing.bounds.bottom().min(cand.bounds.bottom());
            if x1 > x0 && y1 > y0 {
                let inter = ((x1 - x0) * (y1 - y0)) as f64;
                let smaller = existing.bounds.area().min(cand.bounds.area()).max(1) as f64;
                if inter / smaller >= 0.30 {
                    return true;
                }
            }
            false
        });
        if !suppressed {
            kept_grid.push(cand);
        }
    }

    // Map back to full-resolution frame coordinates and apply optional max_faces.
    if settings.max_faces > 0 && kept_grid.len() > settings.max_faces as usize {
        kept_grid.truncate(settings.max_faces as usize);
    }
    let mut full: Vec<RawCandidate> = kept_grid
        .into_iter()
        .filter_map(|c| {
            let fx = (c.bounds.x as f64 * grid.scale_x).round() as usize;
            let fy = (c.bounds.y as f64 * grid.scale_y).round() as usize;
            let fw = (c.bounds.width as f64 * grid.scale_x).round() as usize;
            let fh = (c.bounds.height as f64 * grid.scale_y).round() as usize;
            FaceBox {
                x: fx,
                y: fy,
                width: fw,
                height: fh,
            }
            .clamp_to_frame(src_w, src_h)
            .map(|bounds| RawCandidate {
                bounds,
                confidence: c.confidence,
            })
        })
        .collect();

    // Sort kept faces in reading order (left-to-right, then top-to-bottom)
    // so ephemeral region IDs 1, 2, ... are immediately intuitive to users.
    full.sort_by(|a, b| {
        let row_a = a.bounds.y / a.bounds.height.max(1);
        let row_b = b.bounds.y / b.bounds.height.max(1);
        row_a
            .cmp(&row_b)
            .then_with(|| a.bounds.x.cmp(&b.bounds.x))
            .then_with(|| a.bounds.y.cmp(&b.bounds.y))
    });

    Ok((full, workers, grid_bytes))
}

fn scan_scale(
    grid: &IntegralGrid,
    bw: usize,
    bh: usize,
    threshold: f64,
    out: &mut Vec<RawCandidate>,
) {
    let step_x = (bw / 8).max(2);
    let step_y = (bh / 8).max(2);
    let max_x = grid.width.saturating_sub(bw);
    let max_y = grid.height.saturating_sub(bh);
    let mut y = 0usize;
    while y <= max_y {
        let mut x = 0usize;
        while x <= max_x {
            let score = grid.score_window(x, y, bw, bh);
            if score >= threshold {
                out.push(RawCandidate {
                    bounds: FaceBox {
                        x,
                        y,
                        width: bw,
                        height: bh,
                    },
                    confidence: score,
                });
            }
            x += step_x;
        }
        y += step_y;
    }
}

// ============================================================================
// Multi-Frame Video Face Tracker (Zero Flicker, Strictly Ephemeral)
// ============================================================================

/// Restored RGB patch cached from the previous frame for temporal anti-flicker.
struct TrackPatch {
    width: usize,
    height: usize,
    rgb: WorkBuffer<[f64; 3]>,
}

struct TrackState {
    track_id: u32,
    cx: f64,
    cy: f64,
    w: f64,
    h: f64,
    vx: f64,
    vy: f64,
    confidence: f64,
    missed_frames: u32,
    prev_patch: Option<TrackPatch>,
}

impl TrackState {
    fn to_box(&self, frame_w: usize, frame_h: usize) -> Option<FaceBox> {
        let x = (self.cx - self.w * 0.5).round().max(0.0) as usize;
        let y = (self.cy - self.h * 0.5).round().max(0.0) as usize;
        let w = self.w.round().max(4.0) as usize;
        let h = self.h.round().max(4.0) as usize;
        FaceBox {
            x,
            y,
            width: w,
            height: h,
        }
        .clamp_to_frame(frame_w, frame_h)
    }
}

/// Ephemeral per-run face tracker for multi-frame video consistency.
///
/// Holds no facial identity or biometric embeddings and is dropped immediately
/// when the operation completes.
#[derive(Default)]
pub struct FaceTracker {
    next_track_id: u32,
    tracks: Vec<TrackState>,
}

impl FaceTracker {
    pub fn new() -> Self {
        Self {
            next_track_id: 1,
            tracks: Vec::new(),
        }
    }

    pub fn unique_tracks(&self) -> u32 {
        self.next_track_id.saturating_sub(1)
    }

    /// Match frame detections to existing tracks, smooth bounding boxes, and
    /// coast briefly missed tracks so face masks do not flicker across frames.
    fn update(
        &mut self,
        detections: &[RawCandidate],
        frame_w: usize,
        frame_h: usize,
        temporal_smoothing: f64,
    ) -> Vec<(u32, FaceBox, f64)> {
        // Compute all valid (track_idx, det_idx, score) pairs and match greedily.
        let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
        for (ti, tr) in self.tracks.iter().enumerate() {
            let pred_cx = tr.cx + tr.vx * 0.5;
            let pred_cy = tr.cy + tr.vy * 0.5;
            let pred_box = FaceBox {
                x: (pred_cx - tr.w * 0.5).round().max(0.0) as usize,
                y: (pred_cy - tr.h * 0.5).round().max(0.0) as usize,
                width: tr.w.round().max(4.0) as usize,
                height: tr.h.round().max(4.0) as usize,
            };
            for (di, det) in detections.iter().enumerate() {
                let iou = pred_box.iou(&det.bounds);
                let (dcx, dcy) = det.bounds.center();
                let diag = tr.w.hypot(tr.h).max(1.0);
                let norm_dist = (dcx - pred_cx).hypot(dcy - pred_cy) / diag;
                if iou >= 0.20 || norm_dist <= 0.45 {
                    let match_score = iou + (1.0 - norm_dist).max(0.0) * 0.5;
                    pairs.push((ti, di, match_score));
                }
            }
        }
        pairs.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });

        let mut track_matched = vec![false; self.tracks.len()];
        let mut det_matched = vec![false; detections.len()];
        let alpha = (1.0 - temporal_smoothing * 0.65).clamp(0.25, 1.0);
        let size_alpha = (1.0 - temporal_smoothing * 0.78).clamp(0.18, 1.0);

        for (ti, di, _) in pairs {
            if track_matched[ti] || det_matched[di] {
                continue;
            }
            track_matched[ti] = true;
            det_matched[di] = true;
            let tr = &mut self.tracks[ti];
            let det = detections[di];
            let (dcx, dcy) = det.bounds.center();
            let new_vx = dcx - tr.cx;
            let new_vy = dcy - tr.cy;
            // Adaptive smoothing: track fast motion responsively, smooth small jitter.
            let motion = new_vx.hypot(new_vy) / tr.w.max(1.0);
            let dyn_alpha = (alpha + motion * 1.2).clamp(alpha, 0.92);
            tr.vx = tr.vx * 0.5 + new_vx * 0.5;
            tr.vy = tr.vy * 0.5 + new_vy * 0.5;
            tr.cx = tr.cx * (1.0 - dyn_alpha) + dcx * dyn_alpha;
            tr.cy = tr.cy * (1.0 - dyn_alpha) + dcy * dyn_alpha;
            tr.w = tr.w * (1.0 - size_alpha) + det.bounds.width as f64 * size_alpha;
            tr.h = tr.h * (1.0 - size_alpha) + det.bounds.height as f64 * size_alpha;
            tr.confidence = tr.confidence * 0.35 + det.confidence * 0.65;
            tr.missed_frames = 0;
        }

        // Coast unmatched tracks briefly (up to 2 frames) when temporal smoothing is enabled.
        let max_coast = if temporal_smoothing >= 0.25 { 2 } else { 0 };
        for (ti, tr) in self.tracks.iter_mut().enumerate() {
            if !track_matched[ti] {
                tr.missed_frames += 1;
                tr.cx += tr.vx * 0.5;
                tr.cy += tr.vy * 0.5;
                tr.vx *= 0.6;
                tr.vy *= 0.6;
                tr.confidence *= 0.80;
            }
        }
        self.tracks.retain(|tr| tr.missed_frames <= max_coast);

        // Spawn new tracks for unmatched detections.
        for (di, det) in detections.iter().enumerate() {
            if det_matched[di] {
                continue;
            }
            let (dcx, dcy) = det.bounds.center();
            let id = self.next_track_id;
            self.next_track_id = self.next_track_id.saturating_add(1);
            self.tracks.push(TrackState {
                track_id: id,
                cx: dcx,
                cy: dcy,
                w: det.bounds.width as f64,
                h: det.bounds.height as f64,
                vx: 0.0,
                vy: 0.0,
                confidence: det.confidence,
                missed_frames: 0,
                prev_patch: None,
            });
        }

        let mut active: Vec<(u32, FaceBox, f64)> = self
            .tracks
            .iter()
            .filter_map(|tr| {
                let b = tr.to_box(frame_w, frame_h)?;
                Some((tr.track_id, b, tr.confidence))
            })
            .collect();
        active.sort_by_key(|(id, _, _)| *id);
        active
    }

    fn get_patch(&self, track_id: u32) -> Option<&TrackPatch> {
        self.tracks
            .iter()
            .find(|t| t.track_id == track_id)
            .and_then(|t| t.prev_patch.as_ref())
    }

    fn store_patch(&mut self, track_id: u32, patch: TrackPatch) {
        if let Some(tr) = self.tracks.iter_mut().find(|t| t.track_id == track_id) {
            tr.prev_patch = Some(patch);
        }
    }
}

// ============================================================================
// Face Quality Measurement & Multi-Stage Restoration Engine
// ============================================================================

/// Measure local noise sigma, 8x8 macroblock boundary discontinuity, and
/// Laplacian sharpness over an RGB patch aligned at `(origin_x, origin_y)`.
fn measure_patch_quality(
    rgb: &[[f64; 3]],
    w: usize,
    h: usize,
    origin_x: usize,
    origin_y: usize,
) -> FaceQualityMetrics {
    if w < 5 || h < 5 {
        return FaceQualityMetrics::default();
    }
    let y_at = |x: usize, y: usize| -> f64 {
        let p = rgb[y * w + x];
        0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
    };

    // Robust noise estimate via Immerkaer 3x3 fast noise Laplacian (MAD).
    let mut lap_vals: Vec<f64> = Vec::with_capacity((w - 2) * (h - 2));
    let mut sharp_sum = 0.0f64;
    let mut sharp_count = 0.0f64;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let c = y_at(x, y);
            let n = y_at(x, y - 1);
            let s = y_at(x, y + 1);
            let e = y_at(x + 1, y);
            let wv = y_at(x - 1, y);
            let nw = y_at(x - 1, y - 1);
            let ne = y_at(x + 1, y - 1);
            let sw = y_at(x - 1, y + 1);
            let se = y_at(x + 1, y + 1);
            let immer = (4.0 * c - 2.0 * (n + s + e + wv) + (nw + ne + sw + se)).abs();
            lap_vals.push(immer);
            let grad = (e - wv).abs() + (s - n).abs();
            sharp_sum += grad;
            sharp_count += 1.0;
        }
    }
    lap_vals.sort_by(|a, b| a.total_cmp(b));
    let median = lap_vals.get(lap_vals.len() / 2).copied().unwrap_or(0.0);
    // Immerkaer scale factor: median(|L|) / (0.6745 * 6) ~ noise_sigma.
    let noise_sigma = median / (0.6745 * 6.0);
    let sharpness = if sharp_count > 0.0 {
        sharp_sum / sharp_count
    } else {
        0.0
    };

    // 8x8 macroblock boundary discontinuity ratio vs interior step differences.
    let mut boundary_sum = 0.0f64;
    let mut boundary_n = 0.0f64;
    let mut interior_sum = 0.0f64;
    let mut interior_n = 0.0f64;
    for y in 1..h - 1 {
        let fy = origin_y + y;
        let is_hb = fy % 8 == 0;
        for x in 1..w - 1 {
            let fx = origin_x + x;
            let is_vb = fx % 8 == 0;
            let dx = (y_at(x, y) - y_at(x - 1, y)).abs();
            let dy = (y_at(x, y) - y_at(x, y - 1)).abs();
            if is_vb {
                boundary_sum += dx;
                boundary_n += 1.0;
            } else {
                interior_sum += dx;
                interior_n += 1.0;
            }
            if is_hb {
                boundary_sum += dy;
                boundary_n += 1.0;
            } else {
                interior_sum += dy;
                interior_n += 1.0;
            }
        }
    }
    let b_mean = if boundary_n > 0.0 {
        boundary_sum / boundary_n
    } else {
        0.0
    };
    let i_mean = if interior_n > 0.0 {
        interior_sum / interior_n
    } else {
        0.0
    };
    let blockiness = (b_mean - i_mean).max(0.0);

    FaceQualityMetrics {
        noise_sigma,
        blockiness,
        sharpness,
    }
}

/// Repair isolated 1-pixel impulse / dust / damaged-pixel spikes while leaving
/// real facial edges and eye catchlights untouched.
fn repair_impulse_outliers(
    src: &[[f64; 3]],
    dst: &mut [[f64; 3]],
    w: usize,
    h: usize,
    strength: f64,
) {
    dst.copy_from_slice(src);
    if w < 3 || h < 3 || strength <= 0.0 {
        return;
    }
    // Threshold above which a single-pixel spike deviating from ALL 8 neighbors
    // is treated as an isolated defect/speckle rather than a real feature.
    let spike_thresh = (0.24 - 0.12 * strength).clamp(0.10, 0.24);
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = y * w + x;
            let c = src[idx];
            let cy = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
            let mut nb_y = [0.0f64; 8];
            let mut nb_rgb = [[0.0f64; 3]; 8];
            let mut k = 0usize;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let p = src[(y as isize + dy) as usize * w + (x as isize + dx) as usize];
                    nb_rgb[k] = p;
                    nb_y[k] = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
                    k += 1;
                }
            }
            let min_nb = nb_y.iter().copied().fold(f64::INFINITY, f64::min);
            let max_nb = nb_y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let is_high_spike = cy > max_nb + spike_thresh;
            let is_low_spike = cy + spike_thresh < min_nb;
            if is_high_spike || is_low_spike {
                // Replace with component-wise median of the 8 neighbors.
                let mut repaired = [0.0f64; 3];
                for ch in 0..3 {
                    let mut vals = [
                        nb_rgb[0][ch],
                        nb_rgb[1][ch],
                        nb_rgb[2][ch],
                        nb_rgb[3][ch],
                        nb_rgb[4][ch],
                        nb_rgb[5][ch],
                        nb_rgb[6][ch],
                        nb_rgb[7][ch],
                    ];
                    vals.sort_by(|a, b| a.total_cmp(b));
                    repaired[ch] = 0.5 * (vals[3] + vals[4]);
                }
                for ch in 0..3 {
                    dst[idx][ch] = c[ch] * (1.0 - strength) + repaired[ch] * strength;
                }
            }
        }
    }
}

/// Directional edge-preserving macroblock boundary deblocker aligned to full-frame
/// 8x8 and 16x16 coding boundaries.
fn deblock_patch(
    buf: &mut [[f64; 3]],
    w: usize,
    h: usize,
    origin_x: usize,
    origin_y: usize,
    deblock_strength: f64,
    measured_blockiness: f64,
) {
    if deblock_strength <= 0.0 || w < 6 || h < 6 {
        return;
    }
    let alpha = (0.04 + 0.18 * deblock_strength + measured_blockiness * 1.5).clamp(0.03, 0.28);
    let beta = alpha * 0.45;
    let weight = (0.35 + 0.55 * deblock_strength).clamp(0.0, 0.90);

    // Horizontal pass across vertical 8-pixel boundaries (fx % 8 == 0).
    for y in 0..h {
        let row = y * w;
        for x in 2..w.saturating_sub(2) {
            let fx = origin_x + x;
            if fx % 8 != 0 {
                continue;
            }
            let boost = if fx % 16 == 0 { 1.15 } else { 1.0 };
            let a_eff = (alpha * boost).min(0.32);
            let p1 = buf[row + x - 2];
            let p0 = buf[row + x - 1];
            let q0 = buf[row + x];
            let q1 = buf[row + x + 1];
            let yp1 = 0.299 * p1[0] + 0.587 * p1[1] + 0.114 * p1[2];
            let yp0 = 0.299 * p0[0] + 0.587 * p0[1] + 0.114 * p0[2];
            let yq0 = 0.299 * q0[0] + 0.587 * q0[1] + 0.114 * q0[2];
            let yq1 = 0.299 * q1[0] + 0.587 * q1[1] + 0.114 * q1[2];
            // Only smooth when discontinuity is consistent with a block step,
            // not a strong true facial edge (like an iris or lip contour).
            if (yp0 - yq0).abs() < a_eff
                && (yp1 - yp0).abs() < beta
                && (yq1 - yq0).abs() < beta
            {
                for ch in 0..3 {
                    let delta = ((q0[ch] - p0[ch]) * 0.375
                        + (p1[ch] - q1[ch]) * 0.0625)
                        * weight;
                    buf[row + x - 1][ch] = (p0[ch] + delta).clamp(0.0, 1.0);
                    buf[row + x][ch] = (q0[ch] - delta).clamp(0.0, 1.0);
                    buf[row + x - 2][ch] = (p1[ch] + delta * 0.35).clamp(0.0, 1.0);
                    buf[row + x + 1][ch] = (q1[ch] - delta * 0.35).clamp(0.0, 1.0);
                }
            }
        }
    }

    // Vertical pass across horizontal 8-pixel boundaries (fy % 8 == 0).
    for y in 2..h.saturating_sub(2) {
        let fy = origin_y + y;
        if fy % 8 != 0 {
            continue;
        }
        let boost = if fy % 16 == 0 { 1.15 } else { 1.0 };
        let a_eff = (alpha * boost).min(0.32);
        for x in 0..w {
            let p1 = buf[(y - 2) * w + x];
            let p0 = buf[(y - 1) * w + x];
            let q0 = buf[y * w + x];
            let q1 = buf[(y + 1) * w + x];
            let yp1 = 0.299 * p1[0] + 0.587 * p1[1] + 0.114 * p1[2];
            let yp0 = 0.299 * p0[0] + 0.587 * p0[1] + 0.114 * p0[2];
            let yq0 = 0.299 * q0[0] + 0.587 * q0[1] + 0.114 * q0[2];
            let yq1 = 0.299 * q1[0] + 0.587 * q1[1] + 0.114 * q1[2];
            if (yp0 - yq0).abs() < a_eff
                && (yp1 - yp0).abs() < beta
                && (yq1 - yq0).abs() < beta
            {
                for ch in 0..3 {
                    let delta = ((q0[ch] - p0[ch]) * 0.375
                        + (p1[ch] - q1[ch]) * 0.0625)
                        * weight;
                    buf[(y - 1) * w + x][ch] = (p0[ch] + delta).clamp(0.0, 1.0);
                    buf[y * w + x][ch] = (q0[ch] - delta).clamp(0.0, 1.0);
                    buf[(y - 2) * w + x][ch] = (p1[ch] + delta * 0.35).clamp(0.0, 1.0);
                    buf[(y + 1) * w + x][ch] = (q1[ch] - delta * 0.35).clamp(0.0, 1.0);
                }
            }
        }
    }
}

/// Edge-preserving YCbCr bilateral denoiser parallelized across row bands.
fn bilateral_denoise_patch(
    src_ycc: &[[f64; 3]],
    dst_ycc: &mut [[f64; 3]],
    w: usize,
    h: usize,
    denoise_strength: f64,
    noise_sigma: f64,
    workers: usize,
) -> R<()> {
    if denoise_strength <= 0.0 || w == 0 || h == 0 {
        dst_ycc.copy_from_slice(src_ycc);
        return Ok(());
    }
    let radius: isize = if denoise_strength > 0.55 { 3 } else { 2 };
    let sigma_s = 1.25 + 1.35 * denoise_strength;
    let inv_2ss2 = 0.5 / (sigma_s * sigma_s);
    // Range sigma adapts to measured noise while preserving crisp eye/lip edges.
    let sigma_y = (0.025 + 0.10 * denoise_strength + noise_sigma * 1.25).clamp(0.02, 0.20);
    let sigma_c = (sigma_y * 1.75).clamp(0.05, 0.34);
    let inv_2sy2 = 0.5 / (sigma_y * sigma_y);
    let inv_2sc2 = 0.5 / (sigma_c * sigma_c);

    let filter_rows = |dst_band: &mut [[f64; 3]], y_start: usize, band_h: usize| {
        for ly in 0..band_h {
            let y = y_start + ly;
            for x in 0..w {
                let c = src_ycc[y * w + x];
                let mut sum_y = 0.0;
                let mut w_y = 0.0;
                let mut sum_cb = 0.0;
                let mut sum_cr = 0.0;
                let mut w_c = 0.0;
                for dy in -radius..=radius {
                    let ny = (y as isize + dy).clamp(0, (h - 1) as isize) as usize;
                    let dy2 = (dy * dy) as f64;
                    let row = ny * w;
                    for dx in -radius..=radius {
                        let nx = (x as isize + dx).clamp(0, (w - 1) as isize) as usize;
                        let p = src_ycc[row + nx];
                        let spatial = (-((dx * dx) as f64 + dy2) * inv_2ss2).exp();
                        let diff_y = p[0] - c[0];
                        let wy = spatial * (-(diff_y * diff_y) * inv_2sy2).exp();
                        sum_y += p[0] * wy;
                        w_y += wy;

                        let diff_c2 =
                            diff_y * diff_y * 0.5 + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
                        let wc = spatial * (-diff_c2 * inv_2sc2).exp();
                        sum_cb += p[1] * wc;
                        sum_cr += p[2] * wc;
                        w_c += wc;
                    }
                }
                let out_y = if w_y > 0.0 { sum_y / w_y } else { c[0] };
                let out_cb = if w_c > 0.0 { sum_cb / w_c } else { c[1] };
                let out_cr = if w_c > 0.0 { sum_cr / w_c } else { c[2] };
                dst_band[ly * w + x] = [
                    c[0] * (1.0 - denoise_strength) + out_y * denoise_strength,
                    c[1] * (1.0 - denoise_strength) + out_cb * denoise_strength,
                    c[2] * (1.0 - denoise_strength) + out_cr * denoise_strength,
                ];
            }
        }
    };

    let eff = workers.max(1).min(h);
    if eff == 1 {
        filter_rows(dst_ycc, 0, h);
    } else {
        let base = h / eff;
        let extra = h % eff;
        let mut bands = Vec::with_capacity(eff);
        let mut rest = dst_ycc;
        let mut top = 0usize;
        for idx in 0..eff {
            let rows = base + usize::from(idx < extra);
            let (head, tail) = rest.split_at_mut(rows * w);
            rest = tail;
            bands.push((head, top, rows));
            top += rows;
        }
        let mut worker_error: Option<String> = None;
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(bands.len());
            for (idx, (band, y_start, band_h)) in bands.into_iter().enumerate() {
                match std::thread::Builder::new().spawn_scoped(scope, move || {
                    filter_rows(band, y_start, band_h);
                }) {
                    Ok(h) => handles.push((idx, h)),
                    Err(err) => {
                        worker_error.get_or_insert_with(|| {
                            format!("Face recovery denoise worker {} could not start: {err}", idx + 1)
                        });
                        break;
                    }
                }
            }
            for (idx, h) in handles {
                if h.join().is_err() {
                    worker_error.get_or_insert_with(|| {
                        format!("Face recovery denoise worker {} panicked", idx + 1)
                    });
                }
            }
        });
        if let Some(err) = worker_error {
            return Err(err);
        }
    }
    Ok(())
}

/// Separable 3-tap Gaussian blur (`[0.25, 0.5, 0.25]`) on a scalar luminance plane.
fn blur3_scalar(src: &[f64], tmp: &mut [f64], dst: &mut [f64], w: usize, h: usize) {
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            tmp[row + x] = 0.25 * src[row + xm] + 0.50 * src[row + x] + 0.25 * src[row + xp];
        }
    }
    for y in 0..h {
        let ym = y.saturating_sub(1) * w;
        let yc = y * w;
        let yp = (y + 1).min(h - 1) * w;
        for x in 0..w {
            dst[yc + x] = 0.25 * tmp[ym + x] + 0.50 * tmp[yc + x] + 0.25 * tmp[yp + x];
        }
    }
}

/// Regularized iterative Richardson-Lucy luminance deconvolution + halo-clamped
/// facial detail restoration (boosts eyes/brows/mouth micro-detail cleanly
/// without amplifying noise or shifting skin tone).
fn restore_detail_luma(
    ycc: &mut [[f64; 3]],
    w: usize,
    h: usize,
    roi_box: FaceBox,
    origin_x: usize,
    origin_y: usize,
    landmarks: &FaceLandmarks,
    deblur_strength: f64,
    skin_preserve: f64,
    noise_sigma: f64,
    policy: &BudgetPolicy,
) -> R<()> {
    if deblur_strength <= 0.0 || w < 3 || h < 3 {
        return Ok(());
    }
    let n = w * h;
    let mut observed = WorkBuffer::<f64>::allocate(n, policy, "deblur observed luma")?;
    for p in ycc.iter() {
        observed.data.push(p[0].clamp(0.002, 1.0));
    }
    let mut estimate = WorkBuffer::<f64>::allocate(n, policy, "deblur estimate")?;
    estimate.data.extend_from_slice(&observed.data);
    let mut blurred = WorkBuffer::<f64>::zeroed(n, policy, "deblur blurred")?;
    let mut ratio = WorkBuffer::<f64>::zeroed(n, policy, "deblur ratio")?;
    let mut corr = WorkBuffer::<f64>::zeroed(n, policy, "deblur correction")?;
    let mut scratch = WorkBuffer::<f64>::zeroed(n, policy, "deblur scratch")?;

    // 2 to 4 damped Richardson-Lucy iterations with total-variation damping so
    // noise is suppressed while true blurred edges sharpen naturally.
    let iters = if deblur_strength > 0.65 {
        4
    } else if deblur_strength > 0.30 {
        3
    } else {
        2
    };
    let damping = 0.65 + 0.35 * skin_preserve;

    for _ in 0..iters {
        blur3_scalar(&estimate.data, &mut scratch.data, &mut blurred.data, w, h);
        for i in 0..n {
            ratio.data[i] = observed.data[i] / blurred.data[i].max(0.002);
        }
        blur3_scalar(&ratio.data, &mut scratch.data, &mut corr.data, w, h);
        for i in 0..n {
            let factor = 1.0 + (corr.data[i] - 1.0) * (0.55 / damping);
            estimate.data[i] = (estimate.data[i] * factor.clamp(0.75, 1.30)).clamp(0.0, 1.0);
        }
    }

    // Apply local landmark-weighted detail boost with strict 3x3 overshoot/undershoot
    // halo clamping so dark eyes/eyelashes and bright catchlights never ring.
    let in_box = |fx: usize, fy: usize, b: FaceBox| -> bool {
        fx >= b.x && fx < b.right() && fy >= b.y && fy < b.bottom()
    };

    for y in 0..h {
        let fy = origin_y + y;
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let fx = origin_x + x;
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let idx = y * w + x;
            let orig_y = ycc[idx][0];
            let rl_y = estimate.data[idx];

            // Compute 3x3 neighborhood bounds to prevent ringing halos.
            let mut n_min = orig_y;
            let mut n_max = orig_y;
            for ny in [ym, y, yp] {
                for nx in [xm, x, xp] {
                    let v = ycc[ny * w + nx][0];
                    if v < n_min {
                        n_min = v;
                    }
                    if v > n_max {
                        n_max = v;
                    }
                }
            }

            // Feature-aware weight: slightly stronger clarity in eyes, brows, nose,
            // and mouth; gentler on smooth cheek/forehead skin.
            let in_feature = in_box(fx, fy, landmarks.left_eye)
                || in_box(fx, fy, landmarks.right_eye)
                || in_box(fx, fy, landmarks.mouth)
                || in_box(fx, fy, landmarks.nose);
            let feature_mult = if in_feature {
                1.25
            } else if in_box(fx, fy, roi_box) {
                0.75 + 0.25 * (1.0 - skin_preserve)
            } else {
                0.5
            };

            let raw_delta = rl_y - orig_y;
            let coring = (noise_sigma * 0.75 * (0.5 + 0.5 * skin_preserve)).clamp(0.0, 0.035);
            let cored_delta = if raw_delta.abs() <= coring {
                0.0
            } else {
                raw_delta - raw_delta.signum() * coring
            };
            let delta = cored_delta * (deblur_strength * feature_mult).clamp(0.0, 1.35);
            let margin = (0.04 + 0.06 * deblur_strength) * (n_max - n_min + 0.02);
            let restored_y = (orig_y + delta)
                .clamp((n_min - margin).max(0.0), (n_max + margin).min(1.0));
            ycc[idx][0] = restored_y;
        }
    }
    Ok(())
}

/// Preserve original skin chromaticity balance and natural fine texture so faces
/// keep their authentic appearance instead of looking plastic or color-shifted.
fn preserve_appearance(
    original_rgb: &[[f64; 3]],
    restored_ycc: &mut [[f64; 3]],
    w: usize,
    h: usize,
    skin_preserve: f64,
) {
    if skin_preserve <= 0.0 || w * h == 0 {
        return;
    }
    // 1. Measure mean chromaticity drift on skin-like pixels and gently re-center.
    let mut orig_cb = 0.0;
    let mut orig_cr = 0.0;
    let mut rest_cb = 0.0;
    let mut rest_cr = 0.0;
    let mut w_sum = 0.0;
    for (orig, rest) in original_rgb.iter().zip(restored_ycc.iter()) {
        let sk = skin_likelihood(*orig);
        if sk > 0.15 {
            let oycc = rgb_to_ycbcr(*orig);
            orig_cb += oycc[1] * sk;
            orig_cr += oycc[2] * sk;
            rest_cb += rest[1] * sk;
            rest_cr += rest[2] * sk;
            w_sum += sk;
        }
    }
    let cb_shift = if w_sum > 1.0 {
        (orig_cb - rest_cb) / w_sum
    } else {
        0.0
    };
    let cr_shift = if w_sum > 1.0 {
        (orig_cr - rest_cr) / w_sum
    } else {
        0.0
    };

    // 2. Correct global skin chromaticity drift on skin-like pixels without
    // re-injecting per-pixel sensor chroma noise.
    for (orig, rest) in original_rgb.iter().zip(restored_ycc.iter_mut()) {
        let sk = skin_likelihood(*orig);
        rest[1] = (rest[1] + cb_shift * skin_preserve * sk).clamp(-0.5, 0.5);
        rest[2] = (rest[2] + cr_shift * skin_preserve * sk).clamp(-0.5, 0.5);
    }
}

/// Motion-gated temporal fusion between current restored patch and the tracked
/// previous-frame restored patch. Smooths frame-to-frame flicker on static skin
/// while instantly disengaging on blinking eyes or moving lips to avoid ghosting.
fn fuse_temporal_patch(
    current_rgb: &mut [[f64; 3]],
    w: usize,
    h: usize,
    prev: &TrackPatch,
    temporal_smoothing: f64,
) {
    if temporal_smoothing <= 0.0 || w == 0 || h == 0 || prev.width == 0 || prev.height == 0 {
        return;
    }
    let max_blend = (temporal_smoothing * 0.48).clamp(0.0, 0.48);
    let sigma_motion = 0.055;
    let inv_2sm2 = 0.5 / (sigma_motion * sigma_motion);

    for y in 0..h {
        let py_f = (y as f64 + 0.5) * (prev.height as f64 / h as f64) - 0.5;
        let py0 = (py_f.floor().max(0.0) as usize).min(prev.height - 1);
        let py1 = (py0 + 1).min(prev.height - 1);
        let fy = (py_f - py0 as f64).clamp(0.0, 1.0);
        for x in 0..w {
            let px_f = (x as f64 + 0.5) * (prev.width as f64 / w as f64) - 0.5;
            let px0 = (px_f.floor().max(0.0) as usize).min(prev.width - 1);
            let px1 = (px0 + 1).min(prev.width - 1);
            let fx = (px_f - px0 as f64).clamp(0.0, 1.0);

            let p00 = prev.rgb.data[py0 * prev.width + px0];
            let p10 = prev.rgb.data[py0 * prev.width + px1];
            let p01 = prev.rgb.data[py1 * prev.width + px0];
            let p11 = prev.rgb.data[py1 * prev.width + px1];
            let mut sampled = [0.0f64; 3];
            for ch in 0..3 {
                let top = p00[ch] * (1.0 - fx) + p10[ch] * fx;
                let bot = p01[ch] * (1.0 - fx) + p11[ch] * fx;
                sampled[ch] = top * (1.0 - fy) + bot * fy;
            }

            let cur = &mut current_rgb[y * w + x];
            let cy = 0.299 * cur[0] + 0.587 * cur[1] + 0.114 * cur[2];
            let py = 0.299 * sampled[0] + 0.587 * sampled[1] + 0.114 * sampled[2];
            let diff = cy - py;
            let gate = (-(diff * diff) * inv_2sm2).exp();
            let alpha = max_blend * gate;
            for ch in 0..3 {
                cur[ch] = (cur[ch] * (1.0 - alpha) + sampled[ch] * alpha).clamp(0.0, 1.0);
            }
        }
    }
}

/// Smooth raised-cosine elliptical mask weight in `[0.0, 1.0]`.
/// Strictly `0.0` outside the face ellipse so surrounding pixels are untouched.
#[inline]
fn elliptical_feather_mask(x: usize, y: usize, b: FaceBox, feather: f64) -> f64 {
    let cx = b.x as f64 + b.width as f64 * 0.5;
    let cy = b.y as f64 + b.height as f64 * 0.5;
    let rx = (b.width as f64 * 0.5).max(1.0);
    let ry = (b.height as f64 * 0.5).max(1.0);
    let dx = (x as f64 + 0.5 - cx) / rx;
    let dy = (y as f64 + 0.5 - cy) / ry;
    let r = dx.hypot(dy);
    if r >= 1.0 {
        return 0.0;
    }
    let f = feather.clamp(0.0, 0.5);
    let inner = (1.0 - f).max(0.0);
    if r <= inner || f <= 1e-6 {
        1.0
    } else {
        let t = ((r - inner) / f).clamp(0.0, 1.0);
        0.5 * (1.0 + (std::f64::consts::PI * t).cos())
    }
}

// ============================================================================
// Accelerator / Compute Receipt Builders (R4 / R16 / R20)
// ============================================================================

fn gpu_masked_by_env() -> bool {
    std::env::var_os("CUDA_VISIBLE_DEVICES")
        .is_some_and(|value| value.is_empty() || value == "-1")
}

fn discover_accelerators_snapshot() -> Vec<Value> {
    if gpu_masked_by_env() {
        return Vec::new();
    }
    let mut found = disc_os_ffi::accel::accelerators();
    found.sort_by(|a, b| {
        (a.device.kind.label(), &a.device.name, &a.device.path)
            .cmp(&(b.device.kind.label(), &b.device.name, &b.device.path))
    });
    found
        .iter()
        .map(|a| {
            json!({
                "kind": a.device.kind.label().to_ascii_lowercase(),
                "name": a.device.name,
                "path": a.device.path,
                "unified": a.unified,
                "compute": a.compute,
                "device_bytes": a.device_bytes,
            })
        })
        .collect()
}

fn build_execution_receipt(
    settings: &Settings,
    workers: usize,
    resident_bytes: u64,
    precision: &str,
    elapsed_us: u64,
    policy: &BudgetPolicy,
) -> ExecutionReceipt {
    let discovered = discover_accelerators_snapshot();
    let cpu_isa: Vec<String> = disc_os_ffi::simd_kernels::detected_cpu_isa()
        .into_iter()
        .map(str::to_owned)
        .collect();
    let use_simd = settings.accelerator != AcceleratorMode::Cpu && !cpu_isa.is_empty();
    let selected = if use_simd {
        format!("cpu_{}", cpu_isa[0].to_ascii_lowercase())
    } else {
        "cpu_scalar".to_owned()
    };
    let device_class = if use_simd {
        "cpu_vector".to_owned()
    } else {
        "cpu".to_owned()
    };
    let fallback = match settings.accelerator {
        AcceleratorMode::Gpu => Some((
            "gpu".to_owned(),
            if gpu_masked_by_env() {
                "GPU masked by CUDA_VISIBLE_DEVICES; running deterministic multicore CPU path"
                    .to_owned()
            } else {
                "No eligible GPU face-recovery kernel active; running deterministic multicore CPU path"
                    .to_owned()
            },
        )),
        AcceleratorMode::Npu => Some((
            "npu".to_owned(),
            "No eligible NPU face-recovery operator active; running deterministic multicore CPU path"
                .to_owned(),
        )),
        _ => None,
    };
    ExecutionReceipt {
        requested: settings.accelerator.key().to_owned(),
        selected,
        device_name: format!("Host CPU ({} cores)", policy.runtime_limits().cpu_cores),
        device_class,
        cpu_isa,
        workers,
        unified_memory: true,
        resident_bytes,
        transfer_bytes: 0,
        memory_mode: policy.mode.label().to_ascii_lowercase(),
        precision: precision.to_owned(),
        elapsed_us,
        fallback,
        discovered_accelerators: discovered,
    }
}

// ============================================================================
// Core Per-Frame Orchestration
// ============================================================================

fn process_plane<P: PixelPlane>(
    plane: &mut P,
    settings: &Settings,
    tracker: &mut FaceTracker,
    policy: &BudgetPolicy,
    precision: &str,
    apply_recovery: bool,
) -> R<Report> {
    let started = Instant::now();
    let frame_w = plane.width();
    let frame_h = plane.height();
    let total_pixels = (frame_w as u64).saturating_mul(frame_h as u64);

    if frame_w == 0 || frame_h == 0 {
        let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        return Ok(Report {
            frames_processed: 1,
            total_pixels: 0,
            workers: 1,
            elapsed_ms: started.elapsed().as_millis(),
            frame_width: frame_w,
            frame_height: frame_h,
            execution: build_execution_receipt(settings, 1, 0, precision, elapsed_us, policy),
            ..Report::default()
        });
    }

    // 1. Local multi-scale face detection.
    let (raw_detections, detect_workers, mut resident_bytes) =
        detect_faces_on_plane(plane, settings, policy)?;

    // 2. Consistent multi-frame tracking across video frames.
    let tracked = tracker.update(
        &raw_detections,
        frame_w,
        frame_h,
        settings.temporal_smoothing,
    );

    // Build DetectedFace list combining tracked detections and optional manual boxes.
    let mut regions: Vec<DetectedFace> = Vec::new();
    for (idx, (track_id, bounds, confidence)) in tracked.into_iter().enumerate() {
        let region_id = (idx + 1) as u32;
        let selected = settings.selected_regions.selects_detected(region_id, track_id);
        regions.push(DetectedFace {
            region_id,
            track_id,
            bounds,
            confidence,
            selected,
            manual: false,
            landmarks: FaceLandmarks::from_box(bounds),
            before_metrics: FaceQualityMetrics::default(),
            after_metrics: FaceQualityMetrics::default(),
        });
    }
    for manual_box in &settings.selected_regions.manual_boxes {
        if let Some(clamped) = manual_box.clamp_to_frame(frame_w, frame_h) {
            let region_id = (regions.len() + 1) as u32;
            regions.push(DetectedFace {
                region_id,
                track_id: region_id,
                bounds: clamped,
                confidence: 1.0,
                selected: true,
                manual: true,
                landmarks: FaceLandmarks::from_box(clamped),
                before_metrics: FaceQualityMetrics::default(),
                after_metrics: FaceQualityMetrics::default(),
            });
        }
    }

    let mut report = Report {
        frames_processed: 1,
        frames_with_faces: u64::from(!regions.is_empty()),
        faces_detected_total: regions.len() as u64,
        unique_tracks: tracker.unique_tracks().max(regions.len() as u32),
        total_pixels,
        workers: detect_workers,
        frame_width: frame_w,
        frame_height: frame_h,
        ..Report::default()
    };

    // Measure and optionally recover each face region.
    let pad = 6usize;
    let mut pixels_modified: u64 = 0;

    for face in &mut regions {
        let rx0 = face.bounds.x.saturating_sub(pad);
        let ry0 = face.bounds.y.saturating_sub(pad);
        let rx1 = (face.bounds.right() + pad).min(frame_w);
        let ry1 = (face.bounds.bottom() + pad).min(frame_h);
        let rw = rx1.saturating_sub(rx0);
        let rh = ry1.saturating_sub(ry0);
        if rw < 4 || rh < 4 {
            continue;
        }
        let patch_pixels = rw.checked_mul(rh).ok_or("Face ROI dimensions overflow")?;
        let patch_bytes = (patch_pixels * std::mem::size_of::<[f64; 3]>()) as u64;
        resident_bytes = resident_bytes.max(patch_bytes.saturating_mul(4));

        let mut orig_rgb = WorkBuffer::<[f64; 3]>::allocate(patch_pixels, policy, "face ROI input")?;
        for py in 0..rh {
            for px in 0..rw {
                orig_rgb.data.push(plane.read_rgb(rx0 + px, ry0 + py));
            }
        }
        let before = measure_patch_quality(&orig_rgb.data, rw, rh, rx0, ry0);
        face.before_metrics = before;
        face.after_metrics = before;

        if !apply_recovery || !face.selected || settings.strength <= 0.0 {
            continue;
        }

        // Stage 1: Impulse/speckle outlier repair.
        let mut work_rgb = WorkBuffer::<[f64; 3]>::zeroed(patch_pixels, policy, "face ROI repair")?;
        repair_impulse_outliers(
            &orig_rgb.data,
            &mut work_rgb.data,
            rw,
            rh,
            (settings.denoise * 0.8 + settings.strength * 0.2).clamp(0.0, 1.0),
        );

        // Stage 2: 8x8 / 16x16 macroblock deblocking.
        deblock_patch(
            &mut work_rgb.data,
            rw,
            rh,
            rx0,
            ry0,
            settings.deblock,
            before.blockiness,
        );

        // Stage 3: Opponent-space (YCbCr) edge-preserving bilateral denoising.
        let mut ycc_in = WorkBuffer::<[f64; 3]>::allocate(patch_pixels, policy, "face ROI ycbcr")?;
        for &rgb in &work_rgb.data {
            ycc_in.data.push(rgb_to_ycbcr(rgb));
        }
        let mut ycc_out =
            WorkBuffer::<[f64; 3]>::zeroed(patch_pixels, policy, "face ROI denoised")?;
        let roi_workers = effective_workers(rh, settings.workers, policy);
        report.workers = report.workers.max(roi_workers);
        bilateral_denoise_patch(
            &ycc_in.data,
            &mut ycc_out.data,
            rw,
            rh,
            settings.denoise,
            before.noise_sigma,
            roi_workers,
        )?;

        // Stage 4: Regularized Richardson-Lucy deconvolution + landmark-aware detail recovery.
        restore_detail_luma(
            &mut ycc_out.data,
            rw,
            rh,
            face.bounds,
            rx0,
            ry0,
            &face.landmarks,
            settings.deblur,
            settings.skin_preserve,
            before.noise_sigma,
            policy,
        )?;

        // Stage 5: Skin-tone chromaticity & natural appearance preservation.
        preserve_appearance(
            &orig_rgb.data,
            &mut ycc_out.data,
            rw,
            rh,
            settings.skin_preserve,
        );

        // Convert restored YCbCr back to RGB.
        for (dst, ycc) in work_rgb.data.iter_mut().zip(ycc_out.data.iter()) {
            *dst = ycbcr_to_rgb(*ycc);
        }

        // Stage 6: Motion-gated temporal fusion with previous tracked patch (video).
        if !face.manual && settings.temporal_smoothing > 0.0 {
            if let Some(prev_patch) = tracker.get_patch(face.track_id) {
                fuse_temporal_patch(
                    &mut work_rgb.data,
                    rw,
                    rh,
                    prev_patch,
                    settings.temporal_smoothing,
                );
            }
            // Store restored patch for the next video frame under budget.
            let mut cache_rgb =
                WorkBuffer::<[f64; 3]>::allocate(patch_pixels, policy, "temporal face patch")?;
            cache_rgb.data.extend_from_slice(&work_rgb.data);
            tracker.store_patch(
                face.track_id,
                TrackPatch {
                    width: rw,
                    height: rh,
                    rgb: cache_rgb,
                },
            );
        }

        // Stage 7: Smooth elliptical feathered blend strictly inside `face.bounds`.
        // Pixels outside the ellipse (mask == 0.0) are NEVER written!
        for py in 0..rh {
            let fy = ry0 + py;
            if fy < face.bounds.y || fy >= face.bounds.bottom() {
                continue;
            }
            for px in 0..rw {
                let fx = rx0 + px;
                if fx < face.bounds.x || fx >= face.bounds.right() {
                    continue;
                }
                let mask = elliptical_feather_mask(fx, fy, face.bounds, settings.blend_feather);
                let alpha = (mask * settings.strength).clamp(0.0, 1.0);
                if alpha <= 0.0 {
                    continue;
                }
                let orig = plane.read_rgb(fx, fy);
                let rest = work_rgb.data[py * rw + px];
                let blended = [
                    (orig[0] * (1.0 - alpha) + rest[0] * alpha).clamp(0.0, 1.0),
                    (orig[1] * (1.0 - alpha) + rest[1] * alpha).clamp(0.0, 1.0),
                    (orig[2] * (1.0 - alpha) + rest[2] * alpha).clamp(0.0, 1.0),
                ];
                plane.write_rgb(fx, fy, blended);
                pixels_modified += 1;
            }
        }

        // Measure post-recovery quality inside the face ROI.
        let mut post_rgb = WorkBuffer::<[f64; 3]>::allocate(patch_pixels, policy, "face ROI post")?;
        for py in 0..rh {
            for px in 0..rw {
                post_rgb.data.push(plane.read_rgb(rx0 + px, ry0 + py));
            }
        }
        let after = measure_patch_quality(&post_rgb.data, rw, rh, rx0, ry0);
        face.after_metrics = after;

        report.faces_recovered_total += 1;
        let n = report.metric_samples as f64;
        let next = n + 1.0;
        report.mean_noise_before = (report.mean_noise_before * n + before.noise_sigma) / next;
        report.mean_noise_after = (report.mean_noise_after * n + after.noise_sigma) / next;
        report.mean_blockiness_before =
            (report.mean_blockiness_before * n + before.blockiness) / next;
        report.mean_blockiness_after =
            (report.mean_blockiness_after * n + after.blockiness) / next;
        report.mean_sharpness_before =
            (report.mean_sharpness_before * n + before.sharpness) / next;
        report.mean_sharpness_after = (report.mean_sharpness_after * n + after.sharpness) / next;
        report.metric_samples += 1;
    }

    let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
    report.pixels_modified = pixels_modified;
    report.elapsed_ms = started.elapsed().as_millis();
    report.regions = regions;
    report.execution = build_execution_receipt(
        settings,
        report.workers,
        resident_bytes,
        precision,
        elapsed_us,
        policy,
    );
    Ok(report)
}

// ============================================================================
// Public Entry Points (8-bit RGBA, 16-bit Sample16, Inspection Overlays, Preview)
// ============================================================================

/// Detect and recover faces in an 8-bit RGBA buffer in place.
pub fn recover_bytes(
    rgba: &mut [u8],
    width: usize,
    height: usize,
    settings: &Settings,
    tracker: &mut FaceTracker,
    policy: &BudgetPolicy,
) -> R<Report> {
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .ok_or("Picture dimensions overflow")?;
    if rgba.len() < expected {
        return Err(format!(
            "Face recovery RGBA buffer is short: expected {expected} bytes, got {}",
            rgba.len()
        ));
    }
    let mut plane = Rgba8Plane {
        data: &mut rgba[..expected],
        width,
        height,
    };
    process_plane(
        &mut plane,
        settings,
        tracker,
        policy,
        "rgba8_f64",
        settings.action == Action::Recover,
    )
}

/// Detect and recover faces in a 16-bit `Sample16` buffer in place.
pub fn recover_samples(
    samples: &mut [crate::video_filters::Sample16],
    width: usize,
    height: usize,
    settings: &Settings,
    tracker: &mut FaceTracker,
    policy: &BudgetPolicy,
) -> R<Report> {
    let expected = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow")?;
    if samples.len() < expected {
        return Err(format!(
            "Face recovery 16-bit buffer is short: expected {expected} pixels, got {}",
            samples.len()
        ));
    }
    let mut plane = Sample16Plane {
        data: &mut samples[..expected],
        width,
        height,
    };
    process_plane(
        &mut plane,
        settings,
        tracker,
        policy,
        "rgba16_f64",
        settings.action == Action::Recover,
    )
}

/// Draw crisp region inspection boxes (green for selected, amber for unselected)
/// onto an 8-bit RGBA frame.
pub fn draw_region_overlays_rgba8(
    rgba: &mut [u8],
    width: usize,
    height: usize,
    regions: &[DetectedFace],
) {
    let mut plane = Rgba8Plane {
        data: rgba,
        width,
        height,
    };
    draw_region_overlays_plane(&mut plane, regions);
}

/// Draw crisp region inspection boxes onto a 16-bit `Sample16` frame.
pub fn draw_region_overlays_samples16(
    samples: &mut [crate::video_filters::Sample16],
    width: usize,
    height: usize,
    regions: &[DetectedFace],
) {
    let mut plane = Sample16Plane {
        data: samples,
        width,
        height,
    };
    draw_region_overlays_plane(&mut plane, regions);
}

fn draw_region_overlays_plane<P: PixelPlane>(plane: &mut P, regions: &[DetectedFace]) {
    let w = plane.width();
    let h = plane.height();
    let thickness = ((w.min(h) / 180).max(2)).min(5);
    for region in regions {
        let color = if region.selected {
            [0.18, 0.88, 0.45]
        } else {
            [0.95, 0.68, 0.16]
        };
        let b = region.bounds;
        let x0 = b.x.min(w.saturating_sub(1));
        let y0 = b.y.min(h.saturating_sub(1));
        let x1 = b.right().min(w);
        let y1 = b.bottom().min(h);
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        // Top and bottom borders
        for t in 0..thickness {
            let yt = (y0 + t).min(y1 - 1);
            let yb = y1.saturating_sub(1 + t).max(y0);
            for x in x0..x1 {
                plane.write_rgb(x, yt, color);
                plane.write_rgb(x, yb, color);
            }
        }
        // Left and right borders
        for t in 0..thickness {
            let xl = (x0 + t).min(x1 - 1);
            let xr = x1.saturating_sub(1 + t).max(x0);
            for y in y0..y1 {
                plane.write_rgb(xl, y, color);
                plane.write_rgb(xr, y, color);
            }
        }
        // Corner badge carrying small 3x5 bitmap of the region_id digit(s)
        draw_id_badge_plane(plane, x0 + thickness + 2, y0 + thickness + 2, region.region_id, color);
    }
}

/// Draw a tiny high-contrast numeric ID badge (e.g. `1`, `2`, ...) at `(bx, by)`.
fn draw_id_badge_plane<P: PixelPlane>(
    plane: &mut P,
    bx: usize,
    by: usize,
    id: u32,
    accent: [f64; 3],
) {
    const DIGITS: [[u8; 5]; 10] = [
        [0b111, 0b101, 0b101, 0b101, 0b111], // 0
        [0b010, 0b110, 0b010, 0b010, 0b111], // 1
        [0b111, 0b001, 0b111, 0b100, 0b111], // 2
        [0b111, 0b001, 0b111, 0b001, 0b111], // 3
        [0b101, 0b101, 0b111, 0b001, 0b001], // 4
        [0b111, 0b100, 0b111, 0b001, 0b111], // 5
        [0b111, 0b100, 0b111, 0b101, 0b111], // 6
        [0b111, 0b001, 0b010, 0b010, 0b010], // 7
        [0b111, 0b101, 0b111, 0b101, 0b111], // 8
        [0b111, 0b101, 0b111, 0b001, 0b111], // 9
    ];
    let text = id.to_string();
    let w = plane.width();
    let h = plane.height();
    let scale = ((w.min(h) / 220).max(1)).min(3);
    let badge_w = text.len() * 4 * scale + 2 * scale;
    let badge_h = 7 * scale;
    for dy in 0..badge_h {
        let py = by + dy;
        if py >= h {
            break;
        }
        for dx in 0..badge_w {
            let px = bx + dx;
            if px >= w {
                break;
            }
            plane.write_rgb(px, py, accent);
        }
    }
    for (ci, ch) in text.bytes().enumerate() {
        let digit = (ch.saturating_sub(b'0') as usize).min(9);
        let glyph = DIGITS[digit];
        let ox = bx + scale + ci * 4 * scale;
        let oy = by + scale;
        for (row, &bits) in glyph.iter().enumerate() {
            for col in 0..3 {
                if (bits >> (2 - col)) & 1 == 1 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = ox + col * scale + sx;
                            let py = oy + row * scale + sy;
                            if px < w && py < h {
                                plane.write_rgb(px, py, [0.05, 0.06, 0.08]);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Generate a live preview of the first frame for the Operations UI panel.
pub fn preview(request: &Value) -> R<Preview> {
    let settings = Settings::from_json(request)?;
    let source = request
        .get("source")
        .and_then(|value| value.as_str())
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("Face recovery preview needs a source picture or video")?;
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
        .ok_or("Face recovery preview byte count overflows")?;
    let plane_bytes = crate::color_scopes::frame_resident_bytes(&decoded.frame);
    let planes = reserve_dispatch(&policy, plane_bytes, None)
        .map_err(|err| format!("Face recovery preview source planes: {err}"))?;
    let frame = decoded.frame;
    let mut samples = WorkBuffer::allocate(count, &policy, "preview samples")?;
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

    let orig_samples = if settings.preview_mode == PreviewMode::Split {
        let mut copy = WorkBuffer::allocate(count, &policy, "preview split copy")?;
        copy.data.extend_from_slice(&samples.data);
        Some(copy)
    } else {
        None
    };

    let mut preview_settings = settings.clone();
    if settings.preview_mode == PreviewMode::Regions {
        preview_settings.action = Action::Inspect;
    } else {
        preview_settings.action = Action::Recover;
    }
    let mut tracker = FaceTracker::new();
    let report = recover_samples(
        &mut samples.data,
        width,
        height,
        &preview_settings,
        &mut tracker,
        &policy,
    )?;

    match settings.preview_mode {
        PreviewMode::Recovered => {}
        PreviewMode::Regions => {
            draw_region_overlays_samples16(&mut samples.data, width, height, &report.regions);
        }
        PreviewMode::Split => {
            if let Some(orig) = orig_samples {
                let split_x = width / 2;
                for y in 0..height {
                    let row = y * width;
                    for x in 0..split_x {
                        samples.data[row + x] = orig.data[row + x];
                    }
                    if split_x < width {
                        samples.data[row + split_x] = crate::video_filters::Sample16 {
                            r: 65535,
                            g: 65535,
                            b: 65535,
                            a: 65535,
                        };
                    }
                }
            }
        }
    }

    let mut rgba = WorkBuffer::allocate(rgba_bytes, &policy, "preview RGBA")?;
    for sample in &samples.data {
        rgba.data.extend_from_slice(&sample.to_rgba8());
    }
    Ok(Preview {
        width,
        height,
        rgba: rgba.data,
        regions: report.regions,
        _lease: rgba.lease,
    })
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn policy() -> BudgetPolicy {
        crate::memory_budget::shared_system_policy()
    }

    /// Synthesize a realistic human face portrait on a non-skin studio background
    /// with forehead, shaded cheeks, eyebrows, eyes with catchlights, nose bridge,
    /// nostrils, and mouth so detector, tracker, and restoration can be measured
    /// objectively against exact ground truth.
    fn draw_synthetic_face(
        rgba: &mut [u8],
        width: usize,
        height: usize,
        cx: f64,
        cy: f64,
        rx: f64,
        ry: f64,
        skin_rgb: [f64; 3],
    ) {
        for y in 0..height {
            for x in 0..width {
                let nx = (x as f64 + 0.5 - cx) / rx;
                let ny = (y as f64 + 0.5 - cy) / ry;
                let r2 = nx * nx + ny * ny;
                let idx = (y * width + x) * 4;

                // Dark hair crown above forehead
                let hair_dist = nx * nx + ((ny + 0.35) / 0.85).powi(2);
                if hair_dist < 1.02 && ny < -0.15 {
                    rgba[idx] = 36;
                    rgba[idx + 1] = 28;
                    rgba[idx + 2] = 24;
                    rgba[idx + 3] = 255;
                }

                if r2 <= 1.0 {
                    // 3D ellipsoidal facial shading (brighter forehead & nose bridge, softer edges)
                    let z = (1.0 - r2).sqrt();
                    let shade = 0.68 + 0.32 * z;
                    let mut col = [
                        skin_rgb[0] * shade,
                        skin_rgb[1] * shade,
                        skin_rgb[2] * shade,
                    ];

                    // Subtle rosy cheek warmth
                    for cheek_x in [-0.46, 0.46] {
                        let d2 = ((nx - cheek_x) / 0.28).powi(2) + ((ny - 0.14) / 0.22).powi(2);
                        if d2 < 1.0 {
                            let w = (1.0 - d2) * 0.08;
                            col[0] = (col[0] + w).min(1.0);
                            col[1] = (col[1] - w * 0.25).max(0.0);
                        }
                    }

                    // Nose bridge highlight + nostrils shadow
                    let bridge = ((nx) / 0.12).powi(2) + ((ny + 0.02) / 0.32).powi(2);
                    if bridge < 1.0 {
                        let boost = (1.0 - bridge) * 0.11;
                        for c in &mut col {
                            *c = (*c + boost).min(1.0);
                        }
                    }
                    for nos_x in [-0.11, 0.11] {
                        let d2 = ((nx - nos_x) / 0.065).powi(2) + ((ny - 0.20) / 0.055).powi(2);
                        if d2 < 1.0 {
                            let s = 1.0 - 0.42 * (1.0 - d2);
                            for c in &mut col {
                                *c *= s;
                            }
                        }
                    }

                    // Eyebrows
                    for brow_x in [-0.40, 0.40] {
                        let d2 = ((nx - brow_x) / 0.23).powi(2) + ((ny + 0.36) / 0.065).powi(2);
                        if d2 < 1.0 {
                            let k = (1.0 - d2).powf(0.7);
                            col[0] = col[0] * (1.0 - 0.72 * k) + 0.12 * k;
                            col[1] = col[1] * (1.0 - 0.72 * k) + 0.09 * k;
                            col[2] = col[2] * (1.0 - 0.72 * k) + 0.07 * k;
                        }
                    }

                    // Eyes: dark upper lash socket, white sclera, dark iris/pupil, catchlight
                    for eye_x in [-0.38, 0.38] {
                        let socket = ((nx - eye_x) / 0.21).powi(2) + ((ny + 0.18) / 0.12).powi(2);
                        if socket < 1.0 {
                            let k = (1.0 - socket) * 0.45;
                            for c in &mut col {
                                *c *= 1.0 - k;
                            }
                        }
                        let sclera = ((nx - eye_x) / 0.16).powi(2) + ((ny + 0.17) / 0.075).powi(2);
                        if sclera < 1.0 {
                            col = [0.88, 0.87, 0.86];
                            let iris =
                                ((nx - eye_x) / 0.085).powi(2) + ((ny + 0.17) / 0.068).powi(2);
                            if iris < 1.0 {
                                col = [0.16, 0.13, 0.11];
                                let catchlight = ((nx - (eye_x - 0.025)) / 0.028).powi(2)
                                    + ((ny + 0.19) / 0.024).powi(2);
                                if catchlight < 1.0 {
                                    col = [0.95, 0.96, 0.98];
                                }
                            }
                        }
                    }

                    // Mouth (lips + dark center line)
                    let lips = (nx / 0.34).powi(2) + ((ny - 0.46) / 0.105).powi(2);
                    if lips < 1.0 {
                        let k = (1.0 - lips).powf(0.6);
                        col[0] = col[0] * (1.0 - 0.55 * k) + 0.52 * k;
                        col[1] = col[1] * (1.0 - 0.65 * k) + 0.20 * k;
                        col[2] = col[2] * (1.0 - 0.65 * k) + 0.21 * k;
                        let seam = (nx / 0.30).powi(2) + ((ny - 0.46) / 0.032).powi(2);
                        if seam < 1.0 {
                            let s = 1.0 - 0.65 * (1.0 - seam);
                            for c in &mut col {
                                *c *= s;
                            }
                        }
                    }

                    rgba[idx] = (col[0] * 255.0).round().clamp(0.0, 255.0) as u8;
                    rgba[idx + 1] = (col[1] * 255.0).round().clamp(0.0, 255.0) as u8;
                    rgba[idx + 2] = (col[2] * 255.0).round().clamp(0.0, 255.0) as u8;
                    rgba[idx + 3] = 255;
                }
            }
        }
    }

    fn make_studio_background(width: usize, height: usize) -> Vec<u8> {
        let mut rgba = vec![0u8; width * height * 4];
        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) * 4;
                let t = y as f64 / height.max(1) as f64;
                rgba[idx] = (44.0 + 18.0 * t) as u8;
                rgba[idx + 1] = (68.0 + 26.0 * t) as u8;
                rgba[idx + 2] = (108.0 + 28.0 * t) as u8;
                rgba[idx + 3] = 255;
            }
        }
        rgba
    }

    /// Deterministic pseudo-random signed noise in `[-amp, +amp]`.
    fn add_deterministic_noise(rgba: &mut [u8], width: usize, height: usize, amp: i32) {
        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) * 4;
                let mut h = ((x as u64).wrapping_mul(73856093) ^ (y as u64).wrapping_mul(19349663))
                    .wrapping_add(0x9e37_79b9_7f4a_7c15);
                for ch in 0..3 {
                    h ^= h >> 12;
                    h ^= h << 25;
                    h ^= h >> 27;
                    let v = (h.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as i64;
                    let delta = ((v % (2 * amp as i64 + 1)) - amp as i64) as i32;
                    rgba[idx + ch] = (i32::from(rgba[idx + ch]) + delta).clamp(0, 255) as u8;
                }
            }
        }
    }

    /// Quantize into 8x8 block averages to simulate heavy MPEG/JPEG macroblock compression.
    fn add_block_artifacts(rgba: &mut [u8], width: usize, height: usize) {
        for by in (0..height).step_by(8) {
            for bx in (0..width).step_by(8) {
                let y1 = (by + 8).min(height);
                let x1 = (bx + 8).min(width);
                let mut sum = [0u64; 3];
                let mut n = 0u64;
                for y in by..y1 {
                    for x in bx..x1 {
                        let i = (y * width + x) * 4;
                        for ch in 0..3 {
                            sum[ch] += u64::from(rgba[i + ch]);
                        }
                        n += 1;
                    }
                }
                let avg = [
                    (sum[0] / n) as u8,
                    (sum[1] / n) as u8,
                    (sum[2] / n) as u8,
                ];
                for y in by..y1 {
                    for x in bx..x1 {
                        let i = (y * width + x) * 4;
                        for ch in 0..3 {
                            rgba[i + ch] =
                                ((u16::from(rgba[i + ch]) + u16::from(avg[ch]) * 2) / 3) as u8;
                        }
                    }
                }
            }
        }
    }

    fn mse_inside_box(a: &[u8], b: &[u8], width: usize, bx: FaceBox) -> f64 {
        let mut sum: f64 = 0.0;
        let mut n: f64 = 0.0;
        for y in bx.y..bx.bottom() {
            for x in bx.x..bx.right() {
                let i = (y * width + x) * 4;
                for ch in 0..3 {
                    let d = f64::from(a[i + ch]) - f64::from(b[i + ch]);
                    sum += d * d;
                    n += 1.0;
                }
            }
        }
        sum / n.max(1.0)
    }

    #[test]
    fn detects_local_face_and_rejects_non_face_scenes() {
        let (w, h) = (192, 192);
        let mut portrait = make_studio_background(w, h);
        draw_synthetic_face(&mut portrait, w, h, 96.0, 96.0, 40.0, 48.0, [0.82, 0.62, 0.50]);

        let settings = Settings::from_json(&json!({"action": "inspect"})).unwrap();
        let mut tracker = FaceTracker::new();
        let report = recover_bytes(&mut portrait, w, h, &settings, &mut tracker, &policy()).unwrap();
        assert_eq!(report.regions.len(), 1, "expected 1 face, got {:?}", report.regions);
        let b = report.regions[0].bounds;
        let (cx, cy) = b.center();
        assert!((cx - 96.0).abs() < 18.0 && (cy - 96.0).abs() < 20.0, "box={b:?}");
        assert_eq!(report.pixels_modified, 0, "inspect must not modify pixels");
        assert_eq!(report.to_json(&settings)["identity_stored"], json!(false));

        // Non-face landscape (blue sky + green grass + gray rock): zero detections.
        let mut landscape = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                if y < h / 2 {
                    landscape[i..i + 4].copy_from_slice(&[70, 140, 220, 255]);
                } else {
                    landscape[i..i + 4].copy_from_slice(&[55, 150, 62, 255]);
                }
            }
        }
        let mut tracker2 = FaceTracker::new();
        let no_face =
            recover_bytes(&mut landscape, w, h, &settings, &mut tracker2, &policy()).unwrap();
        assert!(
            no_face.regions.is_empty(),
            "landscape should detect 0 faces, got {:?}",
            no_face.regions
        );
    }

    #[test]
    fn detects_diverse_skin_tones_and_grayscale_faces() {
        let (w, h) = (160, 160);
        for skin in [
            [0.92, 0.78, 0.68], // fair
            [0.78, 0.58, 0.44], // medium
            [0.46, 0.30, 0.22], // deep brown
        ] {
            let mut img = make_studio_background(w, h);
            draw_synthetic_face(&mut img, w, h, 80.0, 80.0, 34.0, 41.0, skin);
            let settings = Settings::from_json(&json!({"action": "inspect"})).unwrap();
            let mut tracker = FaceTracker::new();
            let report = recover_bytes(&mut img, w, h, &settings, &mut tracker, &policy()).unwrap();
            assert!(
                !report.regions.is_empty(),
                "failed to detect face for skin tone {skin:?}"
            );
        }

        // Grayscale portrait
        let mut gray = make_studio_background(w, h);
        draw_synthetic_face(&mut gray, w, h, 80.0, 80.0, 34.0, 41.0, [0.80, 0.62, 0.50]);
        for px in gray.chunks_exact_mut(4) {
            let y = ((77 * u32::from(px[0]) + 150 * u32::from(px[1]) + 29 * u32::from(px[2])) >> 8)
                as u8;
            px[0] = y;
            px[1] = y;
            px[2] = y;
        }
        let settings = Settings::from_json(&json!({"action": "inspect"})).unwrap();
        let mut tracker = FaceTracker::new();
        let report = recover_bytes(&mut gray, w, h, &settings, &mut tracker, &policy()).unwrap();
        assert!(
            !report.regions.is_empty(),
            "grayscale portrait face must be detected"
        );
    }

    #[test]
    fn reduces_noise_and_blockiness_while_leaving_background_bit_exact() {
        let (w, h) = (192, 192);
        let mut clean = make_studio_background(w, h);
        draw_synthetic_face(&mut clean, w, h, 96.0, 96.0, 40.0, 48.0, [0.82, 0.62, 0.50]);

        let mut degraded = clean.clone();
        add_block_artifacts(&mut degraded, w, h);
        add_deterministic_noise(&mut degraded, w, h, 22);
        let before_copy = degraded.clone();

        let settings = Settings::from_json(&json!({
            "strength": 0.85,
            "denoise": 0.75,
            "deblock": 0.70,
            "deblur": 0.45,
            "skin_preserve": 0.75,
            "blend_feather": 0.22,
        }))
        .unwrap();
        let mut tracker = FaceTracker::new();
        let report = recover_bytes(&mut degraded, w, h, &settings, &mut tracker, &policy()).unwrap();
        assert_eq!(report.regions.len(), 1);
        assert!(report.pixels_modified > 0);
        let face_box = report.regions[0].bounds;

        // MSE against clean ground truth inside face must strictly improve, and
        // MSE inside the inner restored face ellipse must drop substantially!
        let mse_before = mse_inside_box(&clean, &before_copy, w, face_box);
        let mse_after = mse_inside_box(&clean, &degraded, w, face_box);
        assert!(
            mse_after < mse_before * 0.92,
            "expected bounding-box MSE improvement inside face: before={mse_before:.2} after={mse_after:.2}"
        );
        // Pure-noise case (no irreversible 8x8 quantization): inner face ellipse MSE drops sharply.
        let mut noisy_only = clean.clone();
        add_deterministic_noise(&mut noisy_only, w, h, 22);
        let noisy_before_copy = noisy_only.clone();
        let mut t_noise = FaceTracker::new();
        let r_noise = recover_bytes(&mut noisy_only, w, h, &settings, &mut t_noise, &policy()).unwrap();
        assert_eq!(r_noise.regions.len(), 1);
        let nbox = r_noise.regions[0].bounds;
        let nmse_before = mse_inside_box(&clean, &noisy_before_copy, w, nbox);
        let nmse_after = mse_inside_box(&clean, &noisy_only, w, nbox);
        assert!(
            nmse_after < nmse_before * 0.70,
            "expected >=30% MSE reduction on noisy face: before={nmse_before:.2} after={nmse_after:.2}"
        );
        assert!(
            report.mean_noise_after < report.mean_noise_before * 0.75,
            "measured noise must decrease substantially: before={} after={}",
            report.mean_noise_before,
            report.mean_noise_after
        );

        // Pixels outside the face bounding box MUST be bit-exact unchanged!
        for y in 0..h {
            for x in 0..w {
                if x >= face_box.x
                    && x < face_box.right()
                    && y >= face_box.y
                    && y < face_box.bottom()
                {
                    continue;
                }
                let i = (y * w + x) * 4;
                assert_eq!(
                    &degraded[i..i + 4],
                    &before_copy[i..i + 4],
                    "pixel outside face box ({x},{y}) was modified"
                );
            }
        }
    }

    #[test]
    fn strength_zero_and_selected_regions_control_which_faces_change() {
        let (w, h) = (320, 192);
        let mut scene = make_studio_background(w, h);
        draw_synthetic_face(&mut scene, w, h, 84.0, 96.0, 36.0, 44.0, [0.84, 0.64, 0.52]);
        draw_synthetic_face(&mut scene, w, h, 236.0, 96.0, 36.0, 44.0, [0.76, 0.56, 0.44]);
        add_deterministic_noise(&mut scene, w, h, 18);

        // strength == 0.0 -> bit-exact unchanged
        let mut zero_img = scene.clone();
        let zero_settings = Settings::from_json(&json!({"strength": 0.0})).unwrap();
        let mut t0 = FaceTracker::new();
        let r0 = recover_bytes(&mut zero_img, w, h, &zero_settings, &mut t0, &policy()).unwrap();
        assert_eq!(r0.regions.len(), 2, "expected 2 faces, got {:?}", r0.regions);
        assert_eq!(zero_img, scene, "strength=0 must leave pixels bit-exact");

        // selected_regions = "1" -> ONLY left face changes; right face stays bit-exact!
        let mut one_img = scene.clone();
        let one_settings = Settings::from_json(&json!({
            "strength": 0.85,
            "selected_regions": "1",
        }))
        .unwrap();
        let mut t1 = FaceTracker::new();
        let r1 = recover_bytes(&mut one_img, w, h, &one_settings, &mut t1, &policy()).unwrap();
        assert_eq!(r1.regions.len(), 2);
        assert!(r1.regions[0].selected);
        assert!(!r1.regions[1].selected);
        assert_eq!(r1.faces_recovered_total, 1);

        let left_box = r1.regions[0].bounds;
        let right_box = r1.regions[1].bounds;
        assert!(mse_inside_box(&scene, &one_img, w, left_box) > 1.0);
        assert_eq!(
            mse_inside_box(&scene, &one_img, w, right_box),
            0.0,
            "unselected face 2 must remain bit-exact unchanged"
        );
    }

    #[test]
    fn tracker_maintains_consistent_track_id_across_moving_video_frames() {
        let (w, h) = (200, 180);
        let settings = Settings::from_json(&json!({
            "strength": 0.70,
            "temporal_smoothing": 0.75,
        }))
        .unwrap();
        let mut tracker = FaceTracker::new();
        let mut track_ids = Vec::new();
        for f in 0..5 {
            let mut frame = make_studio_background(w, h);
            let cx = 84.0 + f as f64 * 5.0;
            draw_synthetic_face(&mut frame, w, h, cx, 90.0, 34.0, 41.0, [0.80, 0.60, 0.48]);
            add_deterministic_noise(&mut frame, w, h, 14);
            let rep = recover_bytes(&mut frame, w, h, &settings, &mut tracker, &policy()).unwrap();
            assert_eq!(rep.regions.len(), 1, "frame {f} lost face");
            track_ids.push(rep.regions[0].track_id);
        }
        assert!(
            track_ids.iter().all(|&id| id == track_ids[0]),
            "face track ID should remain consistent across frames: {track_ids:?}"
        );
    }

    #[test]
    fn sixteen_bit_precision_and_alpha_preserved_and_workers_deterministic() {
        let (w, h) = (160, 160);
        let mut base8 = make_studio_background(w, h);
        draw_synthetic_face(&mut base8, w, h, 80.0, 80.0, 34.0, 41.0, [0.82, 0.62, 0.50]);
        add_deterministic_noise(&mut base8, w, h, 16);

        let to_samples = |rgba: &[u8]| -> Vec<crate::video_filters::Sample16> {
            rgba.chunks_exact(4)
                .enumerate()
                .map(|(i, px)| crate::video_filters::Sample16 {
                    r: u16::from(px[0]) * 257,
                    g: u16::from(px[1]) * 257,
                    b: u16::from(px[2]) * 257,
                    a: 40000u16.wrapping_add((i % 1000) as u16),
                })
                .collect()
        };

        let mut s1 = to_samples(&base8);
        let mut s4 = s1.clone();
        let orig_alpha: Vec<u16> = s1.iter().map(|p| p.a).collect();

        let cfg1 = Settings::from_json(&json!({"workers": 1, "strength": 0.75})).unwrap();
        let cfg4 = Settings::from_json(&json!({"workers": 4, "strength": 0.75})).unwrap();
        let mut t1 = FaceTracker::new();
        let mut t4 = FaceTracker::new();
        let r1 = recover_samples(&mut s1, w, h, &cfg1, &mut t1, &policy()).unwrap();
        let r4 = recover_samples(&mut s4, w, h, &cfg4, &mut t4, &policy()).unwrap();
        assert_eq!(r1.regions.len(), 1);
        assert_eq!(r1.workers, 1);
        assert_eq!(r4.workers, 4);
        assert_eq!(s1, s4, "1-worker and 4-worker output must be deterministic");
        assert!(
            s1.iter().zip(orig_alpha.iter()).all(|(p, &a)| p.a == a),
            "16-bit alpha channel must remain verbatim"
        );
    }

    #[test]
    fn explicit_workers_honored_without_artificial_cap_and_defaults_validated() {
        use crate::memory_budget::ResourceMode;
        let mut active = policy();
        let cores = active.runtime_limits().cpu_cores;
        for mode in [ResourceMode::Standard, ResourceMode::Performance, ResourceMode::Yolo] {
            active.mode = mode;
            assert_eq!(effective_workers(cores + 40, cores + 15, &active), cores + 15);
            assert_eq!(effective_workers(256, 96, &active), 96);
        }
        assert_eq!(effective_workers(cores + 10, 0, &active), cores);

        validate_defaults(&json!({
            "strength": 0.7,
            "denoise": 0.5,
            "deblock": 0.4,
            "deblur": 0.5,
            "skin_preserve": 0.8,
            "selected_regions": "1,2",
            "workers": 12,
        }))
        .unwrap();
        assert!(validate_defaults(&json!({"source": "a.png"})).is_err());
        assert!(validate_defaults(&json!({"output": "b.png"})).is_err());
        assert!(validate_defaults(&json!({"strength": 1.5})).is_err());
        assert!(validate_defaults(&json!({"min_face_size": 4})).is_err());
        assert!(validate_defaults(&json!({"unknown_field": 1})).is_err());
    }

    #[test]
    fn memory_budget_blocks_oversized_allocation_without_mutating_pixels() {
        let mut tight = policy();
        tight.mode = crate::memory_budget::ResourceMode::Standard;
        tight.ceiling = crate::memory_budget::Ceiling::Bytes(1024);
        let (w, h) = (64, 64);
        let orig = make_studio_background(w, h);
        let mut buf = orig.clone();
        let settings = Settings::default();
        let mut tracker = FaceTracker::new();
        let err = recover_bytes(&mut buf, w, h, &settings, &mut tracker, &tight)
            .expect_err("tight memory budget must fail cleanly");
        assert!(err.contains("Face recovery"), "{err}");
        assert_eq!(buf, orig, "failed allocation must not partially mutate pixels");
    }
}
