//! Tilt-shift miniature effect for photos and video.
//!
//! Simulates a Scheimpflug tilt-shift lens plane across still pictures and
//! video clips. A rotatable focus band stays sharp while out-of-focus regions
//! fall off smoothly through a Hermite transition into a variable-radius
//! optical Gaussian blur, followed by contrast and luma-preserving saturation
//! grading to produce a miniature diorama look.
//!
//! Straight alpha is preserved on every pixel, and RGB blur convolutions run
//! in premultiplied alpha space so transparent borders never bleed dark halos
//! into opaque regions. Across video clips, every optical and color parameter
//! can be animated over time via keyframes with cubic-bezier easing.

use crate::keyframe_motion::BezierCurve;
use crate::memory_budget::{reserve_dispatch, BudgetPolicy, DispatchLease};
use serde_json::{json, Value};
use std::time::Instant;

type R<T> = Result<T, String>;

/// Operation name on CLI, RPC, settings, and UI surfaces.
pub const OPERATION: &str = "tilt_shift";

/// Supported keyframe easing curves.
pub const EASING_MODES: &[&str] = &["linear", "hold", "ease_in", "ease_out", "ease_in_out"];

/// Top-level fields accepted by a `tilt_shift` request.
pub const REQUEST_FIELDS: &[&str] = &[
    "source",
    "output",
    "position",
    "angle",
    "focus_width",
    "transition_width",
    "max_blur",
    "saturation",
    "contrast",
    "preview_focus",
    "preview_frame",
    "keyframes",
    "workers",
    "bitrate_kbps",
];

/// Fields accepted inside one entry of `keyframes`.
pub const KEYFRAME_FIELDS: &[&str] = &[
    "time_seconds",
    "frame",
    "position",
    "angle",
    "focus_width",
    "transition_width",
    "max_blur",
    "saturation",
    "contrast",
    "easing",
];

/// Easing shape between one keyframe and the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Easing {
    #[default]
    Linear,
    Hold,
    EaseIn,
    EaseOut,
    EaseInOut,
}

impl Easing {
    /// Canonical string key used in JSON and UI surfaces.
    pub fn key(self) -> &'static str {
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
            other => Err(format!("Unknown tilt_shift keyframe easing '{other}'")),
        }
    }

    /// Map normalized segment progress `u` in `[0, 1]` through this easing curve.
    pub fn evaluate(self, u: f64) -> f64 {
        let clamped = u.clamp(0.0, 1.0);
        match self {
            Easing::Linear => clamped,
            Easing::Hold => {
                if clamped >= 1.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Easing::EaseIn => BezierCurve::ease_in().value_at(clamped),
            Easing::EaseOut => BezierCurve::ease_out().value_at(clamped),
            Easing::EaseInOut => BezierCurve::ease_in_out().value_at(clamped),
        }
    }
}

/// Optical and color parameters evaluated for a single picture or video frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameParams {
    /// Normalized position of the focus band along its perpendicular axis
    /// (`0.5` is the center of the frame; `0.0` is top and `1.0` is bottom at
    /// `angle == 0`).
    pub position: f64,
    /// Rotation angle of the focus band in degrees (`0.0` is horizontal).
    pub angle: f64,
    /// Full normalized width of the sharp in-focus band (`>= 0.0`).
    pub focus_width: f64,
    /// Normalized width of the smooth blur transition on each side of the
    /// focus band (`>= 0.0`).
    pub transition_width: f64,
    /// Maximum blur radius in pixels outside the transition zone (`>= 0.0`).
    pub max_blur: f64,
    /// Luma-preserving color saturation multiplier (`1.0` = neutral, `0.0` =
    /// grayscale, `> 1.0` = heightened miniature color).
    pub saturation: f64,
    /// Mid-gray contrast multiplier (`1.0` = neutral, `0.0` = flat mid-gray,
    /// `> 1.0` = heightened miniature contrast).
    pub contrast: f64,
}

impl Default for FrameParams {
    fn default() -> Self {
        Self {
            position: 0.5,
            angle: 0.0,
            focus_width: 0.2,
            transition_width: 0.2,
            max_blur: 12.0,
            saturation: 1.25,
            contrast: 1.1,
        }
    }
}

impl FrameParams {
    /// Verify that every parameter is finite and respects its physical floor.
    pub fn validate(&self) -> R<()> {
        if !self.position.is_finite() {
            return Err("position must be a finite number".into());
        }
        if !self.angle.is_finite() {
            return Err("angle must be a finite number".into());
        }
        if !self.focus_width.is_finite() || self.focus_width < 0.0 {
            return Err(format!(
                "focus_width carries {}, which must be a non-negative finite number",
                self.focus_width
            ));
        }
        if !self.transition_width.is_finite() || self.transition_width < 0.0 {
            return Err(format!(
                "transition_width carries {}, which must be a non-negative finite number",
                self.transition_width
            ));
        }
        if !self.max_blur.is_finite() || self.max_blur < 0.0 {
            return Err(format!(
                "max_blur carries {}, which must be a non-negative finite number",
                self.max_blur
            ));
        }
        if !self.saturation.is_finite() || self.saturation < 0.0 {
            return Err(format!(
                "saturation carries {}, which must be a non-negative finite number",
                self.saturation
            ));
        }
        if !self.contrast.is_finite() || self.contrast < 0.0 {
            return Err(format!(
                "contrast carries {}, which must be a non-negative finite number",
                self.contrast
            ));
        }
        Ok(())
    }

    /// Serialize this parameter snapshot for operation receipts.
    pub fn to_json(&self) -> Value {
        json!({
            "position": self.position,
            "angle": self.angle,
            "focus_width": self.focus_width,
            "transition_width": self.transition_width,
            "max_blur": self.max_blur,
            "saturation": self.saturation,
            "contrast": self.contrast,
        })
    }
}

/// One animated keyframe across a video clip.
#[derive(Clone, Debug, PartialEq)]
pub struct Keyframe {
    /// Presentation time in seconds from clip start (`>= 0.0`), when given by time.
    pub time_seconds: Option<f64>,
    /// Zero-based presentation frame index, when given by frame number.
    pub frame: Option<u64>,
    /// Optional focus-band position at this keyframe.
    pub position: Option<f64>,
    /// Optional focus-band rotation angle in degrees at this keyframe.
    pub angle: Option<f64>,
    /// Optional sharp focus-band width at this keyframe.
    pub focus_width: Option<f64>,
    /// Optional transition-band width at this keyframe.
    pub transition_width: Option<f64>,
    /// Optional maximum blur radius in pixels at this keyframe.
    pub max_blur: Option<f64>,
    /// Optional saturation multiplier at this keyframe.
    pub saturation: Option<f64>,
    /// Optional contrast multiplier at this keyframe.
    pub contrast: Option<f64>,
    /// Easing curve governing the segment leaving this keyframe.
    pub easing: Easing,
}

impl Keyframe {
    /// Parse and validate one keyframe JSON object.
    pub fn from_json(value: &Value) -> R<Self> {
        let obj = value
            .as_object()
            .ok_or("Each tilt_shift keyframe must be a JSON object")?;
        for key in obj.keys() {
            if !KEYFRAME_FIELDS.contains(&key.as_str()) {
                return Err(format!("Unknown tilt_shift keyframe field '{key}'"));
            }
        }
        let time_seconds = opt_number_field(obj, "time_seconds")?;
        let frame = match obj.get("frame") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_u64()
                    .ok_or_else(|| format!("keyframe frame must be a whole number, got {v}"))?,
            ),
        };
        if time_seconds.is_some() && frame.is_some() {
            return Err("Specify either time_seconds or frame on a tilt_shift keyframe, not both".into());
        }
        if time_seconds.is_none() && frame.is_none() {
            return Err("Each tilt_shift keyframe needs time_seconds or frame".into());
        }
        if let Some(t) = time_seconds {
            if !t.is_finite() || t < 0.0 {
                return Err(format!(
                    "keyframe time_seconds carries {t}, which must be non-negative"
                ));
            }
        }
        let position = opt_number_field(obj, "position")?;
        let angle = opt_number_field(obj, "angle")?;
        let focus_width = opt_number_field(obj, "focus_width")?;
        let transition_width = opt_number_field(obj, "transition_width")?;
        let max_blur = opt_number_field(obj, "max_blur")?;
        let saturation = opt_number_field(obj, "saturation")?;
        let contrast = opt_number_field(obj, "contrast")?;
        let easing = match obj.get("easing") {
            None | Some(Value::Null) => Easing::Linear,
            Some(v) => {
                let text = v
                    .as_str()
                    .ok_or_else(|| format!("keyframe easing must be text, got {v}"))?;
                Easing::parse(text)?
            }
        };
        let keyframe = Self {
            time_seconds,
            frame,
            position,
            angle,
            focus_width,
            transition_width,
            max_blur,
            saturation,
            contrast,
            easing,
        };
        keyframe.validate()?;
        Ok(keyframe)
    }

    /// Validate all present parameter overrides on this keyframe.
    pub fn validate(&self) -> R<()> {
        if let Some(t) = self.time_seconds {
            if !t.is_finite() || t < 0.0 {
                return Err(format!("keyframe time_seconds must be non-negative, got {t}"));
            }
        }
        if self.time_seconds.is_none() && self.frame.is_none() {
            return Err("Each tilt_shift keyframe needs time_seconds or frame".into());
        }
        if self.time_seconds.is_some() && self.frame.is_some() {
            return Err("Specify either time_seconds or frame on a tilt_shift keyframe, not both".into());
        }
        if let Some(v) = self.position {
            if !v.is_finite() {
                return Err("keyframe position must be finite".into());
            }
        }
        if let Some(v) = self.angle {
            if !v.is_finite() {
                return Err("keyframe angle must be finite".into());
            }
        }
        for (name, opt) in [
            ("focus_width", self.focus_width),
            ("transition_width", self.transition_width),
            ("max_blur", self.max_blur),
            ("saturation", self.saturation),
            ("contrast", self.contrast),
        ] {
            if let Some(v) = opt {
                if !v.is_finite() || v < 0.0 {
                    return Err(format!("keyframe {name} must be a non-negative finite number, got {v}"));
                }
            }
        }
        Ok(())
    }

    /// Resolve this keyframe's timestamp in seconds for a clip running at `fps`.
    pub fn resolve_time_seconds(&self, fps: (u32, u32)) -> f64 {
        if let Some(t) = self.time_seconds {
            t
        } else {
            let num = f64::from(fps.0.max(1));
            let den = f64::from(fps.1.max(1));
            self.frame.unwrap_or(0) as f64 * den / num
        }
    }
}

/// Complete control set for one tilt-shift operation request.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// Base focus-band, blur, saturation, and contrast parameters.
    pub base: FrameParams,
    /// Draw the focus-region guide overlay onto the rendered picture.
    pub preview_focus: bool,
    /// Zero-based video frame index rendered for live preview.
    pub preview_frame: usize,
    /// Optional animation keyframes evaluated across video frames.
    pub keyframes: Vec<Keyframe>,
    /// Requested CPU worker threads (`0` selects the active multicore policy default).
    pub workers: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            base: FrameParams::default(),
            preview_focus: false,
            preview_frame: 0,
            keyframes: Vec::new(),
            workers: 0,
        }
    }
}

impl Settings {
    /// Parse and validate settings from a JSON operation request.
    pub fn from_json(request: &Value) -> R<Self> {
        let obj = request
            .as_object()
            .ok_or("The tilt_shift request must be a JSON object")?;
        let mut settings = Settings::default();
        settings.base.position = number_field(obj, "position", settings.base.position)?;
        settings.base.angle = number_field(obj, "angle", settings.base.angle)?;
        settings.base.focus_width = number_field(obj, "focus_width", settings.base.focus_width)?;
        settings.base.transition_width =
            number_field(obj, "transition_width", settings.base.transition_width)?;
        settings.base.max_blur = number_field(obj, "max_blur", settings.base.max_blur)?;
        settings.base.saturation = number_field(obj, "saturation", settings.base.saturation)?;
        settings.base.contrast = number_field(obj, "contrast", settings.base.contrast)?;
        if let Some(value) = obj.get("preview_focus") {
            if !value.is_null() {
                settings.preview_focus = value
                    .as_bool()
                    .ok_or_else(|| format!("preview_focus must be true or false, got {value}"))?;
            }
        }
        if let Some(value) = obj.get("preview_frame") {
            if !value.is_null() {
                let number = value
                    .as_u64()
                    .ok_or_else(|| format!("preview_frame must be a whole number, got {value}"))?;
                settings.preview_frame = usize::try_from(number)
                    .map_err(|_| format!("preview_frame carries {number}, which is out of range"))?;
            }
        }
        if let Some(value) = obj.get("workers") {
            if !value.is_null() {
                let number = value
                    .as_u64()
                    .ok_or_else(|| format!("workers must be a whole number, got {value}"))?;
                settings.workers = usize::try_from(number)
                    .map_err(|_| format!("workers carries {number}, which is out of range"))?;
            }
        }
        if let Some(value) = obj.get("keyframes") {
            if !value.is_null() {
                let list = value
                    .as_array()
                    .ok_or_else(|| format!("keyframes must be an array, got {value}"))?;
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

    /// Validate base parameters and every configured keyframe.
    pub fn validate(&self) -> R<()> {
        self.base.validate()?;
        for kf in &self.keyframes {
            kf.validate()?;
        }
        Ok(())
    }

    /// Resolve effective optical and color parameters at timestamp `time_seconds`.
    pub fn resolve_at_time(&self, time_seconds: f64, fps: (u32, u32)) -> FrameParams {
        if self.keyframes.is_empty() {
            return self.base;
        }
        let mut timed: Vec<(f64, &Keyframe)> = self
            .keyframes
            .iter()
            .map(|kf| (kf.resolve_time_seconds(fps), kf))
            .collect();
        timed.sort_by(|a, b| a.0.total_cmp(&b.0));
        FrameParams {
            position: eval_track(&timed, time_seconds, self.base.position, |k| k.position),
            angle: eval_track(&timed, time_seconds, self.base.angle, |k| k.angle),
            focus_width: eval_track(&timed, time_seconds, self.base.focus_width, |k| {
                k.focus_width
            })
            .max(0.0),
            transition_width: eval_track(&timed, time_seconds, self.base.transition_width, |k| {
                k.transition_width
            })
            .max(0.0),
            max_blur: eval_track(&timed, time_seconds, self.base.max_blur, |k| k.max_blur)
                .max(0.0),
            saturation: eval_track(&timed, time_seconds, self.base.saturation, |k| k.saturation)
                .max(0.0),
            contrast: eval_track(&timed, time_seconds, self.base.contrast, |k| k.contrast)
                .max(0.0),
        }
    }

    /// Resolve effective optical and color parameters at zero-based video frame `frame_index`.
    pub fn resolve_at_frame(&self, frame_index: usize, fps: (u32, u32)) -> FrameParams {
        let num = f64::from(fps.0.max(1));
        let den = f64::from(fps.1.max(1));
        let time_seconds = frame_index as f64 * den / num;
        self.resolve_at_time(time_seconds, fps)
    }
}

fn eval_track(
    timed: &[(f64, &Keyframe)],
    time_seconds: f64,
    fallback: f64,
    extract: impl Fn(&Keyframe) -> Option<f64>,
) -> f64 {
    let mut points: Vec<(f64, f64, Easing)> = Vec::new();
    for &(t, kf) in timed {
        if let Some(value) = extract(kf) {
            points.push((t, value, kf.easing));
        }
    }
    if points.is_empty() {
        return fallback;
    }
    if time_seconds <= points[0].0 {
        return points[0].1;
    }
    let last = points.len() - 1;
    if time_seconds >= points[last].0 {
        return points[last].1;
    }
    for pair in points.windows(2) {
        let (t0, v0, easing) = pair[0];
        let (t1, v1, _) = pair[1];
        if time_seconds <= t1 {
            let span = t1 - t0;
            if span <= 0.0 {
                return v1;
            }
            let u = (time_seconds - t0) / span;
            let f = easing.evaluate(u);
            if v0 == v1 {
                return v0;
            }
            return v0 * (1.0 - f) + v1 * f;
        }
    }
    points[last].1
}

fn number_field(
    obj: &serde_json::Map<String, Value>,
    key: &str,
    default: f64,
) -> R<f64> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_f64()
            .filter(|n| n.is_finite())
            .ok_or_else(|| format!("{key} must be a finite number, got {value}")),
    }
}

fn opt_number_field(
    obj: &serde_json::Map<String, Value>,
    key: &str,
) -> R<Option<f64>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .filter(|n| n.is_finite())
            .map(Some)
            .ok_or_else(|| format!("keyframe {key} must be a finite number, got {value}")),
    }
}

/// Refuse any request carrying unknown top-level fields.
pub fn validate_request_object(fields: &serde_json::Map<String, Value>) -> R<()> {
    for key in fields.keys() {
        if !REQUEST_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown tilt_shift field '{key}'"));
        }
    }
    Ok(())
}

/// Validate persisted `tilt_shift` saved defaults before saving or loading.
pub fn validate_defaults(input: &Value) -> R<()> {
    let fields = input
        .as_object()
        .ok_or("The tilt_shift defaults must be a JSON object")?;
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

// ---------------------------------------------------------------------------
// Focus-band geometry and blur mask
// ---------------------------------------------------------------------------

/// Signed perpendicular distance from the rotated focus-band center line in
/// normalized picture coordinates.
///
/// At `angle_deg == 0.0`, this equals `(y + 0.5) / height - position`.
#[inline]
pub fn signed_band_distance(
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    position: f64,
    angle_deg: f64,
) -> f64 {
    let nx = (x as f64 + 0.5) / width.max(1) as f64;
    let ny = (y as f64 + 0.5) / height.max(1) as f64;
    let (sin_a, cos_a) = angle_deg.to_radians().sin_cos();
    -(nx - 0.5) * sin_a + (ny - 0.5) * cos_a - (position - 0.5)
}

/// Smoothstep blur weight in `[0.0, 1.0]` at signed perpendicular distance
/// `signed_dist`.
///
/// Returns `0.0` inside the sharp focus band (`|d| <= focus_width / 2`),
/// `1.0` beyond the outer transition boundary (`|d| >= focus_width / 2 + transition_width`),
/// and a C1-smooth cubic Hermite ramp across the transition zone.
#[inline]
pub fn blur_weight(signed_dist: f64, focus_width: f64, transition_width: f64) -> f64 {
    let d = signed_dist.abs();
    let half_focus = focus_width * 0.5;
    if d <= half_focus {
        return 0.0;
    }
    if transition_width <= 0.0 {
        return 1.0;
    }
    let u = ((d - half_focus) / transition_width).clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

// ---------------------------------------------------------------------------
// Measured execution report
// ---------------------------------------------------------------------------

/// Measured statistics returned for one tilt-shift picture or video run.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    /// Total pixels processed across all frames.
    pub pixels: u64,
    /// Pixels strictly inside the sharp focus band (`blur_weight == 0`).
    pub in_focus_pixels: u64,
    /// Pixels inside the blur transition zone (`0 < blur_weight < 1`).
    pub transition_pixels: u64,
    /// Pixels at full maximum blur (`blur_weight >= 1`).
    pub max_blur_pixels: u64,
    /// Number of frames processed.
    pub frames: u64,
    /// Maximum number of optical blur pyramid levels evaluated for a frame.
    pub blur_levels: usize,
    /// Active CPU worker threads used per frame.
    pub workers: usize,
    /// Explicit user-requested worker count (`0` when policy automatic).
    pub requested_workers: usize,
    /// Total processing time in milliseconds.
    pub elapsed_ms: u128,
    /// Parameters evaluated on the first frame.
    pub first_frame_params: FrameParams,
    /// Parameters evaluated on the last frame.
    pub last_frame_params: FrameParams,
    /// Whether the focus-region guide overlay was drawn.
    pub preview_focus: bool,
}

impl Default for Report {
    fn default() -> Self {
        Self {
            pixels: 0,
            in_focus_pixels: 0,
            transition_pixels: 0,
            max_blur_pixels: 0,
            frames: 0,
            blur_levels: 0,
            workers: 0,
            requested_workers: 0,
            elapsed_ms: 0,
            first_frame_params: FrameParams::default(),
            last_frame_params: FrameParams::default(),
            preview_focus: false,
        }
    }
}

impl Report {
    /// Merge another frame's measured report into this clip report.
    pub fn merge(&mut self, other: &Report) {
        if self.frames == 0 {
            *self = other.clone();
            return;
        }
        self.pixels += other.pixels;
        self.in_focus_pixels += other.in_focus_pixels;
        self.transition_pixels += other.transition_pixels;
        self.max_blur_pixels += other.max_blur_pixels;
        self.frames += other.frames;
        self.blur_levels = self.blur_levels.max(other.blur_levels);
        self.workers = self.workers.max(other.workers);
        self.elapsed_ms = self.elapsed_ms.saturating_add(other.elapsed_ms);
        self.last_frame_params = other.last_frame_params;
        self.preview_focus = self.preview_focus || other.preview_focus;
    }

    /// Serialize this report for CLI, RPC, and GUI receipts.
    pub fn to_json(&self, settings: &Settings) -> Value {
        let denom = self.pixels.max(1) as f64;
        json!({
            "position": self.first_frame_params.position,
            "angle": self.first_frame_params.angle,
            "focus_width": self.first_frame_params.focus_width,
            "transition_width": self.first_frame_params.transition_width,
            "max_blur": self.first_frame_params.max_blur,
            "saturation": self.first_frame_params.saturation,
            "contrast": self.first_frame_params.contrast,
            "preview_focus": self.preview_focus,
            "keyframes": settings.keyframes.len(),
            "first_frame": self.first_frame_params.to_json(),
            "last_frame": self.last_frame_params.to_json(),
            "frames": self.frames,
            "pixels": self.pixels,
            "in_focus_pixels": self.in_focus_pixels,
            "transition_pixels": self.transition_pixels,
            "max_blur_pixels": self.max_blur_pixels,
            "in_focus_share": self.in_focus_pixels as f64 / denom,
            "transition_share": self.transition_pixels as f64 / denom,
            "max_blur_share": self.max_blur_pixels as f64 / denom,
            "blur_levels": self.blur_levels,
            "workers": self.workers,
            "requested_workers": self.requested_workers,
            "elapsed_ms": self.elapsed_ms,
        })
    }
}

// ---------------------------------------------------------------------------
// Memory-budgeted working buffer & multicore worker policy
// ---------------------------------------------------------------------------

struct WorkBuffer<T> {
    data: Vec<T>,
    lease: DispatchLease,
}

impl<T> WorkBuffer<T> {
    fn allocate(count: usize, policy: &BudgetPolicy, purpose: &str) -> R<Self> {
        let byte_count = |len: usize| {
            len.checked_mul(std::mem::size_of::<T>())
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or_else(|| format!("Tilt-shift {purpose} byte count overflows"))
        };
        let bytes = byte_count(count)?;
        let mut lease = reserve_dispatch(policy, bytes, None)
            .map_err(|err| format!("Tilt-shift {purpose} ({bytes} bytes): {err}"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(count)
            .map_err(|err| format!("Tilt-shift could not allocate {purpose}: {err}"))?;
        lease
            .resize(policy, byte_count(data.capacity())?)
            .map_err(|err| format!("Tilt-shift {purpose}: {err}"))?;
        Ok(Self { data, lease })
    }
}

/// Effective CPU worker threads for a picture of `height` rows.
///
/// When `requested == 0`, uses multicore CPU processing by default (and all
/// available CPU cores in Performance/YOLO modes). Explicit non-zero user
/// worker counts are honored without artificial caps, bounded only by the
/// picture height so every worker owns at least one row.
pub fn effective_workers(height: usize, requested: usize, policy: &BudgetPolicy) -> usize {
    let chosen = if requested == 0 {
        if policy.mode.is_yolo() {
            policy.runtime_limits().cpu_cores.max(1)
        } else {
            crate::memory_budget::shared_parallel_encodes().unwrap_or_else(|| {
                crate::memory_budget::auto_parallel_encodes(
                    policy.mode,
                    policy.runtime_limits().cpu_cores,
                )
            })
        }
    } else {
        requested
    };
    chosen.max(1).min(height.max(1))
}

fn band_ranges(height: usize, workers: usize) -> Vec<(usize, usize)> {
    if height == 0 {
        return Vec::new();
    }
    let bands = workers.max(1).min(height);
    let base = height / bands;
    let extra = height % bands;
    let mut out = Vec::with_capacity(bands);
    let mut top = 0usize;
    for idx in 0..bands {
        let rows = base + usize::from(idx < extra);
        out.push((top, top + rows));
        top += rows;
    }
    out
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

/// Run a row-parallel closure over disjoint horizontal row bands of `dst`,
/// propagating any worker spawn failure or panic as a scoped error.
fn parallel_row_bands<T: Send, F>(
    dst: &mut [T],
    width: usize,
    height: usize,
    workers: usize,
    f: F,
) -> R<usize>
where
    F: Fn(usize, &mut [T]) + Sync,
{
    let ranges = band_ranges(height, workers);
    if ranges.is_empty() {
        return Ok(0);
    }
    if ranges.len() == 1 {
        f(0, dst);
        return Ok(1);
    }
    let mut slices = Vec::with_capacity(ranges.len());
    let mut rest = dst;
    for (start_row, end_row) in ranges {
        let rows = end_row - start_row;
        let (head, tail) = rest.split_at_mut(rows * width);
        slices.push((start_row, head));
        rest = tail;
    }
    let f_ref = &f;
    let mut worker_error: Option<String> = None;
    let mut spawned = 0usize;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(slices.len());
        for (band_index, (start_row, slice)) in slices.into_iter().enumerate() {
            match std::thread::Builder::new().spawn_scoped(scope, move || {
                f_ref(start_row, slice);
            }) {
                Ok(handle) => {
                    spawned += 1;
                    handles.push((band_index, handle));
                }
                Err(err) => {
                    if worker_error.is_none() {
                        worker_error = Some(format!(
                            "Tilt-shift worker band {} could not start: {err}",
                            band_index + 1
                        ));
                    }
                    break;
                }
            }
        }
        for (band_index, handle) in handles {
            if let Err(payload) = handle.join() {
                if worker_error.is_none() {
                    worker_error = Some(format!(
                        "Tilt-shift worker band {} panicked: {}",
                        band_index + 1,
                        panic_message(payload.as_ref())
                    ));
                }
            }
        }
    });
    if let Some(err) = worker_error {
        return Err(err);
    }
    Ok(spawned.max(1))
}

// ---------------------------------------------------------------------------
// Incremental premultiplied-alpha separable Gaussian blur
// ---------------------------------------------------------------------------

/// Build strictly increasing blur radii from `0.0` to `max_blur`.
fn blur_radius_schedule(max_blur: f64) -> Vec<f64> {
    if !max_blur.is_finite() || max_blur <= 1e-6 {
        return vec![0.0];
    }
    let mut radii = vec![0.0];
    let mut r = 1.0f64.min(max_blur);
    while r < max_blur - 1e-6 {
        radii.push(r);
        let next = (r * 1.35).max(r + 1.0);
        if !next.is_finite() || max_blur - next < 0.35 * (next - r) {
            break;
        }
        r = next;
    }
    radii.push(max_blur);
    radii
}

/// Build strictly increasing blur radii tailored to a `width x height` frame,
/// avoiding thousands of redundant intermediate levels above the asymptotic
/// clamped-blur convergence scale while preserving all finite `max_blur` values
/// with no artificial cap.
fn blur_radius_schedule_for_frame(
    max_blur: f64,
    width: usize,
    height: usize,
    min_local_r: Option<f64>,
) -> Vec<f64> {
    if !max_blur.is_finite() || max_blur <= 1e-6 {
        return vec![0.0];
    }
    let max_dim = width.max(height).max(1) as f64;
    // Above `1e6 * max_dim`, the clamped box blur differs from the infinite-radius
    // limit by at most `0.5e-6` per pass (< 0.04 of a 16-bit code value).
    let r_sat = max_dim * 1_000_000.0;
    if max_blur <= r_sat {
        return blur_radius_schedule(max_blur);
    }
    let Some(min_r) = min_local_r else {
        return vec![0.0];
    };
    if min_r >= r_sat {
        return vec![0.0, r_sat, max_blur];
    }
    let mut radii = vec![0.0];
    let mut r = if min_r > 1.35 {
        (min_r / 1.35).min(r_sat)
    } else {
        1.0f64.min(r_sat)
    };
    while r < r_sat - 1e-6 {
        radii.push(r);
        let next = (r * 1.35).max(r + 1.0);
        if !next.is_finite() || r_sat - next < 0.35 * (next - r) {
            break;
        }
        r = next;
    }
    radii.push(r_sat);
    radii.push(max_blur);
    radii
}

/// Overflow-free incremental Gaussian standard deviation `sqrt(s_curr^2 - s_prev^2)`.
#[inline]
fn delta_gaussian_sigma(s_prev: f64, s_curr: f64) -> f64 {
    if !s_curr.is_finite() || s_curr <= s_prev || s_curr <= 0.0 {
        return 0.0;
    }
    let ratio = (s_prev / s_curr).clamp(0.0, 1.0);
    s_curr * (1.0 - ratio * ratio).max(0.0).sqrt()
}

/// Normalized 1D symmetric Gaussian kernel for standard deviation `sigma`.
fn gaussian_kernel_1d(sigma: f64) -> Vec<f32> {
    let radius = (sigma * 2.5).ceil().max(1.0) as usize;
    let inv_two_var = 1.0 / (2.0 * sigma * sigma);
    let mut kernel = Vec::with_capacity(radius * 2 + 1);
    let mut sum = 0.0f64;
    for i in -(radius as isize)..=(radius as isize) {
        let d = i as f64;
        let w = (-d * d * inv_two_var).exp();
        kernel.push(w);
        sum += w;
    }
    let inv_sum = 1.0 / sum;
    kernel.into_iter().map(|w| (w * inv_sum) as f32).collect()
}

/// Radius for one pass of the Kovesi 3-pass separable box blur.
#[derive(Clone, Copy, Debug, PartialEq)]
enum BoxRadius {
    /// Exact integer radius representable in `usize`.
    Exact(usize),
    /// Finite radius exceeding `usize::MAX`.
    Huge(f64),
}

impl BoxRadius {
    #[inline]
    fn is_zero(self) -> bool {
        matches!(self, BoxRadius::Exact(0))
    }

    /// Return `Some(r)` only when `r < dim - 1` so the sliding window operates
    /// strictly within the finite buffer dimensions; otherwise callers use the
    /// O(dim) clamped full-span formula with `self.as_f64()`.
    #[inline]
    fn sliding_within(self, dim: usize) -> Option<usize> {
        match self {
            BoxRadius::Exact(r) if r < dim.saturating_sub(1) => Some(r),
            _ => None,
        }
    }

    #[inline]
    fn as_f64(self) -> f64 {
        match self {
            BoxRadius::Exact(r) => r as f64,
            BoxRadius::Huge(r) => r,
        }
    }
}

/// Kovesi exact-sigma 3-pass symmetric box blur radii with checked arithmetic
/// across all finite `sigma > 0.0` (up to `f64::MAX`).
fn box_blur_radii_for_sigma(sigma: f64) -> [BoxRadius; 3] {
    if !sigma.is_finite() || sigma <= 0.0 {
        return [BoxRadius::Exact(0); 3];
    }
    const MAX_EXACT_SIGMA: f64 = (usize::MAX / 4) as f64;
    if sigma >= MAX_EXACT_SIGMA {
        return [BoxRadius::Huge(sigma); 3];
    }
    let ideal = (2.0 * sigma).hypot(1.0);
    let wl_floor = ideal.floor();
    if !wl_floor.is_finite() || wl_floor >= (usize::MAX - 2) as f64 {
        return [BoxRadius::Huge(sigma); 3];
    }
    let mut wl = wl_floor as usize;
    if wl % 2 == 0 {
        wl = wl.saturating_sub(1);
    }
    wl = wl.max(1);
    let Some(wu) = wl.checked_add(2) else {
        return [BoxRadius::Huge(sigma); 3];
    };

    // Algebraically equivalent to Kovesi's `(12*sigma^2 - 3*wl^2 - 12*wl - 9) / (-4*wl - 4)`:
    // use checked `wl * wl` while exact in IEEE-754 integers, and the factored
    // `0.75 * (wu - ideal) * ((wu + ideal) / (wl + 1))` identity otherwise so
    // neither integer nor floating-point squaring can overflow.
    let m_ideal = if let Some(wl_sq) = wl.checked_mul(wl) {
        if (wl_sq as u128) <= (1u128 << 52) && (12.0 * sigma * sigma).is_finite() {
            (12.0 * sigma * sigma - 3.0 * (wl_sq as f64) - 12.0 * (wl as f64) - 9.0)
                / (-4.0 * (wl as f64) - 4.0)
        } else {
            let wl_f = wl as f64;
            let wu_f = wu as f64;
            0.75 * (wu_f - ideal) * ((wu_f + ideal) / (wl_f + 1.0))
        }
    } else {
        let wl_f = wl as f64;
        let wu_f = wu as f64;
        0.75 * (wu_f - ideal) * ((wu_f + ideal) / (wl_f + 1.0))
    };

    let m = m_ideal.round().clamp(0.0, 3.0) as usize;
    let mut radii = [BoxRadius::Exact(0); 3];
    for (idx, slot) in radii.iter_mut().enumerate() {
        let w = if idx < m { wl } else { wu };
        *slot = BoxRadius::Exact(w / 2);
    }
    radii
}

/// Apply one separable horizontal + vertical Gaussian pass with standard
/// deviation `sigma` from `src` into `dst`, using `temp` as intermediate scratch.
fn separable_gaussian_rgba(
    src: &[[f32; 4]],
    temp: &mut [[f32; 4]],
    dst: &mut [[f32; 4]],
    width: usize,
    height: usize,
    sigma: f64,
    workers: usize,
) -> R<()> {
    if !sigma.is_finite() || sigma <= 1e-5 {
        dst.copy_from_slice(src);
        return Ok(());
    }
    if sigma <= 8.0 {
        let kernel = gaussian_kernel_1d(sigma);
        let radius = kernel.len() / 2;
        let max_x = width.saturating_sub(1) as isize;
        let max_y = height.saturating_sub(1) as isize;

        // Horizontal pass: src -> temp
        parallel_row_bands(temp, width, height, workers, |start_row, out_band| {
            let rows = out_band.len() / width;
            for local_y in 0..rows {
                let y = start_row + local_y;
                let src_row = &src[y * width..(y + 1) * width];
                let dst_row = &mut out_band[local_y * width..(local_y + 1) * width];
                for x in 0..width {
                    let mut acc = [0.0f32; 4];
                    let ix = x as isize;
                    for (k, &weight) in kernel.iter().enumerate() {
                        let sx = (ix + k as isize - radius as isize).clamp(0, max_x) as usize;
                        let p = src_row[sx];
                        acc[0] += p[0] * weight;
                        acc[1] += p[1] * weight;
                        acc[2] += p[2] * weight;
                        acc[3] += p[3] * weight;
                    }
                    dst_row[x] = acc;
                }
            }
        })?;

        // Vertical pass: temp -> dst
        let temp_ref: &[[f32; 4]] = temp;
        parallel_row_bands(dst, width, height, workers, |start_row, out_band| {
            let rows = out_band.len() / width;
            for local_y in 0..rows {
                let y = start_row + local_y;
                let iy = y as isize;
                let dst_row = &mut out_band[local_y * width..(local_y + 1) * width];
                for p in dst_row.iter_mut() {
                    *p = [0.0; 4];
                }
                for (k, &weight) in kernel.iter().enumerate() {
                    let sy = (iy + k as isize - radius as isize).clamp(0, max_y) as usize;
                    let src_row = &temp_ref[sy * width..(sy + 1) * width];
                    for x in 0..width {
                        let p = src_row[x];
                        let d = &mut dst_row[x];
                        d[0] += p[0] * weight;
                        d[1] += p[1] * weight;
                        d[2] += p[2] * weight;
                        d[3] += p[3] * weight;
                    }
                }
            }
        })?;
        return Ok(());
    }

    // Large sigma: O(1)-per-pixel Kovesi 3-pass separable box blur with
    // O(min(radius, dim)) initialization (never proportional to radius).
    let box_radii = box_blur_radii_for_sigma(sigma);
    dst.copy_from_slice(src);
    let max_x = width.saturating_sub(1);
    let max_y = height.saturating_sub(1);
    for radius in box_radii {
        if radius.is_zero() {
            continue;
        }

        // Horizontal pass: dst -> temp
        if let Some(r) = radius.sliding_within(width) {
            let window_len = r
                .checked_mul(2)
                .and_then(|v| v.checked_add(1))
                .ok_or("Tilt-shift horizontal blur window overflows")?;
            let inv = 1.0f64 / (window_len as f64);
            let r_f = r as f64;
            let src_ref: &[[f32; 4]] = dst;
            parallel_row_bands(temp, width, height, workers, |start_row, out_band| {
                let rows = out_band.len() / width;
                for local_y in 0..rows {
                    let y = start_row + local_y;
                    let src_row = &src_ref[y * width..(y + 1) * width];
                    let dst_row = &mut out_band[local_y * width..(local_y + 1) * width];
                    let p0 = src_row[0];
                    let mut sum = [
                        f64::from(p0[0]) * r_f,
                        f64::from(p0[1]) * r_f,
                        f64::from(p0[2]) * r_f,
                        f64::from(p0[3]) * r_f,
                    ];
                    for p in &src_row[..=r] {
                        for ch in 0..4 {
                            sum[ch] += f64::from(p[ch]);
                        }
                    }
                    for x in 0..width {
                        dst_row[x] = [
                            (sum[0] * inv) as f32,
                            (sum[1] * inv) as f32,
                            (sum[2] * inv) as f32,
                            (sum[3] * inv) as f32,
                        ];
                        let sub = src_row[x.saturating_sub(r)];
                        let add = src_row[x.saturating_add(r).saturating_add(1).min(max_x)];
                        for ch in 0..4 {
                            sum[ch] += f64::from(add[ch]) - f64::from(sub[ch]);
                        }
                    }
                }
            })?;
        } else if width <= 1 {
            temp.copy_from_slice(dst);
        } else {
            // Radius >= width - 1: every window covers the entire row plus
            // exact closed-form left/right edge clamp multiplicities in O(width).
            let r_f = radius.as_f64();
            let inv_r = 1.0 / r_f;
            let denom = 2.0 + inv_r;
            let w_int = inv_r / denom;
            let max_xf = max_x as f64;
            let src_ref: &[[f32; 4]] = dst;
            parallel_row_bands(temp, width, height, workers, |start_row, out_band| {
                let rows = out_band.len() / width;
                for local_y in 0..rows {
                    let y = start_row + local_y;
                    let src_row = &src_ref[y * width..(y + 1) * width];
                    let dst_row = &mut out_band[local_y * width..(local_y + 1) * width];
                    let mut total = [0.0f64; 4];
                    for p in src_row {
                        for ch in 0..4 {
                            total[ch] += f64::from(p[ch]);
                        }
                    }
                    let first = src_row[0];
                    let last = src_row[max_x];
                    for x in 0..width {
                        let xf = x as f64;
                        let w_left = (1.0 - xf * inv_r).max(0.0) / denom;
                        let w_right = (1.0 + (xf - max_xf) * inv_r).max(0.0) / denom;
                        dst_row[x] = [
                            (w_left * f64::from(first[0])
                                + w_int * total[0]
                                + w_right * f64::from(last[0]))
                                as f32,
                            (w_left * f64::from(first[1])
                                + w_int * total[1]
                                + w_right * f64::from(last[1]))
                                as f32,
                            (w_left * f64::from(first[2])
                                + w_int * total[2]
                                + w_right * f64::from(last[2]))
                                as f32,
                            (w_left * f64::from(first[3])
                                + w_int * total[3]
                                + w_right * f64::from(last[3]))
                                as f32,
                        ];
                    }
                }
            })?;
        }

        // Vertical pass: temp -> dst
        if let Some(r) = radius.sliding_within(height) {
            let window_len = r
                .checked_mul(2)
                .and_then(|v| v.checked_add(1))
                .ok_or("Tilt-shift vertical blur window overflows")?;
            let inv = 1.0f64 / (window_len as f64);
            let temp_ref: &[[f32; 4]] = temp;
            parallel_row_bands(dst, width, height, workers, |start_row, out_band| {
                let rows = out_band.len() / width;
                let mut col_sums = vec![[0.0f64; 4]; width];
                let top_pad = r.saturating_sub(start_row) as f64;
                let lo = start_row.saturating_sub(r);
                let hi = start_row.saturating_add(r).min(max_y);
                let bot_pad = start_row.saturating_add(r).saturating_sub(max_y) as f64;
                if top_pad > 0.0 {
                    let first_row = &temp_ref[..width];
                    for x in 0..width {
                        let p = first_row[x];
                        for ch in 0..4 {
                            col_sums[x][ch] += f64::from(p[ch]) * top_pad;
                        }
                    }
                }
                for sy in lo..=hi {
                    let row = &temp_ref[sy * width..(sy + 1) * width];
                    for x in 0..width {
                        let p = row[x];
                        for ch in 0..4 {
                            col_sums[x][ch] += f64::from(p[ch]);
                        }
                    }
                }
                if bot_pad > 0.0 {
                    let last_row = &temp_ref[max_y * width..(max_y + 1) * width];
                    for x in 0..width {
                        let p = last_row[x];
                        for ch in 0..4 {
                            col_sums[x][ch] += f64::from(p[ch]) * bot_pad;
                        }
                    }
                }
                for local_y in 0..rows {
                    let y = start_row + local_y;
                    let dst_row = &mut out_band[local_y * width..(local_y + 1) * width];
                    for x in 0..width {
                        let s = col_sums[x];
                        dst_row[x] = [
                            (s[0] * inv) as f32,
                            (s[1] * inv) as f32,
                            (s[2] * inv) as f32,
                            (s[3] * inv) as f32,
                        ];
                    }
                    if local_y + 1 < rows {
                        let sub_y = y.saturating_sub(r);
                        let add_y = y.saturating_add(r).saturating_add(1).min(max_y);
                        let sub_row = &temp_ref[sub_y * width..(sub_y + 1) * width];
                        let add_row = &temp_ref[add_y * width..(add_y + 1) * width];
                        for x in 0..width {
                            let sub = sub_row[x];
                            let add = add_row[x];
                            for ch in 0..4 {
                                col_sums[x][ch] += f64::from(add[ch]) - f64::from(sub[ch]);
                            }
                        }
                    }
                }
            })?;
        } else if height <= 1 {
            dst.copy_from_slice(temp);
        } else {
            // Radius >= height - 1: every column window covers the full column
            // plus exact closed-form top/bottom edge clamp multiplicities in O(height).
            let r_f = radius.as_f64();
            let inv_r = 1.0 / r_f;
            let denom = 2.0 + inv_r;
            let w_int = inv_r / denom;
            let max_yf = max_y as f64;
            let temp_ref: &[[f32; 4]] = temp;
            let mut col_totals = vec![[0.0f64; 4]; width];
            for y in 0..height {
                let row = &temp_ref[y * width..(y + 1) * width];
                for x in 0..width {
                    let p = row[x];
                    for ch in 0..4 {
                        col_totals[x][ch] += f64::from(p[ch]);
                    }
                }
            }
            let first_row = &temp_ref[..width];
            let last_row = &temp_ref[max_y * width..(max_y + 1) * width];
            let totals_ref: &[[f64; 4]] = &col_totals;
            parallel_row_bands(dst, width, height, workers, |start_row, out_band| {
                let rows = out_band.len() / width;
                for local_y in 0..rows {
                    let y = start_row + local_y;
                    let yf = y as f64;
                    let w_top = (1.0 - yf * inv_r).max(0.0) / denom;
                    let w_bot = (1.0 + (yf - max_yf) * inv_r).max(0.0) / denom;
                    let dst_row = &mut out_band[local_y * width..(local_y + 1) * width];
                    for x in 0..width {
                        let first = first_row[x];
                        let last = last_row[x];
                        let tot = totals_ref[x];
                        dst_row[x] = [
                            (w_top * f64::from(first[0])
                                + w_int * tot[0]
                                + w_bot * f64::from(last[0]))
                                as f32,
                            (w_top * f64::from(first[1])
                                + w_int * tot[1]
                                + w_bot * f64::from(last[1]))
                                as f32,
                            (w_top * f64::from(first[2])
                                + w_int * tot[2]
                                + w_bot * f64::from(last[2]))
                                as f32,
                            (w_top * f64::from(first[3])
                                + w_int * tot[3]
                                + w_bot * f64::from(last[3]))
                                as f32,
                        ];
                    }
                }
            })?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Miniature grading and focus-region overlay
// ---------------------------------------------------------------------------

/// Apply contrast around mid-gray (`0.5`) and Rec. 709 luma-preserving saturation.
#[inline]
pub fn grade_rgb(rgb: [f64; 3], contrast: f64, saturation: f64) -> [f64; 3] {
    let mut c = [
        ((rgb[0] - 0.5) * contrast + 0.5).clamp(0.0, 1.0),
        ((rgb[1] - 0.5) * contrast + 0.5).clamp(0.0, 1.0),
        ((rgb[2] - 0.5) * contrast + 0.5).clamp(0.0, 1.0),
    ];
    if (saturation - 1.0).abs() > 1e-12 {
        let luma = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        c[0] = (luma + (c[0] - luma) * saturation).clamp(0.0, 1.0);
        c[1] = (luma + (c[1] - luma) * saturation).clamp(0.0, 1.0);
        c[2] = (luma + (c[2] - luma) * saturation).clamp(0.0, 1.0);
    }
    c
}

#[inline]
fn blend_tint(rgb: [f64; 3], tint: [f64; 3], strength: f64) -> [f64; 3] {
    let inv = 1.0 - strength;
    [
        (rgb[0] * inv + tint[0] * strength).clamp(0.0, 1.0),
        (rgb[1] * inv + tint[1] * strength).clamp(0.0, 1.0),
        (rgb[2] * inv + tint[2] * strength).clamp(0.0, 1.0),
    ]
}

/// Overlay focus-band boundaries, transition falloff tint, and center axis line.
#[inline]
fn apply_focus_overlay(
    rgb: [f64; 3],
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    signed_dist: f64,
    weight: f64,
    params: &FrameParams,
) -> [f64; 3] {
    let min_dim = width.min(height).max(1) as f64;
    let line_half = (1.25 / min_dim).max(0.0025);
    let abs_d = signed_dist.abs();
    let half_focus = params.focus_width * 0.5;
    let outer_edge = half_focus + params.transition_width;

    // Subtle zone wash so the sharp band, transition ramp, and full-blur zone
    // are immediately legible at a glance.
    let mut out = if weight <= 0.0 {
        rgb
    } else if weight < 1.0 {
        // Cool cyan wash over transition ramp.
        blend_tint(rgb, [0.12, 0.76, 1.0], 0.14 + 0.14 * weight)
    } else {
        // Warm coral-amber wash over full-blur miniature background/foreground.
        blend_tint(rgb, [1.0, 0.36, 0.22], 0.22)
    };

    // Dashed pattern along the focus line direction.
    let (sin_a, cos_a) = params.angle.to_radians().sin_cos();
    let along = x as f64 * cos_a + y as f64 * sin_a;
    let dash_on = ((along.rem_euclid(16.0)) as usize) < 9;

    // Crisp solid cyan focus-band edges.
    if (abs_d - half_focus).abs() <= line_half {
        out = blend_tint(out, [0.18, 0.96, 1.0], 0.88);
    } else if params.transition_width > 0.0
        && (abs_d - outer_edge).abs() <= line_half
        && dash_on
    {
        // Dashed amber outer transition edges.
        out = blend_tint(out, [1.0, 0.78, 0.18], 0.78);
    } else if abs_d <= line_half * 0.7 && dash_on {
        // Subtle dashed white center focus plane axis.
        out = blend_tint(out, [1.0, 1.0, 1.0], 0.55);
    }

    out
}

// ---------------------------------------------------------------------------
// Core float-RGBA tilt-shift pipeline (shared by 8-bit & 16-bit paths)
// ---------------------------------------------------------------------------

/// Execute the tilt-shift miniature effect over normalized straight-alpha
/// RGBA pixels `src_rgba` (`[r, g, b, a]` in `[0.0, 1.0]`), writing the
/// graded and selectively blurred output into `out_rgba` while preserving
/// each pixel's original alpha channel verbatim.
fn execute_tilt_shift_f32(
    src_rgba: &[[f32; 4]],
    out_rgba: &mut [[f32; 4]],
    width: usize,
    height: usize,
    params: &FrameParams,
    preview_focus: bool,
    requested_workers: usize,
    policy: &BudgetPolicy,
) -> R<Report> {
    let started = Instant::now();
    params.validate()?;
    let count = width
        .checked_mul(height)
        .ok_or("Tilt-shift picture dimensions overflow")?;
    if width == 0 || height == 0 {
        return Ok(Report {
            frames: 1,
            workers: 0,
            requested_workers,
            elapsed_ms: started.elapsed().as_millis(),
            first_frame_params: *params,
            last_frame_params: *params,
            preview_focus,
            ..Report::default()
        });
    }
    if src_rgba.len() < count || out_rgba.len() < count {
        return Err("Tilt-shift pixel buffer is smaller than picture dimensions".into());
    }
    let workers = effective_workers(height, requested_workers, policy);

    // Precompute per-pixel signed distance and blur weight into a compact buffer.
    let mut mask_buf = WorkBuffer::<[f32; 2]>::allocate(count, policy, "focus mask")?;
    mask_buf.data.resize(count, [0.0; 2]);
    let (sin_a, cos_a) = params.angle.to_radians().sin_cos();
    let inv_w = 1.0 / width as f64;
    let inv_h = 1.0 / height as f64;
    let pos_shift = params.position - 0.5;
    let focus_width = params.focus_width;
    let transition_width = params.transition_width;

    let actual_workers = parallel_row_bands(
        &mut mask_buf.data,
        width,
        height,
        workers,
        |start_row, band| {
            let rows = band.len() / width;
            for local_y in 0..rows {
                let y = start_row + local_y;
                let ny_shift = (y as f64 + 0.5) * inv_h - 0.5;
                let row_term = ny_shift * cos_a - pos_shift;
                let row_slice = &mut band[local_y * width..(local_y + 1) * width];
                for x in 0..width {
                    let nx_shift = (x as f64 + 0.5) * inv_w - 0.5;
                    let signed_dist = -nx_shift * sin_a + row_term;
                    let w = blur_weight(signed_dist, focus_width, transition_width);
                    row_slice[x] = [signed_dist as f32, w as f32];
                }
            }
        },
    )?;

    // Count focus/transition/max-blur coverage deterministically and track the
    // smallest nonzero blur weight so huge radii skip empty lower brackets.
    let mut in_focus_pixels = 0u64;
    let mut transition_pixels = 0u64;
    let mut max_blur_pixels = 0u64;
    let mut min_nonzero_weight = f64::INFINITY;
    for &[_, w] in &mask_buf.data {
        if w <= 0.0 {
            in_focus_pixels += 1;
        } else {
            let wf = f64::from(w);
            if wf < min_nonzero_weight {
                min_nonzero_weight = wf;
            }
            if w >= 1.0 {
                max_blur_pixels += 1;
            } else {
                transition_pixels += 1;
            }
        }
    }
    let min_local_r = if min_nonzero_weight.is_finite() {
        Some(min_nonzero_weight * params.max_blur)
    } else {
        None
    };
    let radii = blur_radius_schedule_for_frame(params.max_blur, width, height, min_local_r);
    let levels = radii.len().saturating_sub(1);

    // Start output from sharp source pixels (preserves in-focus pixels & alpha).
    out_rgba[..count].copy_from_slice(&src_rgba[..count]);

    if levels > 0 {
        let mut prev_buf = WorkBuffer::<[f32; 4]>::allocate(count, policy, "blur level prev")?;
        let mut curr_buf = WorkBuffer::<[f32; 4]>::allocate(count, policy, "blur level curr")?;
        let mut temp_buf = WorkBuffer::<[f32; 4]>::allocate(count, policy, "blur scratch")?;
        prev_buf.data.resize(count, [0.0; 4]);
        curr_buf.data.resize(count, [0.0; 4]);
        temp_buf.data.resize(count, [0.0; 4]);

        // Initialize level 0 as premultiplied [r*a, g*a, b*a, a].
        parallel_row_bands(
            &mut prev_buf.data,
            width,
            height,
            actual_workers,
            |start_row, band| {
                let rows = band.len() / width;
                for local_y in 0..rows {
                    let y = start_row + local_y;
                    let src_row = &src_rgba[y * width..(y + 1) * width];
                    let dst_row = &mut band[local_y * width..(local_y + 1) * width];
                    for x in 0..width {
                        let p = src_row[x];
                        let a = p[3];
                        dst_row[x] = [p[0] * a, p[1] * a, p[2] * a, a];
                    }
                }
            },
        )?;

        let mask_ref: &[[f32; 2]] = &mask_buf.data;
        let max_blur = params.max_blur;

        for level in 1..=levels {
            let r_prev = radii[level - 1];
            let r_curr = radii[level];
            let s_prev = r_prev * 0.5;
            let s_curr = r_curr * 0.5;
            let delta_sigma = delta_gaussian_sigma(s_prev, s_curr);

            separable_gaussian_rgba(
                &prev_buf.data,
                &mut temp_buf.data,
                &mut curr_buf.data,
                width,
                height,
                delta_sigma,
                actual_workers,
            )?;

            let prev_ref: &[[f32; 4]] = &prev_buf.data;
            let curr_ref: &[[f32; 4]] = &curr_buf.data;
            let is_last = level == levels;
            let span = (r_curr - r_prev).max(1e-9);

            parallel_row_bands(
                &mut out_rgba[..count],
                width,
                height,
                actual_workers,
                |start_row, band| {
                    let rows = band.len() / width;
                    for local_y in 0..rows {
                        let y = start_row + local_y;
                        let base = y * width;
                        let dst_row = &mut band[local_y * width..(local_y + 1) * width];
                        for x in 0..width {
                            let idx = base + x;
                            let w = f64::from(mask_ref[idx][1]);
                            if w <= 0.0 {
                                continue;
                            }
                            let local_r = w * max_blur;
                            let in_bracket = local_r > r_prev
                                && (local_r <= r_curr || is_last);
                            if !in_bracket {
                                continue;
                            }
                            let frac = ((local_r - r_prev) / span).clamp(0.0, 1.0) as f32;
                            let inv = 1.0 - frac;
                            let a0 = prev_ref[idx];
                            let a1 = curr_ref[idx];
                            let premul_r = a0[0] * inv + a1[0] * frac;
                            let premul_g = a0[1] * inv + a1[1] * frac;
                            let premul_b = a0[2] * inv + a1[2] * frac;
                            let alpha_sum = a0[3] * inv + a1[3] * frac;
                            if alpha_sum > 1e-6 {
                                let inv_a = 1.0 / alpha_sum;
                                dst_row[x][0] = (premul_r * inv_a).clamp(0.0, 1.0);
                                dst_row[x][1] = (premul_g * inv_a).clamp(0.0, 1.0);
                                dst_row[x][2] = (premul_b * inv_a).clamp(0.0, 1.0);
                            }
                            // Preserve original pixel alpha verbatim.
                            dst_row[x][3] = src_rgba[idx][3];
                        }
                    }
                },
            )?;

            std::mem::swap(&mut prev_buf, &mut curr_buf);
        }
    }

    // Apply contrast, saturation, and optional focus-region overlay in parallel.
    let mask_ref: &[[f32; 2]] = &mask_buf.data;
    let contrast = params.contrast;
    let saturation = params.saturation;
    let params_copy = *params;
    parallel_row_bands(
        &mut out_rgba[..count],
        width,
        height,
        actual_workers,
        |start_row, band| {
            let rows = band.len() / width;
            for local_y in 0..rows {
                let y = start_row + local_y;
                let base = y * width;
                let dst_row = &mut band[local_y * width..(local_y + 1) * width];
                for x in 0..width {
                    let idx = base + x;
                    let p = dst_row[x];
                    let mut rgb = grade_rgb(
                        [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])],
                        contrast,
                        saturation,
                    );
                    if preview_focus {
                        let [signed_dist, w] = mask_ref[idx];
                        rgb = apply_focus_overlay(
                            rgb,
                            x,
                            y,
                            width,
                            height,
                            f64::from(signed_dist),
                            f64::from(w),
                            &params_copy,
                        );
                    }
                    dst_row[x] = [rgb[0] as f32, rgb[1] as f32, rgb[2] as f32, p[3]];
                }
            }
        },
    )?;

    Ok(Report {
        pixels: count as u64,
        in_focus_pixels,
        transition_pixels,
        max_blur_pixels,
        frames: 1,
        blur_levels: levels,
        workers: actual_workers,
        requested_workers,
        elapsed_ms: started.elapsed().as_millis(),
        first_frame_params: *params,
        last_frame_params: *params,
        preview_focus,
    })
}

// ---------------------------------------------------------------------------
// Public 8-bit and 16-bit entry points
// ---------------------------------------------------------------------------

/// Apply the tilt-shift miniature effect in place to 8-bit straight-alpha RGBA
/// pixels (`width * height * 4` bytes).
pub fn process_bytes(
    rgba: &mut [u8],
    width: usize,
    height: usize,
    params: &FrameParams,
    preview_focus: bool,
    requested_workers: usize,
    policy: &BudgetPolicy,
) -> R<Report> {
    params.validate()?;
    let count = width
        .checked_mul(height)
        .ok_or("Tilt-shift picture dimensions overflow")?;
    let expected_bytes = count
        .checked_mul(4)
        .ok_or("Tilt-shift RGBA byte count overflows")?;
    if rgba.len() < expected_bytes {
        return Err(format!(
            "Tilt-shift RGBA buffer is short: expected {expected_bytes} bytes, got {}",
            rgba.len()
        ));
    }
    if count == 0 {
        return Ok(Report {
            frames: 1,
            workers: 0,
            requested_workers,
            first_frame_params: *params,
            last_frame_params: *params,
            preview_focus,
            ..Report::default()
        });
    }
    let mut src_f = WorkBuffer::<[f32; 4]>::allocate(count, policy, "source RGBA float")?;
    let mut out_f = WorkBuffer::<[f32; 4]>::allocate(count, policy, "output RGBA float")?;
    for px in rgba[..expected_bytes].chunks_exact(4) {
        src_f.data.push([
            f32::from(px[0]) / 255.0,
            f32::from(px[1]) / 255.0,
            f32::from(px[2]) / 255.0,
            f32::from(px[3]) / 255.0,
        ]);
    }
    out_f.data.resize(count, [0.0; 4]);

    let report = execute_tilt_shift_f32(
        &src_f.data,
        &mut out_f.data,
        width,
        height,
        params,
        preview_focus,
        requested_workers,
        policy,
    )?;

    for (dst, src) in rgba[..expected_bytes]
        .chunks_exact_mut(4)
        .zip(out_f.data.iter())
    {
        dst[0] = (src[0] * 255.0).round().clamp(0.0, 255.0) as u8;
        dst[1] = (src[1] * 255.0).round().clamp(0.0, 255.0) as u8;
        dst[2] = (src[2] * 255.0).round().clamp(0.0, 255.0) as u8;
        // Original alpha byte stays untouched.
    }
    Ok(report)
}

/// Apply the tilt-shift miniature effect in place to 16-bit straight-alpha
/// `Sample16` pixels (`width * height` samples).
pub fn process_samples(
    samples: &mut [crate::video_filters::Sample16],
    width: usize,
    height: usize,
    params: &FrameParams,
    preview_focus: bool,
    requested_workers: usize,
    policy: &BudgetPolicy,
) -> R<Report> {
    params.validate()?;
    let count = width
        .checked_mul(height)
        .ok_or("Tilt-shift picture dimensions overflow")?;
    if samples.len() < count {
        return Err(format!(
            "Tilt-shift 16-bit sample buffer is short: expected {count} pixels, got {}",
            samples.len()
        ));
    }
    if count == 0 {
        return Ok(Report {
            frames: 1,
            workers: 0,
            requested_workers,
            first_frame_params: *params,
            last_frame_params: *params,
            preview_focus,
            ..Report::default()
        });
    }
    let mut src_f = WorkBuffer::<[f32; 4]>::allocate(count, policy, "16-bit source float")?;
    let mut out_f = WorkBuffer::<[f32; 4]>::allocate(count, policy, "16-bit output float")?;
    for s in &samples[..count] {
        src_f.data.push([
            f32::from(s.r) / 65535.0,
            f32::from(s.g) / 65535.0,
            f32::from(s.b) / 65535.0,
            f32::from(s.a) / 65535.0,
        ]);
    }
    out_f.data.resize(count, [0.0; 4]);

    let report = execute_tilt_shift_f32(
        &src_f.data,
        &mut out_f.data,
        width,
        height,
        params,
        preview_focus,
        requested_workers,
        policy,
    )?;

    for (dst, src) in samples[..count].iter_mut().zip(out_f.data.iter()) {
        dst.r = (f64::from(src[0]) * 65535.0).round().clamp(0.0, 65535.0) as u16;
        dst.g = (f64::from(src[1]) * 65535.0).round().clamp(0.0, 65535.0) as u16;
        dst.b = (f64::from(src[2]) * 65535.0).round().clamp(0.0, 65535.0) as u16;
        // Original 16-bit alpha sample stays untouched.
    }
    Ok(report)
}

// ---------------------------------------------------------------------------
// Live preview for native Operations UI (photos and video keyframes)
// ---------------------------------------------------------------------------

/// Rendered 8-bit RGBA preview picture with its active memory-budget lease.
pub struct Preview {
    /// Width of the rendered preview picture, in pixels.
    pub width: usize,
    /// Height of the rendered preview picture, in pixels.
    pub height: usize,
    /// Straight-alpha 8-bit RGBA bytes (`width * height * 4`).
    pub rgba: Vec<u8>,
    /// Selected frame index rendered.
    pub frame_index: usize,
    /// Total frames reported by the source (`1` for still photos).
    pub total_frames: usize,
    /// Active memory-budget lease kept alive until the preview canvas drops it.
    pub(crate) _lease: DispatchLease,
}

/// Render a live preview frame of a photo or video source with the configured
/// tilt-shift parameters, keyframes, and optional focus-region overlay.
pub fn preview(request: &Value) -> R<Preview> {
    let settings = Settings::from_json(request)?;
    let source = request
        .get("source")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("The tilt_shift preview needs a source picture or video")?;
    let policy = crate::memory_budget::shared_system_policy();
    let selection = if settings.preview_frame == 0 {
        crate::color_scopes::VideoSelection::Default
    } else {
        crate::color_scopes::VideoSelection::Frame(settings.preview_frame)
    };
    let decoded = crate::color_scopes::read_source(std::path::Path::new(source), selection, true)?;
    let (width, height) = (decoded.frame.width, decoded.frame.height);
    let selected_frame = decoded.selected_frame;
    let total_frames = decoded.total_frames.max(1);
    let timestamp_seconds = decoded.timestamp_ms as f64 / 1000.0;
    let count = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow")?;
    let rgba_bytes = count
        .checked_mul(4)
        .ok_or("Tilt-shift preview byte count overflows")?;
    let plane_bytes = crate::color_scopes::frame_resident_bytes(&decoded.frame);
    let planes = reserve_dispatch(&policy, plane_bytes, None)
        .map_err(|err| format!("Tilt-shift preview source planes: {err}"))?;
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

    let effective_fps = if selected_frame > 0 && timestamp_seconds > 0.0 {
        let rate = (selected_frame as f64 / timestamp_seconds).round().max(1.0) as u32;
        (rate, 1)
    } else {
        (30, 1)
    };
    let params = if settings.keyframes.is_empty() {
        settings.base
    } else if selected_frame > 0 && timestamp_seconds > 0.0 {
        settings.resolve_at_time(timestamp_seconds, effective_fps)
    } else {
        settings.resolve_at_frame(selected_frame, effective_fps)
    };

    process_samples(
        &mut samples.data,
        width,
        height,
        &params,
        settings.preview_focus,
        settings.workers,
        &policy,
    )?;

    let mut rgba = WorkBuffer::allocate(rgba_bytes, &policy, "preview RGBA")?;
    for sample in &samples.data {
        rgba.data.extend_from_slice(&sample.to_rgba8());
    }
    Ok(Preview {
        width,
        height,
        rgba: rgba.data,
        frame_index: selected_frame,
        total_frames,
        _lease: rgba.lease,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_budget::shared_system_policy;

    fn synthetic_checkerboard(width: usize, height: usize, tile: usize) -> Vec<u8> {
        let mut rgba = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                let high = ((x / tile) + (y / tile)) % 2 == 0;
                let (r, g, b) = if high { (230, 60, 40) } else { (30, 110, 210) };
                let a = if (x + y) % 5 == 0 { 128 } else { 255 };
                rgba.extend_from_slice(&[r, g, b, a]);
            }
        }
        rgba
    }

    fn row_variance(rgba: &[u8], width: usize, y: usize) -> f64 {
        let row = &rgba[y * width * 4..(y + 1) * width * 4];
        let mut sum = 0.0f64;
        for px in row.chunks_exact(4) {
            sum += f64::from(px[0]);
        }
        let mean = sum / width as f64;
        let mut var = 0.0f64;
        for px in row.chunks_exact(4) {
            let d = f64::from(px[0]) - mean;
            var += d * d;
        }
        var / width as f64
    }

    #[test]
    fn focus_band_stays_sharp_while_outer_regions_blur_and_alpha_is_preserved() {
        let policy = shared_system_policy();
        let (w, h) = (96, 96);
        let original = synthetic_checkerboard(w, h, 4);
        let mut out = original.clone();
        let params = FrameParams {
            position: 0.5,
            angle: 0.0,
            focus_width: 0.25,
            transition_width: 0.15,
            max_blur: 14.0,
            saturation: 1.0,
            contrast: 1.0,
        };
        let report = process_bytes(&mut out, w, h, &params, false, 2, &policy).unwrap();
        assert_eq!(report.pixels, (w * h) as u64);
        assert!(report.in_focus_pixels > 0);
        assert!(report.transition_pixels > 0);
        assert!(report.max_blur_pixels > 0);

        // Center row is strictly inside focus band: exact pixel match.
        let center_row = h / 2;
        for x in 0..w {
            let off = (center_row * w + x) * 4;
            assert_eq!(
                &out[off..off + 4],
                &original[off..off + 4],
                "in-focus center pixel ({x}, {center_row}) must stay sharp"
            );
        }

        // Top and bottom rows are in max-blur zone: variance drops dramatically.
        let sharp_var = row_variance(&original, w, 4);
        let blurred_top_var = row_variance(&out, w, 4);
        let blurred_bottom_var = row_variance(&out, w, h - 5);
        assert!(
            blurred_top_var < sharp_var * 0.25,
            "top row should blur strongly: {blurred_top_var} vs {sharp_var}"
        );
        assert!(
            blurred_bottom_var < sharp_var * 0.25,
            "bottom row should blur strongly: {blurred_bottom_var} vs {sharp_var}"
        );

        // Every single pixel preserves its exact alpha channel.
        for (idx, (orig_px, out_px)) in original
            .chunks_exact(4)
            .zip(out.chunks_exact(4))
            .enumerate()
        {
            assert_eq!(
                out_px[3], orig_px[3],
                "alpha mismatch at pixel {idx}"
            );
        }
    }

    #[test]
    fn angle_rotates_the_focus_band_to_vertical() {
        let policy = shared_system_policy();
        let (w, h) = (80, 80);
        let original = synthetic_checkerboard(w, h, 4);
        let mut out = original.clone();
        let params = FrameParams {
            position: 0.5,
            angle: 90.0,
            focus_width: 0.25,
            transition_width: 0.1,
            max_blur: 12.0,
            saturation: 1.0,
            contrast: 1.0,
        };
        process_bytes(&mut out, w, h, &params, false, 2, &policy).unwrap();

        // Center column (x = 40) is inside the vertical focus band across all rows.
        for y in 4..(h - 4) {
            let off = (y * w + w / 2) * 4;
            assert_eq!(&out[off..off + 3], &original[off..off + 3]);
        }
        // Left edge (x = 2) is outside the vertical focus band and blurred.
        let mut diffs = 0usize;
        for y in 4..(h - 4) {
            let off = (y * w + 2) * 4;
            if out[off] != original[off] {
                diffs += 1;
            }
        }
        assert!(diffs > 20, "left edge should be blurred at 90° angle");
    }

    #[test]
    fn saturation_and_contrast_follow_exact_formula() {
        let policy = shared_system_policy();
        let mut px = vec![200u8, 100, 50, 180];
        let params = FrameParams {
            position: 0.5,
            angle: 0.0,
            focus_width: 2.0,
            transition_width: 0.0,
            max_blur: 0.0,
            saturation: 0.0,
            contrast: 1.5,
        };
        process_bytes(&mut px, 1, 1, &params, false, 1, &policy).unwrap();
        let expected = grade_rgb([200.0 / 255.0, 100.0 / 255.0, 50.0 / 255.0], 1.5, 0.0);
        for ch in 0..3 {
            let want = (expected[ch] * 255.0).round() as u8;
            assert!((i16::from(px[ch]) - i16::from(want)).abs() <= 1);
        }
        assert_eq!(px[0], px[1]);
        assert_eq!(px[1], px[2]);
        assert_eq!(px[3], 180);
    }

    #[test]
    fn worker_counts_produce_bit_identical_results_and_honor_explicit_counts() {
        let policy = shared_system_policy();
        assert_eq!(effective_workers(256, 96, &policy), 96);
        let (w, h) = (24, 32);
        let original = synthetic_checkerboard(w, h, 3);
        let params = FrameParams {
            position: 0.4,
            angle: 22.5,
            focus_width: 0.18,
            transition_width: 0.22,
            max_blur: 3.0,
            saturation: 1.4,
            contrast: 1.2,
        };
        let mut out_1 = original.clone();
        let mut out_4 = original.clone();
        let mut out_96 = original.clone();
        let r1 = process_bytes(&mut out_1, w, h, &params, false, 1, &policy).unwrap();
        let r4 = process_bytes(&mut out_4, w, h, &params, false, 4, &policy).unwrap();
        let r96 = process_bytes(&mut out_96, w, h, &params, false, 96, &policy).unwrap();
        assert_eq!(r1.workers, 1);
        assert_eq!(r4.workers, 4);
        assert_eq!(r96.workers, h); // 96 requested, bounded only by 32 rows, never capped at cores
        assert_eq!(r96.requested_workers, 96);
        assert_eq!(out_1, out_4);
        assert_eq!(out_1, out_96);
    }

    #[test]
    fn preview_focus_draws_distinct_focus_region_overlay_preserving_alpha() {
        let policy = shared_system_policy();
        let (w, h) = (64, 64);
        let original = synthetic_checkerboard(w, h, 4);
        let params = FrameParams::default();
        let mut plain = original.clone();
        let mut overlay = original.clone();
        process_bytes(&mut plain, w, h, &params, false, 2, &policy).unwrap();
        let rep = process_bytes(&mut overlay, w, h, &params, true, 2, &policy).unwrap();
        assert!(rep.preview_focus);
        assert_ne!(plain, overlay, "preview_focus must render visible guide overlay");
        for (a, b) in plain.chunks_exact(4).zip(overlay.chunks_exact(4)) {
            assert_eq!(a[3], b[3], "preview_focus overlay must preserve alpha");
        }
    }

    #[test]
    fn keyframes_interpolate_linear_hold_and_ease_in_out_across_video() {
        let req = json!({
            "position": 0.5,
            "angle": 0.0,
            "focus_width": 0.2,
            "transition_width": 0.2,
            "max_blur": 10.0,
            "saturation": 1.2,
            "contrast": 1.1,
            "keyframes": [
                {
                    "time_seconds": 0.0,
                    "position": 0.2,
                    "angle": -20.0,
                    "max_blur": 6.0,
                    "easing": "linear"
                },
                {
                    "time_seconds": 1.0,
                    "position": 0.8,
                    "angle": 20.0,
                    "max_blur": 18.0,
                    "easing": "hold"
                },
                {
                    "time_seconds": 2.0,
                    "position": 0.5,
                    "angle": 0.0,
                    "max_blur": 24.0,
                    "easing": "ease_in_out"
                }
            ]
        });
        let settings = Settings::from_json(&req).unwrap();
        let fps = (10, 1);

        let f0 = settings.resolve_at_frame(0, fps);
        assert!((f0.position - 0.2).abs() < 1e-9);
        assert!((f0.angle - (-20.0)).abs() < 1e-9);
        assert!((f0.max_blur - 6.0).abs() < 1e-9);

        let f5 = settings.resolve_at_frame(5, fps); // t = 0.5s -> midpoint of linear segment
        assert!((f5.position - 0.5).abs() < 1e-9);
        assert!((f5.angle - 0.0).abs() < 1e-9);
        assert!((f5.max_blur - 12.0).abs() < 1e-9);

        let f15 = settings.resolve_at_frame(15, fps); // t = 1.5s -> hold segment keeps 1.0s values
        assert!((f15.position - 0.8).abs() < 1e-9);
        assert!((f15.angle - 20.0).abs() < 1e-9);
        assert!((f15.max_blur - 18.0).abs() < 1e-9);

        let f20 = settings.resolve_at_frame(20, fps); // t = 2.0s -> lands on final keyframe
        assert!((f20.position - 0.5).abs() < 1e-9);
        assert!((f20.max_blur - 24.0).abs() < 1e-9);
    }

    #[test]
    fn validation_refuses_invalid_inputs_and_unknown_fields() {
        assert!(Settings::from_json(&json!({"max_blur": -1.0})).is_err());
        assert!(Settings::from_json(&json!({"focus_width": -0.1})).is_err());
        assert!(Settings::from_json(&json!({"transition_width": -0.1})).is_err());
        assert!(Settings::from_json(&json!({"saturation": -0.5})).is_err());
        assert!(Settings::from_json(&json!({"contrast": -0.5})).is_err());
        assert!(Settings::from_json(&json!({"keyframes": [{"position": 0.5}]})).is_err());
        assert!(Settings::from_json(&json!({"keyframes": [{"time_seconds": -1.0}]})).is_err());
        assert!(Settings::from_json(&json!({"keyframes": [{"time_seconds": 0.0, "easing": "bounce"}]})).is_err());
        assert!(validate_defaults(&json!({"source": "a.png"})).is_err());
        assert!(validate_defaults(&json!({"position": 0.4, "max_blur": 200.0, "workers": 128})).is_ok());
    }

    #[test]
    fn large_blur_radius_uses_kovesi_box_blur_smoothly() {
        let policy = shared_system_policy();
        let (w, h) = (64, 64);
        let original = synthetic_checkerboard(w, h, 4);
        let mut out = original.clone();
        let params = FrameParams {
            position: 0.5,
            angle: 0.0,
            focus_width: 0.1,
            transition_width: 0.1,
            max_blur: 40.0,
            saturation: 1.0,
            contrast: 1.0,
        };
        let rep = process_bytes(&mut out, w, h, &params, false, 2, &policy).unwrap();
        assert!(rep.blur_levels >= 5);
        assert!(row_variance(&out, w, 2) < row_variance(&original, w, 2) * 0.15);
    }

    #[test]
    fn box_blur_radii_checked_across_extreme_and_boundary_sigmas() {
        // Moderate sigmas match Kovesi's exact variance equation closely.
        for sigma in [8.5, 10.0, 12.5, 40.0, 500.0] {
            let radii = box_blur_radii_for_sigma(sigma);
            let total_var: f64 = radii
                .iter()
                .map(|r| {
                    let w = 2.0 * r.as_f64() + 1.0;
                    (w * w - 1.0) / 12.0
                })
                .sum();
            let target_var = sigma * sigma;
            assert!(
                (total_var - target_var).abs() / target_var < 0.05,
                "sigma={sigma}: got variance {total_var} vs {target_var}"
            );
        }

        // Boundary and extreme finite sigmas never overflow or produce non-finite radii.
        let sigmas = [
            40_000.0,
            100_000.0,
            2.5e9,
            1e10,
            1e15,
            1e18,
            1e19,
            1e20,
            1e154,
            1e200,
            f64::MAX * 0.5,
            1e308,
            f64::MAX,
        ];
        let mut prev_min = 0.0f64;
        for sigma in sigmas {
            let radii = box_blur_radii_for_sigma(sigma);
            for r in radii {
                let rf = r.as_f64();
                assert!(rf.is_finite() && rf > 0.0, "sigma={sigma} produced {r:?}");
                assert!(
                    rf >= prev_min * 0.99,
                    "sigma={sigma} radius {rf} regressed below {prev_min}"
                );
            }
            prev_min = radii
                .iter()
                .map(|r| r.as_f64())
                .fold(f64::INFINITY, f64::min);
        }
    }

    #[test]
    fn sliding_window_and_full_span_box_blur_match_reference_clamped_blur() {
        fn brute_force_box_1d(src: &[[f32; 4]], radius: usize) -> Vec<[f32; 4]> {
            let n = src.len();
            let max_i = n.saturating_sub(1) as isize;
            let r = radius as isize;
            let inv = 1.0f64 / (2 * radius + 1) as f64;
            (0..n)
                .map(|i| {
                    let mut sum = [0.0f64; 4];
                    for k in -r..=r {
                        let idx = (i as isize + k).clamp(0, max_i) as usize;
                        for ch in 0..4 {
                            sum[ch] += f64::from(src[idx][ch]);
                        }
                    }
                    [
                        (sum[0] * inv) as f32,
                        (sum[1] * inv) as f32,
                        (sum[2] * inv) as f32,
                        (sum[3] * inv) as f32,
                    ]
                })
                .collect()
        }

        fn brute_force_separable_3pass(
            src: &[[f32; 4]],
            width: usize,
            height: usize,
            sigma: f64,
        ) -> Vec<[f32; 4]> {
            let radii = box_blur_radii_for_sigma(sigma);
            let mut buf = src.to_vec();
            let mut tmp = vec![[0.0f32; 4]; width * height];
            for r in radii {
                let BoxRadius::Exact(radius) = r else {
                    panic!("expected exact radius for small test sigma={sigma}");
                };
                if radius == 0 {
                    continue;
                }
                for y in 0..height {
                    let row = brute_force_box_1d(&buf[y * width..(y + 1) * width], radius);
                    tmp[y * width..(y + 1) * width].copy_from_slice(&row);
                }
                for x in 0..width {
                    let col: Vec<[f32; 4]> = (0..height).map(|y| tmp[y * width + x]).collect();
                    let blurred = brute_force_box_1d(&col, radius);
                    for y in 0..height {
                        buf[y * width + x] = blurred[y];
                    }
                }
            }
            buf
        }

        let (w, h) = (17usize, 13usize);
        let src: Vec<[f32; 4]> = (0..(w * h))
            .map(|i| {
                [
                    ((i * 37) % 256) as f32 / 255.0,
                    ((i * 73 + 11) % 256) as f32 / 255.0,
                    ((i * 19 + 97) % 256) as f32 / 255.0,
                    0.75,
                ]
            })
            .collect();

        // Exercise radii strictly below dim-1 (sliding window), crossing dim-1
        // (mixed horizontal/vertical), and strictly above both dims (full-span).
        for sigma in [9.0, 12.0, 16.0, 25.0] {
            let expected = brute_force_separable_3pass(&src, w, h, sigma);
            let mut temp = vec![[0.0f32; 4]; w * h];
            let mut actual = vec![[0.0f32; 4]; w * h];
            separable_gaussian_rgba(&src, &mut temp, &mut actual, w, h, sigma, 3).unwrap();
            for (idx, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
                for ch in 0..4 {
                    assert!(
                        (a[ch] - e[ch]).abs() < 1e-5,
                        "sigma={sigma} pixel={idx} ch={ch}: got {} expected {}",
                        a[ch],
                        e[ch]
                    );
                }
            }
        }
    }

    #[test]
    fn extreme_max_blur_values_complete_without_overflow_or_stall() {
        let policy = shared_system_policy();
        let (w, h) = (48usize, 48usize);
        let original = synthetic_checkerboard(w, h, 4);
        let sharp_top_var = row_variance(&original, w, 2);

        for max_blur in [1e6, 1e10, 1e20, 1e155, 1e300, f64::MAX] {
            let params = FrameParams {
                position: 0.5,
                angle: 0.0,
                focus_width: 0.25,
                transition_width: 0.15,
                max_blur,
                saturation: 1.0,
                contrast: 1.0,
            };

            let started = Instant::now();
            let mut out_w1 = original.clone();
            let mut out_w4 = original.clone();
            let rep1 = process_bytes(&mut out_w1, w, h, &params, false, 1, &policy).unwrap();
            let rep4 = process_bytes(&mut out_w4, w, h, &params, false, 4, &policy).unwrap();
            assert!(
                started.elapsed().as_secs() < 5,
                "max_blur={max_blur:e} took too long: {:?}",
                started.elapsed()
            );

            // No artificial cap: the accepted max_blur is preserved verbatim.
            assert_eq!(rep1.first_frame_params.max_blur, max_blur);
            assert_eq!(rep4.first_frame_params.max_blur, max_blur);
            assert_eq!(out_w1, out_w4, "worker determinism failed for max_blur={max_blur:e}");

            // Focus band stays exact; out-of-focus rows blur strongly; alpha preserved.
            let center_row = h / 2;
            for x in 0..w {
                let off = (center_row * w + x) * 4;
                assert_eq!(&out_w1[off..off + 4], &original[off..off + 4]);
            }
            assert!(
                row_variance(&out_w1, w, 2) < sharp_top_var * 0.1,
                "outer band did not blur for max_blur={max_blur:e}"
            );
            for (orig_px, out_px) in original.chunks_exact(4).zip(out_w1.chunks_exact(4)) {
                assert_eq!(out_px[3], orig_px[3]);
            }
        }

        // Also verify 16-bit path at f64::MAX preserves alpha and completes promptly.
        let orig16: Vec<crate::video_filters::Sample16> = original
            .chunks_exact(4)
            .enumerate()
            .map(|(i, p)| crate::video_filters::Sample16 {
                r: u16::from(p[0]) * 257,
                g: u16::from(p[1]) * 257,
                b: u16::from(p[2]) * 257,
                a: ((i * 257) % 65536) as u16,
            })
            .collect();
        let mut out16 = orig16.clone();
        let params_max = FrameParams {
            position: 0.5,
            angle: 0.0,
            focus_width: 0.25,
            transition_width: 0.15,
            max_blur: f64::MAX,
            saturation: 1.0,
            contrast: 1.0,
        };
        let rep16 = process_samples(&mut out16, w, h, &params_max, false, 2, &policy).unwrap();
        assert_eq!(rep16.first_frame_params.max_blur, f64::MAX);
        for (o, p) in orig16.iter().zip(out16.iter()) {
            assert_eq!(p.a, o.a);
        }
    }

    #[test]
    fn keyframes_with_extreme_max_blur_interpolate_without_overflow() {
        let req = json!({
            "position": 0.5,
            "focus_width": 0.2,
            "transition_width": 0.15,
            "max_blur": 10.0,
            "keyframes": [
                {"time_seconds": 0.0, "max_blur": 10.0, "easing": "linear"},
                {"time_seconds": 1.0, "max_blur": 1e300, "easing": "linear"}
            ]
        });
        let settings = Settings::from_json(&req).unwrap();
        let mid = settings.resolve_at_time(0.5, (10, 1));
        assert!(mid.max_blur.is_finite() && mid.max_blur > 1e299);

        let policy = shared_system_policy();
        let (w, h) = (32, 32);
        let mut px = synthetic_checkerboard(w, h, 4);
        let rep = process_bytes(&mut px, w, h, &mid, false, 2, &policy).unwrap();
        assert!(rep.first_frame_params.max_blur.is_finite());
    }
}
