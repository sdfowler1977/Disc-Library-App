//! Privacy pixelation: masks that hide what a picture or a clip shows.
//!
//! The engine hides a region of a frame behind an effect. A region carries a
//! shape — a rectangle or an ellipse — a place on the frame, and the effect
//! that covers it: pixelation, blur or a flat colour. Every region can carry
//! keyframes, so the region can follow something that moves, and a time range,
//! so the region can only stand on part of a clip. A region can also be
//! inverted, which turns the shape into a hole and hides everything around it
//! instead.
//!
//! The geometry of a region is written as a share of the frame: the centre
//! and the extents run from zero to one across the width and the height of
//! the frame. A region therefore keeps its place when a clip is resized, and
//! the effect sizes — the block of a pixelation, the radius of a blur — are
//! counted in pixels of the frame they land on.
//!
//! The work runs across multicore CPU worker bands with runtime-dispatched
//! SIMD vector kernels (AVX-512F, AVX2, SSE4.1/4.2, Arm64 NEON, or scalar
//! fallback) and optional verified GPU/NPU hardware offload (3x3 convolution
//! and block-averaging matrix kernels) with deterministic CPU fallback.

use crate::hdr_replay_widgets::{canonical_json, parse_json, Json};
use crate::memory_budget::{reserve_dispatch, BudgetPolicy, DispatchLease};
use crate::video_filters::Sample16;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

type R<T> = Result<T, String>;

/// The name the operation surface uses.
pub const OPERATION: &str = "privacy_pixelation";

/// The shapes a region can carry.
pub const SHAPES: &[&str] = &["rectangle", "ellipse"];

/// The effects a region can hide behind.
pub const EFFECTS: &[&str] = &["pixelate", "blur", "fill"];

/// The compute accelerator preferences a privacy request can carry.
pub const ACCELERATORS: &[&str] = &["auto", "gpu", "npu", "simd", "cpu"];

/// The fields one privacy request carries.
pub const REQUEST_FIELDS: &[&str] = &[
    "source",
    "output",
    "regions",
    "invert",
    "feather",
    "workers",
    "accelerator",
    "bitrate_kbps",
];

/// The fields one region carries.
pub const REGION_FIELDS: &[&str] = &[
    "shape",
    "x",
    "y",
    "width",
    "height",
    "rotation",
    "feather",
    "effect",
    "block_size",
    "blur_radius",
    "color",
    "invert",
    "start_frame",
    "end_frame",
    "start_seconds",
    "end_seconds",
    "keyframes",
];

/// The fields one keyframe carries.
pub const KEYFRAME_FIELDS: &[&str] = &[
    "frame",
    "x",
    "y",
    "width",
    "height",
    "rotation",
    "feather",
    "block_size",
    "blur_radius",
    "color",
    "effect",
];

/// The shape a region carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// A rectangle with the given centre and extents.
    Rectangle,
    /// An ellipse with the given centre and extents.
    Ellipse,
}

impl Shape {
    /// The name the request and the receipt write the shape under.
    pub fn key(&self) -> &'static str {
        match self {
            Shape::Rectangle => "rectangle",
            Shape::Ellipse => "ellipse",
        }
    }

    /// Read the shape a request names.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "rectangle" | "rect" => Ok(Shape::Rectangle),
            "ellipse" | "circle" | "oval" => Ok(Shape::Ellipse),
            other => Err(format!(
                "shape carries {other:?}, which is not one of {}",
                SHAPES.join(", ")
            )),
        }
    }
}

/// The effect a region hides behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffectKind {
    /// The region is covered by blocks of one colour.
    Pixelate,
    /// The region is covered by a blur of the picture under it.
    Blur,
    /// The region is covered by one flat colour.
    Fill,
}

impl EffectKind {
    /// The name the request and the receipt write the effect under.
    pub fn key(&self) -> &'static str {
        match self {
            EffectKind::Pixelate => "pixelate",
            EffectKind::Blur => "blur",
            EffectKind::Fill => "fill",
        }
    }

    /// Read the effect a request names.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "pixelate" | "pixelation" | "mosaic" => Ok(EffectKind::Pixelate),
            "blur" => Ok(EffectKind::Blur),
            "fill" | "solid" | "colour" | "color" => Ok(EffectKind::Fill),
            other => Err(format!(
                "effect carries {other:?}, which is not one of {}",
                EFFECTS.join(", ")
            )),
        }
    }
}

/// The effect of a region, with the sizes it works at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Effect {
    /// The kind of the effect.
    pub kind: EffectKind,
    /// The width and height of one block of a pixelation, in pixels.
    pub block_size: u32,
    /// The radius of a blur, in pixels.
    pub blur_radius: f64,
    /// The colour a fill lays down.
    pub colour: [u8; 3],
}

impl Default for Effect {
    fn default() -> Self {
        Effect {
            kind: EffectKind::Pixelate,
            block_size: 16,
            blur_radius: 8.0,
            colour: [0, 0, 0],
        }
    }
}

/// One point on the path of a region.
#[derive(Clone, Copy, Debug, Default)]
pub struct Keyframe {
    /// The frame the point stands on.
    pub frame: u64,
    /// The centre of the region, as a share of the frame.
    pub x: Option<f64>,
    /// The centre of the region, as a share of the frame.
    pub y: Option<f64>,
    /// The width of the region, as a share of the frame.
    pub width: Option<f64>,
    /// The height of the region, as a share of the frame.
    pub height: Option<f64>,
    /// The turn of the region, in degrees.
    pub rotation: Option<f64>,
    /// The softness of the edge of the region, in pixels.
    pub feather: Option<f64>,
    /// The width and height of one block of a pixelation, in pixels.
    pub block_size: Option<f64>,
    /// The radius of a blur, in pixels.
    pub blur_radius: Option<f64>,
    /// The colour a fill lays down.
    pub colour: Option<[f64; 3]>,
    /// The kind of the effect.
    pub effect: Option<EffectKind>,
}

/// One region of a frame that is hidden.
#[derive(Clone, Debug)]
pub struct Region {
    /// The shape of the region.
    pub shape: Shape,
    /// The kind of the effect the region hides behind.
    pub effect: EffectKind,
    /// The centre of the region, as a share of the frame.
    pub x: f64,
    /// The centre of the region, as a share of the frame.
    pub y: f64,
    /// The width of the region, as a share of the frame.
    pub width: f64,
    /// The height of the region, as a share of the frame.
    pub height: f64,
    /// The turn of the region, in degrees.
    pub rotation: f64,
    /// The softness of the edge of the region, in pixels.
    pub feather: f64,
    /// The width and height of one block of a pixelation, in pixels.
    pub block_size: u32,
    /// The radius of a blur, in pixels.
    pub blur_radius: f64,
    /// The colour a fill lays down.
    pub colour: [u8; 3],
    /// Whether the shape of the region is a hole rather than a cover.
    pub invert: bool,
    /// The first frame the region stands on.
    pub start_frame: Option<u64>,
    /// The frame the region stops standing on.
    pub end_frame: Option<u64>,
    /// The first second the region stands on.
    pub start_seconds: Option<f64>,
    /// The second the region stops standing on.
    pub end_seconds: Option<f64>,
    /// The points on the path of the region.
    pub keyframes: Vec<Keyframe>,
}

impl Default for Region {
    fn default() -> Self {
        Region {
            shape: Shape::Rectangle,
            effect: EffectKind::Pixelate,
            x: 0.5,
            y: 0.5,
            width: 0.25,
            height: 0.25,
            rotation: 0.0,
            feather: 0.0,
            block_size: 16,
            blur_radius: 8.0,
            colour: [0, 0, 0],
            invert: false,
            start_frame: None,
            end_frame: None,
            start_seconds: None,
            end_seconds: None,
            keyframes: Vec::new(),
        }
    }
}

/// The compute accelerator preference a privacy request carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcceleratorMode {
    /// Discover and schedule eligible GPU/NPU and CPU SIMD accelerators by
    /// default, falling back deterministically to multicore CPU when hardware
    /// is absent, masked, over budget, or unsupported.
    Auto,
    /// Prefer a verified GPU accelerator with deterministic CPU SIMD fallback.
    Gpu,
    /// Prefer a verified NPU accelerator with deterministic CPU SIMD fallback.
    Npu,
    /// Execute on multicore CPU SIMD vector kernels without GPU/NPU dispatch.
    Simd,
    /// Execute on deterministic multicore CPU scalar kernels only.
    Cpu,
}

impl AcceleratorMode {
    /// The name the request and the receipt write the accelerator mode under.
    pub fn key(&self) -> &'static str {
        match self {
            AcceleratorMode::Auto => "auto",
            AcceleratorMode::Gpu => "gpu",
            AcceleratorMode::Npu => "npu",
            AcceleratorMode::Simd => "simd",
            AcceleratorMode::Cpu => "cpu",
        }
    }

    /// Read an accelerator preference from a request string.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(AcceleratorMode::Auto),
            "gpu" => Ok(AcceleratorMode::Gpu),
            "npu" => Ok(AcceleratorMode::Npu),
            "simd" => Ok(AcceleratorMode::Simd),
            "cpu" => Ok(AcceleratorMode::Cpu),
            other => Err(format!(
                "accelerator carries {other:?}, which is not one of {}",
                ACCELERATORS.join(", ")
            )),
        }
    }
}

/// The whole control set of the operation.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The regions that are hidden.
    pub regions: Vec<Region>,
    /// Whether every region is a hole rather than a cover.
    pub invert: bool,
    /// The softness of the edge of every region, in pixels.
    pub feather: f64,
    /// The workers the engine runs on. Zero lets the active resource policy
    /// choose the count.
    pub workers: usize,
    /// The compute accelerator preference (`auto`, `gpu`, `npu`, `simd`, `cpu`).
    pub accelerator: AcceleratorMode,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            regions: Vec::new(),
            invert: false,
            feather: 0.0,
            workers: 0,
            accelerator: AcceleratorMode::Auto,
        }
    }
}

impl Settings {
    /// Read the whole control set from a JSON request string.
    pub fn from_json_str(text: &str) -> R<Self> {
        let value = parse_json(text)?;
        Self::from_json_value(&value)
    }

    /// Read the whole control set from one parsed pure-Rust JSON request.
    /// A field the request leaves out keeps the product default for it.
    pub fn from_json_value(request: &Json) -> R<Self> {
        let fields = json_as_object(request).ok_or("The privacy request must be a JSON object")?;
        let mut settings = Settings::default();
        if let Some(value) = fields.get("invert") {
            settings.invert = json_as_bool(value).ok_or_else(|| {
                format!("invert must be true or false, got {}", json_display(value))
            })?;
        }
        settings.feather = number_field(fields, "feather", settings.feather)?;
        if let Some(value) = fields.get("workers") {
            let number = json_as_u64(value).ok_or_else(|| {
                format!(
                    "workers must be a whole number, got {}",
                    json_display(value)
                )
            })?;
            settings.workers = usize::try_from(number)
                .map_err(|_| format!("workers carries {number}, which is out of range"))?;
        }
        if let Some(value) = fields.get("accelerator") {
            if !matches!(value, Json::Null) {
                let text = json_as_str(value).ok_or_else(|| {
                    format!("accelerator must be text, got {}", json_display(value))
                })?;
                settings.accelerator = AcceleratorMode::parse(text)?;
            }
        }
        match fields.get("regions") {
            None | Some(Json::Null) => {}
            Some(value) => {
                let list = json_as_array(value).ok_or_else(|| {
                    format!("regions must be a list, got {}", json_display(value))
                })?;
                for (index, entry) in list.iter().enumerate() {
                    settings
                        .regions
                        .push(Region::from_json_value(entry, index, &settings)?);
                }
            }
        }
        settings.validate()?;
        Ok(settings)
    }

    /// Whether the control set is within the range the engine can work with.
    pub fn validate(&self) -> R<()> {
        if !self.feather.is_finite() || self.feather < 0.0 {
            return Err(format!(
                "feather carries {}, which must be a finite non-negative pixel distance",
                self.feather
            ));
        }
        for (index, region) in self.regions.iter().enumerate() {
            region.validate(index)?;
        }
        Ok(())
    }

    /// The regions that stand on the given frame, with the place and the
    /// effect they carry at that frame.
    pub fn placed(&self, frame: u64, fps: f64, width: usize, height: usize) -> Vec<Placed> {
        self.regions
            .iter()
            .filter(|region| region.active_at(frame, fps))
            .map(|region| region.placed(frame, width, height))
            .collect()
    }

    /// What every region of the control set hides, as pure-Rust JSON for the
    /// receipt of the operation.
    pub fn summary_json(&self) -> Json {
        Json::Array(
            self.regions
                .iter()
                .enumerate()
                .map(|(index, region)| {
                    let mut map = BTreeMap::new();
                    map.insert("index".to_owned(), json_u64(index as u64));
                    map.insert("shape".to_owned(), Json::Str(region.shape.key().to_owned()));
                    map.insert(
                        "effect".to_owned(),
                        Json::Str(region.effect.key().to_owned()),
                    );
                    map.insert("invert".to_owned(), Json::Bool(region.invert));
                    map.insert(
                        "keyframes".to_owned(),
                        json_u64(region.keyframes.len() as u64),
                    );
                    map.insert(
                        "start_frame".to_owned(),
                        region.start_frame.map_or(Json::Null, json_u64),
                    );
                    map.insert(
                        "end_frame".to_owned(),
                        region.end_frame.map_or(Json::Null, json_u64),
                    );
                    map.insert(
                        "start_seconds".to_owned(),
                        region.start_seconds.map_or(Json::Null, Json::Float),
                    );
                    map.insert(
                        "end_seconds".to_owned(),
                        region.end_seconds.map_or(Json::Null, Json::Float),
                    );
                    Json::Object(map)
                })
                .collect(),
        )
    }

    /// Serialized JSON string of `summary_json()`.
    pub fn summary_json_string(&self) -> String {
        canonical_json(&self.summary_json())
    }
}

impl Region {
    /// Read one region out of a request.
    pub fn from_json_value(value: &Json, index: usize, settings: &Settings) -> R<Self> {
        let fields = json_as_object(value).ok_or_else(|| {
            format!(
                "region {index} must be a JSON object, got {}",
                json_display(value)
            )
        })?;
        for key in fields.keys() {
            if !REGION_FIELDS.contains(&key.as_str()) {
                return Err(format!("Unknown {OPERATION} region field '{key}'"));
            }
        }
        let mut region = Region {
            feather: settings.feather,
            invert: settings.invert,
            ..Region::default()
        };
        if let Some(value) = fields.get("shape") {
            let text = json_as_str(value).ok_or_else(|| {
                format!(
                    "region {index} shape must be text, got {}",
                    json_display(value)
                )
            })?;
            region.shape = Shape::parse(text)?;
        }
        if let Some(value) = fields.get("effect") {
            let text = json_as_str(value).ok_or_else(|| {
                format!(
                    "region {index} effect must be text, got {}",
                    json_display(value)
                )
            })?;
            region.effect = EffectKind::parse(text)?;
        }
        region.x = number_field(fields, "x", region.x)?;
        region.y = number_field(fields, "y", region.y)?;
        region.width = number_field(fields, "width", region.width)?;
        region.height = number_field(fields, "height", region.height)?;
        region.rotation = number_field(fields, "rotation", region.rotation)?;
        region.feather = number_field(fields, "feather", region.feather)?;
        region.blur_radius = number_field(fields, "blur_radius", region.blur_radius)?;
        if let Some(value) = fields.get("block_size") {
            let number = json_as_u64(value).ok_or_else(|| {
                format!(
                    "region {index} block_size must be a whole number, got {}",
                    json_display(value)
                )
            })?;
            region.block_size = u32::try_from(number).map_err(|_| {
                format!("region {index} block_size carries {number}, which is out of range")
            })?;
        }
        if let Some(value) = fields.get("color").or_else(|| fields.get("colour")) {
            let text = json_as_str(value).ok_or_else(|| {
                format!(
                    "region {index} color must be text, got {}",
                    json_display(value)
                )
            })?;
            region.colour = parse_colour(text)?;
        }
        if let Some(value) = fields.get("invert") {
            region.invert = json_as_bool(value).ok_or_else(|| {
                format!(
                    "region {index} invert must be true or false, got {}",
                    json_display(value)
                )
            })?;
        }
        region.start_frame = frame_field(fields, "start_frame")?;
        region.end_frame = frame_field(fields, "end_frame")?;
        region.start_seconds = seconds_field(fields, "start_seconds")?;
        region.end_seconds = seconds_field(fields, "end_seconds")?;
        match fields.get("keyframes") {
            None | Some(Json::Null) => {}
            Some(value) => {
                let list = json_as_array(value).ok_or_else(|| {
                    format!(
                        "region {index} keyframes must be a list, got {}",
                        json_display(value)
                    )
                })?;
                let mut keyframes = Vec::with_capacity(list.len());
                for entry in list {
                    keyframes.push(Keyframe::from_json_value(entry, index)?);
                }
                keyframes.sort_by_key(|key| key.frame);
                region.keyframes = keyframes;
            }
        }
        Ok(region)
    }

    /// Whether the control set of the region is within the range the engine
    /// can work with.
    pub fn validate(&self, index: usize) -> R<()> {
        if !(0.0..=1.0).contains(&self.x) {
            return Err(format!(
                "region {index} x carries {}, which is outside the share of 0 to 1",
                self.x
            ));
        }
        if !(0.0..=1.0).contains(&self.y) {
            return Err(format!(
                "region {index} y carries {}, which is outside the share of 0 to 1",
                self.y
            ));
        }
        if !(0.0..=1.0).contains(&self.width) || self.width <= 0.0 {
            return Err(format!(
                "region {index} width carries {}, which is outside the share of 0 to 1",
                self.width
            ));
        }
        if !(0.0..=1.0).contains(&self.height) || self.height <= 0.0 {
            return Err(format!(
                "region {index} height carries {}, which is outside the share of 0 to 1",
                self.height
            ));
        }
        if !self.rotation.is_finite() {
            return Err(format!(
                "region {index} rotation carries {}, which must be a finite number of degrees",
                self.rotation
            ));
        }
        if !self.feather.is_finite() || self.feather < 0.0 {
            return Err(format!(
                "region {index} feather carries {}, which must be a finite non-negative pixel distance",
                self.feather
            ));
        }
        if self.block_size == 0 {
            return Err(format!(
                "region {index} block_size must be at least 1 pixel"
            ));
        }
        if !self.blur_radius.is_finite() || self.blur_radius < 0.0 {
            return Err(format!(
                "region {index} blur_radius carries {}, which must be a finite non-negative pixel radius",
                self.blur_radius
            ));
        }
        if let (Some(start), Some(end)) = (self.start_frame, self.end_frame) {
            if end <= start {
                return Err(format!(
                    "region {index} ends on frame {end}, which is not after its start of {start}"
                ));
            }
        }
        if let (Some(start), Some(end)) = (self.start_seconds, self.end_seconds) {
            if end <= start {
                return Err(format!(
                    "region {index} ends on {end} seconds, which is not after its start of {start}"
                ));
            }
        }
        for (key_index, key) in self.keyframes.iter().enumerate() {
            key.validate(index, key_index)?;
        }
        Ok(())
    }

    /// Whether the region stands on the given frame.
    pub fn active_at(&self, frame: u64, fps: f64) -> bool {
        let start = match (self.start_frame, self.start_seconds) {
            (Some(frame), _) => frame,
            (None, Some(seconds)) => (seconds * fps).round().max(0.0) as u64,
            (None, None) => 0,
        };
        let end = match (self.end_frame, self.end_seconds) {
            (Some(frame), _) => Some(frame),
            (None, Some(seconds)) => Some((seconds * fps).round().max(0.0) as u64),
            (None, None) => None,
        };
        frame >= start && end.is_none_or(|last| frame < last)
    }

    /// The place and the effect the region carries at the given frame.
    pub fn placed(&self, frame: u64, width: usize, height: usize) -> Placed {
        let track = self.track_at(frame);
        let half_width = (track.width * width as f64) / 2.0;
        let half_height = (track.height * height as f64) / 2.0;
        Placed {
            shape: self.shape,
            effect: Effect {
                kind: track.effect,
                block_size: track.block_size.max(1.0).round() as u32,
                blur_radius: track.blur_radius,
                colour: [
                    track.colour[0].round().clamp(0.0, 255.0) as u8,
                    track.colour[1].round().clamp(0.0, 255.0) as u8,
                    track.colour[2].round().clamp(0.0, 255.0) as u8,
                ],
            },
            cx: track.x * width as f64,
            cy: track.y * height as f64,
            half_width,
            half_height,
            rotation: track.rotation.to_radians(),
            feather: track.feather,
            invert: self.invert,
        }
    }

    /// The values of the region at the given frame, with the keyframes read
    /// into them.
    fn track_at(&self, frame: u64) -> Track {
        let base = Track {
            x: self.x,
            y: self.y,
            width: self.width,
            height: self.height,
            rotation: self.rotation,
            feather: self.feather,
            block_size: f64::from(self.block_size),
            blur_radius: self.blur_radius,
            colour: [
                f64::from(self.colour[0]),
                f64::from(self.colour[1]),
                f64::from(self.colour[2]),
            ],
            effect: self.effect,
        };
        if self.keyframes.is_empty() {
            return base;
        }
        let last = self.keyframes.len() - 1;
        let (lower, upper, ratio) = if frame <= self.keyframes[0].frame {
            (&self.keyframes[0], &self.keyframes[0], 0.0)
        } else if frame >= self.keyframes[last].frame {
            (&self.keyframes[last], &self.keyframes[last], 0.0)
        } else {
            let mut index = 0;
            while index < last && self.keyframes[index + 1].frame <= frame {
                index += 1;
            }
            let lower = &self.keyframes[index];
            let upper = &self.keyframes[index + 1];
            let span = (upper.frame - lower.frame).max(1) as f64;
            let ratio = (frame - lower.frame) as f64 / span;
            (lower, upper, ratio)
        };
        let mut track = base;
        track.x = blend(lower.x, upper.x, ratio, base.x);
        track.y = blend(lower.y, upper.y, ratio, base.y);
        track.width = blend(lower.width, upper.width, ratio, base.width);
        track.height = blend(lower.height, upper.height, ratio, base.height);
        track.rotation = blend(lower.rotation, upper.rotation, ratio, base.rotation);
        track.feather = blend(lower.feather, upper.feather, ratio, base.feather);
        track.block_size = blend(lower.block_size, upper.block_size, ratio, base.block_size);
        track.blur_radius = blend(
            lower.blur_radius,
            upper.blur_radius,
            ratio,
            base.blur_radius,
        );
        if let Some(colour) = blend_colour(lower.colour, upper.colour, ratio, base.colour) {
            track.colour = colour;
        }
        // The kind of the effect steps at the keyframe that names it, so a
        // region can change what it hides behind without the change sliding
        // in between the two points.
        for key in self.keyframes.iter() {
            if key.frame <= frame {
                if let Some(effect) = key.effect {
                    track.effect = effect;
                }
            } else {
                break;
            }
        }
        track
    }
}

impl Keyframe {
    /// Read one keyframe out of a request.
    pub fn from_json_value(value: &Json, index: usize) -> R<Self> {
        let fields = json_as_object(value).ok_or_else(|| {
            format!(
                "region {index} keyframe must be a JSON object, got {}",
                json_display(value)
            )
        })?;
        for key in fields.keys() {
            if !KEYFRAME_FIELDS.contains(&key.as_str()) {
                return Err(format!("Unknown {OPERATION} keyframe field '{key}'"));
            }
        }
        let frame = fields
            .get("frame")
            .and_then(json_as_u64)
            .ok_or_else(|| format!("region {index} keyframe carries no frame number"))?;
        let mut key = Keyframe {
            frame,
            ..Keyframe::default()
        };
        key.x = optional_number(fields, "x")?;
        key.y = optional_number(fields, "y")?;
        key.width = optional_number(fields, "width")?;
        key.height = optional_number(fields, "height")?;
        key.rotation = optional_number(fields, "rotation")?;
        key.feather = optional_number(fields, "feather")?;
        key.block_size = optional_number(fields, "block_size")?;
        key.blur_radius = optional_number(fields, "blur_radius")?;
        if let Some(value) = fields.get("color").or_else(|| fields.get("colour")) {
            let text = json_as_str(value).ok_or_else(|| {
                format!(
                    "region {index} keyframe color must be text, got {}",
                    json_display(value)
                )
            })?;
            let colour = parse_colour(text)?;
            key.colour = Some([
                f64::from(colour[0]),
                f64::from(colour[1]),
                f64::from(colour[2]),
            ]);
        }
        if let Some(value) = fields.get("effect") {
            let text = json_as_str(value).ok_or_else(|| {
                format!(
                    "region {index} keyframe effect must be text, got {}",
                    json_display(value)
                )
            })?;
            key.effect = Some(EffectKind::parse(text)?);
        }
        Ok(key)
    }

    /// Validate that every optional field on a keyframe lies within valid
    /// geometric and numeric bounds without arbitrary upper caps on feather,
    /// blur radius, or block size.
    pub fn validate(&self, region_index: usize, key_index: usize) -> R<()> {
        if let Some(x) = self.x {
            if !(0.0..=1.0).contains(&x) {
                return Err(format!(
                    "region {region_index} keyframe {key_index} x carries {x}, which is outside the share of 0 to 1"
                ));
            }
        }
        if let Some(y) = self.y {
            if !(0.0..=1.0).contains(&y) {
                return Err(format!(
                    "region {region_index} keyframe {key_index} y carries {y}, which is outside the share of 0 to 1"
                ));
            }
        }
        if let Some(width) = self.width {
            if !(0.0..=1.0).contains(&width) || width <= 0.0 {
                return Err(format!(
                    "region {region_index} keyframe {key_index} width carries {width}, which is outside the share of 0 to 1"
                ));
            }
        }
        if let Some(height) = self.height {
            if !(0.0..=1.0).contains(&height) || height <= 0.0 {
                return Err(format!(
                    "region {region_index} keyframe {key_index} height carries {height}, which is outside the share of 0 to 1"
                ));
            }
        }
        if let Some(rotation) = self.rotation {
            if !rotation.is_finite() {
                return Err(format!(
                    "region {region_index} keyframe {key_index} rotation carries {rotation}, which must be a finite number of degrees"
                ));
            }
        }
        if let Some(feather) = self.feather {
            if !feather.is_finite() || feather < 0.0 {
                return Err(format!(
                    "region {region_index} keyframe {key_index} feather carries {feather}, which must be a finite non-negative pixel distance"
                ));
            }
        }
        if let Some(block_size) = self.block_size {
            if !block_size.is_finite() || block_size < 1.0 || block_size > f64::from(u32::MAX) {
                return Err(format!(
                    "region {region_index} keyframe {key_index} block_size must be at least 1 pixel"
                ));
            }
        }
        if let Some(blur_radius) = self.blur_radius {
            if !blur_radius.is_finite() || blur_radius < 0.0 {
                return Err(format!(
                    "region {region_index} keyframe {key_index} blur_radius carries {blur_radius}, which must be a finite non-negative pixel radius"
                ));
            }
        }
        Ok(())
    }
}

/// The values of a region at one frame.
#[derive(Clone, Copy, Debug)]
struct Track {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
    rotation: f64,
    feather: f64,
    block_size: f64,
    blur_radius: f64,
    colour: [f64; 3],
    effect: EffectKind,
}

/// A region placed on a frame of a known size.
#[derive(Clone, Copy, Debug)]
pub struct Placed {
    /// The shape of the region.
    pub shape: Shape,
    /// The effect the region hides behind.
    pub effect: Effect,
    /// The centre of the region, in pixels.
    pub cx: f64,
    /// The centre of the region, in pixels.
    pub cy: f64,
    /// Half the width of the region, in pixels.
    pub half_width: f64,
    /// Half the height of the region, in pixels.
    pub half_height: f64,
    /// The turn of the region, in radians.
    pub rotation: f64,
    /// The softness of the edge of the region, in pixels.
    pub feather: f64,
    /// Whether the shape of the region is a hole rather than a cover.
    pub invert: bool,
}

impl Placed {
    /// The share of the pixel at the given place the region covers, in `[0.0, 1.0]`
    /// (Porter & Duff, SIGGRAPH 1984 compositing coverage).
    ///
    /// The distance to the edge of the shape is negative inside the shape and
    /// positive outside it. The feather softens the edge over that many
    /// pixels, and an inverted region covers the other side of the edge.
    /// `f64::MIN_POSITIVE` (IEEE 754-2008 binary64 smallest positive normal,
    /// `2^-1022`) prevents division by zero in normalized ellipse coordinates.
    pub fn coverage(&self, x: usize, y: usize) -> f64 {
        let dx = x as f64 + 0.5 - self.cx;
        let dy = y as f64 + 0.5 - self.cy;
        let (sine, cosine) = self.rotation.sin_cos();
        let rx = dx * cosine + dy * sine;
        let ry = -dx * sine + dy * cosine;
        let distance = match self.shape {
            Shape::Rectangle => (rx.abs() - self.half_width).max(ry.abs() - self.half_height),
            Shape::Ellipse => {
                // IEEE 754-2008 binary64 smallest positive normal (2^-1022).
                let u = rx / self.half_width.max(f64::MIN_POSITIVE);
                let v = ry / self.half_height.max(f64::MIN_POSITIVE);
                let radius = (u * u + v * v).sqrt();
                (radius - 1.0) * self.half_width.min(self.half_height)
            }
        };
        if self.feather <= 0.0 {
            let covered = if self.invert {
                distance >= 0.0
            } else {
                distance <= 0.0
            };
            return if covered { 1.0 } else { 0.0 };
        }
        let share = if self.invert {
            (self.feather + distance) / self.feather
        } else {
            (self.feather - distance) / self.feather
        };
        // Porter-Duff compositing coverage fraction is bounded to [0.0, 1.0].
        share.clamp(0.0, 1.0)
    }
    /// Convert this placed region into the parameter block consumed by
    /// runtime-dispatched SIMD span kernels.
    fn to_kernel(&self) -> disc_os_ffi::simd_kernels::PrivacyRegionKernel {
        let (sin_r, cos_r) = self.rotation.sin_cos();
        disc_os_ffi::simd_kernels::PrivacyRegionKernel {
            shape: match self.shape {
                Shape::Rectangle => 0,
                Shape::Ellipse => 1,
            },
            cx: self.cx,
            cy: self.cy,
            half_width: self.half_width,
            half_height: self.half_height,
            cos_r,
            sin_r,
            feather: self.feather,
            invert: self.invert,
        }
    }
}

/// Snapshot of one discovered non-CPU hardware accelerator on this host.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DiscoveredAccelerator {
    /// Device kind (`gpu`, `npu`, etc.).
    pub kind: String,
    /// Human-readable adapter name.
    pub name: String,
    /// OS device path or identifier.
    pub path: String,
    /// Whether physical memory backing is coherent/unified with the host CPU.
    pub unified: bool,
    /// Whether compute dispatch is supported.
    pub compute: bool,
    /// Dedicated device-local memory bytes (zero on unified-memory devices).
    pub device_bytes: u64,
    /// Shared host-coherent memory bytes.
    pub shared_bytes: u64,
}

impl DiscoveredAccelerator {
    fn to_json_value(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("kind".to_owned(), Json::Str(self.kind.clone()));
        map.insert("name".to_owned(), Json::Str(self.name.clone()));
        map.insert("path".to_owned(), Json::Str(self.path.clone()));
        map.insert("unified".to_owned(), Json::Bool(self.unified));
        map.insert("compute".to_owned(), Json::Bool(self.compute));
        map.insert("device_bytes".to_owned(), json_u64(self.device_bytes));
        map.insert("shared_bytes".to_owned(), json_u64(self.shared_bytes));
        Json::Object(map)
    }
}

/// Measured compute execution receipt for R4/R16/R20 transparency.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExecutionReceipt {
    /// Requested accelerator policy (`auto`, `gpu`, `npu`, `simd`, `cpu`).
    pub requested: String,
    /// Actual compute backend executed (e.g. `gpu`, `npu`, `cpu_avx512f`, `cpu_avx2`, `cpu_sse42`, `cpu_neon`, `cpu_scalar`).
    pub selected: String,
    /// Human-readable device identity that executed the kernel.
    pub device_name: String,
    /// Device class (`gpu`, `npu`, `cpu_vector`, or `cpu`).
    pub device_class: String,
    /// CPU vector/matrix ISA features detected on the host.
    pub cpu_isa: Vec<String>,
    /// Peak CPU worker threads used for band execution.
    pub workers: usize,
    /// Whether physical memory backing is coherent/unified.
    pub unified_memory: bool,
    /// Peak measured resident working bytes for execution.
    pub resident_bytes: u64,
    /// Measured host-to-device and device-to-host transfer bytes (`0` on CPU/unified zero-copy).
    pub transfer_bytes: u64,
    /// Active R16 resource mode (`standard`, `performance`, or `yolo`).
    pub memory_mode: String,
    /// Sample precision executed (`u8`, `u16`, or `f64_hdr`).
    pub precision: String,
    /// Measured execution duration in microseconds.
    pub elapsed_us: u64,
    /// Truthful fallback detail `(from, reason)` when a requested or discovered tier fell back.
    pub fallback: Option<(String, String)>,
    /// Discovered hardware accelerators on this host.
    pub discovered_accelerators: Vec<DiscoveredAccelerator>,
}

impl ExecutionReceipt {
    /// Fold one frame's execution receipt into a clip total.
    pub fn merge(&mut self, other: &ExecutionReceipt) {
        if self.selected.is_empty() {
            *self = other.clone();
            return;
        }
        self.workers = self.workers.max(other.workers);
        self.resident_bytes = self.resident_bytes.max(other.resident_bytes);
        self.transfer_bytes = self.transfer_bytes.saturating_add(other.transfer_bytes);
        self.elapsed_us = self.elapsed_us.saturating_add(other.elapsed_us);
        if other.device_class == "gpu" || other.device_class == "npu" {
            self.selected = other.selected.clone();
            self.device_name = other.device_name.clone();
            self.device_class = other.device_class.clone();
            self.unified_memory = other.unified_memory;
        }
        if self.fallback.is_none() && other.fallback.is_some() {
            self.fallback = other.fallback.clone();
        }
    }

    /// Serialize the measured execution receipt to pure-Rust JSON.
    pub fn to_json_value(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("requested".to_owned(), Json::Str(self.requested.clone()));
        map.insert("selected".to_owned(), Json::Str(self.selected.clone()));
        map.insert(
            "device_name".to_owned(),
            Json::Str(self.device_name.clone()),
        );
        map.insert(
            "device_class".to_owned(),
            Json::Str(self.device_class.clone()),
        );
        map.insert(
            "cpu_isa".to_owned(),
            Json::Array(self.cpu_isa.iter().cloned().map(Json::Str).collect()),
        );
        map.insert("workers".to_owned(), json_u64(self.workers as u64));
        map.insert("unified_memory".to_owned(), Json::Bool(self.unified_memory));
        map.insert("resident_bytes".to_owned(), json_u64(self.resident_bytes));
        map.insert("transfer_bytes".to_owned(), json_u64(self.transfer_bytes));
        map.insert(
            "memory_mode".to_owned(),
            Json::Str(self.memory_mode.clone()),
        );
        map.insert("precision".to_owned(), Json::Str(self.precision.clone()));
        map.insert("elapsed_us".to_owned(), json_u64(self.elapsed_us));
        map.insert(
            "fallback".to_owned(),
            match &self.fallback {
                Some((from, reason)) => {
                    let mut fb = BTreeMap::new();
                    fb.insert("from".to_owned(), Json::Str(from.clone()));
                    fb.insert("reason".to_owned(), Json::Str(reason.clone()));
                    Json::Object(fb)
                }
                None => Json::Null,
            },
        );
        map.insert(
            "discovered_accelerators".to_owned(),
            Json::Array(
                self.discovered_accelerators
                    .iter()
                    .map(DiscoveredAccelerator::to_json_value)
                    .collect(),
            ),
        );
        Json::Object(map)
    }
}

/// What one pass over the frames measured.
#[derive(Clone, Debug)]
pub struct Report {
    /// The pixels the engine read.
    pub pixels: u64,
    /// The pixels a region covered.
    pub masked_pixels: u64,
    /// The regions the request carried.
    pub regions: usize,
    /// The regions that stood on the frames.
    pub active_regions: usize,
    /// The peak worker threads the engine actually spawned.
    pub workers: usize,
    /// The worker count requested by the request or active policy before
    /// clamping to available band work.
    pub requested_workers: usize,
    /// Measured wall-clock duration in milliseconds.
    pub elapsed_ms: u128,
    /// Processing channel bit depth (8, 10, 12, 16, or 32 for linear float HDR).
    pub bit_depth: u8,
    /// Processing precision identifier ("u8", "u16", or "f64_hdr").
    pub precision: &'static str,
    /// Execution device class ("gpu", "npu", or "cpu").
    pub device: &'static str,
    /// Measured execution backend ("gpu", "npu", "cpu_avx512f", "cpu_avx2", "cpu_sse42", "cpu_neon", or "cpu_scalar").
    pub backend: &'static str,
    /// Whether an accelerator fallback occurred.
    pub fallback_used: bool,
    /// Peak host bytes reserved for frame output and effect scratch buffers.
    pub reserved_bytes: u64,
    /// Detailed measured compute execution receipt (device, ISA, residency, transfers, fallback).
    pub execution: ExecutionReceipt,
}

impl Default for Report {
    fn default() -> Self {
        Self {
            pixels: 0,
            masked_pixels: 0,
            regions: 0,
            active_regions: 0,
            workers: 0,
            requested_workers: 0,
            elapsed_ms: 0,
            bit_depth: 8,
            precision: "u8",
            device: "cpu",
            backend: "cpu_scalar",
            fallback_used: false,
            reserved_bytes: 0,
            execution: ExecutionReceipt::default(),
        }
    }
}

impl Report {
    /// Fold one frame's measurement into a clip total.
    pub fn merge(&mut self, other: &Report) {
        self.pixels = self.pixels.saturating_add(other.pixels);
        self.masked_pixels = self.masked_pixels.saturating_add(other.masked_pixels);
        self.regions = self.regions.max(other.regions);
        self.active_regions = self.active_regions.max(other.active_regions);
        self.workers = self.workers.max(other.workers);
        self.requested_workers = self.requested_workers.max(other.requested_workers);
        self.elapsed_ms = self.elapsed_ms.saturating_add(other.elapsed_ms);
        self.bit_depth = self.bit_depth.max(other.bit_depth);
        if other.precision != "u8" || self.precision == "u8" {
            self.precision = other.precision;
        }
        if other.device == "gpu" || other.device == "npu" || self.device == "cpu" {
            self.device = other.device;
            self.backend = other.backend;
        }
        self.fallback_used |= other.fallback_used;
        self.reserved_bytes = self.reserved_bytes.max(other.reserved_bytes);
        self.execution.merge(&other.execution);
    }

    /// Write the measurement into a pure-Rust JSON value for the receipt.
    pub fn to_json_value(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("pixels".to_owned(), json_u64(self.pixels));
        map.insert("masked_pixels".to_owned(), json_u64(self.masked_pixels));
        map.insert("regions".to_owned(), json_u64(self.regions as u64));
        map.insert(
            "active_regions".to_owned(),
            json_u64(self.active_regions as u64),
        );
        map.insert("workers".to_owned(), json_u64(self.workers as u64));
        map.insert(
            "requested_workers".to_owned(),
            json_u64(self.requested_workers as u64),
        );
        map.insert(
            "elapsed_ms".to_owned(),
            json_u64(self.elapsed_ms.min(u64::MAX as u128) as u64),
        );
        map.insert("bit_depth".to_owned(), json_u64(u64::from(self.bit_depth)));
        map.insert("precision".to_owned(), Json::Str(self.precision.to_owned()));
        map.insert("device".to_owned(), Json::Str(self.device.to_owned()));
        map.insert("backend".to_owned(), Json::Str(self.backend.to_owned()));
        map.insert("fallback_used".to_owned(), Json::Bool(self.fallback_used));
        map.insert("reserved_bytes".to_owned(), json_u64(self.reserved_bytes));
        map.insert(
            "accelerator".to_owned(),
            Json::Str(if self.execution.requested.is_empty() {
                "auto".to_owned()
            } else {
                self.execution.requested.clone()
            }),
        );
        map.insert("execution".to_owned(), self.execution.to_json_value());
        Json::Object(map)
    }

    /// Serialized JSON string of `to_json_value()`.
    pub fn to_json_string(&self) -> String {
        canonical_json(&self.to_json_value())
    }
}

fn json_u64(v: u64) -> Json {
    match i64::try_from(v) {
        Ok(n) => Json::Int(n),
        Err(_) => Json::Float(v as f64),
    }
}

fn json_as_object(value: &Json) -> Option<&BTreeMap<String, Json>> {
    match value {
        Json::Object(map) => Some(map),
        _ => None,
    }
}

fn json_as_array(value: &Json) -> Option<&[Json]> {
    match value {
        Json::Array(list) => Some(list.as_slice()),
        _ => None,
    }
}

fn json_as_str(value: &Json) -> Option<&str> {
    match value {
        Json::Str(text) => Some(text.as_str()),
        _ => None,
    }
}

fn json_as_bool(value: &Json) -> Option<bool> {
    match value {
        Json::Bool(flag) => Some(*flag),
        _ => None,
    }
}

fn json_as_u64(value: &Json) -> Option<u64> {
    match value {
        Json::Int(n) => u64::try_from(*n).ok(),
        _ => None,
    }
}

fn json_as_f64(value: &Json) -> Option<f64> {
    match value {
        Json::Int(n) => Some(*n as f64),
        Json::Float(f) if f.is_finite() => Some(*f),
        _ => None,
    }
}

fn json_display(value: &Json) -> String {
    canonical_json(value)
}

/// Read a number a request carries, keeping the current value when the
/// request leaves the field out.
fn number_field(fields: &BTreeMap<String, Json>, key: &str, current: f64) -> R<f64> {
    match fields.get(key) {
        None | Some(Json::Null) => Ok(current),
        Some(value) => json_as_f64(value)
            .ok_or_else(|| format!("{key} must be a number, got {}", json_display(value))),
    }
}

/// Read a number a request may leave out.
fn optional_number(fields: &BTreeMap<String, Json>, key: &str) -> R<Option<f64>> {
    match fields.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(value) => json_as_f64(value)
            .map(Some)
            .ok_or_else(|| format!("{key} must be a number, got {}", json_display(value))),
    }
}

/// Read a frame number a request may leave out.
fn frame_field(fields: &BTreeMap<String, Json>, key: &str) -> R<Option<u64>> {
    match fields.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(value) => {
            let number = json_as_u64(value).ok_or_else(|| {
                format!("{key} must be a whole number, got {}", json_display(value))
            })?;
            Ok(Some(number))
        }
    }
}

/// Read a number of seconds a request may leave out.
fn seconds_field(fields: &BTreeMap<String, Json>, key: &str) -> R<Option<f64>> {
    match fields.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(value) => {
            let number = json_as_f64(value)
                .filter(|number| *number >= 0.0)
                .ok_or_else(|| {
                    format!(
                        "{key} must be a number of seconds, got {}",
                        json_display(value)
                    )
                })?;
            Ok(Some(number))
        }
    }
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

/// Read one value of a path, blending the two points that bracket the frame.
fn blend(lower: Option<f64>, upper: Option<f64>, ratio: f64, base: f64) -> f64 {
    match (lower, upper) {
        (Some(a), Some(b)) => a + (b - a) * ratio,
        (Some(a), None) => a,
        (None, Some(b)) => {
            if ratio >= 1.0 {
                b
            } else {
                base
            }
        }
        (None, None) => base,
    }
}

/// Read one colour of a path, blending the two points that bracket the frame.
fn blend_colour(
    lower: Option<[f64; 3]>,
    upper: Option<[f64; 3]>,
    ratio: f64,
    base: [f64; 3],
) -> Option<[f64; 3]> {
    match (lower, upper) {
        (Some(a), Some(b)) => Some([
            a[0] + (b[0] - a[0]) * ratio,
            a[1] + (b[1] - a[1]) * ratio,
            a[2] + (b[2] - a[2]) * ratio,
        ]),
        (Some(a), None) => Some(a),
        (None, Some(b)) => {
            if ratio >= 1.0 {
                Some(b)
            } else {
                Some(base)
            }
        }
        (None, None) => None,
    }
}

/// Refuse a request that carries a field the engine does not read.
pub fn validate_request_keys<'a>(keys: impl IntoIterator<Item = &'a str>) -> R<()> {
    for key in keys {
        if !REQUEST_FIELDS.contains(&key) {
            return Err(format!("Unknown {OPERATION} field '{key}'"));
        }
    }
    Ok(())
}

/// Refuse a JSON request string that carries an unknown field.
pub fn validate_request_json_str(text: &str) -> R<()> {
    let value = parse_json(text)?;
    let fields = json_as_object(&value).ok_or("The privacy request must be a JSON object")?;
    validate_request_keys(fields.keys().map(String::as_str))
}

/// Validate persisted `privacy_pixelation` saved defaults from a JSON string
/// before writing to or reading from `studio.json`.
pub fn validate_defaults_str(text: &str) -> R<()> {
    let value = parse_json(text)?;
    validate_defaults_value(&value)
}

/// Validate persisted `privacy_pixelation` saved defaults before writing to or
/// reading from `studio.json`. Every control is checked so turning the masks
/// back on never uncovers invalid saved defaults.
pub fn validate_defaults_value(input: &Json) -> R<()> {
    let fields = json_as_object(input).ok_or("The privacy defaults must be a JSON object")?;
    for field in ["source", "output"] {
        if fields.contains_key(field) {
            return Err(format!(
                "Provide {field} with the operation, not as a saved default"
            ));
        }
    }
    validate_request_keys(fields.keys().map(String::as_str))?;
    let settings = Settings::from_json_value(input)?;
    settings.validate()
}

/// How many bands a picture of `height` rows is worked in.
///
/// Zero selects the policy default (using all available CPU cores in YOLO
/// mode, or the configured parallel worker target otherwise). An explicit
/// worker count is honored without artificial clamping.
pub fn effective_workers(requested: usize, policy: &BudgetPolicy) -> usize {
    if requested > 0 {
        return requested;
    }
    if policy.mode.is_yolo() {
        return policy.runtime_limits().cpu_cores.max(1);
    }
    if let Some(count) = crate::memory_budget::shared_parallel_encodes() {
        if count > 0 {
            return count;
        }
    }
    crate::memory_budget::auto_parallel_encodes(policy.mode, policy.runtime_limits().cpu_cores)
}

/// A heap buffer whose byte capacity is reserved in the active R16 memory
/// budget BEFORE allocation and released automatically on drop.
pub struct BudgetedVec<T> {
    pub data: Vec<T>,
    pub lease: DispatchLease,
    reserved_bytes: u64,
}

impl<T> BudgetedVec<T> {
    /// Reserve memory under `policy` and allocate uninitialized capacity for
    /// `count` elements.
    pub fn with_capacity(count: usize, policy: &BudgetPolicy, purpose: &str) -> R<Self> {
        let byte_count = |len: usize| {
            len.checked_mul(std::mem::size_of::<T>())
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or_else(|| format!("Privacy {purpose} byte count overflows"))
        };
        let bytes = byte_count(count)?;
        let mut lease = reserve_dispatch(policy, bytes, None)
            .map_err(|err| format!("Privacy {purpose} ({bytes} bytes): {err}"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(count)
            .map_err(|err| format!("Privacy could not allocate {purpose}: {err}"))?;
        let actual_bytes = byte_count(data.capacity())?;
        lease
            .resize(policy, actual_bytes)
            .map_err(|err| format!("Privacy {purpose}: {err}"))?;
        Ok(Self {
            data,
            lease,
            reserved_bytes: actual_bytes,
        })
    }

    /// Reserve memory under `policy` and allocate `count` elements initialized
    /// to `value`.
    pub fn filled(count: usize, value: T, policy: &BudgetPolicy, purpose: &str) -> R<Self>
    where
        T: Clone,
    {
        let mut buf = Self::with_capacity(count, policy, purpose)?;
        buf.data.resize(count, value);
        Ok(buf)
    }

    /// Reserve memory under `policy` and copy `slice` into a newly allocated
    /// budgeted buffer.
    pub fn from_slice(slice: &[T], policy: &BudgetPolicy, purpose: &str) -> R<Self>
    where
        T: Copy,
    {
        let mut buf = Self::with_capacity(slice.len(), policy, purpose)?;
        buf.data.extend_from_slice(slice);
        Ok(buf)
    }

    /// Bytes currently reserved for this buffer.
    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    /// Unwrap the underlying vector and live dispatch lease.
    pub fn into_parts(self) -> (Vec<T>, DispatchLease) {
        (self.data, self.lease)
    }
}

/// Probed dimensions and bit depth of a still image header, obtained without
/// decoding any pixels so callers can reserve memory before decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StillHeader {
    pub width: usize,
    pub height: usize,
    pub depth: u8,
    pub has_alpha: bool,
    pub is_hdr: bool,
}

impl StillHeader {
    /// Resident bytes required by `color_scopes::Frame` (3 or 4 `u16` planes).
    pub fn decoded_frame_bytes(&self) -> R<u64> {
        let count = self
            .width
            .checked_mul(self.height)
            .ok_or("Privacy picture dimensions overflow")?;
        let planes = if self.has_alpha { 4usize } else { 3usize };
        let bytes = count
            .checked_mul(planes)
            .and_then(|n| n.checked_mul(std::mem::size_of::<u16>()))
            .ok_or("Privacy picture byte count overflows")?;
        u64::try_from(bytes).map_err(|_| "Privacy picture byte count overflows".into())
    }
}

fn parse_radiance_resolution_line(res_line: &str) -> Option<StillHeader> {
    let parts: Vec<&str> = res_line.split_whitespace().collect();
    if parts.len() == 4 {
        let first = parts[1].parse::<usize>().ok();
        let second = parts[3].parse::<usize>().ok();
        let (width, height) = match (parts[0], parts[2], first, second) {
            ("-Y" | "+Y", "+X" | "-X", Some(h), Some(w)) => (w, h),
            ("+X" | "-X", "-Y" | "+Y", Some(w), Some(h)) => (w, h),
            _ => (0, 0),
        };
        if width > 0 && height > 0 {
            return Some(StillHeader {
                width,
                height,
                depth: 32,
                has_alpha: false,
                is_hdr: true,
            });
        }
    }
    None
}

/// Probe the header of in-memory still picture bytes (PNG, P6 PPM, BMP, JPEG,
/// or Radiance HDR) without decoding any pixels.
///
/// Format header offsets follow published specifications with no arbitrary
/// prefix truncation:
/// - PNG: ISO/IEC 15948 (8-byte signature + 4-byte length + `"IHDR"` + 13-byte IHDR = 29 bytes).
/// - Radiance HDR: Ward 1994 Radiance PIC (`#?RADIANCE`/`#?RGBE` header to empty line + resolution line).
/// - Netpbm P6 PPM: Netpbm `ppm(5)` (`P6` magic + 3 ASCII tokens; maxval `255` or `65535`).
/// - BMP: 14-byte file header + DIB header (`12`, `40`, `52`, `56`, `108`, or `124` bytes).
/// - JPEG: ITU-T T.81 / ISO/IEC 10918-1 (`0xFF 0xD8` SOI + marker segments to SOF/SOS/EOI).
pub fn probe_still_header(bytes: &[u8]) -> Option<StillHeader> {
    // PNG (ISO/IEC 15948): 8-byte signature + 4-byte length + 4-byte "IHDR" + 13-byte IHDR = 29 bytes.
    if bytes.len() >= 29 && bytes.starts_with(b"\x89PNG\r\n\x1a\n") && &bytes[12..16] == b"IHDR" {
        let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;
        let bit_depth = bytes[24];
        let color_type = bytes[25];
        if width > 0 && height > 0 {
            return Some(StillHeader {
                width,
                height,
                // Sub-byte PNG depths (1, 2, 4 per ISO/IEC 15948 Table 11.1) decode to >= 8-bit planes.
                depth: bit_depth.max(8),
                has_alpha: matches!(color_type, 4 | 6),
                is_hdr: false,
            });
        }
    }
    // Radiance HDR (Ward 1994 Radiance PIC: #?RADIANCE / #?RGBE, lines to empty line + resolution).
    if bytes.starts_with(b"#?RADIANCE") || bytes.starts_with(b"#?RGBE") {
        let mut pos = 0usize;
        while pos < bytes.len() {
            let line_end = bytes[pos..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(bytes.len(), |off| pos + off);
            let line = std::str::from_utf8(&bytes[pos..line_end])
                .unwrap_or("")
                .trim();
            pos = (line_end + 1).min(bytes.len());
            if line.is_empty() {
                let res_end = bytes[pos..]
                    .iter()
                    .position(|&b| b == b'\n')
                    .map_or(bytes.len(), |off| pos + off);
                let res_line = std::str::from_utf8(&bytes[pos..res_end])
                    .unwrap_or("")
                    .trim();
                return parse_radiance_resolution_line(res_line);
            }
        }
    }
    // Netpbm P6 PPM.
    if bytes.len() >= 11 && bytes.starts_with(b"P6") && bytes[2].is_ascii_whitespace() {
        let mut at = 2usize;
        let mut tokens = Vec::with_capacity(3);
        while tokens.len() < 3 && at < bytes.len() {
            while at < bytes.len() {
                if bytes[at] == b'#' {
                    while at < bytes.len() && bytes[at] != b'\n' {
                        at += 1;
                    }
                } else if bytes[at].is_ascii_whitespace() {
                    at += 1;
                } else {
                    break;
                }
            }
            let start = at;
            while at < bytes.len() && !bytes[at].is_ascii_whitespace() {
                at += 1;
            }
            if start == at {
                break;
            }
            tokens.push(std::str::from_utf8(&bytes[start..at]).ok()?);
        }
        if tokens.len() == 3 {
            let width = tokens[0].parse::<usize>().ok()?;
            let height = tokens[1].parse::<usize>().ok()?;
            let peak = tokens[2].parse::<usize>().ok()?;
            if width > 0 && height > 0 && (peak == 255 || peak == 65535) {
                return Some(StillHeader {
                    width,
                    height,
                    depth: if peak == 65535 { 16 } else { 8 },
                    has_alpha: false,
                    is_hdr: false,
                });
            }
        }
    }
    // BMP.
    if bytes.len() >= 26 && &bytes[0..2] == b"BM" {
        let dib_size = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
        let (width, height) = if dib_size == 12 {
            (
                u16::from_le_bytes([bytes[18], bytes[19]]) as usize,
                u16::from_le_bytes([bytes[20], bytes[21]]) as usize,
            )
        } else if matches!(dib_size, 40 | 52 | 56 | 108 | 124) {
            (
                i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]).unsigned_abs()
                    as usize,
                i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]).unsigned_abs()
                    as usize,
            )
        } else {
            (0, 0)
        };
        if width > 0 && height > 0 {
            return Some(StillHeader {
                width,
                height,
                depth: 8,
                has_alpha: false,
                is_hdr: false,
            });
        }
    }
    // JPEG SOF marker.
    if bytes.len() >= 4 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let mut pos = 2usize;
        while pos + 4 <= bytes.len() {
            while pos < bytes.len() && bytes[pos] != 0xFF {
                pos += 1;
            }
            while pos < bytes.len() && bytes[pos] == 0xFF {
                pos += 1;
            }
            if pos >= bytes.len() {
                break;
            }
            let marker = bytes[pos];
            pos += 1;
            if marker == 0xD9 || marker == 0xDA {
                break;
            }
            if (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
                continue;
            }
            if pos + 2 > bytes.len() {
                break;
            }
            let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
            if seg_len < 2 || pos + seg_len > bytes.len() {
                break;
            }
            if matches!(
                marker,
                0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
            ) && seg_len >= 7
            {
                let height = u16::from_be_bytes([bytes[pos + 3], bytes[pos + 4]]) as usize;
                let width = u16::from_be_bytes([bytes[pos + 5], bytes[pos + 6]]) as usize;
                if width > 0 && height > 0 {
                    return Some(StillHeader {
                        width,
                        height,
                        depth: 8,
                        has_alpha: false,
                        is_hdr: false,
                    });
                }
            }
            pos += seg_len;
        }
    }
    None
}

/// Probe the header of a still picture file by streaming only format header
/// structures (with no fixed byte-prefix truncation), so callers can reserve
/// memory before loading or decoding the file.
pub fn probe_still_file_header(path: &Path) -> Option<StillHeader> {
    use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
    let file = std::fs::File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    // 29 bytes covers both PNG signature+IHDR (ISO/IEC 15948) and BMP file+DIB header (26 bytes).
    let mut lead = [0u8; 29];
    let mut n = 0usize;
    while n < lead.len() {
        let got = reader.read(&mut lead[n..]).ok()?;
        if got == 0 {
            break;
        }
        n += got;
    }
    let head = &lead[..n];
    if head.starts_with(b"\x89PNG\r\n\x1a\n") || (head.len() >= 2 && &head[0..2] == b"BM") {
        return probe_still_header(head);
    }
    // Radiance HDR (Ward 1994 Radiance PIC): stream lines to empty separator + resolution line.
    if head.starts_with(b"#?RADIANCE") || head.starts_with(b"#?RGBE") {
        reader.seek(SeekFrom::Start(0)).ok()?;
        let mut line = Vec::new();
        loop {
            line.clear();
            let got = reader.read_until(b'\n', &mut line).ok()?;
            if got == 0 {
                return None;
            }
            if std::str::from_utf8(&line).unwrap_or("").trim().is_empty() {
                line.clear();
                let res_got = reader.read_until(b'\n', &mut line).ok()?;
                if res_got == 0 {
                    return None;
                }
                let res_line = std::str::from_utf8(&line).unwrap_or("").trim();
                return parse_radiance_resolution_line(res_line);
            }
        }
    }
    // Netpbm P6 PPM (`ppm(5)`): stream past whitespace and `#` comments for 3 header tokens.
    if head.len() >= 3 && head.starts_with(b"P6") && head[2].is_ascii_whitespace() {
        reader.seek(SeekFrom::Start(2)).ok()?;
        let mut tokens: Vec<String> = Vec::with_capacity(3);
        let mut byte = [0u8; 1];
        let mut pending: Option<u8> = None;
        while tokens.len() < 3 {
            let mut b = loop {
                let next = if let Some(p) = pending.take() {
                    p
                } else if reader.read(&mut byte).ok()? == 0 {
                    return None;
                } else {
                    byte[0]
                };
                if next == b'#' {
                    loop {
                        if reader.read(&mut byte).ok()? == 0 {
                            return None;
                        }
                        if byte[0] == b'\n' {
                            break;
                        }
                    }
                } else if !next.is_ascii_whitespace() {
                    break next;
                }
            };
            let mut tok = Vec::new();
            loop {
                tok.push(b);
                if reader.read(&mut byte).ok()? == 0 {
                    break;
                }
                if byte[0].is_ascii_whitespace() || byte[0] == b'#' {
                    pending = Some(byte[0]);
                    break;
                }
                b = byte[0];
            }
            tokens.push(String::from_utf8(tok).ok()?);
        }
        let width = tokens[0].parse::<usize>().ok()?;
        let height = tokens[1].parse::<usize>().ok()?;
        let peak = tokens[2].parse::<usize>().ok()?;
        if width > 0 && height > 0 && (peak == 255 || peak == 65535) {
            return Some(StillHeader {
                width,
                height,
                depth: if peak == 65535 { 16 } else { 8 },
                has_alpha: false,
                is_hdr: false,
            });
        }
        return None;
    }
    // JPEG (ITU-T T.81 / ISO/IEC 10918-1): walk marker segments, seeking past
    // non-SOF metadata segments of arbitrary size until SOF, SOS, or EOI.
    if head.len() >= 2 && head[0] == 0xFF && head[1] == 0xD8 {
        reader.seek(SeekFrom::Start(2)).ok()?;
        let mut byte = [0u8; 1];
        loop {
            loop {
                if reader.read(&mut byte).ok()? == 0 {
                    return None;
                }
                if byte[0] == 0xFF {
                    break;
                }
            }
            let marker = loop {
                if reader.read(&mut byte).ok()? == 0 {
                    return None;
                }
                if byte[0] != 0xFF {
                    break byte[0];
                }
            };
            if marker == 0xD9 || marker == 0xDA {
                return None;
            }
            if (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
                continue;
            }
            let mut len_bytes = [0u8; 2];
            reader.read_exact(&mut len_bytes).ok()?;
            let seg_len = u16::from_be_bytes(len_bytes) as usize;
            if seg_len < 2 {
                return None;
            }
            if matches!(
                marker,
                0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
            ) && seg_len >= 7
            {
                let mut sof = [0u8; 5];
                reader.read_exact(&mut sof).ok()?;
                let height = u16::from_be_bytes([sof[1], sof[2]]) as usize;
                let width = u16::from_be_bytes([sof[3], sof[4]]) as usize;
                if width > 0 && height > 0 {
                    return Some(StillHeader {
                        width,
                        height,
                        depth: 8,
                        has_alpha: false,
                        is_hdr: false,
                    });
                }
                return None;
            }
            reader.seek(SeekFrom::Current((seg_len - 2) as i64)).ok()?;
        }
    }
    None
}

/// The colours of the blocks of an 8-bit frame, one colour for every block of
/// the grid the blocks sit on.
struct BlockMap {
    block: u32,
    cols: usize,
    colours: BudgetedVec<[u8; 3]>,
}

/// The colours of the blocks of a 16-bit frame.
struct BlockMap16 {
    block: u32,
    cols: usize,
    colours: BudgetedVec<[u16; 3]>,
}

/// The colours of the blocks of a linear HDR float frame.
struct BlockMapHdr {
    block: u32,
    cols: usize,
    colours: BudgetedVec<[f64; 3]>,
}

/// The blurred colour of every pixel of an 8-bit frame.
struct BlurPlane {
    rgb: BudgetedVec<u8>,
}

/// The blurred colour of every pixel of a 16-bit frame.
struct BlurPlane16 {
    rgb: BudgetedVec<u16>,
}

/// The blurred colour of every pixel of a linear HDR float frame.
struct BlurPlaneHdr {
    rgb: BudgetedVec<[f64; 3]>,
}

/// The bands a frame of `height` rows is worked in.
///
/// Each band holds at least one row, so the number of bands never exceeds
/// `height` or `workers`.
fn band_ranges(height: usize, workers: usize) -> Vec<(usize, usize)> {
    let workers = workers.max(1).min(height.max(1));
    if height == 0 {
        return Vec::new();
    }
    let rows = height.div_ceil(workers);
    (0..height)
        .step_by(rows)
        .map(|top| (top, (top + rows).min(height)))
        .collect()
}

/// The colour of every block of an 8-bit frame, with its allocation reserved
/// before creation and actual worker bands counted truthfully.
fn block_map(
    source: &[u8],
    width: usize,
    height: usize,
    block: u32,
    workers: usize,
    policy: &BudgetPolicy,
) -> R<(BlockMap, usize)> {
    let block = block.max(1);
    let block_usize = block as usize;
    let cols = width.div_ceil(block_usize);
    let rows = height.div_ceil(block_usize);
    let total_blocks = cols
        .checked_mul(rows)
        .ok_or("Privacy block map dimensions overflow")?;
    let mut colours = BudgetedVec::filled(total_blocks, [0u8; 3], policy, "block map")?;
    let bands = band_ranges(rows, workers);
    let spawned = bands.len();
    let mut rest: &mut [[u8; 3]] = &mut colours.data;
    std::thread::scope(|scope| {
        for (top, bottom) in bands {
            let (band, tail) = rest.split_at_mut((bottom - top) * cols);
            rest = tail;
            scope.spawn(move || {
                for (offset, slot) in band.iter_mut().enumerate() {
                    let row = top + offset / cols;
                    let col = offset % cols;
                    let y0 = row.saturating_mul(block_usize);
                    let y1 = row
                        .saturating_add(1)
                        .saturating_mul(block_usize)
                        .min(height);
                    let x0 = col.saturating_mul(block_usize);
                    let x1 = col.saturating_add(1).saturating_mul(block_usize).min(width);
                    let mut totals = [0u64; 3];
                    let mut count = 0u64;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let index = (y * width + x) * 4;
                            totals[0] += u64::from(source[index]);
                            totals[1] += u64::from(source[index + 1]);
                            totals[2] += u64::from(source[index + 2]);
                            count += 1;
                        }
                    }
                    if count == 0 {
                        continue;
                    }
                    *slot = [
                        (totals[0] / count) as u8,
                        (totals[1] / count) as u8,
                        (totals[2] / count) as u8,
                    ];
                }
            });
        }
    });
    Ok((
        BlockMap {
            block,
            cols,
            colours,
        },
        spawned,
    ))
}

/// The colour of every block of a 16-bit frame.
fn block_map_samples16(
    source: &[Sample16],
    width: usize,
    height: usize,
    block: u32,
    workers: usize,
    policy: &BudgetPolicy,
) -> R<(BlockMap16, usize)> {
    let block = block.max(1);
    let block_usize = block as usize;
    let cols = width.div_ceil(block_usize);
    let rows = height.div_ceil(block_usize);
    let total_blocks = cols
        .checked_mul(rows)
        .ok_or("Privacy 16-bit block map dimensions overflow")?;
    let mut colours = BudgetedVec::filled(total_blocks, [0u16; 3], policy, "16-bit block map")?;
    let bands = band_ranges(rows, workers);
    let spawned = bands.len();
    let mut rest: &mut [[u16; 3]] = &mut colours.data;
    std::thread::scope(|scope| {
        for (top, bottom) in bands {
            let (band, tail) = rest.split_at_mut((bottom - top) * cols);
            rest = tail;
            scope.spawn(move || {
                for (offset, slot) in band.iter_mut().enumerate() {
                    let row = top + offset / cols;
                    let col = offset % cols;
                    let y0 = row.saturating_mul(block_usize);
                    let y1 = row
                        .saturating_add(1)
                        .saturating_mul(block_usize)
                        .min(height);
                    let x0 = col.saturating_mul(block_usize);
                    let x1 = col.saturating_add(1).saturating_mul(block_usize).min(width);
                    let mut totals = [0u64; 3];
                    let mut count = 0u64;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let sample = source[y * width + x];
                            totals[0] += u64::from(sample.r);
                            totals[1] += u64::from(sample.g);
                            totals[2] += u64::from(sample.b);
                            count += 1;
                        }
                    }
                    if count == 0 {
                        continue;
                    }
                    *slot = [
                        (totals[0] / count) as u16,
                        (totals[1] / count) as u16,
                        (totals[2] / count) as u16,
                    ];
                }
            });
        }
    });
    Ok((
        BlockMap16 {
            block,
            cols,
            colours,
        },
        spawned,
    ))
}

/// The colour of every block of a linear HDR float frame.
fn block_map_hdr(
    source: &[[f64; 3]],
    width: usize,
    height: usize,
    block: u32,
    workers: usize,
    policy: &BudgetPolicy,
) -> R<(BlockMapHdr, usize)> {
    let block = block.max(1);
    let block_usize = block as usize;
    let cols = width.div_ceil(block_usize);
    let rows = height.div_ceil(block_usize);
    let total_blocks = cols
        .checked_mul(rows)
        .ok_or("Privacy HDR block map dimensions overflow")?;
    let mut colours = BudgetedVec::filled(total_blocks, [0.0f64; 3], policy, "HDR block map")?;
    let bands = band_ranges(rows, workers);
    let spawned = bands.len();
    let mut rest: &mut [[f64; 3]] = &mut colours.data;
    std::thread::scope(|scope| {
        for (top, bottom) in bands {
            let (band, tail) = rest.split_at_mut((bottom - top) * cols);
            rest = tail;
            scope.spawn(move || {
                for (offset, slot) in band.iter_mut().enumerate() {
                    let row = top + offset / cols;
                    let col = offset % cols;
                    let y0 = row.saturating_mul(block_usize);
                    let y1 = row
                        .saturating_add(1)
                        .saturating_mul(block_usize)
                        .min(height);
                    let x0 = col.saturating_mul(block_usize);
                    let x1 = col.saturating_add(1).saturating_mul(block_usize).min(width);
                    let mut totals = [0.0f64; 3];
                    let mut count = 0u64;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let px = source[y * width + x];
                            totals[0] += px[0];
                            totals[1] += px[1];
                            totals[2] += px[2];
                            count += 1;
                        }
                    }
                    if count == 0 {
                        continue;
                    }
                    let inv = 1.0 / count as f64;
                    *slot = [totals[0] * inv, totals[1] * inv, totals[2] * inv];
                }
            });
        }
    });
    Ok((
        BlockMapHdr {
            block,
            cols,
            colours,
        },
        spawned,
    ))
}

/// Convert a floating-point blur radius to its mathematically equivalent
/// discrete window half-width `<= axis_len - 1`.
///
/// For a discrete box filter on `[0, axis_len - 1]`, any radius `r >= axis_len - 1`
/// covers the full axis `[0..=axis_len - 1]` for every pixel, producing the exact
/// same neighborhood average without capping the caller's requested `blur_radius`.
fn clamped_blur_radius(radius: f64, axis_len: usize) -> usize {
    if !radius.is_finite() || radius <= 0.0 || axis_len <= 1 {
        return 0;
    }
    let max_span = axis_len - 1;
    if radius >= max_span as f64 {
        max_span
    } else {
        (radius.round() as usize).min(max_span)
    }
}

/// The blurred colour of every pixel of an 8-bit frame, computed in O(W*H)
/// using exact integer sliding-window sums with all planes memory-reserved
/// before allocation.
fn blur_plane(
    source: &[u8],
    width: usize,
    height: usize,
    radius: f64,
    workers: usize,
    policy: &BudgetPolicy,
) -> R<(BlurPlane, usize, u64)> {
    let stride = width
        .checked_mul(3)
        .ok_or("Privacy blur stride overflows")?;
    let plane_len = stride
        .checked_mul(height)
        .ok_or("Privacy blur plane size overflows")?;
    let mut horizontal = BudgetedVec::filled(plane_len, 0u8, policy, "horizontal blur plane")?;
    let mut rgb = BudgetedVec::filled(plane_len, 0u8, policy, "vertical blur plane")?;
    let peak_bytes = horizontal
        .reserved_bytes()
        .saturating_add(rgb.reserved_bytes());
    let rx = clamped_blur_radius(radius, width);
    let ry = clamped_blur_radius(radius, height);
    let mut spawned = 0usize;

    if rx == 0 {
        for index in 0..width * height {
            horizontal.data[index * 3..index * 3 + 3]
                .copy_from_slice(&source[index * 4..index * 4 + 3]);
        }
    } else {
        let bands = band_ranges(height, workers);
        spawned = spawned.max(bands.len());
        let mut rest: &mut [u8] = &mut horizontal.data;
        std::thread::scope(|scope| {
            for (top, bottom) in bands {
                let (band, tail) = rest.split_at_mut((bottom - top) * stride);
                rest = tail;
                scope.spawn(move || {
                    for y in top..bottom {
                        let row_src = y * width;
                        let row_dst = (y - top) * stride;
                        let mut totals = [0u64; 3];
                        let init_last = rx.min(width - 1);
                        for sx in 0..=init_last {
                            let idx = (row_src + sx) * 4;
                            totals[0] += u64::from(source[idx]);
                            totals[1] += u64::from(source[idx + 1]);
                            totals[2] += u64::from(source[idx + 2]);
                        }
                        let mut count = (init_last + 1) as u64;
                        band[row_dst] = (totals[0] / count) as u8;
                        band[row_dst + 1] = (totals[1] / count) as u8;
                        band[row_dst + 2] = (totals[2] / count) as u8;
                        for x in 1..width {
                            if x + rx < width {
                                let idx = (row_src + x + rx) * 4;
                                totals[0] += u64::from(source[idx]);
                                totals[1] += u64::from(source[idx + 1]);
                                totals[2] += u64::from(source[idx + 2]);
                                count += 1;
                            }
                            if x > rx {
                                let idx = (row_src + x - rx - 1) * 4;
                                totals[0] -= u64::from(source[idx]);
                                totals[1] -= u64::from(source[idx + 1]);
                                totals[2] -= u64::from(source[idx + 2]);
                                count -= 1;
                            }
                            let dst = row_dst + x * 3;
                            band[dst] = (totals[0] / count) as u8;
                            band[dst + 1] = (totals[1] / count) as u8;
                            band[dst + 2] = (totals[2] / count) as u8;
                        }
                    }
                });
            }
        });
    }

    if ry == 0 {
        rgb.data.copy_from_slice(&horizontal.data);
    } else {
        let bands = band_ranges(height, workers);
        spawned = spawned.max(bands.len());
        let scratch_len = width
            .checked_mul(bands.len())
            .ok_or("Privacy vertical blur scratch overflows")?;
        let mut col_totals_buf =
            BudgetedVec::filled(scratch_len, [0u64; 3], policy, "vertical blur running sums")?;
        let peak_with_cols = peak_bytes.saturating_add(col_totals_buf.reserved_bytes());
        let horiz: &[u8] = &horizontal.data;
        let mut rest: &mut [u8] = &mut rgb.data;
        let mut sums_rest: &mut [[u64; 3]] = &mut col_totals_buf.data;
        std::thread::scope(|scope| {
            for (top, bottom) in bands {
                let (band, tail) = rest.split_at_mut((bottom - top) * stride);
                rest = tail;
                let (col_totals, sums_tail) = sums_rest.split_at_mut(width);
                sums_rest = sums_tail;
                scope.spawn(move || {
                    let init_first = top.saturating_sub(ry);
                    let init_last = (top + ry).min(height - 1);
                    for sy in init_first..=init_last {
                        let row = &horiz[sy * stride..(sy + 1) * stride];
                        for x in 0..width {
                            let off = x * 3;
                            col_totals[x][0] += u64::from(row[off]);
                            col_totals[x][1] += u64::from(row[off + 1]);
                            col_totals[x][2] += u64::from(row[off + 2]);
                        }
                    }
                    let mut count = (init_last - init_first + 1) as u64;
                    for x in 0..width {
                        let off = x * 3;
                        band[off] = (col_totals[x][0] / count) as u8;
                        band[off + 1] = (col_totals[x][1] / count) as u8;
                        band[off + 2] = (col_totals[x][2] / count) as u8;
                    }
                    for y in (top + 1)..bottom {
                        if y + ry < height {
                            let add_row = &horiz[(y + ry) * stride..(y + ry + 1) * stride];
                            for x in 0..width {
                                let off = x * 3;
                                col_totals[x][0] += u64::from(add_row[off]);
                                col_totals[x][1] += u64::from(add_row[off + 1]);
                                col_totals[x][2] += u64::from(add_row[off + 2]);
                            }
                            count += 1;
                        }
                        if y > ry {
                            let sub_row = &horiz[(y - ry - 1) * stride..(y - ry) * stride];
                            for x in 0..width {
                                let off = x * 3;
                                col_totals[x][0] -= u64::from(sub_row[off]);
                                col_totals[x][1] -= u64::from(sub_row[off + 1]);
                                col_totals[x][2] -= u64::from(sub_row[off + 2]);
                            }
                            count -= 1;
                        }
                        let dst_row = &mut band[(y - top) * stride..(y - top + 1) * stride];
                        for x in 0..width {
                            let off = x * 3;
                            dst_row[off] = (col_totals[x][0] / count) as u8;
                            dst_row[off + 1] = (col_totals[x][1] / count) as u8;
                            dst_row[off + 2] = (col_totals[x][2] / count) as u8;
                        }
                    }
                });
            }
        });
        drop(col_totals_buf);
        drop(horizontal);
        return Ok((BlurPlane { rgb }, spawned, peak_with_cols));
    }

    drop(horizontal);
    Ok((BlurPlane { rgb }, spawned, peak_bytes))
}

/// The blurred colour of every pixel of a 16-bit frame, computed in O(W*H)
/// using exact 64-bit integer sliding-window sums with all planes reserved
/// before allocation.
fn blur_plane_samples16(
    source: &[Sample16],
    width: usize,
    height: usize,
    radius: f64,
    workers: usize,
    policy: &BudgetPolicy,
) -> R<(BlurPlane16, usize, u64)> {
    let stride = width
        .checked_mul(3)
        .ok_or("Privacy 16-bit blur stride overflows")?;
    let plane_len = stride
        .checked_mul(height)
        .ok_or("Privacy 16-bit blur plane size overflows")?;
    let mut horizontal =
        BudgetedVec::filled(plane_len, 0u16, policy, "16-bit horizontal blur plane")?;
    let mut rgb = BudgetedVec::filled(plane_len, 0u16, policy, "16-bit vertical blur plane")?;
    let peak_bytes = horizontal
        .reserved_bytes()
        .saturating_add(rgb.reserved_bytes());
    let rx = clamped_blur_radius(radius, width);
    let ry = clamped_blur_radius(radius, height);
    let mut spawned = 0usize;

    if rx == 0 {
        for index in 0..width * height {
            let s = source[index];
            horizontal.data[index * 3] = s.r;
            horizontal.data[index * 3 + 1] = s.g;
            horizontal.data[index * 3 + 2] = s.b;
        }
    } else {
        let bands = band_ranges(height, workers);
        spawned = spawned.max(bands.len());
        let mut rest: &mut [u16] = &mut horizontal.data;
        std::thread::scope(|scope| {
            for (top, bottom) in bands {
                let (band, tail) = rest.split_at_mut((bottom - top) * stride);
                rest = tail;
                scope.spawn(move || {
                    for y in top..bottom {
                        let row_src = y * width;
                        let row_dst = (y - top) * stride;
                        let mut totals = [0u64; 3];
                        let init_last = rx.min(width - 1);
                        for sx in 0..=init_last {
                            let s = source[row_src + sx];
                            totals[0] += u64::from(s.r);
                            totals[1] += u64::from(s.g);
                            totals[2] += u64::from(s.b);
                        }
                        let mut count = (init_last + 1) as u64;
                        band[row_dst] = (totals[0] / count) as u16;
                        band[row_dst + 1] = (totals[1] / count) as u16;
                        band[row_dst + 2] = (totals[2] / count) as u16;
                        for x in 1..width {
                            if x + rx < width {
                                let s = source[row_src + x + rx];
                                totals[0] += u64::from(s.r);
                                totals[1] += u64::from(s.g);
                                totals[2] += u64::from(s.b);
                                count += 1;
                            }
                            if x > rx {
                                let s = source[row_src + x - rx - 1];
                                totals[0] -= u64::from(s.r);
                                totals[1] -= u64::from(s.g);
                                totals[2] -= u64::from(s.b);
                                count -= 1;
                            }
                            let dst = row_dst + x * 3;
                            band[dst] = (totals[0] / count) as u16;
                            band[dst + 1] = (totals[1] / count) as u16;
                            band[dst + 2] = (totals[2] / count) as u16;
                        }
                    }
                });
            }
        });
    }

    if ry == 0 {
        rgb.data.copy_from_slice(&horizontal.data);
    } else {
        let bands = band_ranges(height, workers);
        spawned = spawned.max(bands.len());
        let scratch_len = width
            .checked_mul(bands.len())
            .ok_or("Privacy 16-bit vertical blur scratch overflows")?;
        let mut col_totals_buf = BudgetedVec::filled(
            scratch_len,
            [0u64; 3],
            policy,
            "16-bit vertical blur running sums",
        )?;
        let peak_with_cols = peak_bytes.saturating_add(col_totals_buf.reserved_bytes());
        let horiz: &[u16] = &horizontal.data;
        let mut rest: &mut [u16] = &mut rgb.data;
        let mut sums_rest: &mut [[u64; 3]] = &mut col_totals_buf.data;
        std::thread::scope(|scope| {
            for (top, bottom) in bands {
                let (band, tail) = rest.split_at_mut((bottom - top) * stride);
                rest = tail;
                let (col_totals, sums_tail) = sums_rest.split_at_mut(width);
                sums_rest = sums_tail;
                scope.spawn(move || {
                    let init_first = top.saturating_sub(ry);
                    let init_last = (top + ry).min(height - 1);
                    for sy in init_first..=init_last {
                        let row = &horiz[sy * stride..(sy + 1) * stride];
                        for x in 0..width {
                            let off = x * 3;
                            col_totals[x][0] += u64::from(row[off]);
                            col_totals[x][1] += u64::from(row[off + 1]);
                            col_totals[x][2] += u64::from(row[off + 2]);
                        }
                    }
                    let mut count = (init_last - init_first + 1) as u64;
                    for x in 0..width {
                        let off = x * 3;
                        band[off] = (col_totals[x][0] / count) as u16;
                        band[off + 1] = (col_totals[x][1] / count) as u16;
                        band[off + 2] = (col_totals[x][2] / count) as u16;
                    }
                    for y in (top + 1)..bottom {
                        if y + ry < height {
                            let add_row = &horiz[(y + ry) * stride..(y + ry + 1) * stride];
                            for x in 0..width {
                                let off = x * 3;
                                col_totals[x][0] += u64::from(add_row[off]);
                                col_totals[x][1] += u64::from(add_row[off + 1]);
                                col_totals[x][2] += u64::from(add_row[off + 2]);
                            }
                            count += 1;
                        }
                        if y > ry {
                            let sub_row = &horiz[(y - ry - 1) * stride..(y - ry) * stride];
                            for x in 0..width {
                                let off = x * 3;
                                col_totals[x][0] -= u64::from(sub_row[off]);
                                col_totals[x][1] -= u64::from(sub_row[off + 1]);
                                col_totals[x][2] -= u64::from(sub_row[off + 2]);
                            }
                            count -= 1;
                        }
                        let dst_row = &mut band[(y - top) * stride..(y - top + 1) * stride];
                        for x in 0..width {
                            let off = x * 3;
                            dst_row[off] = (col_totals[x][0] / count) as u16;
                            dst_row[off + 1] = (col_totals[x][1] / count) as u16;
                            dst_row[off + 2] = (col_totals[x][2] / count) as u16;
                        }
                    }
                });
            }
        });
        drop(col_totals_buf);
        drop(horizontal);
        return Ok((BlurPlane16 { rgb }, spawned, peak_with_cols));
    }

    drop(horizontal);
    Ok((BlurPlane16 { rgb }, spawned, peak_bytes))
}

/// The blurred colour of every pixel of a linear HDR float frame, using
/// cancellation-free additive block sums with all planes reserved before
/// allocation.
fn blur_plane_hdr(
    source: &[[f64; 3]],
    width: usize,
    height: usize,
    radius: f64,
    workers: usize,
    policy: &BudgetPolicy,
) -> R<(BlurPlaneHdr, usize, u64)> {
    // 32x32 cache-blocking transpose strip (32 * 32 * 3 * sizeof(f64) = 24 KiB,
    // fitting within a standard 32 KiB L1 data cache without altering output).
    const BLOCK: usize = 32;
    let count = width
        .checked_mul(height)
        .ok_or("Privacy HDR blur dimensions overflow")?;
    let mut horizontal =
        BudgetedVec::filled(count, [0.0f64; 3], policy, "HDR horizontal blur plane")?;
    let mut rgb = BudgetedVec::filled(count, [0.0f64; 3], policy, "HDR vertical blur plane")?;
    let peak_bytes = horizontal
        .reserved_bytes()
        .saturating_add(rgb.reserved_bytes());
    let rx = clamped_blur_radius(radius, width);
    let ry = clamped_blur_radius(radius, height);
    let mut spawned = 0usize;

    if rx == 0 {
        horizontal.data.copy_from_slice(source);
    } else {
        let bands = band_ranges(height, workers);
        spawned = spawned.max(bands.len());
        let mut rest: &mut [[f64; 3]] = &mut horizontal.data;
        std::thread::scope(|scope| {
            for (top, bottom) in bands {
                let (band, tail) = rest.split_at_mut((bottom - top) * width);
                rest = tail;
                scope.spawn(move || {
                    let block_count = width.div_ceil(BLOCK);
                    let mut row_blocks = vec![[0.0f64; 3]; block_count];
                    for y in top..bottom {
                        let row = &source[y * width..(y + 1) * width];
                        for (b_idx, slot) in row_blocks.iter_mut().enumerate() {
                            let start = b_idx * BLOCK;
                            let end = (start + BLOCK).min(width);
                            let mut s = [0.0f64; 3];
                            for px in &row[start..end] {
                                s[0] += px[0];
                                s[1] += px[1];
                                s[2] += px[2];
                            }
                            *slot = s;
                        }
                        let dst_row = &mut band[(y - top) * width..(y - top + 1) * width];
                        for x in 0..width {
                            let first = x.saturating_sub(rx);
                            let last = (x + rx).min(width - 1);
                            let mut s = [0.0f64; 3];
                            let mut pos = first;
                            while pos <= last {
                                if pos % BLOCK == 0 && pos + BLOCK - 1 <= last {
                                    let blk = row_blocks[pos / BLOCK];
                                    s[0] += blk[0];
                                    s[1] += blk[1];
                                    s[2] += blk[2];
                                    pos += BLOCK;
                                } else {
                                    let px = row[pos];
                                    s[0] += px[0];
                                    s[1] += px[1];
                                    s[2] += px[2];
                                    pos += 1;
                                }
                            }
                            let inv = 1.0 / (last - first + 1) as f64;
                            dst_row[x] = [s[0] * inv, s[1] * inv, s[2] * inv];
                        }
                    }
                });
            }
        });
    }

    if ry == 0 {
        rgb.data.copy_from_slice(&horizontal.data);
    } else {
        let bands = band_ranges(height, workers);
        spawned = spawned.max(bands.len());
        let block_rows = height.div_ceil(BLOCK);
        let mut col_blocks = BudgetedVec::filled(
            block_rows
                .checked_mul(width)
                .ok_or("Privacy HDR vertical blur block buffer overflows")?,
            [0.0f64; 3],
            policy,
            "HDR vertical blur blocks",
        )?;
        let peak_with_blocks = peak_bytes.saturating_add(col_blocks.reserved_bytes());
        let horiz: &[[f64; 3]] = &horizontal.data;
        for b_row in 0..block_rows {
            let y0 = b_row * BLOCK;
            let y1 = (y0 + BLOCK).min(height);
            let dst = &mut col_blocks.data[b_row * width..(b_row + 1) * width];
            for sy in y0..y1 {
                let row = &horiz[sy * width..(sy + 1) * width];
                for x in 0..width {
                    dst[x][0] += row[x][0];
                    dst[x][1] += row[x][1];
                    dst[x][2] += row[x][2];
                }
            }
        }
        let col_blocks_ref: &[[f64; 3]] = &col_blocks.data;
        let mut rest: &mut [[f64; 3]] = &mut rgb.data;
        std::thread::scope(|scope| {
            for (top, bottom) in bands {
                let (band, tail) = rest.split_at_mut((bottom - top) * width);
                rest = tail;
                scope.spawn(move || {
                    for y in top..bottom {
                        let first = y.saturating_sub(ry);
                        let last = (y + ry).min(height - 1);
                        let inv = 1.0 / (last - first + 1) as f64;
                        let dst_row = &mut band[(y - top) * width..(y - top + 1) * width];
                        for slot in dst_row.iter_mut() {
                            *slot = [0.0; 3];
                        }
                        let mut sy = first;
                        while sy <= last {
                            if sy % BLOCK == 0 && sy + BLOCK - 1 <= last {
                                let blk_row =
                                    &col_blocks_ref[(sy / BLOCK) * width..(sy / BLOCK + 1) * width];
                                for x in 0..width {
                                    dst_row[x][0] += blk_row[x][0];
                                    dst_row[x][1] += blk_row[x][1];
                                    dst_row[x][2] += blk_row[x][2];
                                }
                                sy += BLOCK;
                            } else {
                                let row = &horiz[sy * width..(sy + 1) * width];
                                for x in 0..width {
                                    dst_row[x][0] += row[x][0];
                                    dst_row[x][1] += row[x][1];
                                    dst_row[x][2] += row[x][2];
                                }
                                sy += 1;
                            }
                        }
                        for slot in dst_row.iter_mut() {
                            slot[0] *= inv;
                            slot[1] *= inv;
                            slot[2] *= inv;
                        }
                    }
                });
            }
        });
        drop(col_blocks);
        drop(horizontal);
        return Ok((BlurPlaneHdr { rgb }, spawned, peak_with_blocks));
    }

    drop(horizontal);
    Ok((BlurPlaneHdr { rgb }, spawned, peak_bytes))
}

// ---------------------------------------------------------------------------
// R20 Compute Topology Discovery, Verified GPU/NPU Offload, and Receipts
// ---------------------------------------------------------------------------

/// True when the runtime environment disables non-CPU accelerators.
fn accelerators_disabled_by_env() -> bool {
    std::env::var_os("DISC_LIBRARY_DISABLE_ACCELERATORS")
        .is_some_and(|value| value == "1" || value == "true")
}

/// Snapshot of discovered non-CPU accelerators without probing masked GPUs.
fn discover_accelerators_snapshot() -> Vec<DiscoveredAccelerator> {
    if accelerators_disabled_by_env() {
        return Vec::new();
    }
    let mut found = disc_os_ffi::accel::accelerators();
    found.sort_by(|a, b| {
        (a.device.kind.label(), &a.device.name, &a.device.path).cmp(&(
            b.device.kind.label(),
            &b.device.name,
            &b.device.path,
        ))
    });
    found
        .into_iter()
        .map(|a| DiscoveredAccelerator {
            kind: a.device.kind.label().to_ascii_lowercase(),
            name: a.device.name,
            path: a.device.path,
            unified: a.unified,
            compute: a.compute,
            device_bytes: a.device_bytes,
            shared_bytes: a.shared_bytes,
        })
        .collect()
}

fn memory_mode_label(policy: &BudgetPolicy) -> String {
    match policy.mode {
        crate::memory_budget::ResourceMode::Yolo => "yolo".to_owned(),
        crate::memory_budget::ResourceMode::Performance => "performance".to_owned(),
        crate::memory_budget::ResourceMode::Standard => "standard".to_owned(),
    }
}

/// Measured hardware offload receipt returned by a verified GPU/NPU pass.
struct HardwarePassReceipt {
    backend: &'static str,
    device_name: String,
    unified: bool,
    resident_bytes: u64,
    transfer_bytes: u64,
}

fn gpu_block_map_host_output_bytes(out_len: usize) -> R<(u64, u64)> {
    let channel_bytes = out_len
        .checked_mul(3)
        .and_then(|count| count.checked_mul(std::mem::size_of::<f32>()))
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or("Privacy GPU block-map channel output byte count overflows")?;
    let interleaved_bytes = out_len
        .checked_mul(std::mem::size_of::<[f32; 3]>())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or("Privacy GPU block-map interleaved output byte count overflows")?;
    Ok((channel_bytes, interleaved_bytes))
}

fn gpu_block_map_host_temporary_bytes(tmp_len: usize) -> R<u64> {
    tmp_len
        .checked_mul(std::mem::size_of::<f32>())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or("Privacy GPU block-map temporary byte count overflows".into())
}

/// Select a verified compatible GPU or NPU device that fits `resident_bytes`
/// within the active R16 accelerator memory budget.
fn select_compute_device(
    mode: AcceleratorMode,
    resident_bytes: u64,
    policy: &BudgetPolicy,
    allow_npu: bool,
) -> Result<(disc_os_ffi::compute::DeviceInfo, bool), String> {
    if matches!(mode, AcceleratorMode::Cpu | AcceleratorMode::Simd) {
        return Err("CPU/SIMD accelerator selected".into());
    }
    if mode == AcceleratorMode::Npu && !allow_npu {
        return Err("operation kernel is not supported on NPU".into());
    }
    if accelerators_disabled_by_env() {
        return Err("Accelerator dispatch disabled by DISC_LIBRARY_DISABLE_ACCELERATORS".into());
    }
    let report = match mode {
        AcceleratorMode::Gpu => disc_os_ffi::compute::probe_gpu_only(),
        AcceleratorMode::Npu | AcceleratorMode::Auto => {
            if allow_npu {
                disc_os_ffi::compute::probe()
            } else {
                disc_os_ffi::compute::probe_gpu_only()
            }
        }
        AcceleratorMode::Simd | AcceleratorMode::Cpu => unreachable!(),
    };
    let want_backend = match mode {
        AcceleratorMode::Gpu => Some("gpu"),
        AcceleratorMode::Npu => Some("npu"),
        _ => None,
    };
    let Some(device) = report.devices.into_iter().find(|d| {
        let ok = match d.backend.as_str() {
            "gpu" => report.gpu.is_ok(),
            "npu" => allow_npu && report.npu.is_ok(),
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
    let unified = device.dedicated_bytes.unwrap_or(0) == 0;
    Ok((device, unified))
}

struct RestoreJobDevice(Option<String>);
impl Drop for RestoreJobDevice {
    fn drop(&mut self) {
        disc_os_ffi::compute::JOB_DEVICE.set(self.0.take());
    }
}

/// Attempt optional verified GPU/NPU 3x3 RGB box blur via
/// `disc_os_ffi::compute::convolve` for `rx == 1 && ry == 1`. Border pixels
/// are normalized for exact valid-window counts and sampled pixels are
/// verified against `sample_ref_rgb` before accepting hardware output.
fn try_gpu_npu_blur_3x3(
    mode: AcceleratorMode,
    width: usize,
    height: usize,
    policy: &BudgetPolicy,
    fill_planar_rgb: impl FnOnce(&mut [f32]),
    sample_ref_rgb: impl Fn(usize, usize) -> [f32; 3],
) -> Result<(Vec<f32>, HardwarePassReceipt), String> {
    if width == 0 || height == 0 {
        return Err("picture dimensions must be non-zero for GPU/NPU blur".into());
    }
    let plane = width
        .checked_mul(height)
        .ok_or("Privacy GPU/NPU blur dimensions overflow")?;
    let tensor_len = plane
        .checked_mul(3)
        .ok_or("Privacy GPU/NPU blur tensor overflows")?;
    let tensor_bytes = (tensor_len.saturating_mul(std::mem::size_of::<f32>())) as u64;
    let transfer_bytes = tensor_bytes.saturating_mul(2);
    let resident_bytes = transfer_bytes.saturating_add(81 * 4);

    let (device, unified) = select_compute_device(mode, resident_bytes, policy, true)?;
    let mut input = BudgetedVec::filled(tensor_len, 0.0f32, policy, "accelerator blur input")?;
    fill_planar_rgb(&mut input.data);

    // 3-in, 3-out OIHW 3x3 diagonal box-averaging kernel (1/9 per tap on matching channel).
    let mut weights = [0.0f32; 3 * 3 * 9];
    for ch in 0..3 {
        let base = (ch * 3 + ch) * 9;
        for tap in 0..9 {
            weights[base + tap] = 1.0 / 9.0;
        }
    }

    let id = format!("{}:{}", device.backend, device.id);
    let _restore = RestoreJobDevice(disc_os_ffi::compute::JOB_DEVICE.replace(Some(id.clone())));
    let mut output = disc_os_ffi::compute::convolve(
        device.backend == "npu",
        &input.data,
        width,
        height,
        3,
        3,
        &weights,
    )?;
    drop(input);
    if output.len() != tensor_len || output.iter().any(|v| !v.is_finite()) {
        return Err("accelerator returned non-finite or short blur readback".into());
    }
    // Compensate 1-pixel zero padding on image borders so every pixel holds
    // the exact valid-neighborhood mean across any width >= 1, height >= 1.
    for ch in 0..3 {
        let base = ch * plane;
        for y in 0..height {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(height - 1);
            let wy = (y1 - y0 + 1) as f32;
            for x in 0..width {
                if y == 0 || y + 1 == height || x == 0 || x + 1 == width {
                    let x0 = x.saturating_sub(1);
                    let x1 = (x + 1).min(width - 1);
                    let wx = (x1 - x0 + 1) as f32;
                    output[base + y * width + x] *= 9.0 / (wx * wy);
                }
            }
        }
    }
    // Verify numerical equivalence against deterministic reference on an
    // O(sqrt(N)) grid of sampled pixels. Tolerance is IEEE 754-2008 binary16
    // machine epsilon (2^-10 = 1/1024) to accommodate f16/f32 device kernels.
    let step = (plane as f64).sqrt().floor().max(1.0) as usize;
    let rel_eps = 1.0f32 / 1024.0;
    for idx in (0..plane).step_by(step) {
        let x = idx % width;
        let y = idx / width;
        let expected = sample_ref_rgb(x, y);
        for ch in 0..3 {
            let got = output[ch * plane + idx];
            let tol = expected[ch].abs().max(1.0) * rel_eps;
            if (got - expected[ch]).abs() > tol {
                return Err(
                    "accelerator blur readback diverged from deterministic reference".into(),
                );
            }
        }
    }
    let backend: &'static str = if device.backend == "npu" {
        "npu"
    } else {
        "gpu"
    };
    Ok((
        output,
        HardwarePassReceipt {
            backend,
            device_name: format!("{} ({})", device.name, id),
            unified,
            resident_bytes,
            transfer_bytes: if unified { 0 } else { transfer_bytes },
        },
    ))
}

/// Attempt optional verified GPU block-averaging via
/// `disc_os_ffi::compute::matmul_gpu` (`P_v * X_c * P_h`) for pixelation.
/// Verifies sampled block means against deterministic reference before accepting.
fn try_gpu_block_map(
    mode: AcceleratorMode,
    width: usize,
    height: usize,
    block: u32,
    policy: &BudgetPolicy,
    fill_channel: impl Fn(usize, &mut [f32]),
    sample_ref_block: impl Fn(usize, usize) -> [f32; 3],
) -> Result<(BudgetedVec<[f32; 3]>, usize, HardwarePassReceipt), String> {
    if width == 0 || height == 0 {
        return Err("picture dimensions must be non-zero for GPU block-map".into());
    }
    let block_usize = block.max(1) as usize;
    let cols = width.div_ceil(block_usize);
    let rows = height.div_ceil(block_usize);
    let plane = width
        .checked_mul(height)
        .ok_or("Privacy GPU block-map dimensions overflow")?;
    let pv_len = rows
        .checked_mul(height)
        .ok_or("Privacy GPU block-map matrix overflows")?;
    let ph_len = width
        .checked_mul(cols)
        .ok_or("Privacy GPU block-map matrix overflows")?;
    let tmp_len = rows
        .checked_mul(width)
        .ok_or("Privacy GPU block-map scratch overflows")?;
    let out_len = rows
        .checked_mul(cols)
        .ok_or("Privacy GPU block-map output overflows")?;
    let resident_elems = plane
        .saturating_add(pv_len)
        .saturating_add(ph_len)
        .saturating_add(tmp_len)
        .saturating_add(out_len);
    let resident_bytes = (resident_elems.saturating_mul(std::mem::size_of::<f32>())) as u64;
    let transfer_bytes = ((plane
        .saturating_mul(3)
        .saturating_add(pv_len)
        .saturating_add(ph_len)
        .saturating_add(out_len.saturating_mul(3)))
    .saturating_mul(std::mem::size_of::<f32>())) as u64;

    let (device, unified) = select_compute_device(mode, resident_bytes, policy, false)?;
    let (channel_output_bytes, _) = gpu_block_map_host_output_bytes(out_len)?;
    let mut channel_output_lease =
        reserve_dispatch(policy, channel_output_bytes, None).map_err(|err| {
            format!("Privacy GPU block-map channel outputs ({channel_output_bytes} bytes): {err}")
        })?;
    let mut pv = BudgetedVec::filled(pv_len, 0.0f32, policy, "GPU vertical block matrix")?;
    for r in 0..rows {
        let y0 = r.saturating_mul(block_usize);
        let y1 = r.saturating_add(1).saturating_mul(block_usize).min(height);
        let inv = 1.0f32 / (y1 - y0).max(1) as f32;
        for y in y0..y1 {
            pv.data[r * height + y] = inv;
        }
    }
    let mut ph = BudgetedVec::filled(ph_len, 0.0f32, policy, "GPU horizontal block matrix")?;
    for c in 0..cols {
        let x0 = c.saturating_mul(block_usize);
        let x1 = c.saturating_add(1).saturating_mul(block_usize).min(width);
        let inv = 1.0f32 / (x1 - x0).max(1) as f32;
        for x in x0..x1 {
            ph.data[x * cols + c] = inv;
        }
    }
    let mut plane_buf = BudgetedVec::filled(plane, 0.0f32, policy, "GPU channel plane")?;

    let id = format!("{}:{}", device.backend, device.id);
    let _restore = RestoreJobDevice(disc_os_ffi::compute::JOB_DEVICE.replace(Some(id.clone())));

    let mut channels = [Vec::new(), Vec::new(), Vec::new()];
    let temp_bytes = gpu_block_map_host_temporary_bytes(tmp_len)?;
    for ch in 0..channels.len() {
        let mut temp_lease = reserve_dispatch(policy, temp_bytes, None).map_err(|err| {
            format!("Privacy GPU block-map temporary output ({temp_bytes} bytes): {err}")
        })?;
        fill_channel(ch, &mut plane_buf.data);
        let tmp = disc_os_ffi::compute::matmul_gpu(&pv.data, &plane_buf.data, rows, height, width)?;
        let actual_temp_bytes = tmp
            .capacity()
            .checked_mul(std::mem::size_of::<f32>())
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or("Privacy GPU block-map live temporary byte count overflows")?;
        temp_lease.resize(policy, actual_temp_bytes)?;
        let out = disc_os_ffi::compute::matmul_gpu(&tmp, &ph.data, rows, width, cols)?;
        if out.len() != out_len || out.iter().any(|v| !v.is_finite()) {
            return Err("GPU block-map readback returned non-finite or short output".into());
        }
        let future_output_elems = channels
            .len()
            .saturating_sub(ch + 1)
            .checked_mul(out_len)
            .ok_or("Privacy GPU block-map projected output capacity overflows")?;
        let retained_output_elems = channels[..ch]
            .iter()
            .try_fold(out.capacity(), |total, channel| {
                total.checked_add(channel.capacity())
            })
            .and_then(|total| total.checked_add(future_output_elems))
            .ok_or("Privacy GPU block-map live output capacity overflows")?;
        let actual_channel_bytes = retained_output_elems
            .checked_mul(std::mem::size_of::<f32>())
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or("Privacy GPU block-map live channel byte count overflows")?;
        channel_output_lease.resize(policy, actual_channel_bytes)?;
        channels[ch] = out;
        drop(tmp);
        drop(temp_lease);
    }
    drop(plane_buf);
    drop(ph);
    drop(pv);

    // Verify sampled blocks against deterministic reference on an O(sqrt(N))
    // stride before accepting. Tolerance is IEEE 754-2008 binary16 machine
    // epsilon (2^-10 = 1/1024).
    let step = (out_len as f64).sqrt().floor().max(1.0) as usize;
    let rel_eps = 1.0f32 / 1024.0;
    for idx in (0..out_len).step_by(step) {
        let br = idx / cols;
        let bc = idx % cols;
        let expected = sample_ref_block(br, bc);
        for ch in 0..3 {
            let got = channels[ch][idx];
            let tol = expected[ch].abs().max(1.0) * rel_eps;
            if (got - expected[ch]).abs() > tol {
                return Err("GPU block-map readback diverged from deterministic reference".into());
            }
        }
    }

    let mut combined =
        BudgetedVec::with_capacity(out_len, policy, "GPU interleaved block-map output")?;
    for i in 0..out_len {
        combined
            .data
            .push([channels[0][i], channels[1][i], channels[2][i]]);
    }
    drop(channels);
    drop(channel_output_lease);
    Ok((
        combined,
        cols,
        HardwarePassReceipt {
            backend: "gpu",
            device_name: format!("{} ({})", device.name, id),
            unified,
            resident_bytes,
            transfer_bytes: if unified { 0 } else { transfer_bytes },
        },
    ))
}

/// Build the truthful `ExecutionReceipt` and `(device, backend)` tags for a frame.
#[allow(clippy::too_many_arguments)]
fn finalize_execution_receipt(
    settings: &Settings,
    workers: usize,
    host_resident_bytes: u64,
    precision: &str,
    elapsed_us: u64,
    simd_backend: &'static str,
    hw: Option<HardwarePassReceipt>,
    fallback: Option<(String, String)>,
    policy: &BudgetPolicy,
) -> (&'static str, &'static str, ExecutionReceipt) {
    let discovered = discover_accelerators_snapshot();
    let cpu_isa: Vec<String> = disc_os_ffi::simd_kernels::detected_cpu_isa()
        .into_iter()
        .map(str::to_owned)
        .collect();
    if let Some(dev) = hw {
        let receipt = ExecutionReceipt {
            requested: settings.accelerator.key().to_owned(),
            selected: dev.backend.to_owned(),
            device_name: dev.device_name,
            device_class: dev.backend.to_owned(),
            cpu_isa,
            workers,
            unified_memory: dev.unified,
            resident_bytes: host_resident_bytes.saturating_add(dev.resident_bytes),
            transfer_bytes: dev.transfer_bytes,
            memory_mode: memory_mode_label(policy),
            precision: precision.to_owned(),
            elapsed_us,
            fallback: None,
            discovered_accelerators: discovered,
        };
        return (dev.backend, dev.backend, receipt);
    }
    let device_class = if simd_backend == "cpu_scalar" {
        "cpu"
    } else {
        "cpu_vector"
    };
    let unified = policy.capacity.unified
        || cfg!(target_arch = "aarch64")
        || discovered.iter().any(|a| a.unified);
    let receipt = ExecutionReceipt {
        requested: settings.accelerator.key().to_owned(),
        selected: simd_backend.to_owned(),
        device_name: format!("Host CPU ({workers} threads, {simd_backend})"),
        device_class: device_class.to_owned(),
        cpu_isa,
        workers,
        unified_memory: unified,
        resident_bytes: host_resident_bytes,
        transfer_bytes: 0,
        memory_mode: memory_mode_label(policy),
        precision: precision.to_owned(),
        elapsed_us,
        fallback,
        discovered_accelerators: discovered,
    };
    ("cpu", simd_backend, receipt)
}

/// Record a fallback reason when an explicitly requested hardware tier (`gpu`
/// or `npu`) could not execute a pass.
fn record_hw_fallback(mode: AcceleratorMode, slot: &mut Option<(String, String)>, reason: String) {
    if matches!(mode, AcceleratorMode::Gpu | AcceleratorMode::Npu) && slot.is_none() {
        *slot = Some((mode.key().to_owned(), reason));
    }
}

/// Blend one placed region into a horizontal RGB tile span.
///
/// When SIMD execution is enabled, dispatches to the runtime-selected CPU
/// vector kernel (`AVX-512F`, `AVX2`, `SSE4.1/4.2`, or `NEON`, with scalar
/// fallback); when scalar CPU execution is requested, evaluates
/// `Placed::coverage` directly.
#[allow(clippy::too_many_arguments)]
fn blend_region_span(
    r_buf: &mut [f64],
    g_buf: &mut [f64],
    b_buf: &mut [f64],
    eff_r: &[f64],
    eff_g: &[f64],
    eff_b: &[f64],
    cov_buf: &mut [u8],
    x_start: usize,
    y: usize,
    region: &Placed,
    kernel: &disc_os_ffi::simd_kernels::PrivacyRegionKernel,
    allow_simd: bool,
) {
    if allow_simd {
        disc_os_ffi::simd_kernels::privacy_blend_span_f64(
            r_buf, g_buf, b_buf, eff_r, eff_g, eff_b, cov_buf, x_start, y, kernel, true,
        );
    } else {
        for i in 0..r_buf.len() {
            let share = region.coverage(x_start + i, y);
            if share > 0.0 {
                cov_buf[i] = 1;
                r_buf[i] += (eff_r[i] - r_buf[i]) * share;
                g_buf[i] += (eff_g[i] - g_buf[i]) * share;
                b_buf[i] += (eff_b[i] - b_buf[i]) * share;
            }
        }
    }
}

/// Hide the regions of one 8-bit RGBA frame under the given memory budget
/// policy, reserving every output and effect scratch allocation before
/// allocating, dispatching eligible GPU/NPU and CPU SIMD kernels, and
/// reporting actual spawned workers and execution details truthfully.
pub fn apply_frame_with_policy(
    source: &[u8],
    width: usize,
    height: usize,
    settings: &Settings,
    frame: u64,
    fps: f64,
    workers: usize,
    policy: &BudgetPolicy,
) -> R<(BudgetedVec<u8>, Report)> {
    let started = Instant::now();
    let count = width
        .checked_mul(height)
        .ok_or("Privacy pixelation picture dimensions overflow")?;
    let bytes = count
        .checked_mul(4)
        .ok_or("Privacy pixelation picture byte count overflows")?;
    if source.len() < bytes {
        return Err("Privacy pixelation needs a whole picture".into());
    }
    let requested_workers = effective_workers(settings.workers.max(workers), policy);
    let allow_simd = settings.accelerator != AcceleratorMode::Cpu;
    let simd_backend = disc_os_ffi::simd_kernels::privacy_vector_backend(allow_simd);
    let placed = settings.placed(frame, fps, width, height);
    let mut dest = BudgetedVec::from_slice(&source[..bytes], policy, "output RGBA frame")?;
    let mut live_bytes = dest.reserved_bytes();
    let mut peak_bytes = live_bytes;
    let mut report = Report {
        pixels: count as u64,
        regions: settings.regions.len(),
        active_regions: placed.len(),
        workers: 0,
        requested_workers,
        bit_depth: 8,
        precision: "u8",
        device: "cpu",
        backend: simd_backend,
        fallback_used: false,
        reserved_bytes: peak_bytes,
        execution: ExecutionReceipt::default(),
        ..Report::default()
    };
    if placed.is_empty() {
        let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        report.elapsed_ms = started.elapsed().as_millis();
        let (dev, backend, execution) = finalize_execution_receipt(
            settings,
            0,
            peak_bytes,
            "u8",
            elapsed_us,
            simd_backend,
            None,
            None,
            policy,
        );
        report.device = dev;
        report.backend = backend;
        report.execution = execution;
        return Ok((dest, report));
    }

    let mut max_spawned = 0usize;
    let mut hw_receipt: Option<HardwarePassReceipt> = None;
    let mut fallback: Option<(String, String)> = None;
    let try_hw = matches!(
        settings.accelerator,
        AcceleratorMode::Auto | AcceleratorMode::Gpu | AcceleratorMode::Npu
    );
    let mut blocks: BTreeMap<u32, BlockMap> = BTreeMap::new();
    let mut blurs: BTreeMap<u64, BlurPlane> = BTreeMap::new();
    for region in &placed {
        match region.effect.kind {
            EffectKind::Pixelate => {
                if !blocks.contains_key(&region.effect.block_size) {
                    let mut built_on_hw = false;
                    if try_hw {
                        let bs = region.effect.block_size.max(1) as usize;
                        match try_gpu_block_map(
                            settings.accelerator,
                            width,
                            height,
                            region.effect.block_size,
                            policy,
                            |ch, buf| {
                                for i in 0..count {
                                    buf[i] = f32::from(source[i * 4 + ch]);
                                }
                            },
                            |br, bc| {
                                let y0 = br * bs;
                                let y1 = ((br + 1) * bs).min(height);
                                let x0 = bc * bs;
                                let x1 = ((bc + 1) * bs).min(width);
                                let mut sum = [0.0f64; 3];
                                let mut n = 0u64;
                                for y in y0..y1 {
                                    for x in x0..x1 {
                                        let idx = (y * width + x) * 4;
                                        sum[0] += f64::from(source[idx]);
                                        sum[1] += f64::from(source[idx + 1]);
                                        sum[2] += f64::from(source[idx + 2]);
                                        n += 1;
                                    }
                                }
                                let inv = 1.0 / n.max(1) as f64;
                                [
                                    (sum[0] * inv) as f32,
                                    (sum[1] * inv) as f32,
                                    (sum[2] * inv) as f32,
                                ]
                            },
                        ) {
                            Ok((means, cols, receipt)) => {
                                let mut colours = BudgetedVec::with_capacity(
                                    means.data.len(),
                                    policy,
                                    "GPU block map",
                                )?;
                                for &px in &means.data {
                                    colours.data.push([
                                        px[0].round().clamp(0.0, 255.0) as u8,
                                        px[1].round().clamp(0.0, 255.0) as u8,
                                        px[2].round().clamp(0.0, 255.0) as u8,
                                    ]);
                                }
                                peak_bytes = peak_bytes.max(
                                    live_bytes
                                        .saturating_add(means.reserved_bytes())
                                        .saturating_add(colours.reserved_bytes()),
                                );
                                drop(means);
                                live_bytes = live_bytes.saturating_add(colours.reserved_bytes());
                                peak_bytes = peak_bytes.max(live_bytes);
                                blocks.insert(
                                    region.effect.block_size,
                                    BlockMap {
                                        block: region.effect.block_size.max(1),
                                        cols,
                                        colours,
                                    },
                                );
                                hw_receipt = Some(receipt);
                                built_on_hw = true;
                            }
                            Err(reason) => {
                                record_hw_fallback(settings.accelerator, &mut fallback, reason);
                            }
                        }
                    }
                    if !built_on_hw {
                        let (map, spawned) = block_map(
                            source,
                            width,
                            height,
                            region.effect.block_size,
                            requested_workers,
                            policy,
                        )?;
                        max_spawned = max_spawned.max(spawned);
                        live_bytes = live_bytes.saturating_add(map.colours.reserved_bytes());
                        peak_bytes = peak_bytes.max(live_bytes);
                        blocks.insert(region.effect.block_size, map);
                    }
                }
            }
            EffectKind::Blur => {
                let radius = region.effect.blur_radius.round().max(0.0) as u64;
                if !blurs.contains_key(&radius) {
                    let rx = clamped_blur_radius(region.effect.blur_radius, width);
                    let ry = clamped_blur_radius(region.effect.blur_radius, height);
                    let mut built_on_hw = false;
                    if try_hw && rx == 1 && ry == 1 {
                        match try_gpu_npu_blur_3x3(
                            settings.accelerator,
                            width,
                            height,
                            policy,
                            |buf| {
                                for ch in 0..3 {
                                    let base = ch * count;
                                    for i in 0..count {
                                        buf[base + i] = f32::from(source[i * 4 + ch]);
                                    }
                                }
                            },
                            |x, y| {
                                let y0 = y.saturating_sub(1);
                                let y1 = (y + 1).min(height - 1);
                                let x0 = x.saturating_sub(1);
                                let x1 = (x + 1).min(width - 1);
                                let mut sum = [0.0f64; 3];
                                let mut n = 0u64;
                                for sy in y0..=y1 {
                                    for sx in x0..=x1 {
                                        let idx = (sy * width + sx) * 4;
                                        sum[0] += f64::from(source[idx]);
                                        sum[1] += f64::from(source[idx + 1]);
                                        sum[2] += f64::from(source[idx + 2]);
                                        n += 1;
                                    }
                                }
                                let inv = 1.0 / n.max(1) as f64;
                                [
                                    (sum[0] * inv) as f32,
                                    (sum[1] * inv) as f32,
                                    (sum[2] * inv) as f32,
                                ]
                            },
                        ) {
                            Ok((blurred, receipt)) => {
                                let mut rgb = BudgetedVec::with_capacity(
                                    count.saturating_mul(3),
                                    policy,
                                    "accelerator blur plane",
                                )?;
                                for i in 0..count {
                                    rgb.data.push(blurred[i].round().clamp(0.0, 255.0) as u8);
                                    rgb.data
                                        .push(blurred[count + i].round().clamp(0.0, 255.0) as u8);
                                    rgb.data.push(
                                        blurred[count * 2 + i].round().clamp(0.0, 255.0) as u8
                                    );
                                }
                                live_bytes = live_bytes.saturating_add(rgb.reserved_bytes());
                                peak_bytes = peak_bytes.max(live_bytes);
                                blurs.insert(radius, BlurPlane { rgb });
                                hw_receipt = Some(receipt);
                                built_on_hw = true;
                            }
                            Err(reason) => {
                                record_hw_fallback(settings.accelerator, &mut fallback, reason);
                            }
                        }
                    } else if try_hw {
                        record_hw_fallback(
                            settings.accelerator,
                            &mut fallback,
                            format!(
                                "separable blur radius {} executes on deterministic multicore CPU SIMD",
                                region.effect.blur_radius
                            ),
                        );
                    }
                    if !built_on_hw {
                        let (plane, spawned, blur_peak) = blur_plane(
                            source,
                            width,
                            height,
                            region.effect.blur_radius,
                            requested_workers,
                            policy,
                        )?;
                        max_spawned = max_spawned.max(spawned);
                        peak_bytes = peak_bytes.max(live_bytes.saturating_add(blur_peak));
                        live_bytes = live_bytes.saturating_add(plane.rgb.reserved_bytes());
                        peak_bytes = peak_bytes.max(live_bytes);
                        blurs.insert(radius, plane);
                    }
                }
            }
            EffectKind::Fill => {
                if try_hw {
                    record_hw_fallback(
                        settings.accelerator,
                        &mut fallback,
                        "solid fill mask compositing executes on deterministic multicore CPU SIMD"
                            .to_owned(),
                    );
                }
            }
        }
    }

    let kernels: Vec<disc_os_ffi::simd_kernels::PrivacyRegionKernel> =
        placed.iter().map(Placed::to_kernel).collect();
    let masked = std::sync::atomic::AtomicU64::new(0);
    let stride = width * 4;
    let placed_ref = &placed;
    let kernels_ref = &kernels;
    let blocks_ref = &blocks;
    let blurs_ref = &blurs;
    let masked_ref = &masked;
    let bands = band_ranges(height, requested_workers);
    max_spawned = max_spawned.max(bands.len());
    let mut rest: &mut [u8] = &mut dest.data;
    std::thread::scope(|scope| {
        for (top, bottom) in bands {
            let (band, tail) = rest.split_at_mut((bottom - top) * stride);
            rest = tail;
            scope.spawn(move || {
                // 64 f64 lanes = 512 bytes (8 x 64-byte cache lines), an exact
                // multiple of 8-wide (512-bit), 4-wide (256-bit), and 2-wide (128-bit) SIMD.
                const TILE: usize = 64;
                let mut r_buf = [0.0f64; TILE];
                let mut g_buf = [0.0f64; TILE];
                let mut b_buf = [0.0f64; TILE];
                let mut eff_r = [0.0f64; TILE];
                let mut eff_g = [0.0f64; TILE];
                let mut eff_b = [0.0f64; TILE];
                let mut cov_buf = [0u8; TILE];
                let mut local_masked = 0u64;

                for y in top..bottom {
                    let src_row = y * width;
                    let dst_row = (y - top) * stride;
                    let mut x = 0usize;
                    while x < width {
                        let len = (width - x).min(TILE);
                        for i in 0..len {
                            let idx = (src_row + x + i) * 4;
                            r_buf[i] = f64::from(source[idx]);
                            g_buf[i] = f64::from(source[idx + 1]);
                            b_buf[i] = f64::from(source[idx + 2]);
                            cov_buf[i] = 0;
                        }
                        for (region, kernel) in placed_ref.iter().zip(kernels_ref.iter()) {
                            match region.effect.kind {
                                EffectKind::Pixelate => {
                                    let map = &blocks_ref[&region.effect.block_size];
                                    let block_usize = map.block as usize;
                                    let row = (y / block_usize)
                                        .min(map.colours.data.len() / map.cols - 1);
                                    let row_off = row * map.cols;
                                    for i in 0..len {
                                        let col = ((x + i) / block_usize).min(map.cols - 1);
                                        let c = map.colours.data[row_off + col];
                                        eff_r[i] = f64::from(c[0]);
                                        eff_g[i] = f64::from(c[1]);
                                        eff_b[i] = f64::from(c[2]);
                                    }
                                }
                                EffectKind::Blur => {
                                    let radius = region.effect.blur_radius.round().max(0.0) as u64;
                                    let plane = &blurs_ref[&radius];
                                    for i in 0..len {
                                        let at = (src_row + x + i) * 3;
                                        eff_r[i] = f64::from(plane.rgb.data[at]);
                                        eff_g[i] = f64::from(plane.rgb.data[at + 1]);
                                        eff_b[i] = f64::from(plane.rgb.data[at + 2]);
                                    }
                                }
                                EffectKind::Fill => {
                                    let fr = f64::from(region.effect.colour[0]);
                                    let fg = f64::from(region.effect.colour[1]);
                                    let fb = f64::from(region.effect.colour[2]);
                                    eff_r[..len].fill(fr);
                                    eff_g[..len].fill(fg);
                                    eff_b[..len].fill(fb);
                                }
                            }
                            blend_region_span(
                                &mut r_buf[..len],
                                &mut g_buf[..len],
                                &mut b_buf[..len],
                                &eff_r[..len],
                                &eff_g[..len],
                                &eff_b[..len],
                                &mut cov_buf[..len],
                                x,
                                y,
                                region,
                                kernel,
                                allow_simd,
                            );
                        }
                        for i in 0..len {
                            local_masked += u64::from(cov_buf[i]);
                            let at = dst_row + (x + i) * 4;
                            let src_alpha = source[(src_row + x + i) * 4 + 3];
                            band[at] = r_buf[i].round().clamp(0.0, 255.0) as u8;
                            band[at + 1] = g_buf[i].round().clamp(0.0, 255.0) as u8;
                            band[at + 2] = b_buf[i].round().clamp(0.0, 255.0) as u8;
                            band[at + 3] = src_alpha;
                        }
                        x += len;
                    }
                }
                if local_masked > 0 {
                    masked_ref.fetch_add(local_masked, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
    });
    let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
    let (dev, backend, execution) = finalize_execution_receipt(
        settings,
        max_spawned,
        peak_bytes,
        "u8",
        elapsed_us,
        simd_backend,
        hw_receipt,
        fallback,
        policy,
    );
    report.masked_pixels = masked.load(std::sync::atomic::Ordering::Relaxed);
    report.workers = max_spawned;
    report.reserved_bytes = execution.resident_bytes;
    report.elapsed_ms = started.elapsed().as_millis();
    report.device = dev;
    report.backend = backend;
    report.fallback_used = execution.fallback.is_some();
    report.execution = execution;
    Ok((dest, report))
}

/// Hide the regions of one 16-bit RGBA frame (`Sample16`) at full 16-bit
/// precision without 8-bit truncation, reserving all output and effect scratch
/// buffers before allocating and dispatching eligible GPU/NPU and CPU SIMD kernels.
pub fn apply_frame_samples_with_policy(
    source: &[Sample16],
    width: usize,
    height: usize,
    settings: &Settings,
    frame: u64,
    fps: f64,
    workers: usize,
    bit_depth: u8,
    policy: &BudgetPolicy,
) -> R<(BudgetedVec<Sample16>, Report)> {
    let started = Instant::now();
    let count = width
        .checked_mul(height)
        .ok_or("Privacy pixelation picture dimensions overflow")?;
    if source.len() < count {
        return Err("Privacy pixelation needs a whole 16-bit picture".into());
    }
    let requested_workers = effective_workers(settings.workers.max(workers), policy);
    let allow_simd = settings.accelerator != AcceleratorMode::Cpu;
    let simd_backend = disc_os_ffi::simd_kernels::privacy_vector_backend(allow_simd);
    let placed = settings.placed(frame, fps, width, height);
    let mut dest = BudgetedVec::from_slice(&source[..count], policy, "output 16-bit RGBA frame")?;
    let mut live_bytes = dest.reserved_bytes();
    let mut peak_bytes = live_bytes;
    let mut report = Report {
        pixels: count as u64,
        regions: settings.regions.len(),
        active_regions: placed.len(),
        workers: 0,
        requested_workers,
        bit_depth: bit_depth.max(8),
        precision: "u16",
        device: "cpu",
        backend: simd_backend,
        fallback_used: false,
        reserved_bytes: peak_bytes,
        execution: ExecutionReceipt::default(),
        ..Report::default()
    };
    if placed.is_empty() {
        let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        report.elapsed_ms = started.elapsed().as_millis();
        let (dev, backend, execution) = finalize_execution_receipt(
            settings,
            0,
            peak_bytes,
            "u16",
            elapsed_us,
            simd_backend,
            None,
            None,
            policy,
        );
        report.device = dev;
        report.backend = backend;
        report.execution = execution;
        return Ok((dest, report));
    }

    let mut max_spawned = 0usize;
    let mut hw_receipt: Option<HardwarePassReceipt> = None;
    let mut fallback: Option<(String, String)> = None;
    let try_hw = matches!(
        settings.accelerator,
        AcceleratorMode::Auto | AcceleratorMode::Gpu | AcceleratorMode::Npu
    );
    let mut blocks: BTreeMap<u32, BlockMap16> = BTreeMap::new();
    let mut blurs: BTreeMap<u64, BlurPlane16> = BTreeMap::new();
    for region in &placed {
        match region.effect.kind {
            EffectKind::Pixelate => {
                if !blocks.contains_key(&region.effect.block_size) {
                    let mut built_on_hw = false;
                    if try_hw {
                        let bs = region.effect.block_size.max(1) as usize;
                        match try_gpu_block_map(
                            settings.accelerator,
                            width,
                            height,
                            region.effect.block_size,
                            policy,
                            |ch, buf| {
                                for i in 0..count {
                                    let s = source[i];
                                    buf[i] = match ch {
                                        0 => f32::from(s.r),
                                        1 => f32::from(s.g),
                                        _ => f32::from(s.b),
                                    };
                                }
                            },
                            |br, bc| {
                                let y0 = br * bs;
                                let y1 = ((br + 1) * bs).min(height);
                                let x0 = bc * bs;
                                let x1 = ((bc + 1) * bs).min(width);
                                let mut sum = [0.0f64; 3];
                                let mut n = 0u64;
                                for y in y0..y1 {
                                    for x in x0..x1 {
                                        let s = source[y * width + x];
                                        sum[0] += f64::from(s.r);
                                        sum[1] += f64::from(s.g);
                                        sum[2] += f64::from(s.b);
                                        n += 1;
                                    }
                                }
                                let inv = 1.0 / n.max(1) as f64;
                                [
                                    (sum[0] * inv) as f32,
                                    (sum[1] * inv) as f32,
                                    (sum[2] * inv) as f32,
                                ]
                            },
                        ) {
                            Ok((means, cols, receipt)) => {
                                let mut colours = BudgetedVec::with_capacity(
                                    means.data.len(),
                                    policy,
                                    "GPU 16-bit block map",
                                )?;
                                for &px in &means.data {
                                    colours.data.push([
                                        px[0].round().clamp(0.0, 65535.0) as u16,
                                        px[1].round().clamp(0.0, 65535.0) as u16,
                                        px[2].round().clamp(0.0, 65535.0) as u16,
                                    ]);
                                }
                                peak_bytes = peak_bytes.max(
                                    live_bytes
                                        .saturating_add(means.reserved_bytes())
                                        .saturating_add(colours.reserved_bytes()),
                                );
                                drop(means);
                                live_bytes = live_bytes.saturating_add(colours.reserved_bytes());
                                peak_bytes = peak_bytes.max(live_bytes);
                                blocks.insert(
                                    region.effect.block_size,
                                    BlockMap16 {
                                        block: region.effect.block_size.max(1),
                                        cols,
                                        colours,
                                    },
                                );
                                hw_receipt = Some(receipt);
                                built_on_hw = true;
                            }
                            Err(reason) => {
                                record_hw_fallback(settings.accelerator, &mut fallback, reason);
                            }
                        }
                    }
                    if !built_on_hw {
                        let (map, spawned) = block_map_samples16(
                            source,
                            width,
                            height,
                            region.effect.block_size,
                            requested_workers,
                            policy,
                        )?;
                        max_spawned = max_spawned.max(spawned);
                        live_bytes = live_bytes.saturating_add(map.colours.reserved_bytes());
                        peak_bytes = peak_bytes.max(live_bytes);
                        blocks.insert(region.effect.block_size, map);
                    }
                }
            }
            EffectKind::Blur => {
                let radius = region.effect.blur_radius.round().max(0.0) as u64;
                if !blurs.contains_key(&radius) {
                    let rx = clamped_blur_radius(region.effect.blur_radius, width);
                    let ry = clamped_blur_radius(region.effect.blur_radius, height);
                    let mut built_on_hw = false;
                    if try_hw && rx == 1 && ry == 1 {
                        match try_gpu_npu_blur_3x3(
                            settings.accelerator,
                            width,
                            height,
                            policy,
                            |buf| {
                                for i in 0..count {
                                    let s = source[i];
                                    buf[i] = f32::from(s.r);
                                    buf[count + i] = f32::from(s.g);
                                    buf[count * 2 + i] = f32::from(s.b);
                                }
                            },
                            |x, y| {
                                let y0 = y.saturating_sub(1);
                                let y1 = (y + 1).min(height - 1);
                                let x0 = x.saturating_sub(1);
                                let x1 = (x + 1).min(width - 1);
                                let mut sum = [0.0f64; 3];
                                let mut n = 0u64;
                                for sy in y0..=y1 {
                                    for sx in x0..=x1 {
                                        let s = source[sy * width + sx];
                                        sum[0] += f64::from(s.r);
                                        sum[1] += f64::from(s.g);
                                        sum[2] += f64::from(s.b);
                                        n += 1;
                                    }
                                }
                                let inv = 1.0 / n.max(1) as f64;
                                [
                                    (sum[0] * inv) as f32,
                                    (sum[1] * inv) as f32,
                                    (sum[2] * inv) as f32,
                                ]
                            },
                        ) {
                            Ok((blurred, receipt)) => {
                                let mut rgb = BudgetedVec::with_capacity(
                                    count.saturating_mul(3),
                                    policy,
                                    "accelerator 16-bit blur plane",
                                )?;
                                for i in 0..count {
                                    rgb.data.push(blurred[i].round().clamp(0.0, 65535.0) as u16);
                                    rgb.data
                                        .push(blurred[count + i].round().clamp(0.0, 65535.0) as u16);
                                    rgb.data
                                        .push(blurred[count * 2 + i].round().clamp(0.0, 65535.0)
                                            as u16);
                                }
                                live_bytes = live_bytes.saturating_add(rgb.reserved_bytes());
                                peak_bytes = peak_bytes.max(live_bytes);
                                blurs.insert(radius, BlurPlane16 { rgb });
                                hw_receipt = Some(receipt);
                                built_on_hw = true;
                            }
                            Err(reason) => {
                                record_hw_fallback(settings.accelerator, &mut fallback, reason);
                            }
                        }
                    } else if try_hw {
                        record_hw_fallback(
                            settings.accelerator,
                            &mut fallback,
                            format!(
                                "separable 16-bit blur radius {} executes on deterministic multicore CPU SIMD",
                                region.effect.blur_radius
                            ),
                        );
                    }
                    if !built_on_hw {
                        let (plane, spawned, blur_peak) = blur_plane_samples16(
                            source,
                            width,
                            height,
                            region.effect.blur_radius,
                            requested_workers,
                            policy,
                        )?;
                        max_spawned = max_spawned.max(spawned);
                        peak_bytes = peak_bytes.max(live_bytes.saturating_add(blur_peak));
                        live_bytes = live_bytes.saturating_add(plane.rgb.reserved_bytes());
                        peak_bytes = peak_bytes.max(live_bytes);
                        blurs.insert(radius, plane);
                    }
                }
            }
            EffectKind::Fill => {
                if try_hw {
                    record_hw_fallback(
                        settings.accelerator,
                        &mut fallback,
                        "16-bit solid fill mask compositing executes on deterministic multicore CPU SIMD"
                            .to_owned(),
                    );
                }
            }
        }
    }

    let kernels: Vec<disc_os_ffi::simd_kernels::PrivacyRegionKernel> =
        placed.iter().map(Placed::to_kernel).collect();
    let masked = std::sync::atomic::AtomicU64::new(0);
    let placed_ref = &placed;
    let kernels_ref = &kernels;
    let blocks_ref = &blocks;
    let blurs_ref = &blurs;
    let masked_ref = &masked;
    let bands = band_ranges(height, requested_workers);
    max_spawned = max_spawned.max(bands.len());
    let mut rest: &mut [Sample16] = &mut dest.data;
    std::thread::scope(|scope| {
        for (top, bottom) in bands {
            let (band, tail) = rest.split_at_mut((bottom - top) * width);
            rest = tail;
            scope.spawn(move || {
                // 64 f64 lanes = 512 bytes (8 x 64-byte cache lines), an exact
                // multiple of 8-wide (512-bit), 4-wide (256-bit), and 2-wide (128-bit) SIMD.
                const TILE: usize = 64;
                let mut r_buf = [0.0f64; TILE];
                let mut g_buf = [0.0f64; TILE];
                let mut b_buf = [0.0f64; TILE];
                let mut eff_r = [0.0f64; TILE];
                let mut eff_g = [0.0f64; TILE];
                let mut eff_b = [0.0f64; TILE];
                let mut cov_buf = [0u8; TILE];
                let mut local_masked = 0u64;

                for y in top..bottom {
                    let src_row = y * width;
                    let dst_row = (y - top) * width;
                    let mut x = 0usize;
                    while x < width {
                        let len = (width - x).min(TILE);
                        for i in 0..len {
                            let s = source[src_row + x + i];
                            r_buf[i] = f64::from(s.r);
                            g_buf[i] = f64::from(s.g);
                            b_buf[i] = f64::from(s.b);
                            cov_buf[i] = 0;
                        }
                        for (region, kernel) in placed_ref.iter().zip(kernels_ref.iter()) {
                            match region.effect.kind {
                                EffectKind::Pixelate => {
                                    let map = &blocks_ref[&region.effect.block_size];
                                    let block_usize = map.block as usize;
                                    let row = (y / block_usize)
                                        .min(map.colours.data.len() / map.cols - 1);
                                    let row_off = row * map.cols;
                                    for i in 0..len {
                                        let col = ((x + i) / block_usize).min(map.cols - 1);
                                        let c = map.colours.data[row_off + col];
                                        eff_r[i] = f64::from(c[0]);
                                        eff_g[i] = f64::from(c[1]);
                                        eff_b[i] = f64::from(c[2]);
                                    }
                                }
                                EffectKind::Blur => {
                                    let radius = region.effect.blur_radius.round().max(0.0) as u64;
                                    let plane = &blurs_ref[&radius];
                                    for i in 0..len {
                                        let at = (src_row + x + i) * 3;
                                        eff_r[i] = f64::from(plane.rgb.data[at]);
                                        eff_g[i] = f64::from(plane.rgb.data[at + 1]);
                                        eff_b[i] = f64::from(plane.rgb.data[at + 2]);
                                    }
                                }
                                EffectKind::Fill => {
                                    let fr = f64::from(u16::from(region.effect.colour[0]) * 257);
                                    let fg = f64::from(u16::from(region.effect.colour[1]) * 257);
                                    let fb = f64::from(u16::from(region.effect.colour[2]) * 257);
                                    eff_r[..len].fill(fr);
                                    eff_g[..len].fill(fg);
                                    eff_b[..len].fill(fb);
                                }
                            }
                            blend_region_span(
                                &mut r_buf[..len],
                                &mut g_buf[..len],
                                &mut b_buf[..len],
                                &eff_r[..len],
                                &eff_g[..len],
                                &eff_b[..len],
                                &mut cov_buf[..len],
                                x,
                                y,
                                region,
                                kernel,
                                allow_simd,
                            );
                        }
                        for i in 0..len {
                            local_masked += u64::from(cov_buf[i]);
                            let s = source[src_row + x + i];
                            band[dst_row + x + i] = Sample16 {
                                r: r_buf[i].round().clamp(0.0, 65535.0) as u16,
                                g: g_buf[i].round().clamp(0.0, 65535.0) as u16,
                                b: b_buf[i].round().clamp(0.0, 65535.0) as u16,
                                a: s.a,
                            };
                        }
                        x += len;
                    }
                }
                if local_masked > 0 {
                    masked_ref.fetch_add(local_masked, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
    });
    let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
    let (dev, backend, execution) = finalize_execution_receipt(
        settings,
        max_spawned,
        peak_bytes,
        "u16",
        elapsed_us,
        simd_backend,
        hw_receipt,
        fallback,
        policy,
    );
    report.masked_pixels = masked.load(std::sync::atomic::Ordering::Relaxed);
    report.workers = max_spawned;
    report.reserved_bytes = execution.resident_bytes;
    report.elapsed_ms = started.elapsed().as_millis();
    report.device = dev;
    report.backend = backend;
    report.fallback_used = execution.fallback.is_some();
    report.execution = execution;
    Ok((dest, report))
}

/// Hide the regions of a linear floating-point HDR frame (`[f64; 3]`),
/// preserving scene-referred light values above 1.0 without clipping,
/// reserving all output and effect scratch allocations before allocating, and
/// dispatching runtime CPU SIMD kernels with truthful hardware fallback.
pub fn apply_frame_hdr_with_policy(
    source: &[[f64; 3]],
    width: usize,
    height: usize,
    settings: &Settings,
    frame: u64,
    fps: f64,
    workers: usize,
    policy: &BudgetPolicy,
) -> R<(BudgetedVec<[f64; 3]>, Report)> {
    let started = Instant::now();
    let count = width
        .checked_mul(height)
        .ok_or("Privacy pixelation HDR picture dimensions overflow")?;
    if source.len() < count {
        return Err("Privacy pixelation needs a whole HDR picture".into());
    }
    let requested_workers = effective_workers(settings.workers.max(workers), policy);
    let allow_simd = settings.accelerator != AcceleratorMode::Cpu;
    let simd_backend = disc_os_ffi::simd_kernels::privacy_vector_backend(allow_simd);
    let placed = settings.placed(frame, fps, width, height);
    let mut dest = BudgetedVec::from_slice(&source[..count], policy, "output linear HDR frame")?;
    let mut live_bytes = dest.reserved_bytes();
    let mut peak_bytes = live_bytes;
    let mut report = Report {
        pixels: count as u64,
        regions: settings.regions.len(),
        active_regions: placed.len(),
        workers: 0,
        requested_workers,
        bit_depth: 32,
        precision: "f64_hdr",
        device: "cpu",
        backend: simd_backend,
        fallback_used: false,
        reserved_bytes: peak_bytes,
        execution: ExecutionReceipt::default(),
        ..Report::default()
    };
    if placed.is_empty() {
        let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        report.elapsed_ms = started.elapsed().as_millis();
        let (dev, backend, execution) = finalize_execution_receipt(
            settings,
            0,
            peak_bytes,
            "f64_hdr",
            elapsed_us,
            simd_backend,
            None,
            None,
            policy,
        );
        report.device = dev;
        report.backend = backend;
        report.execution = execution;
        return Ok((dest, report));
    }

    let mut max_spawned = 0usize;
    let mut fallback: Option<(String, String)> = None;
    if matches!(
        settings.accelerator,
        AcceleratorMode::Gpu | AcceleratorMode::Npu
    ) {
        record_hw_fallback(
            settings.accelerator,
            &mut fallback,
            "linear f64 HDR precision executes on deterministic multicore CPU SIMD to preserve full f64 dynamic range"
                .to_owned(),
        );
    }
    let mut blocks: BTreeMap<u32, BlockMapHdr> = BTreeMap::new();
    let mut blurs: BTreeMap<u64, BlurPlaneHdr> = BTreeMap::new();
    for region in &placed {
        match region.effect.kind {
            EffectKind::Pixelate => {
                if !blocks.contains_key(&region.effect.block_size) {
                    let (map, spawned) = block_map_hdr(
                        source,
                        width,
                        height,
                        region.effect.block_size,
                        requested_workers,
                        policy,
                    )?;
                    max_spawned = max_spawned.max(spawned);
                    live_bytes = live_bytes.saturating_add(map.colours.reserved_bytes());
                    peak_bytes = peak_bytes.max(live_bytes);
                    blocks.insert(region.effect.block_size, map);
                }
            }
            EffectKind::Blur => {
                let radius = region.effect.blur_radius.round().max(0.0) as u64;
                if !blurs.contains_key(&radius) {
                    let (plane, spawned, blur_peak) = blur_plane_hdr(
                        source,
                        width,
                        height,
                        region.effect.blur_radius,
                        requested_workers,
                        policy,
                    )?;
                    max_spawned = max_spawned.max(spawned);
                    peak_bytes = peak_bytes.max(live_bytes.saturating_add(blur_peak));
                    live_bytes = live_bytes.saturating_add(plane.rgb.reserved_bytes());
                    peak_bytes = peak_bytes.max(live_bytes);
                    blurs.insert(radius, plane);
                }
            }
            EffectKind::Fill => {}
        }
    }

    let kernels: Vec<disc_os_ffi::simd_kernels::PrivacyRegionKernel> =
        placed.iter().map(Placed::to_kernel).collect();
    let masked = std::sync::atomic::AtomicU64::new(0);
    let placed_ref = &placed;
    let kernels_ref = &kernels;
    let blocks_ref = &blocks;
    let blurs_ref = &blurs;
    let masked_ref = &masked;
    let bands = band_ranges(height, requested_workers);
    max_spawned = max_spawned.max(bands.len());
    let mut rest: &mut [[f64; 3]] = &mut dest.data;
    std::thread::scope(|scope| {
        for (top, bottom) in bands {
            let (band, tail) = rest.split_at_mut((bottom - top) * width);
            rest = tail;
            scope.spawn(move || {
                // 64 f64 lanes = 512 bytes (8 x 64-byte cache lines), an exact
                // multiple of 8-wide (512-bit), 4-wide (256-bit), and 2-wide (128-bit) SIMD.
                const TILE: usize = 64;
                let mut r_buf = [0.0f64; TILE];
                let mut g_buf = [0.0f64; TILE];
                let mut b_buf = [0.0f64; TILE];
                let mut eff_r = [0.0f64; TILE];
                let mut eff_g = [0.0f64; TILE];
                let mut eff_b = [0.0f64; TILE];
                let mut cov_buf = [0u8; TILE];
                let mut local_masked = 0u64;

                for y in top..bottom {
                    let src_row = y * width;
                    let dst_row = (y - top) * width;
                    let mut x = 0usize;
                    while x < width {
                        let len = (width - x).min(TILE);
                        for i in 0..len {
                            let px = source[src_row + x + i];
                            r_buf[i] = px[0];
                            g_buf[i] = px[1];
                            b_buf[i] = px[2];
                            cov_buf[i] = 0;
                        }
                        for (region, kernel) in placed_ref.iter().zip(kernels_ref.iter()) {
                            match region.effect.kind {
                                EffectKind::Pixelate => {
                                    let map = &blocks_ref[&region.effect.block_size];
                                    let block_usize = map.block as usize;
                                    let row = (y / block_usize)
                                        .min(map.colours.data.len() / map.cols - 1);
                                    let row_off = row * map.cols;
                                    for i in 0..len {
                                        let col = ((x + i) / block_usize).min(map.cols - 1);
                                        let c = map.colours.data[row_off + col];
                                        eff_r[i] = c[0];
                                        eff_g[i] = c[1];
                                        eff_b[i] = c[2];
                                    }
                                }
                                EffectKind::Blur => {
                                    let radius = region.effect.blur_radius.round().max(0.0) as u64;
                                    let plane = &blurs_ref[&radius];
                                    for i in 0..len {
                                        let c = plane.rgb.data[src_row + x + i];
                                        eff_r[i] = c[0];
                                        eff_g[i] = c[1];
                                        eff_b[i] = c[2];
                                    }
                                }
                                EffectKind::Fill => {
                                    let fr = f64::from(region.effect.colour[0]) / 255.0;
                                    let fg = f64::from(region.effect.colour[1]) / 255.0;
                                    let fb = f64::from(region.effect.colour[2]) / 255.0;
                                    eff_r[..len].fill(fr);
                                    eff_g[..len].fill(fg);
                                    eff_b[..len].fill(fb);
                                }
                            }
                            blend_region_span(
                                &mut r_buf[..len],
                                &mut g_buf[..len],
                                &mut b_buf[..len],
                                &eff_r[..len],
                                &eff_g[..len],
                                &eff_b[..len],
                                &mut cov_buf[..len],
                                x,
                                y,
                                region,
                                kernel,
                                allow_simd,
                            );
                        }
                        for i in 0..len {
                            local_masked += u64::from(cov_buf[i]);
                            band[dst_row + x + i] = [r_buf[i], g_buf[i], b_buf[i]];
                        }
                        x += len;
                    }
                }
                if local_masked > 0 {
                    masked_ref.fetch_add(local_masked, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
    });
    let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
    let (dev, backend, execution) = finalize_execution_receipt(
        settings,
        max_spawned,
        peak_bytes,
        "f64_hdr",
        elapsed_us,
        simd_backend,
        None,
        fallback,
        policy,
    );
    report.masked_pixels = masked.load(std::sync::atomic::Ordering::Relaxed);
    report.workers = max_spawned;
    report.reserved_bytes = execution.resident_bytes;
    report.elapsed_ms = started.elapsed().as_millis();
    report.device = dev;
    report.backend = backend;
    report.fallback_used = execution.fallback.is_some();
    report.execution = execution;
    Ok((dest, report))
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

/// Hide the regions of the first frame of a source from a JSON request string,
/// for the live preview of the operation panel.
pub fn preview_str(request_json: &str) -> R<Preview> {
    let value = parse_json(request_json)?;
    preview_value(&value)
}

/// Hide the regions of the first frame of a source and return the picture the
/// masks carry, for the live preview of the operation panel.
///
/// Dimensions are probed and output/working buffers are reserved in the active
/// memory budget BEFORE decoding pixels.
pub fn preview_value(request: &Json) -> R<Preview> {
    let settings = Settings::from_json_value(request)?;
    let fields =
        json_as_object(request).ok_or("The privacy preview request must be a JSON object")?;
    let source = fields
        .get("source")
        .and_then(json_as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("The privacy preview needs a source picture")?;
    let path = Path::new(source);
    let policy = crate::memory_budget::shared_system_policy();

    // Probe source geometry BEFORE decoding pixels and pre-reserve the preview
    // output RGBA buffer so Standard-mode limits reject oversized inputs
    // before decoding.
    let probed_dims = if let Some(header) = probe_still_file_header(path) {
        Some((header.width, header.height, header.is_hdr))
    } else if let Ok(info) = crate::media_pipeline::source::probe(path) {
        if info.size.0 > 0 && info.size.1 > 0 {
            Some((info.size.0 as usize, info.size.1 as usize, false))
        } else {
            None
        }
    } else {
        None
    };

    let pre_reserved_rgba = if let Some((w, h, _)) = probed_dims {
        let rgba_bytes = w
            .checked_mul(h)
            .and_then(|n| n.checked_mul(4))
            .ok_or("Privacy preview byte count overflows")?;
        Some(
            reserve_dispatch(
                &policy,
                u64::try_from(rgba_bytes).map_err(|_| "Privacy preview byte count overflows")?,
                None,
            )
            .map_err(|err| format!("Privacy preview output buffer ({rgba_bytes} bytes): {err}"))?,
        )
    } else {
        None
    };

    if probed_dims.is_some_and(|(_, _, is_hdr)| is_hdr)
        || path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("hdr") || e.eq_ignore_ascii_case("pic"))
    {
        let file_len = std::fs::metadata(path)
            .map_err(|e| format!("The picture at {} could not be read: {e}", path.display()))?
            .len();
        let file_lease = reserve_dispatch(&policy, file_len, None)
            .map_err(|err| format!("Privacy preview HDR source ({file_len} bytes): {err}"))?;
        let bytes = std::fs::read(path)
            .map_err(|e| format!("The picture at {} could not be read: {e}", path.display()))?;
        let decoded = crate::radiance_hdr::decode(&bytes)?;
        drop(bytes);
        drop(file_lease);
        let width = decoded.width as usize;
        let height = decoded.height as usize;
        let (masked_hdr, _) = apply_frame_hdr_with_policy(
            &decoded.pixels,
            width,
            height,
            &settings,
            0,
            30.0,
            settings.workers,
            &policy,
        )?;
        drop(decoded);
        drop(pre_reserved_rgba);
        let count = width
            .checked_mul(height)
            .ok_or("Privacy preview dimensions overflow")?;
        let rgba_bytes = count
            .checked_mul(4)
            .ok_or("Privacy preview byte count overflows")?;
        let mut out = BudgetedVec::with_capacity(rgba_bytes, &policy, "preview RGBA")?;
        for px in &masked_hdr.data {
            // Reinhard global photographic tone mapping L / (1 + L) (Reinhard
            // et al., SIGGRAPH 2002) with IEC 61966-2-1 2.2 display gamma into
            // 8-bit unsigned [0, u8::MAX] (255) canvas preview.
            let tone = |v: f64| {
                let mapped = (v.max(0.0) / (1.0 + v.max(0.0))).powf(1.0 / 2.2);
                (mapped * f64::from(u8::MAX))
                    .round()
                    .clamp(0.0, f64::from(u8::MAX)) as u8
            };
            out.data.push(tone(px[0]));
            out.data.push(tone(px[1]));
            out.data.push(tone(px[2]));
            out.data.push(255);
        }
        drop(masked_hdr);
        let (rgba, lease) = out.into_parts();
        return Ok(Preview {
            width,
            height,
            rgba,
            _lease: lease,
        });
    }

    let decoded =
        crate::color_scopes::read_source(path, crate::color_scopes::VideoSelection::Default, true)?;
    let width = decoded.frame.width;
    let height = decoded.frame.height;
    let count = width
        .checked_mul(height)
        .ok_or("Privacy preview dimensions overflow")?;
    let plane_bytes = crate::color_scopes::frame_resident_bytes(&decoded.frame);
    let plane_lease = reserve_dispatch(&policy, plane_bytes, None)
        .map_err(|err| format!("Privacy preview source planes ({plane_bytes} bytes): {err}"))?;
    let mut samples = BudgetedVec::with_capacity(count, &policy, "preview 16-bit samples")?;
    for index in 0..count {
        samples.data.push(Sample16 {
            r: decoded.frame.red[index],
            g: decoded.frame.green[index],
            b: decoded.frame.blue[index],
            a: decoded
                .frame
                .alpha
                .as_ref()
                .map_or(65535, |plane| plane[index]),
        });
    }
    let depth = decoded.frame.depth;
    drop(decoded);
    drop(plane_lease);

    let (masked, _) = apply_frame_samples_with_policy(
        &samples.data,
        width,
        height,
        &settings,
        0,
        30.0,
        settings.workers,
        depth,
        &policy,
    )?;
    drop(samples);
    drop(pre_reserved_rgba);

    let rgba_bytes = count
        .checked_mul(4)
        .ok_or("Privacy preview byte count overflows")?;
    let mut out = BudgetedVec::with_capacity(rgba_bytes, &policy, "preview RGBA")?;
    for sample in &masked.data {
        out.data.extend_from_slice(&sample.to_rgba8());
    }
    drop(masked);
    let (rgba, lease) = out.into_parts();
    Ok(Preview {
        width,
        height,
        rgba,
        _lease: lease,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture of one flat colour, as red, green, blue and alpha bytes.
    fn flat_picture(width: usize, height: usize, level: u8) -> Vec<u8> {
        let mut out = Vec::with_capacity(width * height * 4);
        for _ in 0..width * height {
            out.extend_from_slice(&[level, level, level, 255]);
        }
        out
    }

    /// The red byte of one pixel of a picture.
    fn red(picture: &[u8], width: usize, x: usize, y: usize) -> u8 {
        picture[(y * width + x) * 4]
    }

    /// Run `apply_frame_with_policy` under the shared system memory policy and
    /// return the owned RGBA pixels alongside the execution report.
    fn run_frame(
        source: &[u8],
        width: usize,
        height: usize,
        settings: &Settings,
        frame: u64,
        fps: f64,
        workers: usize,
    ) -> R<(Vec<u8>, Report)> {
        let policy = crate::memory_budget::shared_system_policy();
        let (buf, report) = apply_frame_with_policy(
            source, width, height, settings, frame, fps, workers, &policy,
        )?;
        let (data, _lease) = buf.into_parts();
        Ok((data, report))
    }

    /// The settings of one JSON request string, or the message the engine refused it with.
    fn settings_of(request: &str) -> R<Settings> {
        Settings::from_json_str(request)
    }

    #[test]
    fn gpu_block_map_output_budget_covers_all_live_host_vectors() {
        let (channel_bytes, interleaved_bytes) =
            gpu_block_map_host_output_bytes(7).expect("block-map output byte counts");
        assert_eq!(channel_bytes, 7 * 3 * std::mem::size_of::<f32>() as u64);
        assert_eq!(
            interleaved_bytes,
            7 * std::mem::size_of::<[f32; 3]>() as u64
        );
        assert_eq!(gpu_block_map_host_temporary_bytes(11).unwrap(), 11 * 4);
    }

    #[test]
    fn the_accelerator_gate_is_vendor_neutral() {
        // R15: the privacy feature files gate non-CPU dispatch on the
        // vendor-neutral token and name no vendor device environment. Vendor
        // words are assembled at runtime so this test's own literals cannot
        // match the source scan below.
        let feature = include_str!("privacy_pixelation.rs");
        let e2e = include_str!("../tests/privacy_pixelation_e2e.rs");
        let vendors = [
            ["c", "u", "d", "a"].concat(),
            ["n", "v", "i", "d", "i", "a"].concat(),
            ["r", "o", "c", "m"].concat(),
            ["m", "e", "t", "a", "l"].concat(),
            ["v", "u", "l", "k", "a", "n"].concat(),
            ["o", "p", "t", "i", "x"].concat(),
            ["o", "p", "e", "n", "c", "l"].concat(),
        ];
        for (name, source) in [("feature", feature), ("e2e", e2e)] {
            assert!(
                source.contains("DISC_LIBRARY_DISABLE_ACCELERATORS"),
                "the {name} source carries no neutral accelerator token"
            );
            let lowered = source.to_ascii_lowercase();
            for vendor in &vendors {
                assert!(
                    !lowered.contains(vendor.as_str()),
                    "the {name} source carries the vendor token {vendor}"
                );
            }
        }

        // The neutral token really gates discovery and dispatch, and the
        // dispatch refusal reports the neutral token instead of a vendor name.
        let key = "DISC_LIBRARY_DISABLE_ACCELERATORS";
        let saved = std::env::var_os(key);
        std::env::set_var(key, "1");
        assert!(accelerators_disabled_by_env());
        let policy = crate::memory_budget::shared_system_policy();
        let refusal = select_compute_device(AcceleratorMode::Gpu, 0, &policy, false)
            .expect_err("the disabled environment refuses GPU dispatch");
        assert!(refusal.contains(key));
        std::env::remove_var(key);
        assert!(!accelerators_disabled_by_env());
        if let Some(value) = saved {
            std::env::set_var(key, value);
        }
    }

    #[test]
    fn a_rectangle_covers_the_pixels_it_stands_on() {
        let settings = settings_of(
            r##"{"regions":[{"shape":"rectangle","x":0.5,"y":0.5,"width":0.4,"height":0.4,"effect":"fill","color":"#ff0000"}]}"##,
        )
        .expect("settings");
        let (width, height) = (64usize, 48usize);
        let picture = flat_picture(width, height, 0);
        let (out, report) =
            run_frame(&picture, width, height, &settings, 0, 30.0, 0).expect("mask");
        assert_eq!(report.pixels, 3072);
        assert_eq!(report.masked_pixels, 520);
        assert_eq!(report.regions, 1);
        assert_eq!(report.active_regions, 1);
        let mut covered = 0usize;
        for y in 0..height {
            for x in 0..width {
                let inside = (19..=44).contains(&x) && (14..=33).contains(&y);
                let painted = red(&out, width, x, y) == 255;
                assert_eq!(inside, painted, "pixel {x},{y} does not carry the mask");
                if painted {
                    covered += 1;
                }
            }
        }
        assert_eq!(covered as u64, report.masked_pixels);
    }

    #[test]
    fn an_ellipse_covers_less_than_the_rectangle_of_the_same_size() {
        let rectangle = settings_of(
            r#"{"regions":[{"shape":"rectangle","x":0.5,"y":0.5,"width":0.4,"height":0.4,"effect":"fill"}]}"#,
        )
        .expect("settings");
        let ellipse = settings_of(
            r#"{"regions":[{"shape":"ellipse","x":0.5,"y":0.5,"width":0.4,"height":0.4,"effect":"fill"}]}"#,
        )
        .expect("settings");
        let (width, height) = (64usize, 48usize);
        let picture = flat_picture(width, height, 0);
        let (_, rectangle_report) =
            run_frame(&picture, width, height, &rectangle, 0, 30.0, 0).expect("mask");
        let (_, ellipse_report) =
            run_frame(&picture, width, height, &ellipse, 0, 30.0, 0).expect("mask");
        assert_eq!(rectangle_report.masked_pixels, 520);
        assert!(
            ellipse_report.masked_pixels < rectangle_report.masked_pixels,
            "the ellipse covered {} pixels and the rectangle {}",
            ellipse_report.masked_pixels,
            rectangle_report.masked_pixels
        );
        assert!(ellipse_report.masked_pixels > 300);
    }

    #[test]
    fn a_feathered_edge_reaches_past_the_shape_and_softens_it() {
        let hard = settings_of(
            r##"{"regions":[{"x":0.5,"y":0.5,"width":0.4,"height":0.4,"effect":"fill","color":"#ff0000"}]}"##,
        )
        .expect("settings");
        let soft = settings_of(
            r##"{"regions":[{"x":0.5,"y":0.5,"width":0.4,"height":0.4,"feather":4.0,"effect":"fill","color":"#ff0000"}]}"##,
        )
        .expect("settings");
        let (width, height) = (64usize, 48usize);
        let picture = flat_picture(width, height, 0);
        let (hard_out, hard_report) =
            run_frame(&picture, width, height, &hard, 0, 30.0, 0).expect("mask");
        let (soft_out, soft_report) =
            run_frame(&picture, width, height, &soft, 0, 30.0, 0).expect("mask");
        assert_eq!(hard_report.masked_pixels, 520);
        assert_eq!(soft_report.masked_pixels, 952);
        assert_eq!(red(&soft_out, width, 31, 23), 255);
        let edge = red(&soft_out, width, 18, 23);
        assert!(
            (1..255).contains(&edge),
            "the feathered edge carries {edge} and is neither open nor covered"
        );
        assert_eq!(red(&hard_out, width, 18, 23), 0);
    }

    #[test]
    fn an_inverted_region_covers_the_rest_of_the_frame() {
        let settings = settings_of(
            r##"{"regions":[{"x":0.5,"y":0.5,"width":0.4,"height":0.4,"effect":"fill","color":"#ff0000"}],"invert":true}"##,
        )
        .expect("settings");
        let (width, height) = (64usize, 48usize);
        let picture = flat_picture(width, height, 0);
        let (out, report) =
            run_frame(&picture, width, height, &settings, 0, 30.0, 0).expect("mask");
        assert_eq!(report.masked_pixels, 3072 - 520);
        assert_eq!(red(&out, width, 31, 23), 0);
        assert_eq!(red(&out, width, 0, 0), 255);
    }

    #[test]
    fn a_keyframe_moves_the_region_between_its_points() {
        let settings = settings_of(
            r#"{"regions":[{"x":0.25,"y":0.5,"width":0.2,"height":0.2,"keyframes":[{"frame":0,"x":0.25},{"frame":10,"x":0.75}]}]}"#,
        )
        .expect("settings");
        let region = &settings.regions[0];
        let start = region.placed(0, 100, 100);
        let middle = region.placed(5, 100, 100);
        let end = region.placed(10, 100, 100);
        assert!((start.cx - 25.0).abs() < 0.001);
        assert!((middle.cx - 50.0).abs() < 0.001);
        assert!((end.cx - 75.0).abs() < 0.001);
        assert!((region.placed(20, 100, 100).cx - 75.0).abs() < 0.001);
    }

    #[test]
    fn a_keyframe_steps_the_effect_it_names() {
        let settings = settings_of(
            r##"{"regions":[{"x":0.5,"y":0.5,"width":0.4,"height":0.4,"effect":"pixelate","keyframes":[{"frame":5,"effect":"fill","color":"#00ff00"}]}]}"##,
        )
        .expect("settings");
        let region = &settings.regions[0];
        assert_eq!(region.placed(4, 64, 48).effect.kind, EffectKind::Pixelate);
        assert_eq!(region.placed(5, 64, 48).effect.kind, EffectKind::Fill);
        assert_eq!(region.placed(9, 64, 48).effect.kind, EffectKind::Fill);
    }

    #[test]
    fn a_region_stands_only_inside_its_time_range() {
        let frames = settings_of(
            r#"{"regions":[{"x":0.5,"y":0.5,"width":0.2,"height":0.2,"start_frame":2,"end_frame":6}]}"#,
        )
        .expect("settings");
        let region = &frames.regions[0];
        assert!(!region.active_at(1, 30.0));
        assert!(region.active_at(2, 30.0));
        assert!(region.active_at(5, 30.0));
        assert!(!region.active_at(6, 30.0));

        let seconds = settings_of(
            r#"{"regions":[{"x":0.5,"y":0.5,"width":0.2,"height":0.2,"start_seconds":1.0,"end_seconds":2.0}]}"#,
        )
        .expect("settings");
        let region = &seconds.regions[0];
        assert!(!region.active_at(29, 30.0));
        assert!(region.active_at(30, 30.0));
        assert!(region.active_at(59, 30.0));
        assert!(!region.active_at(60, 30.0));
    }

    #[test]
    fn a_region_that_stands_on_no_frame_leaves_the_picture_alone() {
        let settings = settings_of(
            r##"{"regions":[{"x":0.5,"y":0.5,"width":0.4,"height":0.4,"effect":"fill","color":"#ff0000","start_frame":4,"end_frame":8}]}"##,
        )
        .expect("settings");
        let (width, height) = (64usize, 48usize);
        let picture = flat_picture(width, height, 7);
        let (out, report) =
            run_frame(&picture, width, height, &settings, 0, 30.0, 0).expect("mask");
        assert_eq!(report.masked_pixels, 0);
        assert_eq!(report.active_regions, 0);
        assert_eq!(out, picture);
    }

    #[test]
    fn the_workers_do_not_change_the_pixels() {
        let settings = settings_of(
            r#"{"regions":[{"x":0.5,"y":0.5,"width":0.6,"height":0.6,"effect":"pixelate","block_size":8}]}"#,
        )
        .expect("settings");
        let (width, height) = (120usize, 90usize);
        let mut picture = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                picture.extend_from_slice(&[(x % 256) as u8, (y % 256) as u8, 40, 255]);
            }
        }
        let (single, single_report) =
            run_frame(&picture, width, height, &settings, 0, 30.0, 1).expect("mask");
        let (many, many_report) =
            run_frame(&picture, width, height, &settings, 0, 30.0, 8).expect("mask");
        assert_eq!(single, many);
        assert_eq!(single_report.masked_pixels, many_report.masked_pixels);
        assert_eq!(many_report.workers, 8);
    }

    #[test]
    fn the_alpha_of_the_picture_is_carried_through_untouched() {
        let settings = settings_of(
            r##"{"regions":[{"x":0.5,"y":0.5,"width":0.6,"height":0.6,"effect":"fill","color":"#ff0000"}]}"##,
        )
        .expect("settings");
        let (width, height) = (32usize, 32usize);
        let mut picture = flat_picture(width, height, 10);
        for index in 0..width * height {
            picture[index * 4 + 3] = (index % 256) as u8;
        }
        let (out, _) = run_frame(&picture, width, height, &settings, 0, 30.0, 0).expect("mask");
        for index in 0..width * height {
            assert_eq!(out[index * 4 + 3], picture[index * 4 + 3]);
        }
    }

    #[test]
    fn a_pixelation_lays_down_the_colour_of_the_block_it_lands_on() {
        let settings = settings_of(
            r#"{"regions":[{"x":0.25,"y":0.5,"width":0.5,"height":1.0,"effect":"pixelate","block_size":16}]}"#,
        )
        .expect("settings");
        let (width, height) = (32usize, 32usize);
        let mut picture = Vec::with_capacity(width * height * 4);
        for _ in 0..width * height {
            picture.extend_from_slice(&[0, 0, 0, 255]);
        }
        for y in 0..height {
            for x in 0..width {
                picture[(y * width + x) * 4] = x as u8;
            }
        }
        let (out, report) =
            run_frame(&picture, width, height, &settings, 0, 30.0, 0).expect("mask");
        assert!(report.masked_pixels > 0);
        // The left half of the frame sits on one block of sixteen columns, so
        // every covered pixel carries the average of that block.
        assert_eq!(red(&out, width, 0, 0), 7);
        assert_eq!(red(&out, width, 15, 31), 7);
        assert_eq!(red(&out, width, 31, 0), 31);
    }

    #[test]
    fn a_blur_softens_the_edge_it_reaches() {
        let settings = settings_of(
            r#"{"regions":[{"x":0.5,"y":0.5,"width":1.0,"height":1.0,"effect":"blur","blur_radius":2.0}]}"#,
        )
        .expect("settings");
        let (width, height) = (32usize, 32usize);
        let mut picture = flat_picture(width, height, 0);
        for y in 0..height {
            picture[(y * width + 16) * 4] = 255;
        }
        let (out, _) = run_frame(&picture, width, height, &settings, 0, 30.0, 0).expect("mask");
        assert_eq!(red(&out, width, 14, 16), 51);
        assert_eq!(red(&out, width, 2, 16), 0);
    }

    #[test]
    fn a_turned_region_covers_a_different_set_of_pixels() {
        let straight = settings_of(
            r#"{"regions":[{"x":0.5,"y":0.5,"width":0.4,"height":0.4,"effect":"fill"}]}"#,
        )
        .expect("settings");
        let turned = settings_of(
            r#"{"regions":[{"x":0.5,"y":0.5,"width":0.4,"height":0.4,"rotation":45.0,"effect":"fill"}]}"#,
        )
        .expect("settings");
        let (width, height) = (64usize, 64usize);
        let picture = flat_picture(width, height, 0);
        let (_, straight_report) =
            run_frame(&picture, width, height, &straight, 0, 30.0, 0).expect("mask");
        let (turned_out, turned_report) =
            run_frame(&picture, width, height, &turned, 0, 30.0, 0).expect("mask");
        assert_eq!(straight_report.masked_pixels, 26 * 26);
        assert_ne!(turned_report.masked_pixels, straight_report.masked_pixels);
        assert_eq!(red(&turned_out, width, 32, 32), 0);
    }

    #[test]
    fn a_region_may_turn_more_than_once_round() {
        // Two full turns leave a region where it began, so the mask stands
        // on the same pixels as an unturned one.
        let straight = settings_of(
            r#"{"regions":[{"x":0.5,"y":0.5,"width":0.4,"height":0.4,"effect":"fill"}]}"#,
        )
        .expect("settings");
        let twice_round = settings_of(
            r#"{"regions":[{"x":0.5,"y":0.5,"width":0.4,"height":0.4,"rotation":720.0,"effect":"fill"}]}"#,
        )
        .expect("two full turns are accepted");
        assert!(
            (twice_round.regions[0].placed(0, 64, 64).rotation - 4.0 * std::f64::consts::PI).abs()
                < 0.0001
        );
        let (width, height) = (64usize, 64usize);
        let picture = flat_picture(width, height, 40);
        let (straight_out, straight_report) =
            run_frame(&picture, width, height, &straight, 0, 30.0, 0).expect("mask");
        let (turned_out, turned_report) =
            run_frame(&picture, width, height, &twice_round, 0, 30.0, 0).expect("mask");
        assert!(straight_report.masked_pixels > 0);
        assert_eq!(turned_report.masked_pixels, straight_report.masked_pixels);
        assert_eq!(turned_out, straight_out);
    }

    #[test]
    fn a_keyframe_may_turn_more_than_once_round() {
        let settings = settings_of(
            r#"{"regions":[{"x":0.5,"y":0.5,"width":0.6,"height":0.2,"effect":"fill","keyframes":[{"frame":0,"rotation":0.0},{"frame":10,"rotation":720.0}]}]}"#,
        )
        .expect("two full turns are accepted");
        let region = &settings.regions[0];
        // The turn runs the whole way on, so the half-way frame stands a
        // full turn on from where the path began.
        assert!(region.placed(0, 64, 64).rotation.abs() < 0.0001);
        assert!((region.placed(5, 64, 64).rotation - std::f64::consts::TAU).abs() < 0.0001);
        assert!((region.placed(10, 64, 64).rotation - 4.0 * std::f64::consts::PI).abs() < 0.0001);
        let (width, height) = (64usize, 64usize);
        let picture = flat_picture(width, height, 40);
        let (first_out, first_report) =
            run_frame(&picture, width, height, &settings, 0, 30.0, 0).expect("mask");
        let (half_out, half_report) =
            run_frame(&picture, width, height, &settings, 5, 30.0, 0).expect("mask");
        let (turned_out, turned_report) =
            run_frame(&picture, width, height, &settings, 2, 30.0, 0).expect("mask");
        assert_eq!(half_report.masked_pixels, first_report.masked_pixels);
        assert_eq!(half_out, first_out);
        assert_ne!(turned_report.masked_pixels, first_report.masked_pixels);
        assert_ne!(turned_out, first_out);
    }

    #[test]
    fn a_rotation_that_is_not_finite_is_refused() {
        let mut region = Region::default();
        region.rotation = f64::NAN;
        let error = region
            .validate(0)
            .expect_err("a rotation that is not a number is refused");
        assert!(
            error.contains(
                "region 0 rotation carries NaN, which must be a finite number of degrees"
            ),
            "{error}"
        );
        region.rotation = f64::INFINITY;
        let error = region
            .validate(0)
            .expect_err("an endless rotation is refused");
        assert!(
            error.contains(
                "region 0 rotation carries inf, which must be a finite number of degrees"
            ),
            "{error}"
        );
        let mut keyframe = Keyframe::default();
        keyframe.rotation = Some(f64::NAN);
        let error = keyframe
            .validate(0, 0)
            .expect_err("a keyframe rotation that is not a number is refused");
        assert!(
            error.contains(
                "region 0 keyframe 0 rotation carries NaN, which must be a finite number of degrees"
            ),
            "{error}"
        );
    }

    #[test]
    fn a_request_with_an_unknown_field_is_refused() {
        let error = validate_request_json_str(r#"{"source":"a","shade":1}"#)
            .expect_err("the request carries a field the engine does not read");
        assert!(
            error.contains("Unknown privacy_pixelation field 'shade'"),
            "{error}"
        );
    }

    #[test]
    fn a_region_with_an_unknown_field_is_refused() {
        let error = settings_of(r#"{"regions":[{"x":0.5,"shade":1}]}"#)
            .expect_err("the region carries a field the engine does not read");
        assert!(
            error.contains("Unknown privacy_pixelation region field 'shade'"),
            "{error}"
        );
    }

    #[test]
    fn a_keyframe_with_an_unknown_field_is_refused() {
        let error = settings_of(r#"{"regions":[{"keyframes":[{"frame":1,"shade":2}]}]}"#)
            .expect_err("the keyframe carries a field the engine does not read");
        assert!(
            error.contains("Unknown privacy_pixelation keyframe field 'shade'"),
            "{error}"
        );
    }

    #[test]
    fn a_region_outside_the_frame_is_refused() {
        let error = settings_of(r#"{"regions":[{"width":1.5}]}"#)
            .expect_err("the region is wider than the frame");
        assert!(
            error.contains("region 0 width carries 1.5, which is outside the share of 0 to 1"),
            "{error}"
        );
        let error = settings_of(r#"{"regions":[{"x":0.5,"start_frame":4,"end_frame":4}]}"#)
            .expect_err("the region ends where it starts");
        assert!(
            error.contains("region 0 ends on frame 4, which is not after its start of 4"),
            "{error}"
        );
        let error = settings_of(r#"{"regions":[{"effect":"smudge"}]}"#)
            .expect_err("the region names an effect the engine does not know");
        assert!(error.contains("effect carries \"smudge\""), "{error}");
        let error = settings_of(r#"{"regions":[{"shape":"triangle"}]}"#)
            .expect_err("the region names a shape the engine does not know");
        assert!(error.contains("shape carries \"triangle\""), "{error}");
        let error = settings_of(r#"{"regions":[{"color":"reddish"}]}"#)
            .expect_err("the region names a colour the engine cannot read");
        assert!(
            error.contains("is not a colour written as six hexadecimal digits"),
            "{error}"
        );
    }

    #[test]
    fn the_saved_defaults_may_not_carry_the_source_or_the_output() {
        let error = validate_defaults_str(r#"{"source":"/tmp/a.ppm"}"#)
            .expect_err("the saved defaults carry a source");
        assert!(
            error.contains("Provide source with the operation"),
            "{error}"
        );
        let error = validate_defaults_str(r#"{"output":"/tmp/b.ppm"}"#)
            .expect_err("the saved defaults carry an output");
        assert!(
            error.contains("Provide output with the operation"),
            "{error}"
        );
        validate_defaults_str(r#"{"regions":[{"x":0.5,"y":0.5,"width":0.2,"height":0.2}]}"#)
            .expect("the saved defaults carry a region the engine can work with");
    }

    #[test]
    fn a_worker_count_that_is_asked_for_is_honoured() {
        let policy = crate::memory_budget::shared_system_policy();
        assert_eq!(effective_workers(16, &policy), 16);
        assert_eq!(effective_workers(3, &policy), 3);
        assert!(effective_workers(0, &policy) >= 1);
    }

    #[test]
    fn the_receipt_names_the_regions_and_their_effects() {
        let settings = settings_of(
            r#"{"regions":[{"shape":"ellipse","effect":"blur","x":0.5,"y":0.5,"width":0.2,"height":0.2},{"shape":"rectangle","effect":"fill","x":0.1,"y":0.1,"width":0.2,"height":0.2}]}"#,
        )
        .expect("settings");
        let summary = settings.summary_json();
        let list = json_as_array(&summary).expect("the receipt carries a list");
        assert_eq!(list.len(), 2);
        let first = json_as_object(&list[0]).unwrap();
        let second = json_as_object(&list[1]).unwrap();
        assert_eq!(json_as_str(&first["shape"]), Some("ellipse"));
        assert_eq!(json_as_str(&first["effect"]), Some("blur"));
        assert_eq!(json_as_str(&second["shape"]), Some("rectangle"));
        assert_eq!(json_as_str(&second["effect"]), Some("fill"));
    }

    #[test]
    fn no_artificial_caps_on_feather_blur_radius_and_block_size() {
        let request = r#"{
            "feather": 600.0,
            "regions": [
                {
                    "shape": "rectangle",
                    "x": 0.5,
                    "y": 0.5,
                    "width": 1.0,
                    "height": 1.0,
                    "effect": "pixelate",
                    "block_size": 4097,
                    "feather": 750.0,
                    "keyframes": [
                        {"frame": 0, "block_size": 5000, "blur_radius": 900.0, "feather": 800.0}
                    ]
                },
                {
                    "shape": "rectangle",
                    "x": 0.5,
                    "y": 0.5,
                    "width": 1.0,
                    "height": 1.0,
                    "effect": "blur",
                    "blur_radius": 600.0
                }
            ]
        }"#;
        validate_defaults_str(request).expect("large operational parameters must be accepted");
        let settings = Settings::from_json_str(request).expect("settings parse");
        let (width, height) = (16usize, 12usize);
        let mut picture = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                picture.extend_from_slice(&[
                    ((x * 16) % 256) as u8,
                    ((y * 20) % 256) as u8,
                    100,
                    255,
                ]);
            }
        }
        let (out, report) = run_frame(&picture, width, height, &settings, 0, 30.0, 2)
            .expect("apply_frame_with_policy with large block_size/blur_radius/feather succeeds");
        assert_eq!(out.len(), picture.len());
        assert_eq!(report.masked_pixels, (width * height) as u64);
        // Full-frame blur with radius 600 on 16x12 averages the entire image uniformly.
        let expected_r = out[0];
        for px in out.chunks_exact(4) {
            assert_eq!(px[0], expected_r);
        }
    }

    #[test]
    fn actual_workers_reported_truthfully_for_small_images_and_inactive_frames() {
        let settings = settings_of(
            r##"{"regions":[{"x":0.5,"y":0.5,"width":0.5,"height":0.5,"effect":"fill","color":"#ff0000"}]}"##,
        )
        .expect("settings");
        let expected_simd = disc_os_ffi::simd_kernels::privacy_vector_backend(true);
        // Image height is 4, requested workers is 16: only 4 bands can spawn.
        let picture = flat_picture(16, 4, 20);
        let (_, report) = run_frame(&picture, 16, 4, &settings, 0, 30.0, 16).expect("mask");
        assert_eq!(report.requested_workers, 16);
        assert_eq!(report.workers, 4);
        assert_eq!(report.device, "cpu");
        assert_eq!(report.backend, expected_simd);
        assert!(!report.fallback_used);
        assert_eq!(report.execution.requested, "auto");
        assert_eq!(report.execution.selected, expected_simd);
        assert!(!report.execution.cpu_isa.is_empty());
        assert_eq!(report.bit_depth, 8);
        assert_eq!(report.precision, "u8");
        assert!(report.reserved_bytes >= (16 * 4 * 4) as u64);

        // Inactive frame spawns 0 worker threads.
        let ranged = settings_of(
            r#"{"regions":[{"x":0.5,"y":0.5,"width":0.5,"height":0.5,"start_frame":5,"end_frame":10,"effect":"fill"}]}"#,
        )
        .expect("ranged");
        let (_, inactive_report) =
            run_frame(&picture, 16, 4, &ranged, 0, 30.0, 8).expect("inactive");
        assert_eq!(inactive_report.workers, 0);
        assert_eq!(inactive_report.active_regions, 0);
    }

    #[test]
    fn accelerator_modes_dispatch_simd_scalar_and_truthful_fallback() {
        let auto_s = settings_of(
            r##"{"accelerator":"auto","regions":[{"shape":"ellipse","x":0.5,"y":0.5,"width":0.5,"height":0.5,"rotation":25.0,"feather":3.0,"effect":"pixelate","block_size":4}]}"##,
        )
        .expect("auto settings");
        let simd_s = settings_of(
            r##"{"accelerator":"simd","regions":[{"shape":"ellipse","x":0.5,"y":0.5,"width":0.5,"height":0.5,"rotation":25.0,"feather":3.0,"effect":"pixelate","block_size":4}]}"##,
        )
        .expect("simd settings");
        let cpu_s = settings_of(
            r##"{"accelerator":"cpu","regions":[{"shape":"ellipse","x":0.5,"y":0.5,"width":0.5,"height":0.5,"rotation":25.0,"feather":3.0,"effect":"pixelate","block_size":4}]}"##,
        )
        .expect("cpu settings");
        let gpu_s = settings_of(
            r##"{"accelerator":"gpu","regions":[{"shape":"ellipse","x":0.5,"y":0.5,"width":0.5,"height":0.5,"rotation":25.0,"feather":3.0,"effect":"pixelate","block_size":4}]}"##,
        )
        .expect("gpu settings");
        let npu_s = settings_of(
            r##"{"accelerator":"npu","regions":[{"shape":"rectangle","x":0.5,"y":0.5,"width":0.6,"height":0.6,"effect":"blur","blur_radius":1.0}]}"##,
        )
        .expect("npu settings");

        let bad = settings_of(r#"{"accelerator":"quantum"}"#).expect_err("unknown accelerator");
        assert!(bad.contains("accelerator carries \"quantum\""), "{bad}");
        validate_defaults_str(r#"{"accelerator":"simd"}"#).expect("valid accelerator default");

        let (width, height) = (32usize, 24usize);
        let mut picture = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                picture.extend_from_slice(&[
                    ((x * 7 + y * 3) % 256) as u8,
                    ((y * 11 + x * 5) % 256) as u8,
                    ((x * 13 + 40) % 256) as u8,
                    255,
                ]);
            }
        }

        let expected_simd = disc_os_ffi::simd_kernels::privacy_vector_backend(true);
        let (out_auto, rep_auto) = run_frame(&picture, width, height, &auto_s, 0, 30.0, 2).unwrap();
        let (out_simd, rep_simd) = run_frame(&picture, width, height, &simd_s, 0, 30.0, 2).unwrap();
        let (out_cpu, rep_cpu) = run_frame(&picture, width, height, &cpu_s, 0, 30.0, 2).unwrap();
        let (out_gpu, rep_gpu) = run_frame(&picture, width, height, &gpu_s, 0, 30.0, 2).unwrap();
        let (out_npu, rep_npu) = run_frame(&picture, width, height, &npu_s, 0, 30.0, 2).unwrap();

        assert_eq!(
            out_simd, out_cpu,
            "SIMD and scalar outputs must match identically"
        );
        assert_eq!(out_auto, out_cpu);
        assert_eq!(out_gpu, out_cpu);
        assert_eq!(rep_simd.backend, expected_simd);
        assert_eq!(rep_simd.execution.selected, expected_simd);
        assert_eq!(rep_cpu.backend, "cpu_scalar");
        assert_eq!(rep_cpu.execution.selected, "cpu_scalar");
        assert_eq!(rep_cpu.execution.device_class, "cpu");
        assert!(!rep_cpu.fallback_used);
        assert!(!rep_simd.execution.cpu_isa.is_empty());

        // Under CPU-only / masked GPU environments, requesting GPU or NPU falls
        // back truthfully to deterministic multicore CPU SIMD with a recorded reason.
        if accelerators_disabled_by_env() {
            assert!(
                rep_gpu.fallback_used,
                "masked GPU request must record fallback"
            );
            assert_eq!(rep_gpu.execution.requested, "gpu");
            assert_eq!(rep_gpu.execution.selected, expected_simd);
            let (from, reason) = rep_gpu
                .execution
                .fallback
                .as_ref()
                .expect("GPU fallback reason");
            assert_eq!(from, "gpu");
            assert!(!reason.is_empty());

            assert!(
                rep_npu.fallback_used,
                "masked NPU request must record fallback"
            );
            let (from_npu, reason_npu) = rep_npu
                .execution
                .fallback
                .as_ref()
                .expect("NPU fallback reason");
            assert_eq!(from_npu, "npu");
            assert!(!reason_npu.is_empty());
        }
        assert_eq!(out_npu.len(), picture.len());

        // Verify 16-bit and HDR SIMD vs scalar equivalence as well.
        let policy = crate::memory_budget::shared_system_policy();
        let src16: Vec<Sample16> = (0..width * height)
            .map(|i| Sample16 {
                r: ((i * 257) % 65536) as u16,
                g: ((i * 521 + 17) % 65536) as u16,
                b: ((i * 733 + 91) % 65536) as u16,
                a: 0x9012,
            })
            .collect();
        let (o16_simd, r16_simd) = apply_frame_samples_with_policy(
            &src16, width, height, &simd_s, 0, 30.0, 2, 16, &policy,
        )
        .unwrap();
        let (o16_cpu, r16_cpu) =
            apply_frame_samples_with_policy(&src16, width, height, &cpu_s, 0, 30.0, 2, 16, &policy)
                .unwrap();
        assert_eq!(o16_simd.data, o16_cpu.data);
        assert_eq!(r16_simd.backend, expected_simd);
        assert_eq!(r16_cpu.backend, "cpu_scalar");

        let src_hdr: Vec<[f64; 3]> = (0..width * height)
            .map(|i| {
                [
                    1.5 + (i % 17) as f64 * 0.25,
                    0.4 + (i % 11) as f64 * 0.1,
                    3.2,
                ]
            })
            .collect();
        let (oh_simd, rh_simd) =
            apply_frame_hdr_with_policy(&src_hdr, width, height, &simd_s, 0, 30.0, 2, &policy)
                .unwrap();
        let (oh_cpu, rh_cpu) =
            apply_frame_hdr_with_policy(&src_hdr, width, height, &cpu_s, 0, 30.0, 2, &policy)
                .unwrap();
        for (a, b) in oh_simd.data.iter().zip(oh_cpu.data.iter()) {
            assert!((a[0] - b[0]).abs() <= 1e-12);
            assert!((a[1] - b[1]).abs() <= 1e-12);
            assert!((a[2] - b[2]).abs() <= 1e-12);
        }
        assert_eq!(rh_simd.backend, expected_simd);
        assert_eq!(rh_cpu.backend, "cpu_scalar");
        assert_eq!(rep_auto.execution.requested, "auto");
    }

    #[test]
    fn pure_rust_json_serialization_roundtrips_without_third_party_crates() {
        let settings = settings_of(
            r##"{"accelerator":"simd","regions":[{"shape":"rectangle","x":0.5,"y":0.5,"width":0.4,"height":0.4,"effect":"fill","color":"#123456"}]}"##,
        )
        .expect("settings");
        let picture = flat_picture(16, 16, 40);
        let (_, report) = run_frame(&picture, 16, 16, &settings, 0, 30.0, 2).expect("mask");

        let summary_text = settings.summary_json_string();
        let parsed_summary = parse_json(&summary_text).expect("summary JSON parses");
        let summary_list = json_as_array(&parsed_summary).expect("summary array");
        assert_eq!(summary_list.len(), 1);

        let report_text = report.to_json_string();
        let parsed_report = parse_json(&report_text).expect("report JSON parses");
        let obj = json_as_object(&parsed_report).expect("report object");
        assert_eq!(json_as_str(&obj["accelerator"]), Some("simd"));
        assert_eq!(json_as_str(&obj["backend"]), Some(report.backend));
        let exec = json_as_object(&obj["execution"]).expect("execution sub-object");
        assert_eq!(json_as_str(&exec["requested"]), Some("simd"));
        assert_eq!(json_as_str(&exec["selected"]), Some(report.backend));
    }

    #[test]
    fn yolo_mode_uses_all_available_cores_and_explicit_workers_are_never_clamped() {
        let cap = crate::memory_budget::MemoryCapacity::new(
            32 * 1024 * 1024 * 1024,
            16 * 1024 * 1024 * 1024,
            0,
            0,
            false,
        );
        let std_policy = BudgetPolicy::new(crate::memory_budget::ResourceMode::Standard, cap);
        let yolo_policy = BudgetPolicy::new(crate::memory_budget::ResourceMode::Yolo, cap);
        let host_cores = yolo_policy.runtime_limits().cpu_cores.max(1);
        assert_eq!(effective_workers(0, &yolo_policy), host_cores);
        assert_eq!(effective_workers(32, &std_policy), 32);
        assert_eq!(effective_workers(32, &yolo_policy), 32);
    }

    #[test]
    fn sixteen_bit_samples_preserve_full_precision_through_pixelate_blur_and_fill() {
        let policy = crate::memory_budget::shared_system_policy();
        let (width, height) = (16usize, 16usize);
        let mut source = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                source.push(Sample16 {
                    r: 0x1200 + (x as u16) * 3,
                    g: 0x3400 + (y as u16) * 5,
                    b: 0x5678,
                    a: 0x8045,
                });
            }
        }
        let settings = settings_of(
            r#"{"regions":[{"shape":"rectangle","x":0.5,"y":0.5,"width":0.5,"height":0.5,"effect":"pixelate","block_size":4}]}"#,
        )
        .expect("settings");
        let (out, report) = apply_frame_samples_with_policy(
            &source, width, height, &settings, 0, 30.0, 2, 16, &policy,
        )
        .expect("16-bit mask");
        assert_eq!(report.bit_depth, 16);
        assert_eq!(report.precision, "u16");
        // Unmasked corner preserves exact low-byte 16-bit precision & alpha.
        assert_eq!(out.data[0], source[0]);
        // Masked interior averages in 16-bit and keeps exact 16-bit alpha 0x8045.
        let center = out.data[8 * width + 8];
        assert_eq!(center.a, 0x8045);
        assert_eq!(center.b, 0x5678);
        assert_ne!(center.r & 0x00ff, center.r >> 8);
    }

    #[test]
    fn linear_hdr_frame_preserves_values_above_one_without_clipping() {
        let policy = crate::memory_budget::shared_system_policy();
        let (width, height) = (8usize, 8usize);
        let mut source = vec![[12.5f64, 4.25, 0.75]; width * height];
        for x in 0..width {
            source[4 * width + x] = [20.0, 8.0, 2.0];
        }
        let settings = settings_of(
            r#"{"regions":[{"shape":"rectangle","x":0.5,"y":0.5,"width":0.5,"height":0.5,"effect":"blur","blur_radius":2.0}]}"#,
        )
        .expect("settings");
        let (out, report) =
            apply_frame_hdr_with_policy(&source, width, height, &settings, 0, 30.0, 2, &policy)
                .expect("hdr blur");
        assert_eq!(report.bit_depth, 32);
        assert_eq!(report.precision, "f64_hdr");
        assert!((out.data[0][0] - 12.5).abs() < 1e-9);
        assert!(out.data[4 * width + 4][0] > 12.5 && out.data[4 * width + 4][0] < 20.0);
    }

    #[test]
    fn memory_budget_refuses_oversized_frame_and_blur_scratch_before_allocation() {
        let _lock = crate::overrides::test_env_lock();
        let resident_system = {
            let guard = crate::memory_budget::shared_ledger()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.status().resident_system
        };
        let baseline =
            resident_system.saturating_add(crate::memory_budget::shared_dispatch_host_bytes());
        // Give 2 MiB of headroom (far above any tiny sibling test, smaller than 4 MiB
        // output or 1 MiB output + 1.5 MiB blur scratch).
        let headroom = 2 * 1024 * 1024u64;
        let ceiling_target = baseline.saturating_add(headroom);
        let total = ceiling_target.saturating_mul(2);
        let tight_cap = crate::memory_budget::MemoryCapacity::new(total, total, 0, 0, false);
        let tight_policy =
            BudgetPolicy::new(crate::memory_budget::ResourceMode::Standard, tight_cap);
        let settings = settings_of(
            r#"{"regions":[{"x":0.5,"y":0.5,"width":0.5,"height":0.5,"effect":"blur","blur_radius":4.0}]}"#,
        )
        .expect("settings");

        // 1024x1024 RGBA8 output alone is 4 MiB > 2 MiB headroom.
        let big = flat_picture(1024, 1024, 100);
        let err = apply_frame_with_policy(&big, 1024, 1024, &settings, 0, 30.0, 2, &tight_policy)
            .err()
            .expect("tight budget must refuse before allocating output/blur buffers");
        assert!(
            err.to_ascii_lowercase().contains("budget")
                || err.to_ascii_lowercase().contains("memory")
                || err.to_ascii_lowercase().contains("limit")
                || err.to_ascii_lowercase().contains("ceiling")
                || err.to_ascii_lowercase().contains("standard"),
            "unexpected budget refusal: {err}"
        );
        drop(big);

        // 512x512 RGBA8 output is 1 MiB (fits in 2 MiB), but horizontal + vertical
        // blur scratch planes add 1.5 MiB (total 2.5 MiB > 2 MiB) and must be refused.
        let medium = flat_picture(512, 512, 100);
        let blur_err =
            apply_frame_with_policy(&medium, 512, 512, &settings, 0, 30.0, 1, &tight_policy)
                .err()
                .expect("blur scratch planes must be counted against memory budget");
        assert!(
            blur_err.contains("blur"),
            "refusal should identify blur plane allocation: {blur_err}"
        );
    }

    #[test]
    fn still_header_probe_reads_dimensions_without_decoding() {
        let ppm8 = b"P6\n32 24\n255\n";
        let h8 = probe_still_header(ppm8).expect("ppm8 header");
        assert_eq!(
            (h8.width, h8.height, h8.depth, h8.is_hdr),
            (32, 24, 8, false)
        );

        let ppm16 = b"P6\n40 30\n65535\n";
        let h16 = probe_still_header(ppm16).expect("ppm16 header");
        assert_eq!(
            (h16.width, h16.height, h16.depth, h16.is_hdr),
            (40, 30, 16, false)
        );

        let hdr = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 12 +X 20\n";
        let hhdr = probe_still_header(hdr).expect("hdr header");
        assert_eq!(
            (hhdr.width, hhdr.height, hhdr.depth, hhdr.is_hdr),
            (20, 12, 32, true)
        );
        assert_eq!(h8.decoded_frame_bytes().unwrap(), 32 * 24 * 3 * 2);
        let rgba_hdr = StillHeader {
            width: 32,
            height: 24,
            depth: 16,
            has_alpha: true,
            is_hdr: false,
        };
        assert_eq!(rgba_hdr.decoded_frame_bytes().unwrap(), 32 * 24 * 4 * 2);
    }

    #[test]
    fn still_header_file_probe_handles_headers_larger_than_64kib() {
        let dir = std::env::temp_dir().join(format!("privacy-large-header-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        // Radiance HDR with >70 KiB of ASCII header comments before resolution line.
        let mut hdr_bytes = Vec::from(&b"#?RADIANCE\n"[..]);
        let comment = format!("# {}\n", "a".repeat(100));
        for _ in 0..720 {
            hdr_bytes.extend_from_slice(comment.as_bytes());
        }
        hdr_bytes.extend_from_slice(b"FORMAT=32-bit_rle_rgbe\n\n-Y 18 +X 26\n");
        let hdr_path = dir.join("large_header.hdr");
        std::fs::write(&hdr_path, &hdr_bytes).expect("write hdr");
        let probed_hdr = probe_still_file_header(&hdr_path).expect("probe large hdr");
        assert_eq!(
            (probed_hdr.width, probed_hdr.height, probed_hdr.is_hdr),
            (26, 18, true)
        );
        let mem_hdr = probe_still_header(&hdr_bytes).expect("probe large hdr bytes");
        assert_eq!(mem_hdr, probed_hdr);

        // Netpbm P6 PPM with >70 KiB of `#` comment lines before dimensions.
        let mut ppm_bytes = Vec::from(&b"P6\n"[..]);
        for _ in 0..720 {
            ppm_bytes.extend_from_slice(comment.as_bytes());
        }
        ppm_bytes.extend_from_slice(b"14 10\n255\n");
        let ppm_path = dir.join("large_header.ppm");
        std::fs::write(&ppm_path, &ppm_bytes).expect("write ppm");
        let probed_ppm = probe_still_file_header(&ppm_path).expect("probe large ppm");
        assert_eq!(
            (probed_ppm.width, probed_ppm.height, probed_ppm.depth),
            (14, 10, 8)
        );

        // JPEG with two 40 KiB APP1 metadata segments (>80 KiB total) before SOF0.
        let mut jpg_bytes = vec![0xFF, 0xD8];
        for _ in 0..2 {
            jpg_bytes.extend_from_slice(&[0xFF, 0xE1]);
            let seg_len: u16 = 40_002;
            jpg_bytes.extend_from_slice(&seg_len.to_be_bytes());
            jpg_bytes.resize(jpg_bytes.len() + 40_000, 0x42);
        }
        // SOF0 marker: length=11 (2 + 1 precision + 2 height + 2 width + 4 components).
        jpg_bytes.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x20, 0x00, 0x30, 0x01, 0x01, 0x11, 0x00,
        ]);
        let jpg_path = dir.join("large_meta.jpg");
        std::fs::write(&jpg_path, &jpg_bytes).expect("write jpg");
        let probed_jpg = probe_still_file_header(&jpg_path).expect("probe large jpg");
        assert_eq!((probed_jpg.width, probed_jpg.height), (48, 32));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn placed_coverage_matches_simd_span_and_drives_scalar_path() {
        let settings = settings_of(
            r##"{"accelerator":"cpu","regions":[
                {"shape":"rectangle","x":0.4,"y":0.5,"width":0.35,"height":0.3,"rotation":27.5,"feather":3.5,"effect":"fill","color":"#22aa66"},
                {"shape":"ellipse","x":0.65,"y":0.45,"width":0.3,"height":0.4,"rotation":-15.0,"feather":2.5,"invert":true,"effect":"fill","color":"#cc4422"}
            ]}"##,
        )
        .expect("settings");
        let (width, height) = (40usize, 32usize);
        let placed = settings.placed(0, 30.0, width, height);
        assert_eq!(placed.len(), 2);

        // Verify Placed::coverage agrees with the SIMD span kernel at every pixel.
        for region in &placed {
            let kernel = region.to_kernel();
            for y in 0..height {
                let mut r_simd = vec![0.0f64; width];
                let mut g_simd = vec![0.0f64; width];
                let mut b_simd = vec![0.0f64; width];
                let eff_r = vec![100.0f64; width];
                let eff_g = vec![100.0f64; width];
                let eff_b = vec![100.0f64; width];
                let mut cov = vec![0u8; width];
                disc_os_ffi::simd_kernels::privacy_blend_span_f64(
                    &mut r_simd,
                    &mut g_simd,
                    &mut b_simd,
                    &eff_r,
                    &eff_g,
                    &eff_b,
                    &mut cov,
                    0,
                    y,
                    &kernel,
                    true,
                );
                for x in 0..width {
                    let expected = region.coverage(x, y);
                    assert!(
                        (r_simd[x] / 100.0 - expected).abs() <= 1e-12,
                        "coverage mismatch at ({x},{y}): simd={} coverage={expected}",
                        r_simd[x] / 100.0
                    );
                    assert_eq!(cov[x], u8::from(expected > 0.0));
                }
            }
        }

        // Verify full frame scalar (via Placed::coverage) and SIMD produce identical bytes.
        let mut simd_settings = settings.clone();
        simd_settings.accelerator = AcceleratorMode::Simd;
        let picture = flat_picture(width, height, 60);
        let (out_cpu, rep_cpu) = run_frame(&picture, width, height, &settings, 0, 30.0, 2).unwrap();
        let (out_simd, rep_simd) =
            run_frame(&picture, width, height, &simd_settings, 0, 30.0, 2).unwrap();
        assert_eq!(rep_cpu.backend, "cpu_scalar");
        assert_eq!(out_cpu, out_simd);
        assert_eq!(rep_cpu.masked_pixels, rep_simd.masked_pixels);
    }

    #[test]
    fn settings_registry_privacy_label_has_no_duplicate_field_words() {
        let (_, label, _) = crate::settings_registry::OPERATIONS
            .iter()
            .find(|(key, _, _)| *key == "privacy_pixelation")
            .expect("privacy_pixelation entry in settings_registry::OPERATIONS");
        let lower = label.to_ascii_lowercase();
        let words: Vec<&str> = lower
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .filter(|w| !w.is_empty())
            .collect();
        for field in [
            "invert",
            "feather",
            "workers",
            "accelerator",
            "bitrate_kbps",
        ] {
            let count = words.iter().filter(|&&w| w == field).count();
            assert_eq!(
                count, 1,
                "field '{field}' should appear exactly once in settings label: {label}"
            );
        }
    }
}
