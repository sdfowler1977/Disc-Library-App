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
//! The work runs on the CPU across several workers. A frame is read once, the
//! blocks and the blurs it needs are prepared from that read, and the bands
//! of the frame are then composed in parallel, so the pixels a worker writes
//! are its own and no two workers write the same one.

use serde_json::{json, Value};
use std::collections::BTreeMap;

type R<T> = Result<T, String>;

/// The name the operation surface uses.
pub const OPERATION: &str = "privacy_pixelation";

/// The shapes a region can carry.
pub const SHAPES: &[&str] = &["rectangle", "ellipse"];

/// The effects a region can hide behind.
pub const EFFECTS: &[&str] = &["pixelate", "blur", "fill"];

/// The fields one privacy request carries.
pub const REQUEST_FIELDS: &[&str] = &[
    "source",
    "output",
    "regions",
    "invert",
    "feather",
    "workers",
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
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            regions: Vec::new(),
            invert: false,
            feather: 0.0,
            workers: 0,
        }
    }
}

impl Settings {
    /// Read the whole control set from one operation request. A field the
    /// request leaves out keeps the product default for it.
    pub fn from_json(request: &Value) -> R<Self> {
        if !request.is_object() {
            return Err("The privacy request must be a JSON object".into());
        }
        let mut settings = Settings::default();
        if let Some(value) = request.get("invert") {
            settings.invert = value
                .as_bool()
                .ok_or_else(|| format!("invert must be true or false, got {value}"))?;
        }
        settings.feather = number_field(request, "feather", settings.feather)?;
        if let Some(value) = request.get("workers") {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("workers must be a whole number, got {value}"))?;
            settings.workers = usize::try_from(number)
                .map_err(|_| format!("workers carries {number}, which is out of range"))?;
        }
        match request.get("regions") {
            None | Some(Value::Null) => {}
            Some(value) => {
                let list = value
                    .as_array()
                    .ok_or_else(|| format!("regions must be a list, got {value}"))?;
                for (index, entry) in list.iter().enumerate() {
                    settings
                        .regions
                        .push(Region::from_json(entry, index, &settings)?);
                }
            }
        }
        settings.validate()?;
        Ok(settings)
    }

    /// Whether the control set is within the range the engine can work with.
    pub fn validate(&self) -> R<()> {
        if !(0.0..=512.0).contains(&self.feather) {
            return Err(format!(
                "feather carries {}, which is outside the pixels of 0 to 512",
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
    pub fn placed(
        &self,
        frame: u64,
        fps: f64,
        width: usize,
        height: usize,
    ) -> Vec<Placed> {
        self.regions
            .iter()
            .filter(|region| region.active_at(frame, fps))
            .map(|region| region.placed(frame, width, height))
            .collect()
    }

    /// What every region of the control set hides, for the receipt of the
    /// operation.
    pub fn summary(&self) -> Value {
        Value::Array(
            self.regions
                .iter()
                .enumerate()
                .map(|(index, region)| {
                    json!({
                        "index": index,
                        "shape": region.shape.key(),
                        "effect": region.effect.key(),
                        "invert": region.invert,
                        "keyframes": region.keyframes.len(),
                        "start_frame": region.start_frame,
                        "end_frame": region.end_frame,
                        "start_seconds": region.start_seconds,
                        "end_seconds": region.end_seconds,
                    })
                })
                .collect(),
        )
    }
}

impl Region {
    /// Read one region out of a request.
    pub fn from_json(value: &Value, index: usize, settings: &Settings) -> R<Self> {
        let fields = value
            .as_object()
            .ok_or_else(|| format!("region {index} must be a JSON object, got {value}"))?;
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
            let text = value
                .as_str()
                .ok_or_else(|| format!("region {index} shape must be text, got {value}"))?;
            region.shape = Shape::parse(text)?;
        }
        if let Some(value) = fields.get("effect") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("region {index} effect must be text, got {value}"))?;
            region.effect = EffectKind::parse(text)?;
        }
        region.x = number_field(value, "x", region.x)?;
        region.y = number_field(value, "y", region.y)?;
        region.width = number_field(value, "width", region.width)?;
        region.height = number_field(value, "height", region.height)?;
        region.rotation = number_field(value, "rotation", region.rotation)?;
        region.feather = number_field(value, "feather", region.feather)?;
        region.blur_radius = number_field(value, "blur_radius", region.blur_radius)?;
        if let Some(value) = fields.get("block_size") {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("region {index} block_size must be a whole number, got {value}"))?;
            region.block_size = u32::try_from(number)
                .map_err(|_| format!("region {index} block_size carries {number}, which is out of range"))?;
        }
        if let Some(value) = fields.get("color").or_else(|| fields.get("colour")) {
            let text = value
                .as_str()
                .ok_or_else(|| format!("region {index} color must be text, got {value}"))?;
            region.colour = parse_colour(text)?;
        }
        if let Some(value) = fields.get("invert") {
            region.invert = value
                .as_bool()
                .ok_or_else(|| format!("region {index} invert must be true or false, got {value}"))?;
        }
        region.start_frame = frame_field(value, "start_frame")?;
        region.end_frame = frame_field(value, "end_frame")?;
        region.start_seconds = seconds_field(value, "start_seconds")?;
        region.end_seconds = seconds_field(value, "end_seconds")?;
        match fields.get("keyframes") {
            None | Some(Value::Null) => {}
            Some(value) => {
                let list = value
                    .as_array()
                    .ok_or_else(|| format!("region {index} keyframes must be a list, got {value}"))?;
                let mut keyframes = Vec::with_capacity(list.len());
                for entry in list {
                    keyframes.push(Keyframe::from_json(entry, index)?);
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
        if !self.rotation.is_finite() || !(-360.0..=360.0).contains(&self.rotation) {
            return Err(format!(
                "region {index} rotation carries {}, which is outside the degrees of -360 to 360",
                self.rotation
            ));
        }
        if !(0.0..=512.0).contains(&self.feather) {
            return Err(format!(
                "region {index} feather carries {}, which is outside the pixels of 0 to 512",
                self.feather
            ));
        }
        if self.block_size == 0 {
            return Err(format!("region {index} block_size must be at least 1 pixel"));
        }
        if self.block_size > 4096 {
            return Err(format!(
                "region {index} block_size carries {}, which is out of range",
                self.block_size
            ));
        }
        if !(0.0..=512.0).contains(&self.blur_radius) {
            return Err(format!(
                "region {index} blur_radius carries {}, which is outside the pixels of 0 to 512",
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
        track.blur_radius = blend(lower.blur_radius, upper.blur_radius, ratio, base.blur_radius);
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
    pub fn from_json(value: &Value, index: usize) -> R<Self> {
        let fields = value
            .as_object()
            .ok_or_else(|| format!("region {index} keyframe must be a JSON object, got {value}"))?;
        for key in fields.keys() {
            if !KEYFRAME_FIELDS.contains(&key.as_str()) {
                return Err(format!("Unknown {OPERATION} keyframe field '{key}'"));
            }
        }
        let frame = fields
            .get("frame")
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("region {index} keyframe carries no frame number"))?;
        let mut key = Keyframe {
            frame,
            ..Keyframe::default()
        };
        key.x = optional_number(value, "x")?;
        key.y = optional_number(value, "y")?;
        key.width = optional_number(value, "width")?;
        key.height = optional_number(value, "height")?;
        key.rotation = optional_number(value, "rotation")?;
        key.feather = optional_number(value, "feather")?;
        key.block_size = optional_number(value, "block_size")?;
        key.blur_radius = optional_number(value, "blur_radius")?;
        if let Some(value) = fields.get("color").or_else(|| fields.get("colour")) {
            let text = value
                .as_str()
                .ok_or_else(|| format!("region {index} keyframe color must be text, got {value}"))?;
            let colour = parse_colour(text)?;
            key.colour = Some([
                f64::from(colour[0]),
                f64::from(colour[1]),
                f64::from(colour[2]),
            ]);
        }
        if let Some(value) = fields.get("effect") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("region {index} keyframe effect must be text, got {value}"))?;
            key.effect = Some(EffectKind::parse(text)?);
        }
        Ok(key)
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
    /// The share of the pixel at the given place the region covers.
    ///
    /// The distance to the edge of the shape is negative inside the shape and
    /// positive outside it. The feather softens the edge over that many
    /// pixels, and an inverted region covers the other side of the edge.
    pub fn coverage(&self, x: usize, y: usize) -> f64 {
        let dx = x as f64 + 0.5 - self.cx;
        let dy = y as f64 + 0.5 - self.cy;
        let (sine, cosine) = self.rotation.sin_cos();
        let rx = dx * cosine + dy * sine;
        let ry = -dx * sine + dy * cosine;
        let distance = match self.shape {
            Shape::Rectangle => (rx.abs() - self.half_width).max(ry.abs() - self.half_height),
            Shape::Ellipse => {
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
        share.clamp(0.0, 1.0)
    }
}

/// What one pass over the frames measured.
#[derive(Clone, Copy, Debug, Default)]
pub struct Report {
    /// The pixels the engine read.
    pub pixels: u64,
    /// The pixels a region covered.
    pub masked_pixels: u64,
    /// The regions the request carried.
    pub regions: usize,
    /// The regions that stood on the frames.
    pub active_regions: usize,
    /// The workers the engine ran on.
    pub workers: usize,
}

impl Report {
    /// Write the measurement into the receipt of the operation.
    pub fn to_json(&self) -> Value {
        json!({
            "pixels": self.pixels,
            "masked_pixels": self.masked_pixels,
            "regions": self.regions,
            "active_regions": self.active_regions,
            "workers": self.workers,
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

/// Read a number a request may leave out.
fn optional_number(request: &Value, key: &str) -> R<Option<f64>> {
    match request.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .filter(|number| number.is_finite())
            .map(Some)
            .ok_or_else(|| format!("{key} must be a number, got {value}")),
    }
}

/// Read a frame number a request may leave out.
fn frame_field(request: &Value, key: &str) -> R<Option<u64>> {
    match request.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("{key} must be a whole number, got {value}"))?;
            Ok(Some(number))
        }
    }
}

/// Read a number of seconds a request may leave out.
fn seconds_field(request: &Value, key: &str) -> R<Option<f64>> {
    match request.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let number = value
                .as_f64()
                .filter(|number| number.is_finite() && *number >= 0.0)
                .ok_or_else(|| format!("{key} must be a number of seconds, got {value}"))?;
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
pub fn validate_request_object(fields: &serde_json::Map<String, Value>) -> R<()> {
    for key in fields.keys() {
        if !REQUEST_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown {OPERATION} field '{key}'"));
        }
    }
    Ok(())
}

/// Validate persisted `privacy_pixelation` saved defaults before writing to or
/// reading from `studio.json`. Every control is checked so turning the masks
/// back on never uncovers invalid saved defaults.
pub fn validate_defaults(input: &Value) -> R<()> {
    let fields = input
        .as_object()
        .ok_or("The privacy defaults must be a JSON object")?;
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

/// How many bands a picture of `height` rows is worked in.
///
/// Zero selects the runtime setting, and then the policy default. A worker
/// count that is asked for is used as it stands: the bands a picture is split
/// into never outnumber its rows, so the work is simply shared out over the
/// workers that are left.
pub fn effective_workers(
    requested: usize,
    policy: &crate::memory_budget::BudgetPolicy,
) -> usize {
    if requested > 0 {
        return requested;
    }
    if let Some(count) = crate::memory_budget::shared_parallel_encodes() {
        if count > 0 {
            return count;
        }
    }
    crate::memory_budget::auto_parallel_encodes(policy.mode, policy.runtime_limits().cpu_cores)
}

/// The colours of the blocks of a frame, one colour for every block of the
/// grid the blocks sit on.
struct BlockMap {
    /// The width and height of one block, in pixels.
    block: u32,
    /// The number of blocks across the frame.
    cols: usize,
    /// The colour of every block, in reading order.
    colours: Vec<[u8; 3]>,
}

/// The blurred colour of every pixel of a frame.
struct BlurPlane {
    /// The colour of every pixel, red, green and blue each.
    rgb: Vec<u8>,
}

/// The bands a frame of `height` rows is worked in.
///
/// Zero selects the policy default. Each band needs at least one row.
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

/// The colour of every block of the frame, read from the picture itself.
fn block_map(source: &[u8], width: usize, height: usize, block: u32, workers: usize) -> BlockMap {
    let block = block.max(1);
    let cols = width.div_ceil(block as usize);
    let rows = height.div_ceil(block as usize);
    let mut colours = vec![[0u8; 3]; cols * rows];
    let mut rest: &mut [[u8; 3]] = &mut colours;
    std::thread::scope(|scope| {
        for (top, bottom) in band_ranges(rows, workers) {
            let (band, tail) = rest.split_at_mut((bottom - top) * cols);
            rest = tail;
            scope.spawn(move || {
                for (offset, slot) in band.iter_mut().enumerate() {
                    let row = top + offset / cols;
                    let col = offset % cols;
                    let y0 = row * block as usize;
                    let y1 = ((row + 1) * block as usize).min(height);
                    let x0 = col * block as usize;
                    let x1 = ((col + 1) * block as usize).min(width);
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
    BlockMap {
        block,
        cols,
        colours,
    }
}

/// The blurred colour of every pixel of the frame, read from the picture
/// itself.
fn blur_plane(source: &[u8], width: usize, height: usize, radius: f64, workers: usize) -> BlurPlane {
    let radius = radius.round().max(0.0) as usize;
    let stride = width * 3;
    let mut horizontal = vec![0u8; stride * height];
    let mut rgb = vec![0u8; stride * height];
    if radius == 0 {
        for index in 0..width * height {
            horizontal[index * 3..index * 3 + 3]
                .copy_from_slice(&source[index * 4..index * 4 + 3]);
        }
    } else {
        let mut rest: &mut [u8] = &mut horizontal;
        std::thread::scope(|scope| {
            for (top, bottom) in band_ranges(height, workers) {
                let (band, tail) = rest.split_at_mut((bottom - top) * stride);
                rest = tail;
                scope.spawn(move || {
                    for y in top..bottom {
                        for x in 0..width {
                            let mut totals = [0u64; 3];
                            let mut count = 0u64;
                            let first = x.saturating_sub(radius);
                            let last = (x + radius).min(width - 1);
                            for sx in first..=last {
                                let index = (y * width + sx) * 4;
                                totals[0] += u64::from(source[index]);
                                totals[1] += u64::from(source[index + 1]);
                                totals[2] += u64::from(source[index + 2]);
                                count += 1;
                            }
                            let target = (y * width + x) * 3;
                            for channel in 0..3 {
                                band[target - top * stride + channel] =
                                    (totals[channel] / count.max(1)) as u8;
                            }
                        }
                    }
                });
            }
        });
    }
    if radius == 0 {
        rgb.copy_from_slice(&horizontal);
    } else {
        let horizontal = &horizontal;
        let mut rest: &mut [u8] = &mut rgb;
        std::thread::scope(|scope| {
            for (top, bottom) in band_ranges(height, workers) {
                let (band, tail) = rest.split_at_mut((bottom - top) * stride);
                rest = tail;
                scope.spawn(move || {
                    for y in top..bottom {
                        let first = y.saturating_sub(radius);
                        let last = (y + radius).min(height - 1);
                        for x in 0..width {
                            let mut totals = [0u64; 3];
                            let mut count = 0u64;
                            for sy in first..=last {
                                let index = (sy * width + x) * 3;
                                totals[0] += u64::from(horizontal[index]);
                                totals[1] += u64::from(horizontal[index + 1]);
                                totals[2] += u64::from(horizontal[index + 2]);
                                count += 1;
                            }
                            let target = (y * width + x) * 3;
                            for channel in 0..3 {
                                band[target - top * stride + channel] =
                                    (totals[channel] / count.max(1)) as u8;
                            }
                        }
                    }
                });
            }
        });
    }
    BlurPlane { rgb }
}

/// Hide the regions of one frame.
///
/// The picture is read once. The blocks and the blurs the regions need are
/// prepared from that read, and the bands of the frame are then composed in
/// parallel. The alpha of the picture is carried through untouched.
pub fn apply_frame(
    source: &[u8],
    width: usize,
    height: usize,
    settings: &Settings,
    frame: u64,
    fps: f64,
    workers: usize,
) -> R<(Vec<u8>, Report)> {
    let count = width
        .checked_mul(height)
        .ok_or("Privacy pixelation picture dimensions overflow")?;
    let bytes = count
        .checked_mul(4)
        .ok_or("Privacy pixelation picture byte count overflows")?;
    if source.len() < bytes {
        return Err("Privacy pixelation needs a whole picture".into());
    }
    let workers = effective_workers(
        settings.workers.max(workers),
        &crate::memory_budget::shared_system_policy(),
    );
    let placed = settings.placed(frame, fps, width, height);
    let mut report = Report {
        pixels: count as u64,
        regions: settings.regions.len(),
        active_regions: placed.len(),
        workers,
        ..Report::default()
    };
    if placed.is_empty() {
        return Ok((source[..bytes].to_vec(), report));
    }

    // The blocks and the blurs the regions need are prepared once, so every
    // worker reads the same picture and no worker reads another worker's
    // work.
    let mut blocks: BTreeMap<u32, BlockMap> = BTreeMap::new();
    let mut blurs: BTreeMap<u64, BlurPlane> = BTreeMap::new();
    for region in &placed {
        match region.effect.kind {
            EffectKind::Pixelate => {
                blocks.entry(region.effect.block_size).or_insert_with(|| {
                    block_map(source, width, height, region.effect.block_size, workers)
                });
            }
            EffectKind::Blur => {
                let radius = region.effect.blur_radius.round().max(0.0) as u64;
                blurs.entry(radius).or_insert_with(|| {
                    blur_plane(source, width, height, region.effect.blur_radius, workers)
                });
            }
            EffectKind::Fill => {}
        }
    }

    let mut dest = source[..bytes].to_vec();
    let masked = std::sync::atomic::AtomicU64::new(0);
    let stride = width * 4;
    let placed = &placed;
    let blocks = &blocks;
    let blurs = &blurs;
    let masked = &masked;
    let mut rest: &mut [u8] = &mut dest;
    std::thread::scope(|scope| {
        for (top, bottom) in band_ranges(height, workers) {
            let (band, tail) = rest.split_at_mut((bottom - top) * stride);
            rest = tail;
            scope.spawn(move || {
                for y in top..bottom {
                    for x in 0..width {
                        let index = (y * width + x) * 4;
                        let mut colour = [
                            f64::from(source[index]),
                            f64::from(source[index + 1]),
                            f64::from(source[index + 2]),
                        ];
                        let mut covered = false;
                        for region in placed.iter() {
                            let share = region.coverage(x, y);
                            if share <= 0.0 {
                                continue;
                            }
                            covered = true;
                            let effect = match region.effect.kind {
                                EffectKind::Pixelate => {
                                    let map = &blocks[&region.effect.block_size];
                                    let column = (x / map.block as usize).min(map.cols - 1);
                                    let row = (y / map.block as usize).min(map.colours.len() / map.cols - 1);
                                    map.colours[row * map.cols + column]
                                }
                                EffectKind::Blur => {
                                    let radius = region.effect.blur_radius.round().max(0.0) as u64;
                                    let plane = &blurs[&radius];
                                    let at = (y * width + x) * 3;
                                    [
                                        plane.rgb[at],
                                        plane.rgb[at + 1],
                                        plane.rgb[at + 2],
                                    ]
                                }
                                EffectKind::Fill => region.effect.colour,
                            };
                            for channel in 0..3 {
                                colour[channel] +=
                                    (f64::from(effect[channel]) - colour[channel]) * share;
                            }
                        }
                        if covered {
                            masked.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        let at = index - top * stride;
                        band[at] = colour[0].round().clamp(0.0, 255.0) as u8;
                        band[at + 1] = colour[1].round().clamp(0.0, 255.0) as u8;
                        band[at + 2] = colour[2].round().clamp(0.0, 255.0) as u8;
                        band[at + 3] = source[index + 3];
                    }
                }
            });
        }
    });
    report.masked_pixels = masked.load(std::sync::atomic::Ordering::Relaxed);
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
    pub(crate) _lease: crate::memory_budget::DispatchLease,
}

/// Hide the regions of the first frame of a source and return the picture the
/// masks carry, for the live preview of the operation panel.
pub fn preview(request: &Value) -> R<Preview> {
    let settings = Settings::from_json(request)?;
    let source = request
        .get("source")
        .and_then(|value| value.as_str())
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("The privacy preview needs a source picture")?;
    let policy = crate::memory_budget::shared_system_policy();
    let decoded = crate::color_scopes::read_source(
        std::path::Path::new(source),
        crate::color_scopes::VideoSelection::Default,
        false,
    )?;
    let width = decoded.frame.width as usize;
    let height = decoded.frame.height as usize;
    let count = width
        .checked_mul(height)
        .ok_or("Privacy preview dimensions overflow")?;
    let rgba_bytes = count
        .checked_mul(4)
        .ok_or("Privacy preview byte count overflows")?;
    let lease = crate::memory_budget::reserve_dispatch(
        &policy,
        u64::try_from(rgba_bytes).map_err(|_| "Privacy preview byte count overflows")?,
        None,
    )
    .map_err(|err| format!("Privacy preview: {err}"))?;
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(rgba_bytes)
        .map_err(|e| format!("Privacy preview could not allocate the picture: {e}"))?;
    for index in 0..count {
        rgba.push((decoded.frame.red[index] >> 8) as u8);
        rgba.push((decoded.frame.green[index] >> 8) as u8);
        rgba.push((decoded.frame.blue[index] >> 8) as u8);
        rgba.push(
            decoded
                .frame
                .alpha
                .as_ref()
                .map_or(255, |plane| (plane[index] >> 8) as u8),
        );
    }
    let (masked, _) = apply_frame(
        &rgba,
        width,
        height,
        &settings,
        0,
        30.0,
        settings.workers,
    )?;
    Ok(Preview {
        width,
        height,
        rgba: masked,
        _lease: lease,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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

    /// The settings of one request, or the message the engine refused it with.
    fn settings_of(request: &Value) -> R<Settings> {
        Settings::from_json(request)
    }

    #[test]
    fn a_rectangle_covers_the_pixels_it_stands_on() {
        let settings = settings_of(&json!({
            "regions": [{
                "shape": "rectangle", "x": 0.5, "y": 0.5,
                "width": 0.4, "height": 0.4, "effect": "fill", "color": "#ff0000"
            }]
        }))
        .expect("settings");
        let (width, height) = (64usize, 48usize);
        let picture = flat_picture(width, height, 0);
        let (out, report) = apply_frame(&picture, width, height, &settings, 0, 30.0, 0).expect("mask");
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
        let rectangle = settings_of(&json!({
            "regions": [{"shape": "rectangle", "x": 0.5, "y": 0.5, "width": 0.4, "height": 0.4, "effect": "fill"}]
        }))
        .expect("settings");
        let ellipse = settings_of(&json!({
            "regions": [{"shape": "ellipse", "x": 0.5, "y": 0.5, "width": 0.4, "height": 0.4, "effect": "fill"}]
        }))
        .expect("settings");
        let (width, height) = (64usize, 48usize);
        let picture = flat_picture(width, height, 0);
        let (_, rectangle_report) =
            apply_frame(&picture, width, height, &rectangle, 0, 30.0, 0).expect("mask");
        let (_, ellipse_report) =
            apply_frame(&picture, width, height, &ellipse, 0, 30.0, 0).expect("mask");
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
        let hard = settings_of(&json!({
            "regions": [{"x": 0.5, "y": 0.5, "width": 0.4, "height": 0.4, "effect": "fill", "color": "#ff0000"}]
        }))
        .expect("settings");
        let soft = settings_of(&json!({
            "regions": [{"x": 0.5, "y": 0.5, "width": 0.4, "height": 0.4, "feather": 4.0, "effect": "fill", "color": "#ff0000"}]
        }))
        .expect("settings");
        let (width, height) = (64usize, 48usize);
        let picture = flat_picture(width, height, 0);
        let (hard_out, hard_report) =
            apply_frame(&picture, width, height, &hard, 0, 30.0, 0).expect("mask");
        let (soft_out, soft_report) =
            apply_frame(&picture, width, height, &soft, 0, 30.0, 0).expect("mask");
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
        let settings = settings_of(&json!({
            "regions": [{"x": 0.5, "y": 0.5, "width": 0.4, "height": 0.4, "effect": "fill", "color": "#ff0000"}],
            "invert": true
        }))
        .expect("settings");
        let (width, height) = (64usize, 48usize);
        let picture = flat_picture(width, height, 0);
        let (out, report) = apply_frame(&picture, width, height, &settings, 0, 30.0, 0).expect("mask");
        assert_eq!(report.masked_pixels, 3072 - 520);
        assert_eq!(red(&out, width, 31, 23), 0);
        assert_eq!(red(&out, width, 0, 0), 255);
    }

    #[test]
    fn a_keyframe_moves_the_region_between_its_points() {
        let settings = settings_of(&json!({
            "regions": [{
                "x": 0.25, "y": 0.5, "width": 0.2, "height": 0.2,
                "keyframes": [{"frame": 0, "x": 0.25}, {"frame": 10, "x": 0.75}]
            }]
        }))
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
        let settings = settings_of(&json!({
            "regions": [{
                "x": 0.5, "y": 0.5, "width": 0.4, "height": 0.4, "effect": "pixelate",
                "keyframes": [{"frame": 5, "effect": "fill", "color": "#00ff00"}]
            }]
        }))
        .expect("settings");
        let region = &settings.regions[0];
        assert_eq!(region.placed(4, 64, 48).effect.kind, EffectKind::Pixelate);
        assert_eq!(region.placed(5, 64, 48).effect.kind, EffectKind::Fill);
        assert_eq!(region.placed(9, 64, 48).effect.kind, EffectKind::Fill);
    }

    #[test]
    fn a_region_stands_only_inside_its_time_range() {
        let frames = settings_of(&json!({
            "regions": [{"x": 0.5, "y": 0.5, "width": 0.2, "height": 0.2, "start_frame": 2, "end_frame": 6}]
        }))
        .expect("settings");
        let region = &frames.regions[0];
        assert!(!region.active_at(1, 30.0));
        assert!(region.active_at(2, 30.0));
        assert!(region.active_at(5, 30.0));
        assert!(!region.active_at(6, 30.0));

        let seconds = settings_of(&json!({
            "regions": [{"x": 0.5, "y": 0.5, "width": 0.2, "height": 0.2, "start_seconds": 1.0, "end_seconds": 2.0}]
        }))
        .expect("settings");
        let region = &seconds.regions[0];
        assert!(!region.active_at(29, 30.0));
        assert!(region.active_at(30, 30.0));
        assert!(region.active_at(59, 30.0));
        assert!(!region.active_at(60, 30.0));
    }

    #[test]
    fn a_region_that_stands_on_no_frame_leaves_the_picture_alone() {
        let settings = settings_of(&json!({
            "regions": [{"x": 0.5, "y": 0.5, "width": 0.4, "height": 0.4, "effect": "fill", "color": "#ff0000", "start_frame": 4, "end_frame": 8}]
        }))
        .expect("settings");
        let (width, height) = (64usize, 48usize);
        let picture = flat_picture(width, height, 7);
        let (out, report) = apply_frame(&picture, width, height, &settings, 0, 30.0, 0).expect("mask");
        assert_eq!(report.masked_pixels, 0);
        assert_eq!(report.active_regions, 0);
        assert_eq!(out, picture);
    }

    #[test]
    fn the_workers_do_not_change_the_pixels() {
        let settings = settings_of(&json!({
            "regions": [{
                "x": 0.5, "y": 0.5, "width": 0.6, "height": 0.6,
                "effect": "pixelate", "block_size": 8
            }]
        }))
        .expect("settings");
        let (width, height) = (120usize, 90usize);
        let mut picture = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                picture.extend_from_slice(&[(x % 256) as u8, (y % 256) as u8, 40, 255]);
            }
        }
        let (single, single_report) =
            apply_frame(&picture, width, height, &settings, 0, 30.0, 1).expect("mask");
        let (many, many_report) =
            apply_frame(&picture, width, height, &settings, 0, 30.0, 8).expect("mask");
        assert_eq!(single, many);
        assert_eq!(single_report.masked_pixels, many_report.masked_pixels);
        assert_eq!(many_report.workers, 8);
    }

    #[test]
    fn the_alpha_of_the_picture_is_carried_through_untouched() {
        let settings = settings_of(&json!({
            "regions": [{"x": 0.5, "y": 0.5, "width": 0.6, "height": 0.6, "effect": "fill", "color": "#ff0000"}]
        }))
        .expect("settings");
        let (width, height) = (32usize, 32usize);
        let mut picture = flat_picture(width, height, 10);
        for index in 0..width * height {
            picture[index * 4 + 3] = (index % 256) as u8;
        }
        let (out, _) = apply_frame(&picture, width, height, &settings, 0, 30.0, 0).expect("mask");
        for index in 0..width * height {
            assert_eq!(out[index * 4 + 3], picture[index * 4 + 3]);
        }
    }

    #[test]
    fn a_pixelation_lays_down_the_colour_of_the_block_it_lands_on() {
        let settings = settings_of(&json!({
            "regions": [{"x": 0.25, "y": 0.5, "width": 0.5, "height": 1.0, "effect": "pixelate", "block_size": 16}]
        }))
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
        let (out, report) = apply_frame(&picture, width, height, &settings, 0, 30.0, 0).expect("mask");
        assert!(report.masked_pixels > 0);
        // The left half of the frame sits on one block of sixteen columns, so
        // every covered pixel carries the average of that block.
        assert_eq!(red(&out, width, 0, 0), 7);
        assert_eq!(red(&out, width, 15, 31), 7);
        assert_eq!(red(&out, width, 31, 0), 31);
    }

    #[test]
    fn a_blur_softens_the_edge_it_reaches() {
        let settings = settings_of(&json!({
            "regions": [{"x": 0.5, "y": 0.5, "width": 1.0, "height": 1.0, "effect": "blur", "blur_radius": 2.0}]
        }))
        .expect("settings");
        let (width, height) = (32usize, 32usize);
        let mut picture = flat_picture(width, height, 0);
        for y in 0..height {
            picture[(y * width + 16) * 4] = 255;
        }
        let (out, _) = apply_frame(&picture, width, height, &settings, 0, 30.0, 0).expect("mask");
        assert_eq!(red(&out, width, 14, 16), 51);
        assert_eq!(red(&out, width, 2, 16), 0);
    }

    #[test]
    fn a_turned_region_covers_a_different_set_of_pixels() {
        let straight = settings_of(&json!({
            "regions": [{"x": 0.5, "y": 0.5, "width": 0.4, "height": 0.4, "effect": "fill"}]
        }))
        .expect("settings");
        let turned = settings_of(&json!({
            "regions": [{"x": 0.5, "y": 0.5, "width": 0.4, "height": 0.4, "rotation": 45.0, "effect": "fill"}]
        }))
        .expect("settings");
        let (width, height) = (64usize, 64usize);
        let picture = flat_picture(width, height, 0);
        let (_, straight_report) =
            apply_frame(&picture, width, height, &straight, 0, 30.0, 0).expect("mask");
        let (turned_out, turned_report) =
            apply_frame(&picture, width, height, &turned, 0, 30.0, 0).expect("mask");
        assert_eq!(straight_report.masked_pixels, 26 * 26);
        assert_ne!(turned_report.masked_pixels, straight_report.masked_pixels);
        assert_eq!(red(&turned_out, width, 32, 32), 0);
    }

    #[test]
    fn a_request_with_an_unknown_field_is_refused() {
        let error = validate_request_object(&json!({"source": "a", "shade": 1}).as_object().unwrap().clone())
            .expect_err("the request carries a field the engine does not read");
        assert!(error.contains("Unknown privacy_pixelation field 'shade'"), "{error}");
    }

    #[test]
    fn a_region_with_an_unknown_field_is_refused() {
        let error = settings_of(&json!({"regions": [{"x": 0.5, "shade": 1}]}))
            .expect_err("the region carries a field the engine does not read");
        assert!(error.contains("Unknown privacy_pixelation region field 'shade'"), "{error}");
    }

    #[test]
    fn a_keyframe_with_an_unknown_field_is_refused() {
        let error = settings_of(&json!({"regions": [{"keyframes": [{"frame": 1, "shade": 2}]}]}))
            .expect_err("the keyframe carries a field the engine does not read");
        assert!(error.contains("Unknown privacy_pixelation keyframe field 'shade'"), "{error}");
    }

    #[test]
    fn a_region_outside_the_frame_is_refused() {
        let error = settings_of(&json!({"regions": [{"width": 1.5}]}))
            .expect_err("the region is wider than the frame");
        assert!(
            error.contains("region 0 width carries 1.5, which is outside the share of 0 to 1"),
            "{error}"
        );
        let error = settings_of(&json!({"regions": [{"x": 0.5, "start_frame": 4, "end_frame": 4}]}))
            .expect_err("the region ends where it starts");
        assert!(
            error.contains("region 0 ends on frame 4, which is not after its start of 4"),
            "{error}"
        );
        let error = settings_of(&json!({"regions": [{"effect": "smudge"}]}))
            .expect_err("the region names an effect the engine does not know");
        assert!(error.contains("effect carries \"smudge\""), "{error}");
        let error = settings_of(&json!({"regions": [{"shape": "triangle"}]}))
            .expect_err("the region names a shape the engine does not know");
        assert!(error.contains("shape carries \"triangle\""), "{error}");
        let error = settings_of(&json!({"regions": [{"color": "reddish"}]}))
            .expect_err("the region names a colour the engine cannot read");
        assert!(error.contains("is not a colour written as six hexadecimal digits"), "{error}");
    }

    #[test]
    fn the_saved_defaults_may_not_carry_the_source_or_the_output() {
        let error = validate_defaults(&json!({"source": "/tmp/a.ppm"}))
            .expect_err("the saved defaults carry a source");
        assert!(error.contains("Provide source with the operation"), "{error}");
        let error = validate_defaults(&json!({"output": "/tmp/b.ppm"}))
            .expect_err("the saved defaults carry an output");
        assert!(error.contains("Provide output with the operation"), "{error}");
        validate_defaults(&json!({"regions": [{"x": 0.5, "y": 0.5, "width": 0.2, "height": 0.2}]}))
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
        let settings = settings_of(&json!({
            "regions": [
                {"shape": "ellipse", "effect": "blur", "x": 0.5, "y": 0.5, "width": 0.2, "height": 0.2},
                {"shape": "rectangle", "effect": "fill", "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2}
            ]
        }))
        .expect("settings");
        let summary = settings.summary();
        let list = summary.as_array().expect("the receipt carries a list");
        assert_eq!(list.len(), 2);
        assert_eq!(list[0]["shape"], "ellipse");
        assert_eq!(list[0]["effect"], "blur");
        assert_eq!(list[1]["shape"], "rectangle");
        assert_eq!(list[1]["effect"], "fill");
    }
}
