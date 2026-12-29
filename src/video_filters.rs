//! The real-time video filter and keying chain: the picture operations a
//! live program runs on every frame it publishes.
//!
//! One chain holds any number of filters and runs them over a picture in the
//! order they are listed. The filters are:
//!
//! 1. *Chroma key* — drops the colours that sit on the key colour and fades
//!    the picture back in across the band beyond it, and takes back the
//!    colour that spilled into the keyed channel.
//! 2. *Luma key* — drops the picture whose brightness falls below the lower
//!    bound and fades it back in up to the upper bound.
//! 3. *Colour key* — drops the picture that sits on one colour, within a
//!    tolerance, and fades it back in beyond a soft band.
//! 4. *Crop and pad* — cuts a rectangle out of the picture and surrounds it
//!    with a border.
//! 5. *Sharpen* — lifts the edges of the picture with an unsharp mask.
//! 6. *Colour correction* — moves the brightness, the contrast, the tone
//!    curve, the colourfulness, the hue and the opacity of the picture.
//! 7. *Image mask* — lets a second picture drive the transparency of the
//!    frame, or blends that picture over it.
//! 8. *Scroll* — moves the picture across the frame, wrapping it around or
//!    filling the side that comes into view.
//!
//! # Precision
//!
//! The picture is held at 16-bit precision. Every sample of the chain is a
//! 16-bit value, and every stage of a filter rounds its result back to a
//! 16-bit sample, so a difference that no 8-bit picture could hold survives
//! the whole chain. The stages that can be exact are exact: the blur the
//! sharpen mask is taken from sums whole samples and divides by whole
//! counts, and the arithmetic that needs a fraction is carried at a wider
//! precision and rounded once per stage.
//!
//! # The chain
//!
//! The chain holds as many filters as the caller gives it. It states no
//! limit, and no filter count is checked, capped or counted against. Every
//! filter carries an enable flag, so a filter can be taken out of the chain
//! and put back without the chain being rebuilt, and every filter's settings
//! can be moved while the chain runs: a caller names the filter and the
//! setting, and the chain hands the value to that filter.
//!
//! # Purity
//!
//! The module holds no unsafe code, starts no program, depends on no crate
//! beyond the standard library, and reads no clock: the same picture and the
//! same chain always produce the same picture.

/// The result of an operation the module can refuse.
pub type R<T> = Result<T, String>;

use crate::chroma_key::{KeyColor, KeySpace, MattePreview, SpillMode};

// ---------------------------------------------------------------------------
// The samples
// ---------------------------------------------------------------------------

/// A colour whose three channels are held at 16-bit precision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rgb16 {
    /// The red channel.
    pub r: u16,
    /// The green channel.
    pub g: u16,
    /// The blue channel.
    pub b: u16,
}

impl Rgb16 {
    /// The colour of the given 8-bit triple.
    pub fn from_rgb8(pixel: [u8; 3]) -> Rgb16 {
        Rgb16 {
            r: u16::from(pixel[0]) * 257,
            g: u16::from(pixel[1]) * 257,
            b: u16::from(pixel[2]) * 257,
        }
    }

    /// The colour as an 8-bit triple.
    pub fn to_rgb8(self) -> [u8; 3] {
        [narrow(self.r), narrow(self.g), narrow(self.b)]
    }

    /// The colour of the given 16-bit triple.
    pub fn new(r: u16, g: u16, b: u16) -> Rgb16 {
        Rgb16 { r, g, b }
    }

    /// The channel that carries the colour the most, which is the channel a
    /// spill of the key colour lands in.
    pub fn dominant_channel(self) -> usize {
        let channels = [self.r, self.g, self.b];
        let mut best = 0;
        for (index, value) in channels.iter().enumerate() {
            if *value > channels[best] {
                best = index;
            }
        }
        best
    }
}

/// A pixel whose four channels are held at 16-bit precision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sample16 {
    /// The red channel.
    pub r: u16,
    /// The green channel.
    pub g: u16,
    /// The blue channel.
    pub b: u16,
    /// The alpha channel.
    pub a: u16,
}

impl Sample16 {
    /// The sample of the given colour at full opacity.
    pub fn opaque(colour: Rgb16) -> Sample16 {
        Sample16 {
            r: colour.r,
            g: colour.g,
            b: colour.b,
            a: 65535,
        }
    }

    /// The sample as an 8-bit quadruple.
    pub fn to_rgba8(self) -> [u8; 4] {
        [
            narrow(self.r),
            narrow(self.g),
            narrow(self.b),
            narrow(self.a),
        ]
    }
}

/// A picture whose samples are held at 16-bit precision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame16 {
    width: u32,
    height: u32,
    pixels: Vec<Sample16>,
}

impl Frame16 {
    /// A picture of the given size whose samples are all clear.
    pub fn new(width: u32, height: u32) -> R<Self> {
        if width == 0 || height == 0 {
            return Err("video_filters: a picture must carry at least one pixel".into());
        }
        let count = width as usize * height as usize;
        Ok(Self {
            width,
            height,
            pixels: vec![Sample16::default(); count],
        })
    }

    /// A picture of the given size filled with one colour at full opacity.
    pub fn solid(width: u32, height: u32, colour: Rgb16) -> R<Self> {
        let mut frame = Self::new(width, height)?;
        let sample = Sample16::opaque(colour);
        for pixel in frame.pixels.iter_mut() {
            *pixel = sample;
        }
        Ok(frame)
    }

    /// A picture built from 8-bit samples, four bytes per pixel in red,
    /// green, blue and alpha order.
    pub fn from_rgba8(width: u32, height: u32, bytes: &[u8]) -> R<Self> {
        if width == 0 || height == 0 {
            return Err("video_filters: a picture must carry at least one pixel".into());
        }
        let count = width as usize * height as usize;
        if bytes.len() != count * 4 {
            return Err(format!(
                "video_filters: the picture carries {} bytes, the {}x{} geometry needs {}",
                bytes.len(),
                width,
                height,
                count * 4
            ));
        }
        let mut pixels = Vec::with_capacity(count);
        for chunk in bytes.chunks_exact(4) {
            pixels.push(Sample16 {
                r: u16::from(chunk[0]) * 257,
                g: u16::from(chunk[1]) * 257,
                b: u16::from(chunk[2]) * 257,
                a: u16::from(chunk[3]) * 257,
            });
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// The picture as 8-bit samples, four bytes per pixel in red, green,
    /// blue and alpha order.
    pub fn to_rgba8(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.pixels.len() * 4);
        for pixel in &self.pixels {
            bytes.extend_from_slice(&pixel.to_rgba8());
        }
        bytes
    }

    /// The width of the picture in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The height of the picture in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The sample at the given place, or nothing when the place lies outside
    /// the picture.
    pub fn pixel(&self, x: u32, y: u32) -> Option<Sample16> {
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(self.pixels[(y as usize) * (self.width as usize) + x as usize])
    }

    /// Run the keying engine over the sample plane of this picture and report
    /// what it measured. The matte lands in the alpha channel of every sample.
    pub fn key_with(
        &mut self,
        settings: &crate::chroma_key::Settings,
    ) -> R<crate::chroma_key::KeyReport> {
        crate::chroma_key::try_key_samples(
            &mut self.pixels,
            self.width as usize,
            self.height as usize,
            settings,
        )
    }

    /// The sample at the given place, or an error when the place lies
    /// outside the picture.
    pub fn pixel_at(&self, x: u32, y: u32) -> R<Sample16> {
        self.pixel(x, y)
            .ok_or_else(|| "video_filters: the place lies outside the picture".to_string())
    }

    /// Puts a sample at the given place, or returns an error when the place
    /// lies outside the picture.
    pub fn set_pixel(&mut self, x: u32, y: u32, sample: Sample16) -> R<()> {
        if x >= self.width || y >= self.height {
            return Err("video_filters: the place lies outside the picture".into());
        }
        let index = (y as usize) * (self.width as usize) + x as usize;
        self.pixels[index] = sample;
        Ok(())
    }

    /// The samples of the picture in raster order.
    pub fn pixels(&self) -> &[Sample16] {
        &self.pixels
    }

    /// The samples of the picture in raster order, ready to be changed.
    pub fn pixels_mut(&mut self) -> &mut [Sample16] {
        &mut self.pixels
    }
}

// ---------------------------------------------------------------------------
// The geometry
// ---------------------------------------------------------------------------

/// A rectangle in picture pixels; the origin is the top-left corner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rect {
    /// The distance from the left edge of the picture.
    pub x: u32,
    /// The distance from the top edge of the picture.
    pub y: u32,
    /// The width of the rectangle in pixels.
    pub width: u32,
    /// The height of the rectangle in pixels.
    pub height: u32,
}

impl Rect {
    /// The rectangle at the given place with the given size.
    pub fn new(x: u32, y: u32, width: u32, height: u32) -> Rect {
        Rect {
            x,
            y,
            width,
            height,
        }
    }
}

/// The border a crop and pad adds around a picture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pad {
    /// The width of the border on the left.
    pub left: u32,
    /// The width of the border on the top.
    pub top: u32,
    /// The width of the border on the right.
    pub right: u32,
    /// The width of the border on the bottom.
    pub bottom: u32,
}

impl Pad {
    /// A border of the given width on every side.
    pub fn uniform(width: u32) -> Pad {
        Pad {
            left: width,
            top: width,
            right: width,
            bottom: width,
        }
    }
}

// ---------------------------------------------------------------------------
// The blends
// ---------------------------------------------------------------------------

/// The way a picture is combined with the picture below it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlendMode {
    /// The picture above replaces the picture below.
    Normal,
    /// The picture above multiplies the picture below.
    Multiply,
    /// The picture above screens over the picture below.
    Screen,
    /// The picture above multiplies the darker of the two and screens the
    /// lighter.
    Overlay,
    /// The darker of the two pictures.
    Darken,
    /// The lighter of the two pictures.
    Lighten,
    /// The sum of the two pictures.
    Add,
    /// The difference between the two pictures.
    Difference,
}

impl BlendMode {
    /// Every blend the module offers.
    pub const ALL: [BlendMode; 8] = [
        BlendMode::Normal,
        BlendMode::Multiply,
        BlendMode::Screen,
        BlendMode::Overlay,
        BlendMode::Darken,
        BlendMode::Lighten,
        BlendMode::Add,
        BlendMode::Difference,
    ];

    /// The name the blend is stored under.
    pub fn name(self) -> &'static str {
        match self {
            BlendMode::Normal => "normal",
            BlendMode::Multiply => "multiply",
            BlendMode::Screen => "screen",
            BlendMode::Overlay => "overlay",
            BlendMode::Darken => "darken",
            BlendMode::Lighten => "lighten",
            BlendMode::Add => "add",
            BlendMode::Difference => "difference",
        }
    }

    /// The name the blend is shown under.
    pub fn label(self) -> &'static str {
        match self {
            BlendMode::Normal => "Normal",
            BlendMode::Multiply => "Multiply",
            BlendMode::Screen => "Screen",
            BlendMode::Overlay => "Overlay",
            BlendMode::Darken => "Darken",
            BlendMode::Lighten => "Lighten",
            BlendMode::Add => "Add",
            BlendMode::Difference => "Difference",
        }
    }

    /// The blend a name stands for.
    pub fn parse(name: &str) -> Option<BlendMode> {
        match name.trim().to_ascii_lowercase().as_str() {
            "normal" => Some(BlendMode::Normal),
            "multiply" => Some(BlendMode::Multiply),
            "screen" => Some(BlendMode::Screen),
            "overlay" => Some(BlendMode::Overlay),
            "darken" => Some(BlendMode::Darken),
            "lighten" => Some(BlendMode::Lighten),
            "add" => Some(BlendMode::Add),
            "difference" => Some(BlendMode::Difference),
            _ => None,
        }
    }
}

/// The way a picture that an image mask carries is used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskMode {
    /// The brightness of the picture drives the transparency of the frame.
    Mask,
    /// The picture is blended over the frame.
    Blend,
}

impl MaskMode {
    /// Every way the module offers.
    pub const ALL: [MaskMode; 2] = [MaskMode::Mask, MaskMode::Blend];

    /// The name the mode is stored under.
    pub fn name(self) -> &'static str {
        match self {
            MaskMode::Mask => "mask",
            MaskMode::Blend => "blend",
        }
    }

    /// The name the mode is shown under.
    pub fn label(self) -> &'static str {
        match self {
            MaskMode::Mask => "Mask",
            MaskMode::Blend => "Blend",
        }
    }
}

// ---------------------------------------------------------------------------
// The settings
// ---------------------------------------------------------------------------

/// A setting of a filter, named so that a control can address it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parameter {
    /// How close a colour must sit to the key colour to be dropped.
    Similarity,
    /// The width of the band beyond the key colour in which the picture
    /// fades back in.
    Smoothness,
    /// The share of the key colour's spill that is taken back.
    Spill,
    /// The brightness below which the luma key drops the picture.
    LumaLow,
    /// The brightness above which the luma key keeps the picture whole.
    LumaHigh,
    /// The colour distance within which the colour key drops a pixel.
    Tolerance,
    /// The width of the band beyond the tolerance in which the picture fades
    /// back in.
    Softness,
    /// The share of the edge that the sharpen mask adds back.
    Amount,
    /// The radius of the blur the sharpen mask is taken from, in pixels.
    Radius,
    /// The size of the edge below which nothing is sharpened.
    Threshold,
    /// The exponent of the tone curve.
    Gamma,
    /// The contrast around the middle grey.
    Contrast,
    /// The brightness added to every channel.
    Brightness,
    /// The colourfulness of the picture.
    Saturation,
    /// The rotation of the hue, in degrees.
    Hue,
    /// The opacity of the picture.
    Opacity,
    /// The brightness below which the mask is empty.
    Floor,
    /// The brightness above which the mask is full.
    Ceiling,
    /// The distance from the left edge of the picture the crop starts at.
    CropLeft,
    /// The distance from the top edge of the picture the crop starts at.
    CropTop,
    /// The width of the crop, in pixels.
    CropWidth,
    /// The height of the crop, in pixels.
    CropHeight,
    /// The width of the border on the left, in pixels.
    PadLeft,
    /// The width of the border on the top, in pixels.
    PadTop,
    /// The width of the border on the right, in pixels.
    PadRight,
    /// The width of the border on the bottom, in pixels.
    PadBottom,
    /// The distance the picture moves to the right, in pixels.
    OffsetX,
    /// The distance the picture moves down, in pixels.
    OffsetY,
}

impl Parameter {
    /// Every setting the module offers.
    pub const ALL: [Parameter; 28] = [
        Parameter::Similarity,
        Parameter::Smoothness,
        Parameter::Spill,
        Parameter::LumaLow,
        Parameter::LumaHigh,
        Parameter::Tolerance,
        Parameter::Softness,
        Parameter::Amount,
        Parameter::Radius,
        Parameter::Threshold,
        Parameter::Gamma,
        Parameter::Contrast,
        Parameter::Brightness,
        Parameter::Saturation,
        Parameter::Hue,
        Parameter::Opacity,
        Parameter::Floor,
        Parameter::Ceiling,
        Parameter::CropLeft,
        Parameter::CropTop,
        Parameter::CropWidth,
        Parameter::CropHeight,
        Parameter::PadLeft,
        Parameter::PadTop,
        Parameter::PadRight,
        Parameter::PadBottom,
        Parameter::OffsetX,
        Parameter::OffsetY,
    ];

    /// The name the setting is stored under.
    pub fn name(self) -> &'static str {
        match self {
            Parameter::Similarity => "similarity",
            Parameter::Smoothness => "smoothness",
            Parameter::Spill => "spill",
            Parameter::LumaLow => "luma_low",
            Parameter::LumaHigh => "luma_high",
            Parameter::Tolerance => "tolerance",
            Parameter::Softness => "softness",
            Parameter::Amount => "amount",
            Parameter::Radius => "radius",
            Parameter::Threshold => "threshold",
            Parameter::Gamma => "gamma",
            Parameter::Contrast => "contrast",
            Parameter::Brightness => "brightness",
            Parameter::Saturation => "saturation",
            Parameter::Hue => "hue",
            Parameter::Opacity => "opacity",
            Parameter::Floor => "floor",
            Parameter::Ceiling => "ceiling",
            Parameter::CropLeft => "crop_left",
            Parameter::CropTop => "crop_top",
            Parameter::CropWidth => "crop_width",
            Parameter::CropHeight => "crop_height",
            Parameter::PadLeft => "pad_left",
            Parameter::PadTop => "pad_top",
            Parameter::PadRight => "pad_right",
            Parameter::PadBottom => "pad_bottom",
            Parameter::OffsetX => "offset_x",
            Parameter::OffsetY => "offset_y",
        }
    }

    /// The name the setting is shown under.
    pub fn label(self) -> &'static str {
        match self {
            Parameter::Similarity => "Similarity",
            Parameter::Smoothness => "Smoothness",
            Parameter::Spill => "Spill suppression",
            Parameter::LumaLow => "Lower brightness",
            Parameter::LumaHigh => "Upper brightness",
            Parameter::Tolerance => "Tolerance",
            Parameter::Softness => "Softness",
            Parameter::Amount => "Amount",
            Parameter::Radius => "Radius",
            Parameter::Threshold => "Threshold",
            Parameter::Gamma => "Gamma",
            Parameter::Contrast => "Contrast",
            Parameter::Brightness => "Brightness",
            Parameter::Saturation => "Saturation",
            Parameter::Hue => "Hue",
            Parameter::Opacity => "Opacity",
            Parameter::Floor => "Floor",
            Parameter::Ceiling => "Ceiling",
            Parameter::CropLeft => "Crop left",
            Parameter::CropTop => "Crop top",
            Parameter::CropWidth => "Crop width",
            Parameter::CropHeight => "Crop height",
            Parameter::PadLeft => "Pad left",
            Parameter::PadTop => "Pad top",
            Parameter::PadRight => "Pad right",
            Parameter::PadBottom => "Pad bottom",
            Parameter::OffsetX => "Offset X",
            Parameter::OffsetY => "Offset Y",
        }
    }

    /// The setting a name stands for.
    pub fn parse(name: &str) -> Option<Parameter> {
        Parameter::ALL
            .iter()
            .copied()
            .find(|parameter| parameter.name() == name.trim().to_ascii_lowercase())
    }
}

/// The settings of the chroma key.
#[derive(Clone, Debug, PartialEq)]
pub struct ChromaKeySettings {
    /// Whether the filter runs.
    pub enabled: bool,
    /// The colours that are dropped. A pixel is measured against every one of
    /// them and keyed by the nearest.
    pub keys: Vec<KeyColor>,
    /// How close a colour must sit to a key colour to be dropped, from 0
    /// to 1.
    pub similarity: f32,
    /// The width of the band beyond the key colour in which the picture fades
    /// back in, from 0 to 1.
    pub smoothness: f32,
    /// The share of the key colour's spill that is taken back, from 0 to 1.
    pub spill: f32,
    /// The colour space the key distance is measured in.
    pub space: KeySpace,
    /// Whether the matte is turned around before anything reads it.
    pub invert: bool,
    /// The matte level below which a pixel is forced fully keyed out.
    pub clip_black: f32,
    /// The matte level above which a pixel is forced fully kept.
    pub clip_white: f32,
    /// How much a dark pixel's matte is raised.
    pub shadow: f32,
    /// How much a bright pixel's matte is raised.
    pub highlight: f32,
    /// How many pixels the matte edge is eroded or dilated by.
    pub choke: f32,
    /// How many pixels the matte edge is blurred over.
    pub feather: f32,
    /// Which colour the spill suppression pulls out.
    pub spill_mode: SpillMode,
    /// How a keyed picture is presented.
    pub preview: MattePreview,
}

impl ChromaKeySettings {
    /// The settings this filter exposes.
    pub const PARAMETERS: [Parameter; 3] = [
        Parameter::Similarity,
        Parameter::Smoothness,
        Parameter::Spill,
    ];

    /// The settings of a chroma key that drops the given colour.
    pub fn new(key: Rgb16, similarity: f32, smoothness: f32, spill: f32) -> R<Self> {
        let [r, g, b] = key.to_rgb8();
        let settings = ChromaKeySettings {
            enabled: true,
            keys: vec![KeyColor { r, g, b }],
            similarity,
            smoothness,
            spill,
            space: KeySpace::Ycbcr,
            invert: false,
            clip_black: 0.0,
            clip_white: 1.0,
            shadow: 0.0,
            highlight: 0.0,
            choke: 0.0,
            feather: 0.0,
            spill_mode: SpillMode::Auto,
            preview: MattePreview::Keyed,
        };
        settings.validate()?;
        Ok(settings)
    }

    /// Whether the settings are within the range the filter can work with.
    pub fn validate(&self) -> R<()> {
        check_share("the similarity", self.similarity)?;
        check_share("the smoothness", self.smoothness)?;
        check_share("the spill", self.spill)?;
        check_share("the lower clip", self.clip_black)?;
        check_share("the upper clip", self.clip_white)?;
        check_share("the shadow", self.shadow)?;
        check_share("the highlight", self.highlight)?;
        for (name, value) in [("the choke", self.choke), ("the feather", self.feather)] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!(
                    "video_filters: {name} carries {value}, which is not a pixel count of \
                     zero or more"
                ));
            }
        }
        if self.keys.is_empty() {
            return Err("video_filters: the chroma key needs at least one key colour".into());
        }
        Ok(())
    }

    /// The same settings as the control set the keying engine reads.
    pub fn to_settings(&self) -> crate::chroma_key::Settings {
        crate::chroma_key::Settings {
            enabled: self.enabled,
            space: self.space,
            keys: self.keys.clone(),
            similarity: self.similarity,
            smoothness: self.smoothness,
            invert: self.invert,
            clip_black: self.clip_black,
            clip_white: self.clip_white,
            shadow: self.shadow,
            highlight: self.highlight,
            choke: self.choke,
            feather: self.feather,
            spill: crate::chroma_key::Spill {
                mode: self.spill_mode,
                strength: self.spill,
            },
            preview: self.preview,
            workers: 0,
        }
    }

    /// Moves one setting of the filter.
    pub fn set(&mut self, parameter: Parameter, value: f32) -> R<()> {
        match parameter {
            Parameter::Similarity => self.similarity = value,
            Parameter::Smoothness => self.smoothness = value,
            Parameter::Spill => self.spill = value,
            _ => return Err(missing("the chroma key", parameter)),
        }
        self.validate()
    }
}

/// The settings of the luma key.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LumaKeySettings {
    /// Whether the filter runs.
    pub enabled: bool,
    /// The brightness below which the picture is dropped, from 0 to 1.
    pub low: f32,
    /// The brightness above which the picture is kept whole, from 0 to 1.
    pub high: f32,
}

impl LumaKeySettings {
    /// The settings this filter exposes.
    pub const PARAMETERS: [Parameter; 2] = [Parameter::LumaLow, Parameter::LumaHigh];

    /// The settings of a luma key that keeps the band between the bounds.
    pub fn new(low: f32, high: f32) -> R<Self> {
        let settings = LumaKeySettings {
            enabled: true,
            low,
            high,
        };
        settings.validate()?;
        Ok(settings)
    }

    /// Whether the settings are within the range the filter can work with.
    pub fn validate(&self) -> R<()> {
        check_share("the lower brightness", self.low)?;
        check_share("the upper brightness", self.high)?;
        if self.low > self.high {
            return Err(
                "video_filters: the lower brightness must not sit above the upper brightness"
                    .into(),
            );
        }
        Ok(())
    }

    /// Moves one setting of the filter.
    pub fn set(&mut self, parameter: Parameter, value: f32) -> R<()> {
        match parameter {
            Parameter::LumaLow => self.low = value,
            Parameter::LumaHigh => self.high = value,
            _ => return Err(missing("the luma key", parameter)),
        }
        self.validate()
    }
}

/// The settings of the colour key.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorKeySettings {
    /// Whether the filter runs.
    pub enabled: bool,
    /// The colour that is dropped.
    pub key: Rgb16,
    /// The colour distance within which a pixel is dropped, from 0 to 1.
    pub tolerance: f32,
    /// The width of the band beyond the tolerance in which the picture fades
    /// back in, from 0 to 1.
    pub softness: f32,
}

impl ColorKeySettings {
    /// The settings this filter exposes.
    pub const PARAMETERS: [Parameter; 2] = [Parameter::Tolerance, Parameter::Softness];

    /// The settings of a colour key that drops the given colour.
    pub fn new(key: Rgb16, tolerance: f32, softness: f32) -> R<Self> {
        let settings = ColorKeySettings {
            enabled: true,
            key,
            tolerance,
            softness,
        };
        settings.validate()?;
        Ok(settings)
    }

    /// Whether the settings are within the range the filter can work with.
    pub fn validate(&self) -> R<()> {
        check_share("the tolerance", self.tolerance)?;
        check_share("the softness", self.softness)
    }

    /// Moves one setting of the filter.
    pub fn set(&mut self, parameter: Parameter, value: f32) -> R<()> {
        match parameter {
            Parameter::Tolerance => self.tolerance = value,
            Parameter::Softness => self.softness = value,
            _ => return Err(missing("the colour key", parameter)),
        }
        self.validate()
    }
}

/// The settings of the crop and pad.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CropPadSettings {
    /// Whether the filter runs.
    pub enabled: bool,
    /// The rectangle cut out of the picture; nothing is cut when there is
    /// none.
    pub crop: Option<Rect>,
    /// The border added around the picture; no border is added when there is
    /// none.
    pub pad: Option<Pad>,
    /// The colour the border is filled with, at full opacity.
    pub fill: Rgb16,
}

impl CropPadSettings {
    /// The settings this filter exposes.
    pub const PARAMETERS: [Parameter; 8] = [
        Parameter::CropLeft,
        Parameter::CropTop,
        Parameter::CropWidth,
        Parameter::CropHeight,
        Parameter::PadLeft,
        Parameter::PadTop,
        Parameter::PadRight,
        Parameter::PadBottom,
    ];

    /// The settings of a crop and pad.
    pub fn new(crop: Option<Rect>, pad: Option<Pad>, fill: Rgb16) -> R<Self> {
        let settings = CropPadSettings {
            enabled: true,
            crop,
            pad,
            fill,
        };
        settings.validate()?;
        Ok(settings)
    }

    /// Whether the settings are within the range the filter can work with.
    pub fn validate(&self) -> R<()> {
        if let Some(crop) = self.crop {
            if crop.width == 0 || crop.height == 0 {
                return Err("video_filters: the crop must cover at least one pixel".into());
            }
        }
        Ok(())
    }

    /// Moves one setting of the filter.
    pub fn set(&mut self, parameter: Parameter, value: f32) -> R<()> {
        let whole = whole_pixels(value)?;
        match parameter {
            Parameter::CropLeft => {
                let crop = self.crop.get_or_insert(Rect::default());
                crop.x = whole.max(0) as u32;
            }
            Parameter::CropTop => {
                let crop = self.crop.get_or_insert(Rect::default());
                crop.y = whole.max(0) as u32;
            }
            Parameter::CropWidth => {
                let crop = self.crop.get_or_insert(Rect::default());
                crop.width = whole.max(0) as u32;
            }
            Parameter::CropHeight => {
                let crop = self.crop.get_or_insert(Rect::default());
                crop.height = whole.max(0) as u32;
            }
            Parameter::PadLeft => {
                let pad = self.pad.get_or_insert(Pad::default());
                pad.left = whole.max(0) as u32;
            }
            Parameter::PadTop => {
                let pad = self.pad.get_or_insert(Pad::default());
                pad.top = whole.max(0) as u32;
            }
            Parameter::PadRight => {
                let pad = self.pad.get_or_insert(Pad::default());
                pad.right = whole.max(0) as u32;
            }
            Parameter::PadBottom => {
                let pad = self.pad.get_or_insert(Pad::default());
                pad.bottom = whole.max(0) as u32;
            }
            _ => return Err(missing("the crop and pad", parameter)),
        }
        self.validate()
    }
}

/// The settings of the sharpen filter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SharpenSettings {
    /// Whether the filter runs.
    pub enabled: bool,
    /// The share of the edge that is added back to the picture, from 0 up.
    pub amount: f32,
    /// The radius of the blur the mask is taken from, in pixels; a radius of
    /// zero leaves the picture as it is.
    pub radius: u32,
    /// The size of the edge below which nothing is sharpened, from 0 to 1.
    pub threshold: f32,
}

impl SharpenSettings {
    /// The settings this filter exposes.
    pub const PARAMETERS: [Parameter; 3] =
        [Parameter::Amount, Parameter::Radius, Parameter::Threshold];

    /// The settings of a sharpen filter.
    pub fn new(amount: f32, radius: u32, threshold: f32) -> R<Self> {
        let settings = SharpenSettings {
            enabled: true,
            amount,
            radius,
            threshold,
        };
        settings.validate()?;
        Ok(settings)
    }

    /// Whether the settings are within the range the filter can work with.
    pub fn validate(&self) -> R<()> {
        if !self.amount.is_finite() || self.amount < 0.0 {
            return Err("video_filters: the amount must be a number that is not negative".into());
        }
        check_share("the threshold", self.threshold)
    }

    /// Moves one setting of the filter.
    pub fn set(&mut self, parameter: Parameter, value: f32) -> R<()> {
        match parameter {
            Parameter::Amount => self.amount = value,
            Parameter::Radius => {
                let whole = whole_pixels(value)?;
                if whole < 0 {
                    return Err("video_filters: the radius must not be negative".into());
                }
                self.radius = whole as u32;
            }
            Parameter::Threshold => self.threshold = value,
            _ => return Err(missing("the sharpen filter", parameter)),
        }
        self.validate()
    }
}

/// The settings of the colour correction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorCorrectionSettings {
    /// Whether the filter runs.
    pub enabled: bool,
    /// The exponent of the tone curve; one leaves the tone as it is, a value
    /// below one lifts the shadows and a value above one deepens them.
    pub gamma: f32,
    /// The contrast around the middle grey; one leaves it as it is.
    pub contrast: f32,
    /// The brightness added to every channel, from -1 to 1.
    pub brightness: f32,
    /// The colourfulness of the picture; one leaves it as it is and zero
    /// leaves it grey.
    pub saturation: f32,
    /// The rotation of the hue, in degrees.
    pub hue: f32,
    /// The opacity of the picture, from 0 to 1.
    pub opacity: f32,
}

impl ColorCorrectionSettings {
    /// The settings this filter exposes.
    pub const PARAMETERS: [Parameter; 6] = [
        Parameter::Gamma,
        Parameter::Contrast,
        Parameter::Brightness,
        Parameter::Saturation,
        Parameter::Hue,
        Parameter::Opacity,
    ];

    /// The settings of a colour correction.
    pub fn new(
        gamma: f32,
        contrast: f32,
        brightness: f32,
        saturation: f32,
        hue: f32,
        opacity: f32,
    ) -> R<Self> {
        let settings = ColorCorrectionSettings {
            enabled: true,
            gamma,
            contrast,
            brightness,
            saturation,
            hue,
            opacity,
        };
        settings.validate()?;
        Ok(settings)
    }

    /// The settings that leave the picture exactly as it is.
    pub fn identity() -> ColorCorrectionSettings {
        ColorCorrectionSettings {
            enabled: true,
            gamma: 1.0,
            contrast: 1.0,
            brightness: 0.0,
            saturation: 1.0,
            hue: 0.0,
            opacity: 1.0,
        }
    }

    /// Whether the settings are within the range the filter can work with.
    pub fn validate(&self) -> R<()> {
        if !self.gamma.is_finite() || self.gamma <= 0.0 {
            return Err("video_filters: the gamma must be a number larger than zero".into());
        }
        if !self.contrast.is_finite() || self.contrast < 0.0 {
            return Err("video_filters: the contrast must be a number that is not negative".into());
        }
        if !self.brightness.is_finite() || self.brightness < -1.0 || self.brightness > 1.0 {
            return Err("video_filters: the brightness must be within -1 and 1".into());
        }
        if !self.saturation.is_finite() || self.saturation < 0.0 {
            return Err(
                "video_filters: the saturation must be a number that is not negative".into(),
            );
        }
        if !self.hue.is_finite() {
            return Err("video_filters: the hue must be a finite number".into());
        }
        check_share("the opacity", self.opacity)
    }

    /// Moves one setting of the filter.
    pub fn set(&mut self, parameter: Parameter, value: f32) -> R<()> {
        match parameter {
            Parameter::Gamma => self.gamma = value,
            Parameter::Contrast => self.contrast = value,
            Parameter::Brightness => self.brightness = value,
            Parameter::Saturation => self.saturation = value,
            Parameter::Hue => self.hue = value,
            Parameter::Opacity => self.opacity = value,
            _ => return Err(missing("the colour correction", parameter)),
        }
        self.validate()
    }
}

/// The settings of the image mask.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageMaskSettings {
    /// Whether the filter runs.
    pub enabled: bool,
    /// Whether the picture masks the frame or is blended over it.
    pub mode: MaskMode,
    /// The picture that masks or blends; it must have the same size as the
    /// frame it is applied to.
    pub picture: Frame16,
    /// The share of the picture that is taken, from 0 to 1.
    pub opacity: f32,
    /// The brightness below which the mask is empty, from 0 to 1.
    pub floor: f32,
    /// The brightness above which the mask is full, from 0 to 1.
    pub ceiling: f32,
    /// Whether the brightness of the mask is read the other way round.
    pub inverted: bool,
    /// The way the picture is combined with the frame.
    pub blend: BlendMode,
}

impl ImageMaskSettings {
    /// The settings this filter exposes.
    pub const PARAMETERS: [Parameter; 3] =
        [Parameter::Opacity, Parameter::Floor, Parameter::Ceiling];

    /// The settings of an image mask.
    pub fn new(mode: MaskMode, picture: Frame16, opacity: f32) -> R<Self> {
        let settings = ImageMaskSettings {
            enabled: true,
            mode,
            picture,
            opacity,
            floor: 0.0,
            ceiling: 1.0,
            inverted: false,
            blend: BlendMode::Normal,
        };
        settings.validate()?;
        Ok(settings)
    }

    /// Whether the settings are within the range the filter can work with.
    pub fn validate(&self) -> R<()> {
        check_share("the opacity", self.opacity)?;
        check_share("the floor", self.floor)?;
        check_share("the ceiling", self.ceiling)?;
        if self.floor > self.ceiling {
            return Err("video_filters: the floor must not sit above the ceiling".into());
        }
        Ok(())
    }

    /// Moves one setting of the filter.
    pub fn set(&mut self, parameter: Parameter, value: f32) -> R<()> {
        match parameter {
            Parameter::Opacity => self.opacity = value,
            Parameter::Floor => self.floor = value,
            Parameter::Ceiling => self.ceiling = value,
            _ => return Err(missing("the image mask", parameter)),
        }
        self.validate()
    }
}

/// The settings of the scroll.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScrollSettings {
    /// Whether the filter runs.
    pub enabled: bool,
    /// The distance the picture moves to the right, in pixels.
    pub offset_x: i32,
    /// The distance the picture moves down, in pixels.
    pub offset_y: i32,
    /// Whether the picture wraps around the frame or the side that comes
    /// into view is filled.
    pub wrap: bool,
    /// The colour the side that comes into view is filled with, at full
    /// opacity.
    pub fill: Rgb16,
}

impl ScrollSettings {
    /// The settings this filter exposes.
    pub const PARAMETERS: [Parameter; 2] = [Parameter::OffsetX, Parameter::OffsetY];

    /// The settings of a scroll.
    pub fn new(offset_x: i32, offset_y: i32, wrap: bool, fill: Rgb16) -> R<Self> {
        let settings = ScrollSettings {
            enabled: true,
            offset_x,
            offset_y,
            wrap,
            fill,
        };
        settings.validate()?;
        Ok(settings)
    }

    /// Whether the settings are within the range the filter can work with.
    pub fn validate(&self) -> R<()> {
        Ok(())
    }

    /// Moves one setting of the filter.
    pub fn set(&mut self, parameter: Parameter, value: f32) -> R<()> {
        let whole = whole_pixels(value)?;
        match parameter {
            Parameter::OffsetX => self.offset_x = whole as i32,
            Parameter::OffsetY => self.offset_y = whole as i32,
            _ => return Err(missing("the scroll", parameter)),
        }
        self.validate()
    }
}

// ---------------------------------------------------------------------------
// The filters
// ---------------------------------------------------------------------------

/// One filter of the chain.
#[derive(Clone, Debug, PartialEq)]
pub enum Effect {
    /// Drops the colours that sit on the key colour.
    ChromaKey(ChromaKeySettings),
    /// Drops the picture whose brightness falls below the lower bound.
    LumaKey(LumaKeySettings),
    /// Drops the picture that sits on one colour.
    ColorKey(ColorKeySettings),
    /// Cuts a rectangle out of the picture and surrounds it with a border.
    CropPad(CropPadSettings),
    /// Lifts the edges of the picture with an unsharp mask.
    Sharpen(SharpenSettings),
    /// Moves the brightness, the contrast, the tone curve, the colourfulness,
    /// the hue and the opacity of the picture.
    ColorCorrection(ColorCorrectionSettings),
    /// Lets a second picture drive the transparency of the frame, or blends
    /// that picture over it.
    ImageMask(ImageMaskSettings),
    /// Moves the picture across the frame.
    Scroll(ScrollSettings),
}

impl Effect {
    /// The name the filter is stored under.
    pub fn name(&self) -> &'static str {
        match self {
            Effect::ChromaKey(_) => "chroma_key",
            Effect::LumaKey(_) => "luma_key",
            Effect::ColorKey(_) => "color_key",
            Effect::CropPad(_) => "crop_pad",
            Effect::Sharpen(_) => "sharpen",
            Effect::ColorCorrection(_) => "color_correction",
            Effect::ImageMask(_) => "image_mask",
            Effect::Scroll(_) => "scroll",
        }
    }

    /// The name the filter is shown under.
    pub fn label(&self) -> &'static str {
        match self {
            Effect::ChromaKey(_) => "Chroma key",
            Effect::LumaKey(_) => "Luma key",
            Effect::ColorKey(_) => "Color key",
            Effect::CropPad(_) => "Crop and pad",
            Effect::Sharpen(_) => "Sharpen",
            Effect::ColorCorrection(_) => "Color correction",
            Effect::ImageMask(_) => "Image mask",
            Effect::Scroll(_) => "Scroll",
        }
    }

    /// Whether the filter runs.
    pub fn enabled(&self) -> bool {
        match self {
            Effect::ChromaKey(settings) => settings.enabled,
            Effect::LumaKey(settings) => settings.enabled,
            Effect::ColorKey(settings) => settings.enabled,
            Effect::CropPad(settings) => settings.enabled,
            Effect::Sharpen(settings) => settings.enabled,
            Effect::ColorCorrection(settings) => settings.enabled,
            Effect::ImageMask(settings) => settings.enabled,
            Effect::Scroll(settings) => settings.enabled,
        }
    }

    /// Puts the filter into the chain or takes it out of it.
    pub fn set_enabled(&mut self, enabled: bool) {
        match self {
            Effect::ChromaKey(settings) => settings.enabled = enabled,
            Effect::LumaKey(settings) => settings.enabled = enabled,
            Effect::ColorKey(settings) => settings.enabled = enabled,
            Effect::CropPad(settings) => settings.enabled = enabled,
            Effect::Sharpen(settings) => settings.enabled = enabled,
            Effect::ColorCorrection(settings) => settings.enabled = enabled,
            Effect::ImageMask(settings) => settings.enabled = enabled,
            Effect::Scroll(settings) => settings.enabled = enabled,
        }
    }

    /// The settings the filter exposes.
    pub fn parameters(&self) -> &'static [Parameter] {
        match self {
            Effect::ChromaKey(_) => &ChromaKeySettings::PARAMETERS,
            Effect::LumaKey(_) => &LumaKeySettings::PARAMETERS,
            Effect::ColorKey(_) => &ColorKeySettings::PARAMETERS,
            Effect::CropPad(_) => &CropPadSettings::PARAMETERS,
            Effect::Sharpen(_) => &SharpenSettings::PARAMETERS,
            Effect::ColorCorrection(_) => &ColorCorrectionSettings::PARAMETERS,
            Effect::ImageMask(_) => &ImageMaskSettings::PARAMETERS,
            Effect::Scroll(_) => &ScrollSettings::PARAMETERS,
        }
    }

    /// Moves one setting of the filter.
    pub fn set(&mut self, parameter: Parameter, value: f32) -> R<()> {
        match self {
            Effect::ChromaKey(settings) => settings.set(parameter, value),
            Effect::LumaKey(settings) => settings.set(parameter, value),
            Effect::ColorKey(settings) => settings.set(parameter, value),
            Effect::CropPad(settings) => settings.set(parameter, value),
            Effect::Sharpen(settings) => settings.set(parameter, value),
            Effect::ColorCorrection(settings) => settings.set(parameter, value),
            Effect::ImageMask(settings) => settings.set(parameter, value),
            Effect::Scroll(settings) => settings.set(parameter, value),
        }
    }

    /// Runs the filter over the picture.
    pub fn apply(&self, frame: &mut Frame16) -> R<()> {
        match self {
            Effect::ChromaKey(settings) => chroma_key(frame, settings),
            Effect::LumaKey(settings) => {
                luma_key(frame, settings);
                Ok(())
            }
            Effect::ColorKey(settings) => {
                color_key(frame, settings);
                Ok(())
            }
            Effect::CropPad(settings) => crop_pad(frame, settings),
            Effect::Sharpen(settings) => {
                sharpen(frame, settings);
                Ok(())
            }
            Effect::ColorCorrection(settings) => {
                color_correction(frame, settings);
                Ok(())
            }
            Effect::ImageMask(settings) => image_mask(frame, settings),
            Effect::Scroll(settings) => {
                scroll(frame, settings);
                Ok(())
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The chain
// ---------------------------------------------------------------------------

/// A chain of filters, applied to a picture in the order they are listed.
///
/// The chain holds as many filters as the caller gives it; it states no
/// limit on how many filters a chain may carry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FilterChain {
    effects: Vec<Effect>,
}

impl FilterChain {
    /// A chain that holds no filter.
    pub fn new() -> FilterChain {
        FilterChain {
            effects: Vec::new(),
        }
    }

    /// A chain that holds the given filter.
    pub fn with(effect: Effect) -> FilterChain {
        let mut chain = FilterChain::new();
        chain.push(effect);
        chain
    }

    /// Adds a filter to the end of the chain.
    pub fn push(&mut self, effect: Effect) -> &mut Self {
        self.effects.push(effect);
        self
    }

    /// The number of filters the chain holds.
    pub fn len(&self) -> usize {
        self.effects.len()
    }

    /// Whether the chain holds no filter.
    pub fn is_empty(&self) -> bool {
        self.effects.is_empty()
    }

    /// The filters of the chain, in the order they are applied.
    pub fn effects(&self) -> &[Effect] {
        &self.effects
    }

    /// The filter at the given place.
    pub fn effect(&self, index: usize) -> R<&Effect> {
        self.effects
            .get(index)
            .ok_or_else(|| format!("video_filters: the chain holds no filter at {index}"))
    }

    /// The filter at the given place, ready to be changed.
    pub fn effect_mut(&mut self, index: usize) -> R<&mut Effect> {
        self.effects
            .get_mut(index)
            .ok_or_else(|| format!("video_filters: the chain holds no filter at {index}"))
    }

    /// Whether the filter at the given place runs.
    pub fn enabled(&self, index: usize) -> R<bool> {
        Ok(self.effect(index)?.enabled())
    }

    /// Puts the filter at the given place into the chain or takes it out of
    /// it.
    pub fn set_enabled(&mut self, index: usize, enabled: bool) -> R<()> {
        self.effect_mut(index)?.set_enabled(enabled);
        Ok(())
    }

    /// Moves one setting of the filter at the given place.
    pub fn set(&mut self, index: usize, parameter: Parameter, value: f32) -> R<()> {
        self.effect_mut(index)?.set(parameter, value)
    }

    /// Runs every filter that is enabled over the picture, in order.
    pub fn apply(&self, frame: &mut Frame16) -> R<()> {
        for effect in &self.effects {
            if !effect.enabled() {
                continue;
            }
            effect.apply(frame)?;
        }
        Ok(())
    }

    /// Runs every filter that is enabled over a copy of the picture.
    pub fn process(&self, frame: &Frame16) -> R<Frame16> {
        let mut copy = frame.clone();
        self.apply(&mut copy)?;
        Ok(copy)
    }
}

// ---------------------------------------------------------------------------
// The arithmetic
// ---------------------------------------------------------------------------

/// The full-scale value of a 16-bit sample.
const FULL: f64 = 65535.0;

/// The 8-bit value a 16-bit sample narrows to.
fn narrow(value: u16) -> u8 {
    ((u32::from(value) * 255 + 32767) / 65535) as u8
}

/// A 16-bit sample as a fraction of the full scale.
fn unit(value: u16) -> f64 {
    f64::from(value) / FULL
}

/// A fraction of the full scale as a 16-bit sample.
fn widen(value: f64) -> u16 {
    if !(value > 0.0) {
        return 0;
    }
    if value >= 1.0 {
        return 65535;
    }
    (value * FULL).round() as u16
}

/// The curve that runs from zero to one without a corner in it.
fn smoothstep(value: f64) -> f64 {
    if value <= 0.0 {
        return 0.0;
    }
    if value >= 1.0 {
        return 1.0;
    }
    value * value * (3.0 - 2.0 * value)
}

/// The brightness of a colour, weighted the way a video signal weighs it.
fn luma(r: f64, g: f64, b: f64) -> f64 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// The hue, the colourfulness and the brightness of a colour.
fn rgb_to_hsl(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let highest = r.max(g).max(b);
    let lowest = r.min(g).min(b);
    let lightness = (highest + lowest) / 2.0;
    let span = highest - lowest;
    if span <= 0.0 {
        return (0.0, 0.0, lightness);
    }
    let denominator = 1.0 - (2.0 * lightness - 1.0).abs();
    let saturation = if denominator <= 0.0 {
        0.0
    } else {
        span / denominator
    };
    let hue = if highest == r {
        ((g - b) / span).rem_euclid(6.0)
    } else if highest == g {
        (b - r) / span + 2.0
    } else {
        (r - g) / span + 4.0
    } / 6.0;
    (hue, saturation, lightness)
}

/// The colour of a hue, a colourfulness and a brightness.
fn hsl_to_rgb(hue: f64, saturation: f64, lightness: f64) -> (f64, f64, f64) {
    if saturation <= 0.0 {
        return (lightness, lightness, lightness);
    }
    let q = if lightness < 0.5 {
        lightness * (1.0 + saturation)
    } else {
        lightness + saturation - lightness * saturation
    };
    let p = 2.0 * lightness - q;
    let turn = hue.rem_euclid(1.0) * 6.0;
    (
        hue_to_channel(p, q, turn + 2.0),
        hue_to_channel(p, q, turn),
        hue_to_channel(p, q, turn - 2.0),
    )
}

/// One channel of a colour that a hue turns into.
fn hue_to_channel(p: f64, q: f64, turn: f64) -> f64 {
    let mut turn = turn;
    if turn < 0.0 {
        turn += 6.0;
    }
    if turn >= 6.0 {
        turn -= 6.0;
    }
    if turn < 1.0 {
        p + (q - p) * turn
    } else if turn < 3.0 {
        q
    } else if turn < 4.0 {
        p + (q - p) * (4.0 - turn)
    } else {
        p
    }
}

/// A share of the full scale, checked to be a number within 0 and 1.
fn check_share(what: &str, value: f32) -> R<()> {
    if !value.is_finite() || value < 0.0 || value > 1.0 {
        return Err(format!("video_filters: {what} must be within 0 and 1"));
    }
    Ok(())
}

/// A setting that counts whole pixels.
fn whole_pixels(value: f32) -> R<i64> {
    if !value.is_finite() {
        return Err("video_filters: the setting must be a finite number".into());
    }
    Ok(value.round() as i64)
}

/// The error a filter gives when it is asked for a setting it does not hold.
fn missing(filter: &str, parameter: Parameter) -> String {
    format!(
        "video_filters: {filter} has no setting called {}",
        parameter.name()
    )
}

/// Drops the colours that sit on the key colour.
fn chroma_key(frame: &mut Frame16, settings: &ChromaKeySettings) -> R<()> {
    if !settings.enabled {
        return Ok(());
    }
    let engine = settings.to_settings();
    crate::chroma_key::try_key_samples(
        &mut frame.pixels,
        frame.width as usize,
        frame.height as usize,
        &engine,
    )?;
    Ok(())
}

/// Drops the picture whose brightness falls below the lower bound.
fn luma_key(frame: &mut Frame16, settings: &LumaKeySettings) {
    let low = f64::from(settings.low);
    let high = f64::from(settings.high);
    for pixel in frame.pixels.iter_mut() {
        let brightness = luma(unit(pixel.r), unit(pixel.g), unit(pixel.b));
        let kept = if brightness <= low {
            0.0
        } else if brightness >= high {
            1.0
        } else if high > low {
            smoothstep((brightness - low) / (high - low))
        } else {
            1.0
        };
        pixel.a = widen(unit(pixel.a) * kept);
    }
}

/// Drops the picture that sits on one colour.
fn color_key(frame: &mut Frame16, settings: &ColorKeySettings) {
    let key_r = unit(settings.key.r);
    let key_g = unit(settings.key.g);
    let key_b = unit(settings.key.b);
    let tolerance = f64::from(settings.tolerance);
    let outer = tolerance + f64::from(settings.softness);
    for pixel in frame.pixels.iter_mut() {
        let dr = unit(pixel.r) - key_r;
        let dg = unit(pixel.g) - key_g;
        let db = unit(pixel.b) - key_b;
        let distance = ((dr * dr + dg * dg + db * db) / 3.0).sqrt();
        let kept = if distance <= tolerance {
            0.0
        } else if distance >= outer {
            1.0
        } else {
            smoothstep((distance - tolerance) / (outer - tolerance))
        };
        pixel.a = widen(unit(pixel.a) * kept);
    }
}

/// Cuts a rectangle out of the picture and surrounds it with a border.
fn crop_pad(frame: &mut Frame16, settings: &CropPadSettings) -> R<()> {
    settings.validate()?;
    let (origin_x, origin_y, width, height) = match settings.crop {
        Some(crop) => (crop.x, crop.y, crop.width, crop.height),
        None => (0, 0, frame.width, frame.height),
    };
    if u64::from(origin_x) + u64::from(width) > u64::from(frame.width)
        || u64::from(origin_y) + u64::from(height) > u64::from(frame.height)
    {
        return Err("video_filters: the crop reaches past the edge of the picture".into());
    }
    let (pad_left, pad_top, pad_right, pad_bottom) = match settings.pad {
        Some(pad) => (pad.left, pad.top, pad.right, pad.bottom),
        None => (0, 0, 0, 0),
    };
    let out_width = u64::from(width) + u64::from(pad_left) + u64::from(pad_right);
    let out_height = u64::from(height) + u64::from(pad_top) + u64::from(pad_bottom);
    if out_width > u64::from(u32::MAX) || out_height > u64::from(u32::MAX) {
        return Err("video_filters: the padded picture is larger than a picture can be".into());
    }
    let out_width = out_width as u32;
    let out_height = out_height as u32;
    let fill = Sample16::opaque(settings.fill);
    let mut out = vec![fill; out_width as usize * out_height as usize];

    for y in 0..height {
        for x in 0..width {
            let source =
                ((origin_y + y) as usize) * (frame.width as usize) + (origin_x + x) as usize;
            let target = ((y + pad_top) as usize) * (out_width as usize) + (x + pad_left) as usize;
            out[target] = frame.pixels[source];
        }
    }
    frame.width = out_width;
    frame.height = out_height;
    frame.pixels = out;
    Ok(())
}

/// Lifts the edges of the picture with an unsharp mask.
fn sharpen(frame: &mut Frame16, settings: &SharpenSettings) {
    if settings.radius == 0 || settings.amount == 0.0 {
        return;
    }
    let blurred = box_blur(&frame.pixels, frame.width, frame.height, settings.radius);
    let amount = f64::from(settings.amount);
    let threshold = f64::from(settings.threshold);
    for (pixel, mask) in frame.pixels.iter_mut().zip(blurred.iter()) {
        let dr = unit(pixel.r) - unit(mask.r);
        let dg = unit(pixel.g) - unit(mask.g);
        let db = unit(pixel.b) - unit(mask.b);
        let size = dr.abs().max(dg.abs()).max(db.abs());
        if size < threshold {
            continue;
        }
        pixel.r = widen(unit(pixel.r) + amount * dr);
        pixel.g = widen(unit(pixel.g) + amount * dg);
        pixel.b = widen(unit(pixel.b) + amount * db);
    }
}

/// The picture blurred by a box of the given radius, whose sums are taken
/// over whole samples so that the blur is exact.
fn box_blur(pixels: &[Sample16], width: u32, height: u32, radius: u32) -> Vec<Sample16> {
    let w = width as usize;
    let h = height as usize;
    let count = pixels.len();
    let mut horizontal = vec![Sample16::default(); count];
    let mut vertical = vec![Sample16::default(); count];

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let (r, g, b, a) = window_sum(pixels, row, x, 1, w, radius);
            horizontal[row + x] = Sample16 {
                r: r as u16,
                g: g as u16,
                b: b as u16,
                a: a as u16,
            };
        }
    }
    for y in 0..h {
        for x in 0..w {
            let (r, g, b, a) = window_sum(&horizontal, x, y, w, h, radius);
            vertical[y * w + x] = Sample16 {
                r: r as u16,
                g: g as u16,
                b: b as u16,
                a: a as u16,
            };
        }
    }
    vertical
}

/// The sum of the samples of a window that runs from the place out to the
/// radius on either side, held inside the picture.
fn window_sum(
    pixels: &[Sample16],
    base: usize,
    place: usize,
    stride: usize,
    length: usize,
    radius: u32,
) -> (u64, u64, u64, u64) {
    let radius = radius as usize;
    let first = place.saturating_sub(radius);
    let last = (place + radius).min(length - 1);
    let mut r = 0u64;
    let mut g = 0u64;
    let mut b = 0u64;
    let mut a = 0u64;
    let mut samples = 0u64;
    let mut index = first;
    while index <= last {
        let sample = pixels[base + index * stride];
        r += u64::from(sample.r);
        g += u64::from(sample.g);
        b += u64::from(sample.b);
        a += u64::from(sample.a);
        samples += 1;
        index += 1;
    }
    let count = samples.max(1);
    (
        (r + count / 2) / count,
        (g + count / 2) / count,
        (b + count / 2) / count,
        (a + count / 2) / count,
    )
}

/// Moves the brightness, the contrast, the tone curve, the colourfulness,
/// the hue and the opacity of the picture.
fn color_correction(frame: &mut Frame16, settings: &ColorCorrectionSettings) {
    let gamma = f64::from(settings.gamma);
    let contrast = f64::from(settings.contrast);
    let brightness = f64::from(settings.brightness);
    let saturation = f64::from(settings.saturation);
    let hue = f64::from(settings.hue);
    let opacity = f64::from(settings.opacity);

    for pixel in frame.pixels.iter_mut() {
        let mut r = unit(pixel.r);
        let mut g = unit(pixel.g);
        let mut b = unit(pixel.b);

        if brightness != 0.0 {
            r += brightness;
            g += brightness;
            b += brightness;
        }
        if contrast != 1.0 {
            r = (r - 0.5) * contrast + 0.5;
            g = (g - 0.5) * contrast + 0.5;
            b = (b - 0.5) * contrast + 0.5;
        }
        if gamma != 1.0 {
            r = r.clamp(0.0, 1.0).powf(gamma);
            g = g.clamp(0.0, 1.0).powf(gamma);
            b = b.clamp(0.0, 1.0).powf(gamma);
        }
        if saturation != 1.0 {
            let grey = luma(r, g, b);
            r = grey + (r - grey) * saturation;
            g = grey + (g - grey) * saturation;
            b = grey + (b - grey) * saturation;
        }
        if hue != 0.0 {
            let (h, s, l) = rgb_to_hsl(r, g, b);
            let (nr, ng, nb) = hsl_to_rgb(h + hue / 360.0, s, l);
            r = nr;
            g = ng;
            b = nb;
        }

        pixel.r = widen(r);
        pixel.g = widen(g);
        pixel.b = widen(b);
        if opacity != 1.0 {
            pixel.a = widen(unit(pixel.a) * opacity);
        }
    }
}

/// Lets a second picture drive the transparency of the frame, or blends that
/// picture over it.
fn image_mask(frame: &mut Frame16, settings: &ImageMaskSettings) -> R<()> {
    settings.validate()?;
    if settings.picture.width != frame.width || settings.picture.height != frame.height {
        return Err(format!(
            "video_filters: the picture is {}x{}, the frame it is applied to is {}x{}",
            settings.picture.width, settings.picture.height, frame.width, frame.height
        ));
    }
    let opacity = f64::from(settings.opacity);
    let floor = f64::from(settings.floor);
    let ceiling = f64::from(settings.ceiling);

    for (pixel, mask) in frame.pixels.iter_mut().zip(settings.picture.pixels.iter()) {
        match settings.mode {
            MaskMode::Mask => {
                let mut value = luma(unit(mask.r), unit(mask.g), unit(mask.b));
                if settings.inverted {
                    value = 1.0 - value;
                }
                let shaped = if ceiling > floor {
                    smoothstep(((value - floor) / (ceiling - floor)).clamp(0.0, 1.0))
                } else if value >= ceiling {
                    1.0
                } else {
                    0.0
                };
                pixel.a = widen(unit(pixel.a) * (1.0 - opacity + opacity * shaped));
            }
            MaskMode::Blend => {
                let r = unit(pixel.r);
                let g = unit(pixel.g);
                let b = unit(pixel.b);
                let over_r = unit(mask.r);
                let over_g = unit(mask.g);
                let over_b = unit(mask.b);
                pixel.r = widen(r + (blend_channel(settings.blend, r, over_r) - r) * opacity);
                pixel.g = widen(g + (blend_channel(settings.blend, g, over_g) - g) * opacity);
                pixel.b = widen(b + (blend_channel(settings.blend, b, over_b) - b) * opacity);
                pixel.a = widen(unit(pixel.a) + (unit(mask.a) - unit(pixel.a)) * opacity);
            }
        }
    }
    Ok(())
}

/// One channel of a blend of the picture below and the picture above.
fn blend_channel(mode: BlendMode, below: f64, above: f64) -> f64 {
    match mode {
        BlendMode::Normal => above,
        BlendMode::Multiply => below * above,
        BlendMode::Screen => 1.0 - (1.0 - below) * (1.0 - above),
        BlendMode::Overlay => {
            if below < 0.5 {
                2.0 * below * above
            } else {
                1.0 - 2.0 * (1.0 - below) * (1.0 - above)
            }
        }
        BlendMode::Darken => below.min(above),
        BlendMode::Lighten => below.max(above),
        BlendMode::Add => (below + above).min(1.0),
        BlendMode::Difference => (below - above).abs(),
    }
}

/// Moves the picture across the frame.
fn scroll(frame: &mut Frame16, settings: &ScrollSettings) {
    if settings.offset_x == 0 && settings.offset_y == 0 {
        return;
    }
    let w = frame.width as i64;
    let h = frame.height as i64;
    let fill = Sample16::opaque(settings.fill);
    let mut out = vec![fill; frame.pixels.len()];

    for y in 0..h {
        for x in 0..w {
            let source_x = x - i64::from(settings.offset_x);
            let source_y = y - i64::from(settings.offset_y);
            let (source_x, source_y) = if settings.wrap {
                (source_x.rem_euclid(w), source_y.rem_euclid(h))
            } else {
                if source_x < 0 || source_x >= w || source_y < 0 || source_y >= h {
                    continue;
                }
                (source_x, source_y)
            };
            let source = (source_y as usize) * (w as usize) + (source_x as usize);
            let target = (y as usize) * (w as usize) + (x as usize);
            out[target] = frame.pixels[source];
        }
    }
    frame.pixels = out;
}
