//! A codec for layered raster documents.
//!
//! A document of this format is written from the published structure: a file
//! header that names the size, the depth, the colour mode and the number of
//! channels, a colour mode block that carries the palette of an indexed
//! document or the ink table of a duotone document, an image resource block,
//! a layer and mask block that holds the layer records together with the
//! picture of every layer channel, and a composite picture that carries the
//! flattened document.
//!
//! All published sample depths (1-, 8-, 16-, and 32-bit IEEE 754 float) and
//! all published colour modes (Bitmap, Grayscale, Indexed, RGB, CMYK,
//! Multichannel, Duotone, and Lab) are supported for both encoding and
//! decoding.
//!
//! The picture of a document is stored in one of four ways: raw, run length
//! encoded per row, packed with the zlib container, or packed with the zlib
//! container after every sample has been reduced by horizontal prediction
//! (byte/word horizontal differencing for integer depths and byte-plane
//! floating-point prediction for 32-bit float). The run length encoding and
//! the zlib container are the ones the product already carries for its other
//! still formats, so a document needs no codec of its own beyond the
//! container this module writes.
//!
//! Every channel of a layer carries its own word for the way its picture is
//! stored, and the picture of the flattened document carries one word of its
//! own. The two are read apart, so a document that mixes them is read the
//! way it was written.

use std::collections::BTreeMap;

use crate::preview_media_io::inflate_zlib_into_public;
use crate::tiff::{packbits_encode, zlib_encode};

/// The four bytes every document starts with.
const SIGNATURE: [u8; 4] = *b"8BPS";

/// The version of a document that carries pictures of at most thirty thousand
/// pixels on a side.
const VERSION_BASE: u16 = 1;
/// The version of a document that carries larger pictures.
const VERSION_LARGE: u16 = 2;

/// The largest picture a document of the base version carries on a side.
const MAX_BASE_DIMENSION: u32 = 30_000;

/// Maximum channel count permitted by the document header.
const MAX_CHANNELS: usize = 56;

/// The identifier of the transparency channel of a layer.
pub const CHANNEL_TRANSPARENCY: i16 = -1;
/// The identifier of the first colour channel (red, grey, cyan, L*, index, or channel 0).
pub const CHANNEL_RED: i16 = 0;
/// The identifier of the second colour channel (green, magenta, a*, or channel 1).
pub const CHANNEL_GREEN: i16 = 1;
/// The identifier of the third colour channel (blue, yellow, b*, or channel 2).
pub const CHANNEL_BLUE: i16 = 2;
/// The identifier of the fourth colour channel (black/key in CMYK, or channel 3).
pub const CHANNEL_KEY: i16 = 3;

/// The number of bits a sample of a picture carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Depth {
    /// One bit a sample (packed MSB-first per row; Bitmap colour mode).
    One,
    /// Eight bits a sample.
    Eight,
    /// Sixteen bits a sample.
    Sixteen,
    /// Thirty-two bit IEEE 754 floating-point sample.
    ThirtyTwo,
}

impl Depth {
    /// The number of bits a sample of this depth carries.
    pub fn bits(self) -> u16 {
        match self {
            Depth::One => 1,
            Depth::Eight => 8,
            Depth::Sixteen => 16,
            Depth::ThirtyTwo => 32,
        }
    }

    /// The number of bytes one sample of this depth occupies on disk for
    /// byte-addressed depths (8-, 16-, and 32-bit). For 1-bit depth use
    /// [`Depth::row_bytes`].
    pub fn bytes_per_sample(self) -> usize {
        match self {
            Depth::One => 1,
            Depth::Eight => 1,
            Depth::Sixteen => 2,
            Depth::ThirtyTwo => 4,
        }
    }

    /// Bytes occupied in memory by one decoded sample in [`Plane`] / [`LayerChannel`].
    pub fn decoded_sample_bytes(self) -> usize {
        match self {
            Depth::ThirtyTwo => std::mem::size_of::<f32>(),
            Depth::One | Depth::Eight | Depth::Sixteen => std::mem::size_of::<u16>(),
        }
    }

    /// Exact number of encoded bytes for one scanline of `width` pixels.
    pub fn row_bytes(self, width: u32) -> Result<usize, String> {
        let w = width as usize;
        match self {
            Depth::One => Ok(w.div_ceil(8)),
            Depth::Eight => Ok(w),
            Depth::Sixteen => w
                .checked_mul(2)
                .ok_or_else(|| "scanline size overflows".to_owned()),
            Depth::ThirtyTwo => w
                .checked_mul(4)
                .ok_or_else(|| "scanline size overflows".to_owned()),
        }
    }

    /// The depth that carries the given number of bits.
    pub fn from_bits(bits: u16) -> Option<Depth> {
        match bits {
            1 => Some(Depth::One),
            8 => Some(Depth::Eight),
            16 => Some(Depth::Sixteen),
            32 => Some(Depth::ThirtyTwo),
            _ => None,
        }
    }

    /// The name the depth carries.
    pub fn name(self) -> &'static str {
        match self {
            Depth::One => "1",
            Depth::Eight => "8",
            Depth::Sixteen => "16",
            Depth::ThirtyTwo => "32",
        }
    }

    /// All supported sample depths.
    pub fn all() -> &'static [Depth] {
        &[Depth::One, Depth::Eight, Depth::Sixteen, Depth::ThirtyTwo]
    }
}

/// The colour mode a document is written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorMode {
    /// One channel that holds a bit a pixel (0 = white, 1 = black).
    Bitmap,
    /// One channel that holds a grey level.
    Grayscale,
    /// One channel that holds an index into a 256-entry RGB palette.
    Indexed,
    /// Red, green and blue channels.
    Rgb,
    /// Cyan, magenta, yellow and black channels (stored inverted per spec).
    Cmyk,
    /// Independent channels carrying their own meaning.
    Multichannel,
    /// One channel that holds a grey level and an ink table in colour mode data.
    Duotone,
    /// Three channels carrying CIE L* lightness and a*/b* colour axes.
    Lab,
}

impl ColorMode {
    /// The colour mode that carries the given code.
    pub fn from_code(code: u16) -> Option<ColorMode> {
        match code {
            0 => Some(ColorMode::Bitmap),
            1 => Some(ColorMode::Grayscale),
            2 => Some(ColorMode::Indexed),
            3 => Some(ColorMode::Rgb),
            4 => Some(ColorMode::Cmyk),
            7 => Some(ColorMode::Multichannel),
            8 => Some(ColorMode::Duotone),
            9 => Some(ColorMode::Lab),
            _ => None,
        }
    }

    /// The colour mode that carries the given name.
    pub fn from_name(name: &str) -> Option<ColorMode> {
        match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "bitmap" => Some(ColorMode::Bitmap),
            "grayscale" | "greyscale" | "gray" | "grey" => Some(ColorMode::Grayscale),
            "indexed" | "indexed_color" | "indexed_colour" => Some(ColorMode::Indexed),
            "rgb" => Some(ColorMode::Rgb),
            "cmyk" => Some(ColorMode::Cmyk),
            "multichannel" => Some(ColorMode::Multichannel),
            "duotone" => Some(ColorMode::Duotone),
            "lab" | "cielab" => Some(ColorMode::Lab),
            _ => None,
        }
    }

    /// The code the colour mode carries.
    pub fn code(self) -> u16 {
        match self {
            ColorMode::Bitmap => 0,
            ColorMode::Grayscale => 1,
            ColorMode::Indexed => 2,
            ColorMode::Rgb => 3,
            ColorMode::Cmyk => 4,
            ColorMode::Multichannel => 7,
            ColorMode::Duotone => 8,
            ColorMode::Lab => 9,
        }
    }

    /// The name the colour mode carries.
    pub fn name(self) -> &'static str {
        match self {
            ColorMode::Bitmap => "bitmap",
            ColorMode::Grayscale => "grayscale",
            ColorMode::Indexed => "indexed",
            ColorMode::Rgb => "rgb",
            ColorMode::Cmyk => "cmyk",
            ColorMode::Multichannel => "multichannel",
            ColorMode::Duotone => "duotone",
            ColorMode::Lab => "lab",
        }
    }

    /// All supported colour mode names.
    pub fn names() -> &'static [&'static str] {
        &[
            "bitmap",
            "grayscale",
            "indexed",
            "rgb",
            "cmyk",
            "multichannel",
            "duotone",
            "lab",
        ]
    }

    /// All supported colour modes.
    pub fn all() -> &'static [ColorMode] {
        &[
            ColorMode::Bitmap,
            ColorMode::Grayscale,
            ColorMode::Indexed,
            ColorMode::Rgb,
            ColorMode::Cmyk,
            ColorMode::Multichannel,
            ColorMode::Duotone,
            ColorMode::Lab,
        ]
    }

    /// Number of base colour channels (excluding alpha/extra channels) for this mode.
    pub fn base_channels(self) -> usize {
        match self {
            ColorMode::Bitmap | ColorMode::Grayscale | ColorMode::Indexed | ColorMode::Duotone => 1,
            ColorMode::Rgb | ColorMode::Lab | ColorMode::Multichannel => 3,
            ColorMode::Cmyk => 4,
        }
    }

    /// Minimum number of channels required in a valid document of this colour mode.
    pub fn min_channels(self) -> usize {
        match self {
            ColorMode::Bitmap
            | ColorMode::Grayscale
            | ColorMode::Indexed
            | ColorMode::Duotone
            | ColorMode::Multichannel => 1,
            ColorMode::Rgb | ColorMode::Lab => 3,
            ColorMode::Cmyk => 4,
        }
    }

    /// Validates whether `depth` is permitted for this colour mode per the format specification.
    pub fn validate_depth(self, depth: Depth) -> Result<(), String> {
        match (self, depth) {
            (ColorMode::Bitmap, Depth::One) => Ok(()),
            (ColorMode::Bitmap, other) => Err(format!(
                "bitmap color mode requires bit_depth 1, got {}",
                other.bits()
            )),
            (mode, Depth::One) => Err(format!(
                "bit_depth 1 requires bitmap color mode, not {}",
                mode.name()
            )),
            (ColorMode::Indexed, Depth::Eight) => Ok(()),
            (ColorMode::Indexed, other) => Err(format!(
                "indexed color mode requires bit_depth 8, got {}",
                other.bits()
            )),
            (_, Depth::Eight | Depth::Sixteen | Depth::ThirtyTwo) => Ok(()),
        }
    }
}

/// The way the picture of a channel is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    /// The samples are stored as they are.
    Raw,
    /// Every row of the channel is run length encoded on its own.
    Rle,
    /// The picture is packed with the zlib container.
    Zip,
    /// The picture is packed with the zlib container after every sample has
    /// been reduced to the difference from the sample before it in its row.
    ZipPrediction,
}

impl Compression {
    /// The code the compression carries in a document.
    pub fn code(self) -> u16 {
        match self {
            Compression::Raw => 0,
            Compression::Rle => 1,
            Compression::Zip => 2,
            Compression::ZipPrediction => 3,
        }
    }

    /// The compression that carries the given code.
    pub fn from_code(code: u16) -> Option<Compression> {
        match code {
            0 => Some(Compression::Raw),
            1 => Some(Compression::Rle),
            2 => Some(Compression::Zip),
            3 => Some(Compression::ZipPrediction),
            _ => None,
        }
    }

    /// The compression that carries the given name.
    pub fn from_name(name: &str) -> Option<Compression> {
        match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "raw" | "none" => Some(Compression::Raw),
            "rle" | "run_length" => Some(Compression::Rle),
            "zip" | "zlib" | "deflate" => Some(Compression::Zip),
            "zip_prediction" | "predicted" => Some(Compression::ZipPrediction),
            _ => None,
        }
    }

    /// The name the compression carries.
    pub fn name(self) -> &'static str {
        match self {
            Compression::Raw => "raw",
            Compression::Rle => "rle",
            Compression::Zip => "zip",
            Compression::ZipPrediction => "zip_prediction",
        }
    }

    /// The compressions a document may be written with.
    pub fn names() -> &'static [&'static str] {
        &["raw", "rle", "zip", "zip_prediction"]
    }
}

/// The picture of one channel, one sample a pixel, row by row.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plane {
    /// Integer samples of the plane for 1-, 8-, and 16-bit documents, row by row.
    pub samples: Vec<u16>,
    /// IEEE 754 32-bit floating-point samples when the document carries 32-bit depth.
    pub samples_f32: Option<Vec<f32>>,
}

impl Plane {
    /// A plane that holds integer samples (1-, 8-, or 16-bit).
    pub fn new(samples: Vec<u16>) -> Plane {
        Plane {
            samples,
            samples_f32: None,
        }
    }

    /// A plane that holds 32-bit floating-point samples.
    pub fn from_f32(samples: Vec<f32>) -> Plane {
        Plane {
            samples: Vec::new(),
            samples_f32: Some(samples),
        }
    }

    /// Number of samples carried by this plane.
    pub fn len(&self) -> usize {
        self.samples_f32
            .as_ref()
            .map_or(self.samples.len(), Vec::len)
    }

    /// Returns true if the plane holds no samples.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Resident heap bytes occupied by this plane's sample storage.
    pub fn resident_bytes(&self) -> usize {
        self.samples.len() * std::mem::size_of::<u16>()
            + self
                .samples_f32
                .as_ref()
                .map_or(0, |v| v.len() * std::mem::size_of::<f32>())
    }

    /// Read sample `index` normalized to `[0.0, 1.0]` (or unclamped for 32-bit HDR).
    pub fn sample_norm_f32(&self, index: usize, depth: Depth) -> f32 {
        if let Some(ref floats) = self.samples_f32 {
            return floats[index];
        }
        let s = self.samples[index];
        match depth {
            Depth::One => {
                if s == 0 {
                    0.0
                } else {
                    1.0
                }
            }
            Depth::Eight => f32::from(s.min(255)) / 255.0,
            Depth::Sixteen => f32::from(s) / 65_535.0,
            Depth::ThirtyTwo => f32::from(s) / 65_535.0,
        }
    }

    /// Read sample `index` expanded to full 16-bit unsigned range `[0, 65535]`.
    pub fn sample_u16_full(&self, index: usize, depth: Depth) -> u16 {
        if let Some(ref floats) = self.samples_f32 {
            return f32_to_u16(floats[index]);
        }
        let s = self.samples[index];
        match depth {
            Depth::One => {
                if s == 0 {
                    0
                } else {
                    65_535
                }
            }
            Depth::Eight => (s & 0xFF) * 257,
            Depth::Sixteen => s,
            Depth::ThirtyTwo => s,
        }
    }
}

/// One channel of a layer.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerChannel {
    /// The identifier of the channel: zero red (or primary), one green, two blue,
    /// three key/black, and minus one the transparency of the layer.
    pub id: i16,
    /// The width of the picture of the channel.
    pub width: u32,
    /// The height of the picture of the channel.
    pub height: u32,
    /// Integer samples of the channel, row by row (1-, 8-, and 16-bit).
    pub samples: Vec<u16>,
    /// IEEE 754 32-bit floating-point samples when the document carries 32-bit depth.
    pub samples_f32: Option<Vec<f32>>,
}

impl LayerChannel {
    /// Constructs a layer channel holding integer samples.
    pub fn new(id: i16, width: u32, height: u32, samples: Vec<u16>) -> LayerChannel {
        LayerChannel {
            id,
            width,
            height,
            samples,
            samples_f32: None,
        }
    }

    /// Constructs a layer channel holding 32-bit float samples.
    pub fn from_f32(id: i16, width: u32, height: u32, samples: Vec<f32>) -> LayerChannel {
        LayerChannel {
            id,
            width,
            height,
            samples: Vec::new(),
            samples_f32: Some(samples),
        }
    }

    /// Builds a layer channel from a [`Plane`].
    pub fn from_plane(id: i16, width: u32, height: u32, plane: Plane) -> LayerChannel {
        LayerChannel {
            id,
            width,
            height,
            samples: plane.samples,
            samples_f32: plane.samples_f32,
        }
    }

    /// Number of samples carried by this channel.
    pub fn len(&self) -> usize {
        self.samples_f32
            .as_ref()
            .map_or(self.samples.len(), Vec::len)
    }

    /// Returns true if the channel holds no samples.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Resident heap bytes occupied by this channel's sample storage.
    pub fn resident_bytes(&self) -> usize {
        self.samples.len() * std::mem::size_of::<u16>()
            + self
                .samples_f32
                .as_ref()
                .map_or(0, |v| v.len() * std::mem::size_of::<f32>())
    }
}

/// One layer of a document.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    /// The name the layer carries.
    pub name: String,
    /// The row the picture of the layer starts at.
    pub top: i32,
    /// The column the picture of the layer starts at.
    pub left: i32,
    /// The row the picture of the layer ends at.
    pub bottom: i32,
    /// The column the picture of the layer ends at.
    pub right: i32,
    /// The opacity of the layer, two hundred and fifty five being whole.
    pub opacity: u8,
    /// The way the layer is mixed with the layers under it.
    pub blend: String,
    /// The channels of the layer, in the order they are written.
    pub channels: Vec<LayerChannel>,
}

impl Layer {
    /// A layer that covers the whole picture and carries the given channels.
    pub fn full(width: u32, height: u32, name: &str, channels: Vec<LayerChannel>) -> Layer {
        Layer {
            name: name.to_owned(),
            top: 0,
            left: 0,
            bottom: height as i32,
            right: width as i32,
            opacity: 255,
            blend: "norm".to_owned(),
            channels,
        }
    }

    /// Resident heap bytes occupied by all expanded channels of this layer.
    pub fn resident_bytes(&self) -> usize {
        self.channels.iter().map(LayerChannel::resident_bytes).sum()
    }
}

/// A document of this format.
#[derive(Clone, Debug, PartialEq)]
pub struct Document {
    /// The width of the picture of the document.
    pub width: u32,
    /// The height of the picture of the document.
    pub height: u32,
    /// The number of bits a sample of the picture carries.
    pub depth: Depth,
    /// The colour mode of the document.
    pub color_mode: ColorMode,
    /// Colour mode data block (768-byte non-interleaved RGB palette for Indexed,
    /// duotone specification for Duotone, empty for other modes).
    pub color_mode_data: Vec<u8>,
    /// The layers of the document, in document order.
    pub layers: Vec<Layer>,
    /// The flattened picture of the document in the document's native colour
    /// mode, followed by any alpha/extra channels.
    pub composite: Vec<Plane>,
}

impl Document {
    /// Builds an RGB document that holds one layer with the given picture.
    ///
    /// The picture is given as three samples a pixel, red, green and blue in
    /// that order, and the alpha plane holds one sample a pixel. The alpha
    /// plane is written into the transparency channel of the layer and into
    /// the alpha plane of the composite when it is given.
    pub fn single_layer(
        width: u32,
        height: u32,
        depth: Depth,
        name: &str,
        rgb: &[u16],
        alpha: Option<&[u16]>,
    ) -> Document {
        let pixels = width as usize * height as usize;
        let mut red = Vec::with_capacity(pixels);
        let mut green = Vec::with_capacity(pixels);
        let mut blue = Vec::with_capacity(pixels);
        for pixel in 0..pixels {
            red.push(rgb[pixel * 3]);
            green.push(rgb[pixel * 3 + 1]);
            blue.push(rgb[pixel * 3 + 2]);
        }
        let (r_plane, g_plane, b_plane, a_plane) = if depth == Depth::ThirtyTwo {
            let scale = |s: u16| f32::from(s) / 65_535.0;
            (
                Plane::from_f32(red.into_iter().map(scale).collect()),
                Plane::from_f32(green.into_iter().map(scale).collect()),
                Plane::from_f32(blue.into_iter().map(scale).collect()),
                alpha.map(|a| Plane::from_f32(a.iter().copied().map(scale).collect())),
            )
        } else {
            (
                Plane::new(red),
                Plane::new(green),
                Plane::new(blue),
                alpha.map(|a| Plane::new(a.to_vec())),
            )
        };
        let mut channels = vec![
            LayerChannel::from_plane(CHANNEL_RED, width, height, r_plane.clone()),
            LayerChannel::from_plane(CHANNEL_GREEN, width, height, g_plane.clone()),
            LayerChannel::from_plane(CHANNEL_BLUE, width, height, b_plane.clone()),
        ];
        if let Some(ref a) = a_plane {
            channels.push(LayerChannel::from_plane(
                CHANNEL_TRANSPARENCY,
                width,
                height,
                a.clone(),
            ));
        }
        let mut composite = vec![r_plane, g_plane, b_plane];
        if let Some(a) = a_plane {
            composite.push(a);
        }
        Document {
            width,
            height,
            depth,
            color_mode: ColorMode::Rgb,
            color_mode_data: Vec::new(),
            layers: vec![Layer::full(width, height, name, channels)],
            composite,
        }
    }

    /// The number of channels the composite of the document carries.
    pub fn composite_channels(&self) -> usize {
        self.composite.len()
    }

    /// The alpha plane of the composite, when the document carries one.
    pub fn composite_alpha(&self) -> Option<&Plane> {
        let idx = self.alpha_channel_index()?;
        self.composite.get(idx)
    }

    /// Index of the alpha plane within `self.composite`, if present.
    pub fn alpha_channel_index(&self) -> Option<usize> {
        match self.color_mode {
            ColorMode::Bitmap => (self.composite.len() >= 2).then_some(1),
            ColorMode::Grayscale | ColorMode::Indexed | ColorMode::Duotone => {
                (self.composite.len() >= 2).then_some(1)
            }
            ColorMode::Rgb | ColorMode::Lab => (self.composite.len() >= 4).then_some(3),
            ColorMode::Cmyk => (self.composite.len() >= 5).then_some(4),
            ColorMode::Multichannel => match self.composite.len() {
                2 => Some(1),
                n if n >= 4 => Some(3),
                _ => None,
            },
        }
    }

    /// The names of the layers of the document.
    pub fn layer_names(&self) -> Vec<&str> {
        self.layers
            .iter()
            .map(|layer| layer.name.as_str())
            .collect()
    }

    /// Total heap bytes occupied by decoded composite planes, every expanded
    /// layer channel, and the colour mode data block.
    pub fn resident_bytes(&self) -> u64 {
        let composite: usize = self.composite.iter().map(Plane::resident_bytes).sum();
        let layers: usize = self.layers.iter().map(Layer::resident_bytes).sum();
        (composite + layers + self.color_mode_data.len()) as u64
    }

    /// Converts this document's flattened composite into full 16-bit RGB
    /// (`width * height * 3` samples) plus an optional 16-bit alpha plane
    /// (`width * height` samples), supporting all 8 colour modes and all 4 depths.
    pub fn to_rgba16(&self) -> Result<(Vec<u16>, Option<Vec<u16>>), String> {
        let pixels = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or("picture dimensions overflow")?;
        if self.composite.len() < self.color_mode.min_channels() {
            return Err(format!(
                "the {} document carries {} channels where at least {} are needed",
                self.color_mode.name(),
                self.composite.len(),
                self.color_mode.min_channels()
            ));
        }
        for plane in &self.composite {
            if plane.len() != pixels {
                return Err("a channel of the picture does not hold one sample a pixel".to_owned());
            }
        }
        let rgb_len = pixels.checked_mul(3).ok_or("picture buffer overflows")?;
        let mut rgb = Vec::new();
        rgb.try_reserve_exact(rgb_len)
            .map_err(|e| format!("cannot allocate 16-bit RGB buffer: {e}"))?;

        let alpha = if let Some(alpha_plane) = self.composite_alpha() {
            let mut a = Vec::new();
            a.try_reserve_exact(pixels)
                .map_err(|e| format!("cannot allocate 16-bit alpha buffer: {e}"))?;
            for i in 0..pixels {
                a.push(alpha_plane.sample_u16_full(i, self.depth));
            }
            Some(a)
        } else {
            None
        };

        match self.color_mode {
            ColorMode::Bitmap => {
                let plane = &self.composite[0];
                for i in 0..pixels {
                    // In PSD bitmap mode, 0 means white and 1 means black.
                    let val = if plane.samples[i] == 0 {
                        65_535u16
                    } else {
                        0u16
                    };
                    rgb.push(val);
                    rgb.push(val);
                    rgb.push(val);
                }
            }
            ColorMode::Grayscale | ColorMode::Duotone => {
                let plane = &self.composite[0];
                for i in 0..pixels {
                    let g = plane.sample_u16_full(i, self.depth);
                    rgb.push(g);
                    rgb.push(g);
                    rgb.push(g);
                }
            }
            ColorMode::Indexed => {
                if self.color_mode_data.len() < 768 {
                    return Err("the palette of the indexed document is short".to_owned());
                }
                let plane = &self.composite[0];
                for i in 0..pixels {
                    let idx = (plane.samples[i] & 0xFF) as usize;
                    // The indexed palette stores 256 red values, then 256 green and 256 blue.
                    rgb.push(u16::from(self.color_mode_data[idx]) * 257);
                    rgb.push(u16::from(self.color_mode_data[256 + idx]) * 257);
                    rgb.push(u16::from(self.color_mode_data[512 + idx]) * 257);
                }
            }
            ColorMode::Rgb => {
                let r_plane = &self.composite[0];
                let g_plane = &self.composite[1];
                let b_plane = &self.composite[2];
                for i in 0..pixels {
                    rgb.push(r_plane.sample_u16_full(i, self.depth));
                    rgb.push(g_plane.sample_u16_full(i, self.depth));
                    rgb.push(b_plane.sample_u16_full(i, self.depth));
                }
            }
            ColorMode::Cmyk => {
                let c_plane = &self.composite[0];
                let m_plane = &self.composite[1];
                let y_plane = &self.composite[2];
                let k_plane = &self.composite[3];
                for i in 0..pixels {
                    // PSD stores inverted CMYK channels (0 = 100% ink, max = 0% ink).
                    let c_inv = f64::from(c_plane.sample_norm_f32(i, self.depth)).clamp(0.0, 1.0);
                    let m_inv = f64::from(m_plane.sample_norm_f32(i, self.depth)).clamp(0.0, 1.0);
                    let y_inv = f64::from(y_plane.sample_norm_f32(i, self.depth)).clamp(0.0, 1.0);
                    let k_inv = f64::from(k_plane.sample_norm_f32(i, self.depth)).clamp(0.0, 1.0);
                    rgb.push(f64_to_u16(c_inv * k_inv));
                    rgb.push(f64_to_u16(m_inv * k_inv));
                    rgb.push(f64_to_u16(y_inv * k_inv));
                }
            }
            ColorMode::Multichannel => {
                if self.composite.len() >= 3 {
                    let c0 = &self.composite[0];
                    let c1 = &self.composite[1];
                    let c2 = &self.composite[2];
                    for i in 0..pixels {
                        rgb.push(c0.sample_u16_full(i, self.depth));
                        rgb.push(c1.sample_u16_full(i, self.depth));
                        rgb.push(c2.sample_u16_full(i, self.depth));
                    }
                } else {
                    let c0 = &self.composite[0];
                    for i in 0..pixels {
                        let g = c0.sample_u16_full(i, self.depth);
                        rgb.push(g);
                        rgb.push(g);
                        rgb.push(g);
                    }
                }
            }
            ColorMode::Lab => {
                let l_plane = &self.composite[0];
                let a_plane = &self.composite[1];
                let b_plane = &self.composite[2];
                for i in 0..pixels {
                    let (l_star, a_star, b_star) = match self.depth {
                        Depth::Eight => (
                            f64::from(l_plane.samples[i].min(255)) * (100.0 / 255.0),
                            f64::from(a_plane.samples[i].min(255)) - 128.0,
                            f64::from(b_plane.samples[i].min(255)) - 128.0,
                        ),
                        Depth::Sixteen => (
                            f64::from(l_plane.samples[i]) * (100.0 / 65_535.0),
                            (f64::from(a_plane.samples[i]) - 32_768.0) / 256.0,
                            (f64::from(b_plane.samples[i]) - 32_768.0) / 256.0,
                        ),
                        Depth::ThirtyTwo => (
                            f64::from(l_plane.sample_norm_f32(i, self.depth)) * 100.0,
                            f64::from(a_plane.sample_norm_f32(i, self.depth)) * 256.0 - 128.0,
                            f64::from(b_plane.sample_norm_f32(i, self.depth)) * 256.0 - 128.0,
                        ),
                        Depth::One => (0.0, 0.0, 0.0),
                    };
                    let (r, g, b) = lab_to_srgb16(l_star, a_star, b_star);
                    rgb.push(r);
                    rgb.push(g);
                    rgb.push(b);
                }
            }
        }
        Ok((rgb, alpha))
    }
}

/// Converts a 16-bit RGB(+optional Alpha) picture into native planes and colour
/// mode data for any supported [`ColorMode`] and [`Depth`].
pub fn convert_rgb16_to_planes(
    width: u32,
    height: u32,
    rgb: &[u16],
    alpha: Option<&[u16]>,
    mode: ColorMode,
    depth: Depth,
) -> Result<(Vec<Plane>, Vec<u8>), String> {
    mode.validate_depth(depth)?;
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or("picture dimensions overflow")?;
    if rgb.len() != pixels.checked_mul(3).ok_or("picture size overflows")? {
        return Err("RGB buffer does not match picture dimensions".to_owned());
    }
    if let Some(a) = alpha {
        if a.len() != pixels {
            return Err("alpha buffer does not match picture dimensions".to_owned());
        }
    }

    let make_alpha_plane = |a: &[u16]| -> Plane {
        match depth {
            Depth::One => Plane::new(a.iter().map(|&v| u16::from(v >= 32_768)).collect()),
            Depth::Eight => Plane::new(a.iter().map(|&v| u16::from(u16_to_u8(v))).collect()),
            Depth::Sixteen => Plane::new(a.to_vec()),
            Depth::ThirtyTwo => {
                Plane::from_f32(a.iter().map(|&v| f32::from(v) / 65_535.0).collect())
            }
        }
    };

    let mut mode_data = Vec::new();
    let mut planes: Vec<Plane> = match mode {
        ColorMode::Bitmap => {
            let mut bits = Vec::with_capacity(pixels);
            for i in 0..pixels {
                let y = luma_norm(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]);
                // In PSD bitmap mode, 0 means white and 1 means black.
                bits.push(if y < 0.5 { 1u16 } else { 0u16 });
            }
            vec![Plane::new(bits)]
        }
        ColorMode::Grayscale | ColorMode::Duotone => {
            if mode == ColorMode::Duotone {
                mode_data = default_duotone_color_mode_data();
            }
            let plane = match depth {
                Depth::Eight => Plane::new(
                    (0..pixels)
                        .map(|i| {
                            let y = luma_norm(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]);
                            u16::from((y * 255.0).round().clamp(0.0, 255.0) as u8)
                        })
                        .collect(),
                ),
                Depth::Sixteen => Plane::new(
                    (0..pixels)
                        .map(|i| f64_to_u16(luma_norm(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2])))
                        .collect(),
                ),
                Depth::ThirtyTwo => Plane::from_f32(
                    (0..pixels)
                        .map(|i| luma_norm(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]) as f32)
                        .collect(),
                ),
                Depth::One => unreachable!("validated above"),
            };
            vec![plane]
        }
        ColorMode::Indexed => {
            let (indices, palette) = quantize_rgb16_to_indexed(rgb, pixels);
            mode_data = palette;
            vec![Plane::new(indices)]
        }
        ColorMode::Rgb | ColorMode::Multichannel => match depth {
            Depth::Eight => {
                let mut r = Vec::with_capacity(pixels);
                let mut g = Vec::with_capacity(pixels);
                let mut b = Vec::with_capacity(pixels);
                for i in 0..pixels {
                    r.push(u16::from(u16_to_u8(rgb[i * 3])));
                    g.push(u16::from(u16_to_u8(rgb[i * 3 + 1])));
                    b.push(u16::from(u16_to_u8(rgb[i * 3 + 2])));
                }
                vec![Plane::new(r), Plane::new(g), Plane::new(b)]
            }
            Depth::Sixteen => {
                let mut r = Vec::with_capacity(pixels);
                let mut g = Vec::with_capacity(pixels);
                let mut b = Vec::with_capacity(pixels);
                for i in 0..pixels {
                    r.push(rgb[i * 3]);
                    g.push(rgb[i * 3 + 1]);
                    b.push(rgb[i * 3 + 2]);
                }
                vec![Plane::new(r), Plane::new(g), Plane::new(b)]
            }
            Depth::ThirtyTwo => {
                let mut r = Vec::with_capacity(pixels);
                let mut g = Vec::with_capacity(pixels);
                let mut b = Vec::with_capacity(pixels);
                for i in 0..pixels {
                    r.push(f32::from(rgb[i * 3]) / 65_535.0);
                    g.push(f32::from(rgb[i * 3 + 1]) / 65_535.0);
                    b.push(f32::from(rgb[i * 3 + 2]) / 65_535.0);
                }
                vec![Plane::from_f32(r), Plane::from_f32(g), Plane::from_f32(b)]
            }
            Depth::One => unreachable!("validated above"),
        },
        ColorMode::Cmyk => {
            let mut c_f = Vec::with_capacity(pixels);
            let mut m_f = Vec::with_capacity(pixels);
            let mut y_f = Vec::with_capacity(pixels);
            let mut k_f = Vec::with_capacity(pixels);
            for i in 0..pixels {
                let r = f64::from(rgb[i * 3]) / 65_535.0;
                let g = f64::from(rgb[i * 3 + 1]) / 65_535.0;
                let b = f64::from(rgb[i * 3 + 2]) / 65_535.0;
                // Inverted PSD CMYK samples range from 0.0 at full ink to 1.0 at zero ink.
                let k_inv = r.max(g).max(b);
                let (c_inv, m_inv, y_inv) = if k_inv > 0.0 {
                    (r / k_inv, g / k_inv, b / k_inv)
                } else {
                    (1.0, 1.0, 1.0)
                };
                c_f.push(c_inv);
                m_f.push(m_inv);
                y_f.push(y_inv);
                k_f.push(k_inv);
            }
            let pack = |vals: Vec<f64>| -> Plane {
                match depth {
                    Depth::Eight => Plane::new(
                        vals.into_iter()
                            .map(|v| u16::from((v * 255.0).round().clamp(0.0, 255.0) as u8))
                            .collect(),
                    ),
                    Depth::Sixteen => Plane::new(vals.into_iter().map(f64_to_u16).collect()),
                    Depth::ThirtyTwo => {
                        Plane::from_f32(vals.into_iter().map(|v| v as f32).collect())
                    }
                    Depth::One => unreachable!("validated above"),
                }
            };
            vec![pack(c_f), pack(m_f), pack(y_f), pack(k_f)]
        }
        ColorMode::Lab => {
            let mut l_vals = Vec::with_capacity(pixels);
            let mut a_vals = Vec::with_capacity(pixels);
            let mut b_vals = Vec::with_capacity(pixels);
            for i in 0..pixels {
                let (l_star, a_star, b_star) =
                    srgb16_to_lab(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]);
                l_vals.push(l_star);
                a_vals.push(a_star);
                b_vals.push(b_star);
            }
            match depth {
                Depth::Eight => vec![
                    Plane::new(
                        l_vals
                            .into_iter()
                            .map(|l| u16::from((l * 2.55).round().clamp(0.0, 255.0) as u8))
                            .collect(),
                    ),
                    Plane::new(
                        a_vals
                            .into_iter()
                            .map(|a| u16::from((a + 128.0).round().clamp(0.0, 255.0) as u8))
                            .collect(),
                    ),
                    Plane::new(
                        b_vals
                            .into_iter()
                            .map(|b| u16::from((b + 128.0).round().clamp(0.0, 255.0) as u8))
                            .collect(),
                    ),
                ],
                Depth::Sixteen => vec![
                    Plane::new(
                        l_vals
                            .into_iter()
                            .map(|l| (l * (65_535.0 / 100.0)).round().clamp(0.0, 65_535.0) as u16)
                            .collect(),
                    ),
                    Plane::new(
                        a_vals
                            .into_iter()
                            .map(|a| ((a + 128.0) * 256.0).round().clamp(0.0, 65_535.0) as u16)
                            .collect(),
                    ),
                    Plane::new(
                        b_vals
                            .into_iter()
                            .map(|b| ((b + 128.0) * 256.0).round().clamp(0.0, 65_535.0) as u16)
                            .collect(),
                    ),
                ],
                Depth::ThirtyTwo => vec![
                    Plane::from_f32(l_vals.into_iter().map(|l| (l / 100.0) as f32).collect()),
                    Plane::from_f32(
                        a_vals
                            .into_iter()
                            .map(|a| ((a + 128.0) / 256.0) as f32)
                            .collect(),
                    ),
                    Plane::from_f32(
                        b_vals
                            .into_iter()
                            .map(|b| ((b + 128.0) / 256.0) as f32)
                            .collect(),
                    ),
                ],
                Depth::One => unreachable!("validated above"),
            }
        }
    };

    // PSD bitmap mode has a single monochrome channel. All other colour
    // modes carry the alpha plane when supplied.
    if mode != ColorMode::Bitmap {
        if let Some(a) = alpha {
            planes.push(make_alpha_plane(a));
        }
    }
    Ok((planes, mode_data))
}

/// Converts a 16-bit RGB(+optional Alpha) picture into layer channels for any
/// supported [`ColorMode`] and [`Depth`].
pub fn convert_rgb16_to_layer_channels(
    width: u32,
    height: u32,
    rgb: &[u16],
    alpha: Option<&[u16]>,
    mode: ColorMode,
    depth: Depth,
) -> Result<Vec<LayerChannel>, String> {
    let (planes, _) = convert_rgb16_to_planes(width, height, rgb, alpha, mode, depth)?;
    let has_alpha = mode != ColorMode::Bitmap && alpha.is_some();
    let base_count = if has_alpha {
        planes.len().saturating_sub(1)
    } else {
        planes.len()
    };
    let mut channels = Vec::with_capacity(planes.len());
    for (index, plane) in planes.into_iter().enumerate() {
        let id = if has_alpha && index == base_count {
            CHANNEL_TRANSPARENCY
        } else {
            index as i16
        };
        channels.push(LayerChannel::from_plane(id, width, height, plane));
    }
    Ok(channels)
}

/// Builds the required duotone colour-mode data block with one black ink
/// and an identity transfer curve.
fn default_duotone_color_mode_data() -> Vec<u8> {
    let mut out = Vec::with_capacity(524);
    // Version = 1, number of inks = 1.
    out.extend_from_slice(&1u16.to_be_bytes());
    out.extend_from_slice(&1u16.to_be_bytes());
    // 4 ink colour descriptors (10 bytes each: colour space 0=RGB + 4 u16 components).
    for _ in 0..4 {
        out.extend_from_slice(&[0u8; 10]);
    }
    // 4 ink names (64-byte Pascal strings each; first ink is "Black").
    let mut black_name = [0u8; 64];
    let label = b"Black";
    black_name[0] = label.len() as u8;
    black_name[1..1 + label.len()].copy_from_slice(label);
    out.extend_from_slice(&black_name);
    for _ in 0..3 {
        out.extend_from_slice(&[0u8; 64]);
    }
    // 4 transfer curves (13 i16 control points each; -1 means unset, 0..=1000 for endpoints).
    for ink in 0..4 {
        for point in 0..13 {
            let value: i16 = if ink == 0 && point == 0 {
                0
            } else if ink == 0 && point == 12 {
                1000
            } else {
                -1
            };
            out.extend_from_slice(&value.to_be_bytes());
        }
    }
    // 4 overprint colour descriptors (10 bytes each) + override flag (2 bytes) + 4 halftone flags.
    out.extend_from_slice(&[0u8; 40]);
    out.extend_from_slice(&[0u8; 10]);
    out
}

/// Quantizes an RGB16 buffer into 8-bit palette indices and a 768-byte
/// non-interleaved PSD colour table (`256 R`, `256 G`, `256 B`).
///
/// Images with at most 256 unique RGB8 colours are indexed losslessly. Images
/// with more than 256 unique RGB8 colours use deterministic median-cut
/// quantization to build a 256-entry palette and nearest-colour mapping.
fn quantize_rgb16_to_indexed(rgb: &[u16], pixels: usize) -> (Vec<u16>, Vec<u8>) {
    let mut rgb8 = Vec::with_capacity(pixels);
    let mut unique: BTreeMap<[u8; 3], u32> = BTreeMap::new();
    for i in 0..pixels {
        let c = [
            u16_to_u8(rgb[i * 3]),
            u16_to_u8(rgb[i * 3 + 1]),
            u16_to_u8(rgb[i * 3 + 2]),
        ];
        rgb8.push(c);
        *unique.entry(c).or_insert(0) += 1;
    }

    let palette_rgb: Vec<[u8; 3]> = if unique.len() <= 256 {
        unique.keys().copied().collect()
    } else {
        median_cut_palette(&unique, 256)
    };

    let mut mode_data = vec![0u8; 768];
    for (idx, c) in palette_rgb.iter().enumerate().take(256) {
        mode_data[idx] = c[0];
        mode_data[256 + idx] = c[1];
        mode_data[512 + idx] = c[2];
    }

    let indices = if unique.len() <= 256 {
        let lookup: BTreeMap<[u8; 3], u16> = palette_rgb
            .iter()
            .enumerate()
            .map(|(idx, &c)| (c, idx as u16))
            .collect();
        rgb8.into_iter().map(|c| lookup[&c]).collect()
    } else {
        let mut cache: BTreeMap<[u8; 3], u16> = BTreeMap::new();
        rgb8.into_iter()
            .map(|c| {
                *cache.entry(c).or_insert_with(|| {
                    let mut best_idx = 0usize;
                    let mut best_dist = u32::MAX;
                    for (idx, p) in palette_rgb.iter().enumerate() {
                        let dr = i32::from(c[0]) - i32::from(p[0]);
                        let dg = i32::from(c[1]) - i32::from(p[1]);
                        let db = i32::from(c[2]) - i32::from(p[2]);
                        let dist = (dr * dr + dg * dg + db * db) as u32;
                        if dist < best_dist {
                            best_dist = dist;
                            best_idx = idx;
                            if dist == 0 {
                                break;
                            }
                        }
                    }
                    best_idx as u16
                })
            })
            .collect()
    };

    (indices, mode_data)
}

/// Deterministic median-cut colour quantizer producing up to `max_colors` RGB8 entries.
fn median_cut_palette(histogram: &BTreeMap<[u8; 3], u32>, max_colors: usize) -> Vec<[u8; 3]> {
    let entries: Vec<([u8; 3], u32)> = histogram.iter().map(|(&c, &w)| (c, w)).collect();
    let mut boxes: Vec<Vec<([u8; 3], u32)>> = vec![entries];

    let box_range = |items: &[([u8; 3], u32)]| -> (usize, u8) {
        let mut min = [255u8; 3];
        let mut max = [0u8; 3];
        for &(c, _) in items {
            for ch in 0..3 {
                min[ch] = min[ch].min(c[ch]);
                max[ch] = max[ch].max(c[ch]);
            }
        }
        let mut best_ch = 0usize;
        let mut best_span = 0u8;
        for ch in 0..3 {
            let span = max[ch].saturating_sub(min[ch]);
            if span > best_span {
                best_span = span;
                best_ch = ch;
            }
        }
        (best_ch, best_span)
    };

    while boxes.len() < max_colors {
        let mut split_idx = None;
        let mut best_span = 0u8;
        for (idx, b) in boxes.iter().enumerate() {
            if b.len() < 2 {
                continue;
            }
            let (_, span) = box_range(b);
            if span > best_span {
                best_span = span;
                split_idx = Some(idx);
            }
        }
        let Some(idx) = split_idx else {
            break;
        };
        let mut bucket = boxes.swap_remove(idx);
        let (ch, _) = box_range(&bucket);
        bucket.sort_by_key(|&(c, _)| (c[ch], c[0], c[1], c[2]));
        let total_weight: u64 = bucket.iter().map(|&(_, w)| u64::from(w)).sum();
        let half = total_weight / 2;
        let mut accum = 0u64;
        let mut mid = 1usize;
        for (pos, &(_, w)) in bucket.iter().enumerate() {
            accum += u64::from(w);
            if accum >= half && pos + 1 < bucket.len() {
                mid = pos + 1;
                break;
            }
        }
        let right = bucket.split_off(mid);
        boxes.push(bucket);
        boxes.push(right);
    }

    let mut palette = Vec::with_capacity(boxes.len());
    for b in boxes {
        let mut sum = [0u64; 3];
        let mut total = 0u64;
        for (c, w) in b {
            let w = u64::from(w);
            sum[0] += u64::from(c[0]) * w;
            sum[1] += u64::from(c[1]) * w;
            sum[2] += u64::from(c[2]) * w;
            total += w;
        }
        if total > 0 {
            palette.push([
                ((sum[0] + total / 2) / total) as u8,
                ((sum[1] + total / 2) / total) as u8,
                ((sum[2] + total / 2) / total) as u8,
            ]);
        }
    }
    palette
}

fn u16_to_u8(sample: u16) -> u8 {
    ((u32::from(sample) * 255 + 32_768) / 65_535) as u8
}

fn f32_to_u16(value: f32) -> u16 {
    if !value.is_finite() {
        return 0;
    }
    (value.clamp(0.0, 1.0) * 65_535.0).round() as u16
}

fn f64_to_u16(value: f64) -> u16 {
    if !value.is_finite() {
        return 0;
    }
    (value.clamp(0.0, 1.0) * 65_535.0).round() as u16
}

fn luma_norm(r: u16, g: u16, b: u16) -> f64 {
    (0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b)) / 65_535.0
}

fn srgb_to_linear(v: f64) -> f64 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(v: f64) -> f64 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Converts 16-bit sRGB to CIE L*a*b* (D65 reference white).
fn srgb16_to_lab(r: u16, g: u16, b: u16) -> (f64, f64, f64) {
    let rl = srgb_to_linear(f64::from(r) / 65_535.0);
    let gl = srgb_to_linear(f64::from(g) / 65_535.0);
    let bl = srgb_to_linear(f64::from(b) / 65_535.0);
    let x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047;
    let y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl;
    let z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.08883;
    let f = |t: f64| -> f64 {
        const EPSILON: f64 = 216.0 / 24389.0;
        const KAPPA: f64 = 24389.0 / 27.0;
        if t > EPSILON {
            t.cbrt()
        } else {
            (KAPPA * t + 16.0) / 116.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    let l_star = (116.0 * fy - 16.0).clamp(0.0, 100.0);
    let a_star = (500.0 * (fx - fy)).clamp(-128.0, 127.0);
    let b_star = (200.0 * (fy - fz)).clamp(-128.0, 127.0);
    (l_star, a_star, b_star)
}

/// Converts CIE L*a*b* (D65 reference white) to 16-bit sRGB.
fn lab_to_srgb16(l_star: f64, a_star: f64, b_star: f64) -> (u16, u16, u16) {
    const EPSILON: f64 = 216.0 / 24389.0;
    const KAPPA: f64 = 24389.0 / 27.0;
    let fy = (l_star + 16.0) / 116.0;
    let fx = a_star / 500.0 + fy;
    let fz = fy - b_star / 200.0;
    let inv = |f: f64| -> f64 {
        let f3 = f * f * f;
        if f3 > EPSILON {
            f3
        } else {
            (116.0 * f - 16.0) / KAPPA
        }
    };
    let x = inv(fx) * 0.95047;
    let y = if l_star > KAPPA * EPSILON {
        fy * fy * fy
    } else {
        l_star / KAPPA
    };
    let z = inv(fz) * 1.08883;
    let rl = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
    let gl = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
    let bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
    (
        f64_to_u16(linear_to_srgb(rl)),
        f64_to_u16(linear_to_srgb(gl)),
        f64_to_u16(linear_to_srgb(bl)),
    )
}

/// A reader that walks the bytes of a document.
struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    /// A reader that starts at the first byte of the document.
    fn new(data: &'a [u8]) -> Cursor<'a> {
        Cursor { data, at: 0 }
    }

    /// The number of bytes the reader has not walked over yet.
    fn remaining(&self) -> usize {
        self.data.len() - self.at
    }

    /// Takes the next bytes of the document.
    fn take(&mut self, count: usize) -> Result<&'a [u8], String> {
        let end = self
            .at
            .checked_add(count)
            .ok_or("the offsets of the document overflow")?;
        if end > self.data.len() {
            return Err("the document ends before the field it holds".to_owned());
        }
        let slice = &self.data[self.at..end];
        self.at = end;
        Ok(slice)
    }

    /// Takes the next byte of the document.
    fn byte(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    /// Takes the next two bytes of the document.
    fn u16(&mut self) -> Result<u16, String> {
        let bytes = self.take(2)?;
        Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
    }

    /// Takes the next four bytes of the document.
    fn u32(&mut self) -> Result<u32, String> {
        let bytes = self.take(4)?;
        Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    /// Takes the next eight bytes of the document.
    fn u64(&mut self) -> Result<u64, String> {
        let bytes = self.take(8)?;
        Ok(u64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }
}

/// Serializes one scanline of samples into big-endian encoded bytes.
fn row_to_bytes(
    samples_u16: &[u16],
    samples_f32: Option<&[f32]>,
    row: usize,
    width: usize,
    depth: Depth,
) -> Result<Vec<u8>, String> {
    let start = row.checked_mul(width).ok_or("scanline offset overflows")?;
    let end = start
        .checked_add(width)
        .ok_or("scanline offset overflows")?;
    match depth {
        Depth::One => {
            let slice = samples_u16
                .get(start..end)
                .ok_or("channel does not hold enough 1-bit samples")?;
            let row_len = width.div_ceil(8);
            let mut bytes = vec![0u8; row_len];
            for (x, &sample) in slice.iter().enumerate() {
                if sample != 0 {
                    bytes[x / 8] |= 0x80 >> (x % 8);
                }
            }
            Ok(bytes)
        }
        Depth::Eight => {
            let slice = samples_u16
                .get(start..end)
                .ok_or("channel does not hold enough 8-bit samples")?;
            Ok(slice.iter().map(|&sample| sample as u8).collect())
        }
        Depth::Sixteen => {
            let slice = samples_u16
                .get(start..end)
                .ok_or("channel does not hold enough 16-bit samples")?;
            let mut bytes = Vec::with_capacity(width * 2);
            for &sample in slice {
                bytes.extend_from_slice(&sample.to_be_bytes());
            }
            Ok(bytes)
        }
        Depth::ThirtyTwo => {
            let mut bytes = Vec::with_capacity(width * 4);
            if let Some(floats) = samples_f32 {
                let slice = floats
                    .get(start..end)
                    .ok_or("channel does not hold enough 32-bit float samples")?;
                for &sample in slice {
                    bytes.extend_from_slice(&sample.to_be_bytes());
                }
            } else {
                let slice = samples_u16
                    .get(start..end)
                    .ok_or("channel does not hold enough samples for 32-bit float")?;
                for &sample in slice {
                    let f = f32::from(sample) / 65_535.0;
                    bytes.extend_from_slice(&f.to_be_bytes());
                }
            }
            Ok(bytes)
        }
    }
}

/// Serializes every scanline of one channel into packed big-endian bytes.
fn channel_to_bytes(
    samples_u16: &[u16],
    samples_f32: Option<&[f32]>,
    width: u32,
    height: u32,
    depth: Depth,
) -> Result<Vec<u8>, String> {
    let row_len = depth.row_bytes(width)?;
    let total = row_len
        .checked_mul(height as usize)
        .ok_or("channel byte size overflows")?;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|e| format!("cannot allocate channel byte buffer: {e}"))?;
    for row in 0..height as usize {
        let bytes = row_to_bytes(samples_u16, samples_f32, row, width as usize, depth)?;
        out.extend_from_slice(&bytes);
    }
    Ok(out)
}

/// Decodes packed big-endian bytes of one channel into a [`Plane`].
fn bytes_to_plane(bytes: &[u8], width: u32, height: u32, depth: Depth) -> Result<Plane, String> {
    let w = width as usize;
    let h = height as usize;
    let row_len = depth.row_bytes(width)?;
    let expected = row_len
        .checked_mul(h)
        .ok_or("channel byte size overflows")?;
    if bytes.len() < expected {
        return Err("the picture data ends before the channel it holds".to_owned());
    }
    let pixels = w.checked_mul(h).ok_or("picture pixel count overflows")?;
    match depth {
        Depth::One => {
            let mut samples = Vec::new();
            samples
                .try_reserve_exact(pixels)
                .map_err(|e| format!("cannot allocate 1-bit plane: {e}"))?;
            for row in 0..h {
                let row_slice = &bytes[row * row_len..(row + 1) * row_len];
                for x in 0..w {
                    let bit = (row_slice[x / 8] >> (7 - (x % 8))) & 1;
                    samples.push(u16::from(bit));
                }
            }
            Ok(Plane::new(samples))
        }
        Depth::Eight => {
            let mut samples = Vec::new();
            samples
                .try_reserve_exact(pixels)
                .map_err(|e| format!("cannot allocate 8-bit plane: {e}"))?;
            samples.extend(bytes[..expected].iter().map(|&b| u16::from(b)));
            Ok(Plane::new(samples))
        }
        Depth::Sixteen => {
            let mut samples = Vec::new();
            samples
                .try_reserve_exact(pixels)
                .map_err(|e| format!("cannot allocate 16-bit plane: {e}"))?;
            for pair in bytes[..expected].chunks_exact(2) {
                samples.push(u16::from_be_bytes([pair[0], pair[1]]));
            }
            Ok(Plane::new(samples))
        }
        Depth::ThirtyTwo => {
            let mut samples = Vec::new();
            samples
                .try_reserve_exact(pixels)
                .map_err(|e| format!("cannot allocate 32-bit float plane: {e}"))?;
            for quad in bytes[..expected].chunks_exact(4) {
                samples.push(f32::from_be_bytes([quad[0], quad[1], quad[2], quad[3]]));
            }
            Ok(Plane::from_f32(samples))
        }
    }
}

/// Unpacks one row of a channel that is stored with the run length encoding.
fn packbits_decode(data: &[u8], expected: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(expected);
    let mut at = 0usize;
    while at < data.len() && out.len() < expected {
        let header = data[at] as i8;
        at += 1;
        if header >= 0 {
            let count = header as usize + 1;
            let end = at
                .checked_add(count)
                .ok_or("the run length data overflows")?;
            if end > data.len() {
                return Err("the run length data ends inside a run of bytes".to_owned());
            }
            out.extend_from_slice(&data[at..end]);
            at = end;
        } else if header != -128 {
            let count = (-(i32::from(header)) + 1) as usize;
            let value = *data
                .get(at)
                .ok_or("the run length data ends inside a repeated byte")?;
            at += 1;
            for _ in 0..count {
                if out.len() == expected {
                    break;
                }
                out.push(value);
            }
        }
    }
    if out.len() != expected {
        return Err(format!(
            "the run length data holds {} bytes where {expected} are needed",
            out.len()
        ));
    }
    Ok(out)
}

/// Packs the rows of one channel with the run length encoding.
fn pack_rows(
    samples_u16: &[u16],
    samples_f32: Option<&[f32]>,
    width: u32,
    height: u32,
    depth: Depth,
    large: bool,
) -> Result<(Vec<u32>, Vec<u8>), String> {
    let bytes_per_row = depth.row_bytes(width)?;
    if !large && bytes_per_row > u16::MAX as usize {
        return Err(
            "a row of this picture is wider than the run length encoding counts; use the zip compression"
                .to_owned(),
        );
    }
    let mut counts = Vec::with_capacity(height as usize);
    let mut packed = Vec::new();
    for row in 0..height as usize {
        let bytes = row_to_bytes(samples_u16, samples_f32, row, width as usize, depth)?;
        let row_bytes = packbits_encode(&bytes);
        if !large && row_bytes.len() > u16::MAX as usize {
            return Err(
                "a packed row of this picture is wider than the run length table counts; use the zip compression"
                    .to_owned(),
            );
        }
        counts.push(row_bytes.len() as u32);
        packed.extend_from_slice(&row_bytes);
    }
    Ok((counts, packed))
}

/// Unpacks the rows of one channel that is stored with the run length encoding.
fn unpack_rows(
    counts: &[u32],
    packed: &[u8],
    width: u32,
    height: u32,
    depth: Depth,
) -> Result<Plane, String> {
    let bytes_per_row = depth.row_bytes(width)?;
    let total_bytes = bytes_per_row
        .checked_mul(height as usize)
        .ok_or("channel byte size overflows")?;
    let mut raw = Vec::new();
    raw.try_reserve_exact(total_bytes)
        .map_err(|e| format!("cannot allocate unpacked channel buffer: {e}"))?;
    let mut at = 0usize;
    for row in 0..height as usize {
        let count = *counts
            .get(row)
            .ok_or("the run length table holds fewer rows than the picture has")?
            as usize;
        let end = at
            .checked_add(count)
            .ok_or("the run length data overflows")?;
        if end > packed.len() {
            return Err("the run length data holds fewer rows than the table names".to_owned());
        }
        let bytes = packbits_decode(&packed[at..end], bytes_per_row)?;
        raw.extend_from_slice(&bytes);
        at = end;
    }
    bytes_to_plane(&raw, width, height, depth)
}

/// Applies horizontal prediction to raw big-endian channel bytes per row.
///
/// - 1-bit and 8-bit: wrapping byte horizontal differencing per row.
/// - 16-bit: wrapping big-endian 16-bit sample horizontal differencing per row.
/// - 32-bit float uses TIFF Predictor 3. Separate each scanline into four
///   byte planes, then apply horizontal byte differencing across the row.
fn predict_bytes(raw: &[u8], width: u32, rows: usize, depth: Depth) -> Result<Vec<u8>, String> {
    let row_len = depth.row_bytes(width)?;
    let expected = row_len
        .checked_mul(rows)
        .ok_or("prediction buffer overflows")?;
    if raw.len() != expected {
        return Err("prediction input length mismatch".to_owned());
    }
    let mut out = vec![0u8; expected];
    match depth {
        Depth::One | Depth::Eight => {
            for row in 0..rows {
                let s = row * row_len;
                if row_len > 0 {
                    out[s] = raw[s];
                    for i in 1..row_len {
                        out[s + i] = raw[s + i].wrapping_sub(raw[s + i - 1]);
                    }
                }
            }
        }
        Depth::Sixteen => {
            let w = width as usize;
            for row in 0..rows {
                let s = row * row_len;
                let mut prev = 0u16;
                for x in 0..w {
                    let off = s + x * 2;
                    let cur = u16::from_be_bytes([raw[off], raw[off + 1]]);
                    let diff = if x == 0 { cur } else { cur.wrapping_sub(prev) };
                    out[off..off + 2].copy_from_slice(&diff.to_be_bytes());
                    prev = cur;
                }
            }
        }
        Depth::ThirtyTwo => {
            let w = width as usize;
            let mut shuffled = vec![0u8; row_len];
            for row in 0..rows {
                let s = row * row_len;
                // Deinterleave 4 big-endian bytes per pixel into 4 contiguous byte planes.
                for x in 0..w {
                    let off = s + x * 4;
                    shuffled[x] = raw[off];
                    shuffled[w + x] = raw[off + 1];
                    shuffled[2 * w + x] = raw[off + 2];
                    shuffled[3 * w + x] = raw[off + 3];
                }
                if row_len > 0 {
                    out[s] = shuffled[0];
                    for i in 1..row_len {
                        out[s + i] = shuffled[i].wrapping_sub(shuffled[i - 1]);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Reverses [`predict_bytes`] to recover big-endian raw channel bytes.
fn unpredict_bytes(delta: &[u8], width: u32, rows: usize, depth: Depth) -> Result<Vec<u8>, String> {
    let row_len = depth.row_bytes(width)?;
    let expected = row_len
        .checked_mul(rows)
        .ok_or("prediction buffer overflows")?;
    if delta.len() != expected {
        return Err("prediction input length mismatch".to_owned());
    }
    let mut out = vec![0u8; expected];
    match depth {
        Depth::One | Depth::Eight => {
            for row in 0..rows {
                let s = row * row_len;
                if row_len > 0 {
                    out[s] = delta[s];
                    for i in 1..row_len {
                        out[s + i] = out[s + i - 1].wrapping_add(delta[s + i]);
                    }
                }
            }
        }
        Depth::Sixteen => {
            let w = width as usize;
            for row in 0..rows {
                let s = row * row_len;
                let mut acc = 0u16;
                for x in 0..w {
                    let off = s + x * 2;
                    let d = u16::from_be_bytes([delta[off], delta[off + 1]]);
                    acc = if x == 0 { d } else { acc.wrapping_add(d) };
                    out[off..off + 2].copy_from_slice(&acc.to_be_bytes());
                }
            }
        }
        Depth::ThirtyTwo => {
            let w = width as usize;
            let mut accum = vec![0u8; row_len];
            for row in 0..rows {
                let s = row * row_len;
                if row_len > 0 {
                    accum[0] = delta[s];
                    for i in 1..row_len {
                        accum[i] = accum[i - 1].wrapping_add(delta[s + i]);
                    }
                }
                for x in 0..w {
                    let off = s + x * 4;
                    out[off] = accum[x];
                    out[off + 1] = accum[w + x];
                    out[off + 2] = accum[2 * w + x];
                    out[off + 3] = accum[3 * w + x];
                }
            }
        }
    }
    Ok(out)
}

/// Stores the picture of one channel with the given compression.
fn store_channel(
    samples_u16: &[u16],
    samples_f32: Option<&[f32]>,
    width: u32,
    height: u32,
    depth: Depth,
    compression: Compression,
    large: bool,
) -> Result<Vec<u8>, String> {
    match compression {
        Compression::Raw => channel_to_bytes(samples_u16, samples_f32, width, height, depth),
        Compression::Rle => {
            let (counts, packed) =
                pack_rows(samples_u16, samples_f32, width, height, depth, large)?;
            let count_size = if large { 4 } else { 2 };
            let mut out = Vec::with_capacity(counts.len() * count_size + packed.len());
            for count in counts {
                if large {
                    out.extend_from_slice(&count.to_be_bytes());
                } else {
                    out.extend_from_slice(&(count as u16).to_be_bytes());
                }
            }
            out.extend_from_slice(&packed);
            Ok(out)
        }
        Compression::Zip => {
            let bytes = channel_to_bytes(samples_u16, samples_f32, width, height, depth)?;
            Ok(zlib_encode(&bytes, 6))
        }
        Compression::ZipPrediction => {
            let bytes = channel_to_bytes(samples_u16, samples_f32, width, height, depth)?;
            let predicted = predict_bytes(&bytes, width, height as usize, depth)?;
            Ok(zlib_encode(&predicted, 6))
        }
    }
}

/// Reads the picture of one channel that is stored with the given compression.
fn load_channel(
    data: &[u8],
    width: u32,
    height: u32,
    depth: Depth,
    compression: Compression,
    large: bool,
) -> Result<Plane, String> {
    let row_len = depth.row_bytes(width)?;
    let expected_bytes = row_len
        .checked_mul(height as usize)
        .ok_or("the picture of the channel overflows")?;
    match compression {
        Compression::Raw => {
            if data.len() < expected_bytes {
                return Err("the picture data ends before the channel it holds".to_owned());
            }
            bytes_to_plane(&data[..expected_bytes], width, height, depth)
        }
        Compression::Rle => {
            let rows = height as usize;
            let entry_bytes = if large { 4 } else { 2 };
            let table = rows
                .checked_mul(entry_bytes)
                .ok_or("the run length table of the channel overflows")?;
            if data.len() < table {
                return Err("the picture data ends inside the run length table".to_owned());
            }
            let mut counts = Vec::with_capacity(rows);
            for row in 0..rows {
                let at = row * entry_bytes;
                let count = if large {
                    u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
                } else {
                    u32::from(u16::from_be_bytes([data[at], data[at + 1]]))
                };
                counts.push(count);
            }
            unpack_rows(&counts, &data[table..], width, height, depth)
        }
        Compression::Zip | Compression::ZipPrediction => {
            let mut out = Vec::new();
            out.try_reserve_exact(expected_bytes)
                .map_err(|e| format!("cannot allocate inflated channel buffer: {e}"))?;
            inflate_zlib_into_public(data, &mut out, expected_bytes)?;
            if out.len() != expected_bytes {
                return Err(format!(
                    "the packed picture holds {} bytes where {expected_bytes} are needed",
                    out.len()
                ));
            }
            let raw = if compression == Compression::ZipPrediction {
                unpredict_bytes(&out, width, height as usize, depth)?
            } else {
                out
            };
            bytes_to_plane(&raw, width, height, depth)
        }
    }
}

/// Stores the flattened picture of a document with the given compression.
fn store_picture(
    planes: &[Plane],
    width: u32,
    height: u32,
    depth: Depth,
    compression: Compression,
    large: bool,
) -> Result<Vec<u8>, String> {
    match compression {
        Compression::Raw => {
            let mut out = Vec::new();
            for plane in planes {
                out.extend_from_slice(&channel_to_bytes(
                    &plane.samples,
                    plane.samples_f32.as_deref(),
                    width,
                    height,
                    depth,
                )?);
            }
            Ok(out)
        }
        Compression::Rle => {
            let mut counts = Vec::new();
            let mut packed = Vec::new();
            for plane in planes {
                let (rows, bytes) = pack_rows(
                    &plane.samples,
                    plane.samples_f32.as_deref(),
                    width,
                    height,
                    depth,
                    large,
                )?;
                counts.extend(rows);
                packed.extend_from_slice(&bytes);
            }
            let entry_bytes = if large { 4 } else { 2 };
            let mut out = Vec::with_capacity(counts.len() * entry_bytes + packed.len());
            for count in counts {
                if large {
                    out.extend_from_slice(&count.to_be_bytes());
                } else {
                    out.extend_from_slice(&(count as u16).to_be_bytes());
                }
            }
            out.extend_from_slice(&packed);
            Ok(out)
        }
        Compression::Zip => {
            let mut bytes = Vec::new();
            for plane in planes {
                bytes.extend_from_slice(&channel_to_bytes(
                    &plane.samples,
                    plane.samples_f32.as_deref(),
                    width,
                    height,
                    depth,
                )?);
            }
            Ok(zlib_encode(&bytes, 6))
        }
        Compression::ZipPrediction => {
            let mut bytes = Vec::new();
            for plane in planes {
                bytes.extend_from_slice(&channel_to_bytes(
                    &plane.samples,
                    plane.samples_f32.as_deref(),
                    width,
                    height,
                    depth,
                )?);
            }
            let rows = (height as usize)
                .checked_mul(planes.len())
                .ok_or("composite row count overflows")?;
            let predicted = predict_bytes(&bytes, width, rows, depth)?;
            Ok(zlib_encode(&predicted, 6))
        }
    }
}

/// Reads the flattened picture of a document as one [`Plane`] per channel.
fn load_picture(
    picture: &[u8],
    width: u32,
    height: u32,
    depth: Depth,
    count: usize,
    compression: Compression,
    large: bool,
) -> Result<Vec<Plane>, String> {
    let row_len = depth.row_bytes(width)?;
    let plane_bytes = row_len
        .checked_mul(height as usize)
        .ok_or("the picture of the document overflows")?;
    let total_bytes = plane_bytes
        .checked_mul(count)
        .ok_or("the picture of the document overflows")?;
    match compression {
        Compression::Raw => {
            if picture.len() < total_bytes {
                return Err("the picture data ends before the channel it holds".to_owned());
            }
            (0..count)
                .map(|channel| {
                    let start = channel * plane_bytes;
                    let end = start + plane_bytes;
                    bytes_to_plane(&picture[start..end], width, height, depth)
                })
                .collect()
        }
        Compression::Rle => {
            let rows = (height as usize)
                .checked_mul(count)
                .ok_or("the run length table of the picture overflows")?;
            let entry_bytes = if large { 4 } else { 2 };
            let table = rows
                .checked_mul(entry_bytes)
                .ok_or("the run length table of the picture overflows")?;
            if picture.len() < table {
                return Err("the picture data ends inside the run length table".to_owned());
            }
            let mut counts = Vec::with_capacity(rows);
            for row in 0..rows {
                let at = row * entry_bytes;
                let c = if large {
                    u32::from_be_bytes([
                        picture[at],
                        picture[at + 1],
                        picture[at + 2],
                        picture[at + 3],
                    ])
                } else {
                    u32::from(u16::from_be_bytes([picture[at], picture[at + 1]]))
                };
                counts.push(c);
            }
            let h = height as usize;
            let mut planes = Vec::with_capacity(count);
            let mut at = table;
            for channel in 0..count {
                let row_counts = &counts[channel * h..(channel + 1) * h];
                let packed: usize = row_counts.iter().map(|&c| c as usize).sum();
                let end = at
                    .checked_add(packed)
                    .ok_or("the run length data overflows")?;
                if end > picture.len() {
                    return Err(
                        "the run length data holds fewer rows than the table names".to_owned()
                    );
                }
                planes.push(unpack_rows(
                    row_counts,
                    &picture[at..end],
                    width,
                    height,
                    depth,
                )?);
                at = end;
            }
            Ok(planes)
        }
        Compression::Zip | Compression::ZipPrediction => {
            let mut out = Vec::new();
            out.try_reserve_exact(total_bytes)
                .map_err(|e| format!("cannot allocate inflated composite buffer: {e}"))?;
            inflate_zlib_into_public(picture, &mut out, total_bytes)?;
            if out.len() != total_bytes {
                return Err(format!(
                    "the packed picture holds {} bytes where {total_bytes} are needed",
                    out.len()
                ));
            }
            let raw = if compression == Compression::ZipPrediction {
                unpredict_bytes(&out, width, height as usize * count, depth)?
            } else {
                out
            };
            (0..count)
                .map(|channel| {
                    let start = channel * plane_bytes;
                    let end = start + plane_bytes;
                    bytes_to_plane(&raw[start..end], width, height, depth)
                })
                .collect()
        }
    }
}

/// Writes the name of a layer as the padded text the format uses.
fn push_layer_name(out: &mut Vec<u8>, name: &str) {
    let bytes = name.as_bytes();
    let count = bytes.len().min(255);
    out.push(count as u8);
    out.extend_from_slice(&bytes[..count]);
    let padding = (4 - ((count + 1) % 4)) % 4;
    out.extend(std::iter::repeat_n(0u8, padding));
}

/// Writes the record of one layer and notes where the length of the picture
/// of every channel has to be filled in.
fn push_layer_record(out: &mut Vec<u8>, layer: &Layer, large: bool, slots: &mut Vec<usize>) {
    if large {
        out.extend_from_slice(&(layer.top as i64).to_be_bytes());
        out.extend_from_slice(&(layer.left as i64).to_be_bytes());
        out.extend_from_slice(&(layer.bottom as i64).to_be_bytes());
        out.extend_from_slice(&(layer.right as i64).to_be_bytes());
    } else {
        out.extend_from_slice(&layer.top.to_be_bytes());
        out.extend_from_slice(&layer.left.to_be_bytes());
        out.extend_from_slice(&layer.bottom.to_be_bytes());
        out.extend_from_slice(&layer.right.to_be_bytes());
    }
    out.extend_from_slice(&(layer.channels.len() as u16).to_be_bytes());
    for channel in &layer.channels {
        out.extend_from_slice(&channel.id.to_be_bytes());
        slots.push(out.len());
        out.resize(out.len() + if large { 8 } else { 4 }, 0);
    }
    out.extend_from_slice(b"8BIM");
    let mut blend = [b' '; 4];
    for (index, byte) in layer.blend.as_bytes().iter().take(4).enumerate() {
        blend[index] = *byte;
    }
    out.extend_from_slice(&blend);
    out.push(layer.opacity);
    out.push(0);
    out.push(0);
    out.push(0);
    let mut extra = Vec::new();
    extra.extend_from_slice(&0u32.to_be_bytes());
    extra.extend_from_slice(&0u32.to_be_bytes());
    push_layer_name(&mut extra, &layer.name);
    out.extend_from_slice(&(extra.len() as u32).to_be_bytes());
    out.extend_from_slice(&extra);
}

/// Writes the layer information of a document.
fn push_layers(
    out: &mut Vec<u8>,
    layers: &[Layer],
    depth: Depth,
    compression: Compression,
    large: bool,
) -> Result<(), String> {
    if layers.is_empty() {
        return Ok(());
    }
    let mut records = Vec::new();
    records.extend_from_slice(&(layers.len() as i16).to_be_bytes());
    let mut slots = Vec::new();
    for layer in layers {
        push_layer_record(&mut records, layer, large, &mut slots);
    }
    let mut pictures = Vec::new();
    let mut lengths = Vec::with_capacity(slots.len());
    for layer in layers {
        for channel in &layer.channels {
            let mut data = Vec::new();
            data.extend_from_slice(&compression.code().to_be_bytes());
            data.extend_from_slice(&store_channel(
                &channel.samples,
                channel.samples_f32.as_deref(),
                channel.width,
                channel.height,
                depth,
                compression,
                large,
            )?);
            lengths.push(data.len());
            pictures.extend_from_slice(&data);
        }
    }
    for (slot, length) in slots.iter().zip(lengths.iter()) {
        if large {
            records[*slot..slot + 8].copy_from_slice(&(*length as u64).to_be_bytes());
        } else {
            records[*slot..slot + 4].copy_from_slice(&(*length as u32).to_be_bytes());
        }
    }
    let body = records.len() + pictures.len();
    let padding = (4 - (body % 4)) % 4;
    let padded = body + padding;
    if large {
        out.extend_from_slice(&(padded as u64).to_be_bytes());
    } else {
        out.extend_from_slice(&(padded as u32).to_be_bytes());
    }
    out.extend_from_slice(&records);
    out.extend_from_slice(&pictures);
    out.resize(out.len() + padding, 0);
    Ok(())
}

/// Reads the layer and mask block of a document.
fn load_layers(section: &[u8], large: bool, depth: Depth) -> Result<Vec<Layer>, String> {
    if section.is_empty() {
        return Ok(Vec::new());
    }
    let mut inner = Cursor::new(section);
    let info_length = if large {
        inner.u64()? as usize
    } else {
        inner.u32()? as usize
    };
    if info_length == 0 {
        return Ok(Vec::new());
    }
    let info = inner.take(info_length)?;
    let mut reader = Cursor::new(info);
    let count = reader.u16()? as i16;
    let count = count.unsigned_abs() as usize;
    let mut layers = Vec::with_capacity(count);
    let mut ids = Vec::with_capacity(count);
    let mut lengths = Vec::with_capacity(count);
    for _ in 0..count {
        let (top, left, bottom, right) = if large {
            (
                reader.u64()? as i64 as i32,
                reader.u64()? as i64 as i32,
                reader.u64()? as i64 as i32,
                reader.u64()? as i64 as i32,
            )
        } else {
            (
                reader.u32()? as i32,
                reader.u32()? as i32,
                reader.u32()? as i32,
                reader.u32()? as i32,
            )
        };
        let channels = reader.u16()? as usize;
        let mut channel_ids = Vec::with_capacity(channels);
        let mut channel_lengths = Vec::with_capacity(channels);
        for _ in 0..channels {
            channel_ids.push(reader.u16()? as i16);
            channel_lengths.push(if large {
                reader.u64()? as usize
            } else {
                reader.u32()? as usize
            });
        }
        let signature = reader.take(4)?;
        if signature != b"8BIM" {
            return Err("the layer record does not carry the expected signature".to_owned());
        }
        let blend = String::from_utf8_lossy(reader.take(4)?)
            .trim_end()
            .to_owned();
        let opacity = reader.byte()?;
        reader.byte()?;
        reader.byte()?;
        reader.byte()?;
        let extra_length = reader.u32()? as usize;
        let extra = reader.take(extra_length)?;
        let mut extra_reader = Cursor::new(extra);
        let mask_length = extra_reader.u32()? as usize;
        extra_reader.take(mask_length)?;
        let ranges_length = extra_reader.u32()? as usize;
        extra_reader.take(ranges_length)?;
        let name_length = extra_reader.byte()? as usize;
        let name = String::from_utf8_lossy(extra_reader.take(name_length)?)
            .trim_end()
            .to_owned();
        layers.push(Layer {
            name,
            top,
            left,
            bottom,
            right,
            opacity,
            blend,
            channels: Vec::new(),
        });
        ids.push(channel_ids);
        lengths.push(channel_lengths);
    }
    for (index, layer) in layers.iter_mut().enumerate() {
        let width = (layer.right - layer.left).max(0) as u32;
        let height = (layer.bottom - layer.top).max(0) as u32;
        for channel in 0..ids[index].len() {
            let length = lengths[index][channel];
            let data = reader.take(length)?;
            if data.len() < 2 {
                return Err("the picture of a layer channel is too short".to_owned());
            }
            let compression = Compression::from_code(u16::from_be_bytes([data[0], data[1]]))
                .ok_or("the picture of a layer channel carries a compression that is not known")?;
            let plane = if width == 0 || height == 0 {
                Plane::default()
            } else {
                load_channel(&data[2..], width, height, depth, compression, large)?
            };
            layer.channels.push(LayerChannel::from_plane(
                ids[index][channel],
                width,
                height,
                plane,
            ));
        }
    }
    Ok(layers)
}

/// Inspects a PSD/PSB byte buffer's header, colour-mode block, and layer record
/// headers (without decompressing pixel data) to compute the exact resident
/// host bytes [`decode`] will allocate for the composite planes, every expanded
/// layer channel, and the colour-mode data block.
pub fn estimate_decoded_bytes(data: &[u8]) -> Result<u64, String> {
    if data.len() < 26 || &data[0..4] != &SIGNATURE {
        return Ok(0);
    }
    let mut cursor = Cursor::new(data);
    let _sig = cursor.take(4)?;
    let version = cursor.u16()?;
    let large = match version {
        VERSION_BASE => false,
        VERSION_LARGE => true,
        _ => return Ok(0),
    };
    cursor.take(6)?;
    let channels = u64::from(cursor.u16()?);
    let height = u64::from(cursor.u32()?);
    let width = u64::from(cursor.u32()?);
    let depth_bits = cursor.u16()?;
    let _color_mode = cursor.u16()?;
    let Some(depth) = Depth::from_bits(depth_bits) else {
        return Ok(0);
    };
    let sample_bytes = depth.decoded_sample_bytes() as u64;
    let composite_pixels = width
        .checked_mul(height)
        .ok_or("picture dimensions overflow")?;
    let mut total = composite_pixels
        .checked_mul(channels)
        .and_then(|v| v.checked_mul(sample_bytes))
        .ok_or("composite decoded memory estimate overflows")?;

    // Color mode data block (palette or duotone specification).
    let mode_length = cursor.u32()? as usize;
    let _ = cursor.take(mode_length)?;
    total = total
        .checked_add(mode_length as u64)
        .ok_or("decoded memory estimate overflows")?;

    // Image resources block.
    let resource_length = cursor.u32()? as usize;
    let _ = cursor.take(resource_length)?;

    // Layer and mask information block: walk every layer record header and
    // count every expanded channel (width * height * sample_bytes).
    let layer_length = if large {
        cursor.u64()? as usize
    } else {
        cursor.u32()? as usize
    };
    let layer_section = cursor.take(layer_length)?;
    if layer_section.len() >= if large { 8 } else { 4 } {
        let mut inner = Cursor::new(layer_section);
        let info_length = if large {
            inner.u64()? as usize
        } else {
            inner.u32()? as usize
        };
        if info_length > 0 && info_length <= inner.remaining() {
            let info = inner.take(info_length)?;
            let mut reader = Cursor::new(info);
            let count = (reader.u16()? as i16).unsigned_abs() as usize;
            for _ in 0..count {
                let (top, left, bottom, right) = if large {
                    (
                        reader.u64()? as i64,
                        reader.u64()? as i64,
                        reader.u64()? as i64,
                        reader.u64()? as i64,
                    )
                } else {
                    (
                        i64::from(reader.u32()? as i32),
                        i64::from(reader.u32()? as i32),
                        i64::from(reader.u32()? as i32),
                        i64::from(reader.u32()? as i32),
                    )
                };
                let ch_count = u64::from(reader.u16()?);
                let per_ch_meta = if large { 10usize } else { 6usize };
                let meta_len = (ch_count as usize)
                    .checked_mul(per_ch_meta)
                    .ok_or("layer channel metadata overflows")?;
                let _ = reader.take(meta_len)?;
                let sig = reader.take(4)?;
                if sig != b"8BIM" {
                    return Err("the layer record does not carry the expected signature".to_owned());
                }
                // blend (4) + opacity (1) + clipping (1) + flags (1) + filler (1)
                let _ = reader.take(8)?;
                let extra_length = reader.u32()? as usize;
                let _ = reader.take(extra_length)?;

                let lw = right.saturating_sub(left).max(0) as u64;
                let lh = bottom.saturating_sub(top).max(0) as u64;
                let layer_bytes = lw
                    .checked_mul(lh)
                    .and_then(|px| px.checked_mul(ch_count))
                    .and_then(|samples| samples.checked_mul(sample_bytes))
                    .ok_or("layer decoded memory estimate overflows")?;
                total = total
                    .checked_add(layer_bytes)
                    .ok_or("decoded memory estimate overflows")?;
            }
        }
    }
    Ok(total)
}

/// Writes a document into the bytes that carry it.
pub fn encode(document: &Document, compression: Compression) -> Result<Vec<u8>, String> {
    if document.width == 0 || document.height == 0 {
        return Err("a document needs a picture of at least one pixel".to_owned());
    }
    document.color_mode.validate_depth(document.depth)?;
    let pixels = (document.width as usize)
        .checked_mul(document.height as usize)
        .ok_or("the picture of the document overflows")?;
    let min_ch = document.color_mode.min_channels();
    if document.composite.len() < min_ch {
        return Err(format!(
            "a {} document needs at least {min_ch} channel(s)",
            document.color_mode.name()
        ));
    }
    if document.composite.len() > MAX_CHANNELS {
        return Err(format!(
            "the picture of a document carries at most {MAX_CHANNELS} channels"
        ));
    }
    if document.color_mode == ColorMode::Indexed && document.color_mode_data.len() != 768 {
        return Err("an indexed document requires a 768-byte colour table".to_owned());
    }
    for plane in &document.composite {
        if plane.len() != pixels {
            return Err("a channel of the picture does not hold one sample a pixel".to_owned());
        }
    }
    for layer in &document.layers {
        for channel in &layer.channels {
            let expected = (channel.width as usize) * (channel.height as usize);
            if channel.len() != expected {
                return Err("a channel of a layer does not hold one sample a pixel".to_owned());
            }
        }
    }
    let large = document.width > MAX_BASE_DIMENSION || document.height > MAX_BASE_DIMENSION;
    let mut out = Vec::new();
    out.extend_from_slice(&SIGNATURE);
    out.extend_from_slice(&(if large { VERSION_LARGE } else { VERSION_BASE }).to_be_bytes());
    out.extend_from_slice(&[0u8; 6]);
    out.extend_from_slice(&(document.composite.len() as u16).to_be_bytes());
    out.extend_from_slice(&document.height.to_be_bytes());
    out.extend_from_slice(&document.width.to_be_bytes());
    out.extend_from_slice(&document.depth.bits().to_be_bytes());
    out.extend_from_slice(&document.color_mode.code().to_be_bytes());
    // Color mode data section (palette for Indexed, ink spec for Duotone, empty otherwise).
    let mode_data: &[u8] = match document.color_mode {
        ColorMode::Indexed | ColorMode::Duotone => &document.color_mode_data,
        _ => &[],
    };
    out.extend_from_slice(&(mode_data.len() as u32).to_be_bytes());
    out.extend_from_slice(mode_data);
    // Image resource section (empty).
    out.extend_from_slice(&0u32.to_be_bytes());
    // Layer and mask section.
    let mut layers = Vec::new();
    push_layers(
        &mut layers,
        &document.layers,
        document.depth,
        compression,
        large,
    )?;
    let section = if layers.is_empty() {
        0
    } else {
        layers.len() + 4
    };
    if large {
        out.extend_from_slice(&(section as u64).to_be_bytes());
    } else {
        out.extend_from_slice(&(section as u32).to_be_bytes());
    }
    if !layers.is_empty() {
        out.extend_from_slice(&layers);
        out.extend_from_slice(&0u32.to_be_bytes());
    }
    // Flattened composite picture.
    out.extend_from_slice(&compression.code().to_be_bytes());
    out.extend_from_slice(&store_picture(
        &document.composite,
        document.width,
        document.height,
        document.depth,
        compression,
        large,
    )?);
    Ok(out)
}

/// Reads a document from the bytes that carry it.
pub fn decode(data: &[u8]) -> Result<Document, String> {
    let mut cursor = Cursor::new(data);
    let signature = cursor.take(4)?;
    if signature != SIGNATURE {
        return Err("the file does not start with the signature of the format".to_owned());
    }
    let version = cursor.u16()?;
    let large = match version {
        VERSION_BASE => false,
        VERSION_LARGE => true,
        other => return Err(format!("the document carries the unknown version {other}")),
    };
    cursor.take(6)?;
    let channels = cursor.u16()?;
    let height = cursor.u32()?;
    let width = cursor.u32()?;
    let depth_bits = cursor.u16()?;
    let color_mode = cursor.u16()?;
    if width == 0 || height == 0 {
        return Err("the document holds no picture".to_owned());
    }
    let depth = Depth::from_bits(depth_bits)
        .ok_or_else(|| format!("the document carries the depth {depth_bits}, which is not read"))?;
    let mode = ColorMode::from_code(color_mode).ok_or_else(|| {
        format!("the document carries the colour mode {color_mode}, which is not known")
    })?;
    mode.validate_depth(depth)?;
    let count = channels as usize;
    if count < mode.min_channels() || count > MAX_CHANNELS {
        return Err(format!(
            "the {} document carries {count} channels, outside the supported range {}..={MAX_CHANNELS}",
            mode.name(),
            mode.min_channels()
        ));
    }
    // Colour mode data block.
    let mode_length = cursor.u32()? as usize;
    let mode_data = cursor.take(mode_length)?;
    if mode == ColorMode::Indexed && mode_data.len() < 768 {
        return Err("the palette of the indexed document is short".to_owned());
    }
    // Image resource block.
    let resource_length = cursor.u32()? as usize;
    cursor.take(resource_length)?;
    // Layer and mask block.
    let layer_length = if large {
        cursor.u64()? as usize
    } else {
        cursor.u32()? as usize
    };
    let layer_data = cursor.take(layer_length)?;
    // Composite picture.
    let compression = Compression::from_code(cursor.u16()?)
        .ok_or("the document carries a compression that is not known")?;
    let picture = cursor.take(cursor.remaining())?;
    let layers = load_layers(layer_data, large, depth)?;
    let composite = load_picture(picture, width, height, depth, count, compression, large)?;
    Ok(Document {
        width,
        height,
        depth,
        color_mode: mode,
        color_mode_data: mode_data.to_vec(),
        layers,
        composite,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture of a colour that changes from pixel to pixel.
    fn picture(width: u32, height: u32) -> Vec<u16> {
        let mut samples = Vec::with_capacity(width as usize * height as usize * 3);
        for index in 0..width as usize * height as usize {
            samples.push((index % 251) as u16);
            samples.push(((index * 3) % 241) as u16);
            samples.push(((index * 7) % 239) as u16);
        }
        samples
    }

    /// A document that holds one layer with the given picture.
    fn document(width: u32, height: u32, depth: Depth, alpha: bool) -> Document {
        let rgb = picture(width, height);
        let alpha_samples: Option<Vec<u16>> = if alpha {
            Some(
                (0..width as usize * height as usize)
                    .map(|index| (index % 256) as u16)
                    .collect(),
            )
        } else {
            None
        };
        Document::single_layer(
            width,
            height,
            depth,
            "Picture",
            &rgb,
            alpha_samples.as_deref(),
        )
    }

    #[test]
    fn the_run_length_encoding_round_trips() {
        let data = vec![7u8; 300];
        let packed = packbits_encode(&data);
        let back = packbits_decode(&packed, data.len()).expect("the row unpacks");
        assert_eq!(back, data);
    }

    #[test]
    fn the_run_length_encoding_refuses_a_short_row() {
        let error = packbits_decode(&[1, 2, 3], 8).expect_err("the row is short");
        assert!(error.contains("where 8 are needed"), "{error}");
    }

    #[test]
    fn the_prediction_starts_afresh_at_every_row() {
        let samples: Vec<u16> = (0..16u16).collect();
        let raw = channel_to_bytes(&samples, None, 4, 4, Depth::Sixteen).unwrap();
        let predicted = predict_bytes(&raw, 4, 4, Depth::Sixteen).unwrap();
        let recovered = unpredict_bytes(&predicted, 4, 4, Depth::Sixteen).unwrap();
        assert_eq!(recovered, raw);
        let pred_plane = bytes_to_plane(&predicted, 4, 4, Depth::Sixteen).unwrap();
        assert_eq!(
            pred_plane.samples,
            vec![0, 1, 1, 1, 4, 1, 1, 1, 8, 1, 1, 1, 12, 1, 1, 1]
        );
    }

    #[test]
    fn the_prediction_of_eight_bit_samples_wraps_inside_eight_bits() {
        let raw = vec![238u8, 6, 13];
        let predicted = predict_bytes(&raw, 3, 1, Depth::Eight).unwrap();
        assert_eq!(predicted, vec![238, 24, 7]);
        assert_eq!(
            unpredict_bytes(&predicted, 3, 1, Depth::Eight).unwrap(),
            raw
        );
    }

    #[test]
    fn thirty_two_bit_float_prediction_round_trips_exact_bits_including_hdr() {
        let floats = vec![
            0.0f32, 0.25, 0.5, 1.0, 2.75, -0.125, 1e-6, 65504.0, 0.1234567, 0.9876543, 0.33333334,
            1.5,
        ];
        let raw = channel_to_bytes(&[], Some(&floats), 4, 3, Depth::ThirtyTwo).unwrap();
        let predicted = predict_bytes(&raw, 4, 3, Depth::ThirtyTwo).unwrap();
        let recovered = unpredict_bytes(&predicted, 4, 3, Depth::ThirtyTwo).unwrap();
        assert_eq!(recovered, raw);
        let plane = bytes_to_plane(&recovered, 4, 3, Depth::ThirtyTwo).unwrap();
        assert_eq!(plane.samples_f32.unwrap(), floats);
    }

    #[test]
    fn every_compression_carries_the_picture_back() {
        for compression in [
            Compression::Raw,
            Compression::Rle,
            Compression::Zip,
            Compression::ZipPrediction,
        ] {
            for depth in [Depth::Eight, Depth::Sixteen, Depth::ThirtyTwo] {
                let source = document(9, 7, depth, true);
                let bytes = encode(&source, compression).expect("the document is written");
                let back = decode(&bytes).expect("the document is read");
                assert_eq!(back.width, source.width);
                assert_eq!(back.height, source.height);
                assert_eq!(back.depth, depth);
                assert_eq!(back.composite.len(), 4);
                for (plane, expected) in back.composite.iter().zip(source.composite.iter()) {
                    assert_eq!(plane, expected, "{compression:?} {depth:?}");
                }
                assert_eq!(back.layers.len(), 1);
                assert_eq!(back.layers[0].name, "Picture");
                assert_eq!(back.layers[0].channels.len(), 4);
                let transparency = back.layers[0]
                    .channels
                    .iter()
                    .find(|channel| channel.id == CHANNEL_TRANSPARENCY)
                    .expect("the layer carries its transparency");
                if depth == Depth::ThirtyTwo {
                    assert_eq!(
                        transparency.samples_f32,
                        source.composite_alpha().unwrap().samples_f32
                    );
                } else {
                    assert_eq!(
                        transparency.samples,
                        source.composite_alpha().unwrap().samples
                    );
                }
            }
        }
    }

    #[test]
    fn all_eight_color_modes_and_all_four_depths_encode_and_decode_across_compressions() {
        let w = 11u32;
        let h = 7u32;
        let pixels = (w * h) as usize;
        let mut rgb16 = Vec::with_capacity(pixels * 3);
        let mut alpha16 = Vec::with_capacity(pixels);
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let r = if idx % 2 == 0 { 52_000u16 } else { 8_000u16 };
                let g = ((x * 5_500) as u16).min(65_535);
                let b = ((y * 9_000) as u16).min(65_535);
                rgb16.push(r);
                rgb16.push(g);
                rgb16.push(b);
                alpha16.push(((idx * 791) % 65_536) as u16);
            }
        }

        let cases: &[(ColorMode, Depth)] = &[
            (ColorMode::Bitmap, Depth::One),
            (ColorMode::Grayscale, Depth::Eight),
            (ColorMode::Grayscale, Depth::Sixteen),
            (ColorMode::Grayscale, Depth::ThirtyTwo),
            (ColorMode::Indexed, Depth::Eight),
            (ColorMode::Rgb, Depth::Eight),
            (ColorMode::Rgb, Depth::Sixteen),
            (ColorMode::Rgb, Depth::ThirtyTwo),
            (ColorMode::Cmyk, Depth::Eight),
            (ColorMode::Cmyk, Depth::Sixteen),
            (ColorMode::Cmyk, Depth::ThirtyTwo),
            (ColorMode::Multichannel, Depth::Eight),
            (ColorMode::Multichannel, Depth::Sixteen),
            (ColorMode::Multichannel, Depth::ThirtyTwo),
            (ColorMode::Duotone, Depth::Eight),
            (ColorMode::Duotone, Depth::Sixteen),
            (ColorMode::Duotone, Depth::ThirtyTwo),
            (ColorMode::Lab, Depth::Eight),
            (ColorMode::Lab, Depth::Sixteen),
            (ColorMode::Lab, Depth::ThirtyTwo),
        ];

        for &(mode, depth) in cases {
            let (planes, mode_data) =
                convert_rgb16_to_planes(w, h, &rgb16, Some(&alpha16), mode, depth)
                    .expect("convert planes");
            let channels =
                convert_rgb16_to_layer_channels(w, h, &rgb16, Some(&alpha16), mode, depth)
                    .expect("convert layer channels");
            let doc = Document {
                width: w,
                height: h,
                depth,
                color_mode: mode,
                color_mode_data: mode_data,
                layers: vec![Layer::full(w, h, "Layer1", channels)],
                composite: planes,
            };
            for compression in [
                Compression::Raw,
                Compression::Rle,
                Compression::Zip,
                Compression::ZipPrediction,
            ] {
                let bytes = encode(&doc, compression)
                    .unwrap_or_else(|e| panic!("encode {mode:?}/{depth:?}/{compression:?}: {e}"));
                let back = decode(&bytes)
                    .unwrap_or_else(|e| panic!("decode {mode:?}/{depth:?}/{compression:?}: {e}"));
                assert_eq!(back.color_mode, mode);
                assert_eq!(back.depth, depth);
                assert_eq!(
                    back.composite, doc.composite,
                    "{mode:?}/{depth:?}/{compression:?}"
                );
                assert_eq!(
                    back.layers, doc.layers,
                    "{mode:?}/{depth:?}/{compression:?}"
                );
                assert_eq!(
                    back.color_mode_data, doc.color_mode_data,
                    "{mode:?}/{depth:?}/{compression:?}"
                );
                let (decoded_rgb, decoded_alpha) = back
                    .to_rgba16()
                    .unwrap_or_else(|e| panic!("to_rgba16 {mode:?}/{depth:?}: {e}"));
                assert_eq!(decoded_rgb.len(), pixels * 3);
                if mode == ColorMode::Bitmap {
                    assert!(decoded_alpha.is_none());
                    // Every pixel is strictly black (0) or white (65535).
                    assert!(decoded_rgb.iter().all(|&v| v == 0 || v == 65_535));
                } else {
                    let a = decoded_alpha.expect("alpha preserved for non-bitmap mode");
                    assert_eq!(a.len(), pixels);
                    if depth == Depth::Sixteen || depth == Depth::ThirtyTwo {
                        for (got, want) in a.iter().zip(alpha16.iter()) {
                            assert!(
                                (i32::from(*got) - i32::from(*want)).abs() <= 1,
                                "{mode:?}/{depth:?} alpha {got} vs {want}"
                            );
                        }
                    }
                }
                if matches!(mode, ColorMode::Cmyk | ColorMode::Lab) && depth == Depth::Sixteen {
                    for i in 0..pixels * 3 {
                        assert!(
                            (i32::from(decoded_rgb[i]) - i32::from(rgb16[i])).abs() <= 600,
                            "{mode:?}/16 channel {i} got {} want {}",
                            decoded_rgb[i],
                            rgb16[i]
                        );
                    }
                }
                // Verify exact layered memory pre-scan matches actual decoded resident bytes.
                let estimated = estimate_decoded_bytes(&bytes).expect("estimate decoded bytes");
                assert_eq!(
                    estimated,
                    back.resident_bytes(),
                    "estimate_decoded_bytes must match exact composite + all expanded layer channels ({mode:?}/{depth:?})"
                );
            }
        }
    }

    #[test]
    fn estimate_decoded_bytes_counts_every_expanded_layer_channel() {
        let w = 16u32;
        let h = 12u32;
        let pixels = (w * h) as usize;
        let make_layer = |name: &str| {
            Layer::full(
                w,
                h,
                name,
                vec![
                    LayerChannel::new(CHANNEL_RED, w, h, vec![1000; pixels]),
                    LayerChannel::new(CHANNEL_GREEN, w, h, vec![2000; pixels]),
                    LayerChannel::new(CHANNEL_BLUE, w, h, vec![3000; pixels]),
                    LayerChannel::new(CHANNEL_TRANSPARENCY, w, h, vec![65_535; pixels]),
                ],
            )
        };
        let doc = Document {
            width: w,
            height: h,
            depth: Depth::Sixteen,
            color_mode: ColorMode::Rgb,
            color_mode_data: Vec::new(),
            layers: (0..6).map(|i| make_layer(&format!("L{i}"))).collect(),
            composite: vec![
                Plane::new(vec![1000; pixels]),
                Plane::new(vec![2000; pixels]),
                Plane::new(vec![3000; pixels]),
                Plane::new(vec![65_535; pixels]),
            ],
        };
        let bytes = encode(&doc, Compression::Rle).expect("layered encode");
        let estimated = estimate_decoded_bytes(&bytes).expect("estimate");
        let back = decode(&bytes).expect("decode");
        // Composite (4 ch) + 6 layers * 4 ch = 28 channels * 192 px * 2 B = 10,752 B.
        assert_eq!(estimated, 28 * (pixels as u64) * 2);
        assert_eq!(estimated, back.resident_bytes());
    }

    #[test]
    fn indexed_palette_uses_non_interleaved_psd_order() {
        let w = 2u32;
        let h = 1u32;
        let rgb16 = vec![65_535, 0, 0, 0, 65_535, 0];
        let (planes, mode_data) =
            convert_rgb16_to_planes(w, h, &rgb16, None, ColorMode::Indexed, Depth::Eight).unwrap();
        assert_eq!(mode_data.len(), 768);
        let idx0 = planes[0].samples[0] as usize;
        let idx1 = planes[0].samples[1] as usize;
        assert_eq!(
            (
                mode_data[idx0],
                mode_data[256 + idx0],
                mode_data[512 + idx0]
            ),
            (255, 0, 0)
        );
        assert_eq!(
            (
                mode_data[idx1],
                mode_data[256 + idx1],
                mode_data[512 + idx1]
            ),
            (0, 255, 0)
        );
    }

    #[test]
    fn invalid_depth_and_color_mode_combinations_are_refused() {
        assert!(ColorMode::Bitmap.validate_depth(Depth::Eight).is_err());
        assert!(ColorMode::Rgb.validate_depth(Depth::One).is_err());
        assert!(ColorMode::Indexed.validate_depth(Depth::Sixteen).is_err());
        assert!(ColorMode::Indexed.validate_depth(Depth::ThirtyTwo).is_err());
    }

    #[test]
    fn a_document_without_an_alpha_plane_carries_three_channels() {
        let source = document(5, 4, Depth::Eight, false);
        let bytes = encode(&source, Compression::Rle).expect("the document is written");
        let back = decode(&bytes).expect("the document is read");
        assert_eq!(back.composite.len(), 3);
        assert_eq!(back.layers[0].channels.len(), 3);
    }

    #[test]
    fn the_header_names_the_size_and_the_depth() {
        let source = document(4, 3, Depth::Sixteen, false);
        let bytes = encode(&source, Compression::Raw).expect("the document is written");
        assert_eq!(&bytes[..4], b"8BPS");
        assert_eq!(u16::from_be_bytes([bytes[4], bytes[5]]), VERSION_BASE);
        assert_eq!(u16::from_be_bytes([bytes[12], bytes[13]]), 3);
        assert_eq!(
            u32::from_be_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]),
            3
        );
        assert_eq!(
            u32::from_be_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]),
            4
        );
        assert_eq!(u16::from_be_bytes([bytes[22], bytes[23]]), 16);
    }

    #[test]
    fn a_file_without_the_signature_is_refused() {
        let error = decode(b"not a document").expect_err("the file is refused");
        assert!(error.contains("signature"), "{error}");
    }

    #[test]
    fn a_truncated_document_is_refused() {
        let source = document(4, 3, Depth::Eight, false);
        let bytes = encode(&source, Compression::Rle).expect("the document is written");
        let error = decode(&bytes[..bytes.len() / 2]).expect_err("the file is refused");
        assert!(error.contains("ends before"), "{error}");
    }
}
