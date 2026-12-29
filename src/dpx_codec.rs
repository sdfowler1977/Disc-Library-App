//!
//! An in-house DPX (SMPTE 268M) reader and writer.
//!
//! The codec owns the whole container: the file information header, the image
//! information header, the image source information header, the SMPTE 268M-2003
//! user-defined header that carries the extended HDR metadata, and the raster
//! itself. Nothing here calls out to an external image library.
//!
//! # Sample formats
//!
//! The raster carries one component datum per channel per pixel, ordered by the
//! image descriptor: 6 (Luma) emits one ITU-R BT.709 luma datum, 50 (RGB) emits
//! R, G, B, 51 (RGBA) emits R, G, B, A and 52 (ABGR) emits A, B, G, R.
//!
//! | `SampleFormat` | DPX bit size | Packing | Data sign | Datum |
//! |---|---|---|---|---|
//! | [`SampleFormat::Bits1`] | 1 | 0 (packed) | unsigned | one bit, eight datums per byte, most significant bit first |
//! | [`SampleFormat::Bits8`] | 8 | 0 | unsigned | one byte |
//! | [`SampleFormat::Bits10`] | 10 | 1 (Method A) | unsigned | three datums per 32-bit word |
//! | [`SampleFormat::Bits12`] | 12 | 1 (Method A) | unsigned | one datum per 16-bit word, value in bits 15..4 |
//! | [`SampleFormat::Bits16`] | 16 | 0 | unsigned | one 16-bit word |
//! | [`SampleFormat::Float16`] | 16 | 0 | floating point | IEEE 754 binary16 |
//! | [`SampleFormat::Float32`] | 32 | 0 | floating point | IEEE 754 binary32 |
//! | [`SampleFormat::Float64`] | 64 | 0 | floating point | IEEE 754 binary64 |
//!
//! The image element's data sign field separates the two families: zero means
//! unsigned integer codes and two means IEEE 754 floating-point values.
//!
//! # Versions
//!
//! [`DpxVersion::V1`] writes the SMPTE 268M-1993 header and its `V1.0` version
//! string. [`DpxVersion::V2`] writes the SMPTE 268M-2003 header and its `V2.0`
//! version string. Both carry the 1664-byte generic header; the V2.0 file
//! grows to 2048 bytes when it carries the extended HDR metadata, because that
//! metadata lives in the 384-byte user-defined header that follows the generic
//! header.
//!
//! # HDR metadata
//!
//! Two tiers travel together. The standard tier - the transfer characteristic,
//! the colorimetric specification and the reference low/high data code and
//! quantity - lives in the image information header, where every DPX reader
//! sees it. The extended tier - the mastering display primaries and luminance
//! together with the maximum content and frame average light levels - lives in
//! the V2.0 user-defined header under the `DHDR` marker, and records the
//! transfer and colorimetric by name so a round trip stays exact.

use std::fmt;

/// The SMPTE 268M generic header length in bytes.
pub const GENERIC_HEADER_SIZE: usize = 1664;
/// The SMPTE 268M-2003 user-defined header length in bytes.
pub const USER_DEFINED_HEADER_SIZE: usize = 384;
/// The header length of a DPX V2.0 file that carries the extended HDR block.
pub const V2_EXTENDED_HEADER_SIZE: usize = GENERIC_HEADER_SIZE + USER_DEFINED_HEADER_SIZE;

/// The marker the extended HDR block starts with inside the user-defined header.
pub const HDR_BLOCK_MAGIC: &[u8; 4] = b"DHDR";
/// The version of the extended HDR block layout.
pub const HDR_BLOCK_VERSION: u8 = 1;

/// The header offset of the file information header's image data offset.
const OFFSET_DATA: usize = 4;
/// The header offset of the 8-byte ASCII version identifier.
const OFFSET_VERSION: usize = 8;
/// The header offset of the total file size.
const OFFSET_FILE_SIZE: usize = 16;
/// The header offset of the ditto key.
const OFFSET_DITTO: usize = 20;
/// The header offset of the generic header length.
const OFFSET_GENERIC_LENGTH: usize = 24;
/// The header offset of the industry header length.
const OFFSET_INDUSTRY_LENGTH: usize = 28;
/// The header offset of the user-defined header length.
const OFFSET_USER_DEFINED_LENGTH: usize = 32;
/// The header offset of the encryption sentinel.
const OFFSET_ENCRYPTION: usize = 764;
/// The header offset of the image orientation.
const OFFSET_ORIENTATION: usize = 768;
/// The header offset of the image element count.
const OFFSET_ELEMENTS: usize = 770;
/// The header offset of the picture width.
const OFFSET_WIDTH: usize = 772;
/// The header offset of the picture height.
const OFFSET_HEIGHT: usize = 776;
/// The header offset of the image element's data sign.
const OFFSET_DATA_SIGN: usize = 780;
/// The header offset of the image element's reference low data code.
const OFFSET_REFERENCE_LOW_CODE: usize = 784;
/// The header offset of the image element's reference low quantity.
const OFFSET_REFERENCE_LOW_QUANTITY: usize = 788;
/// The header offset of the image element's reference high data code.
const OFFSET_REFERENCE_HIGH_CODE: usize = 792;
/// The header offset of the image element's reference high quantity.
const OFFSET_REFERENCE_HIGH_QUANTITY: usize = 796;
/// The header offset of the image descriptor code.
const OFFSET_DESCRIPTOR: usize = 800;
/// The header offset of the transfer characteristic code.
const OFFSET_TRANSFER: usize = 801;
/// The header offset of the colorimetric specification code.
const OFFSET_COLORIMETRIC: usize = 802;
/// The header offset of the sample bit size.
const OFFSET_BIT_SIZE: usize = 803;
/// The header offset of the packing code.
const OFFSET_PACKING: usize = 804;
/// The header offset of the encoding code.
const OFFSET_ENCODING: usize = 806;
/// The header offset of the image element's data offset.
const OFFSET_ELEMENT_DATA: usize = 808;
/// The header offset of the end-of-line padding.
const OFFSET_EOL_PADDING: usize = 812;
/// The header offset of the end-of-image padding.
const OFFSET_EOI_PADDING: usize = 816;
/// The header offset of the image source information header's X offset.
const OFFSET_SOURCE_X: usize = 1408;
/// The header offset of the image source information header's Y offset.
const OFFSET_SOURCE_Y: usize = 1412;
/// The header offset of the pixel aspect ratio's X value.
const OFFSET_PIXEL_ASPECT_X: usize = 1628;
/// The header offset of the pixel aspect ratio's Y value.
const OFFSET_PIXEL_ASPECT_Y: usize = 1632;

/// The SMPTE 268M-2003 sentinel for an unencrypted file.
const ENCRYPTION_NONE: u32 = 0xFFFF_FFFF;
/// The SMPTE 268M-2003 Table 3B packing code for samples packed into words.
const PACKING_PACKED: u16 = 0;
/// The SMPTE 268M-2003 Table 3B packing code for Method A word filling.
const PACKING_METHOD_A: u16 = 1;
/// The image element data sign for unsigned integer samples.
const DATA_SIGN_UNSIGNED: u32 = 0;
/// The image element data sign for IEEE 754 floating-point samples.
const DATA_SIGN_FLOAT: u32 = 2;

/// The extended HDR block's offset of the mastering display red x coordinate.
const HDR_MASTERING_RED_X: usize = 8;
/// The extended HDR block's offset of the mastering display red y coordinate.
const HDR_MASTERING_RED_Y: usize = 12;
/// The extended HDR block's offset of the mastering display green x coordinate.
const HDR_MASTERING_GREEN_X: usize = 16;
/// The extended HDR block's offset of the mastering display green y coordinate.
const HDR_MASTERING_GREEN_Y: usize = 20;
/// The extended HDR block's offset of the mastering display blue x coordinate.
const HDR_MASTERING_BLUE_X: usize = 24;
/// The extended HDR block's offset of the mastering display blue y coordinate.
const HDR_MASTERING_BLUE_Y: usize = 28;
/// The extended HDR block's offset of the mastering display luminance.
const HDR_MASTERING_LUMINANCE: usize = 32;
/// The extended HDR block's offset of the maximum content light level.
const HDR_MAX_CONTENT_LIGHT: usize = 36;
/// The extended HDR block's offset of the maximum frame average light level.
const HDR_MAX_FRAME_AVERAGE_LIGHT: usize = 38;
/// The extended HDR block's offset of the transfer characteristic name.
const HDR_TRANSFER_NAME: usize = 40;
/// The extended HDR block's offset of the colorimetric name.
const HDR_COLORIMETRIC_NAME: usize = 56;
/// The length of the extended HDR block.
const HDR_BLOCK_LENGTH: usize = 72;

/// The DPX header revision a file declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpxVersion {
    /// SMPTE 268M-1993, the `V1.0` version string.
    V1,
    /// SMPTE 268M-2003, the `V2.0` version string.
    V2,
}

impl DpxVersion {
    /// The name the request and the report use.
    pub fn label(self) -> &'static str {
        match self {
            Self::V1 => "v1",
            Self::V2 => "v2",
        }
    }

    /// The 8-byte ASCII version identifier the header carries.
    pub fn header_version(self) -> &'static [u8; 8] {
        match self {
            Self::V1 => b"V1.0\0\0\0\0",
            Self::V2 => b"V2.0\0\0\0\0",
        }
    }

    /// The version a request name asks for.
    pub fn from_label(name: &str) -> Option<Self> {
        match name {
            "v1" => Some(Self::V1),
            "v2" => Some(Self::V2),
            _ => None,
        }
    }
}

/// The sample format a DPX raster carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFormat {
    /// One-bit samples, eight datums per byte.
    Bits1,
    /// Eight-bit unsigned samples.
    Bits8,
    /// Ten-bit unsigned samples, packed three datums per 32-bit word.
    Bits10,
    /// Twelve-bit unsigned samples, one datum per 16-bit word.
    Bits12,
    /// Sixteen-bit unsigned samples.
    Bits16,
    /// IEEE 754 binary16 samples.
    Float16,
    /// IEEE 754 binary32 samples.
    Float32,
    /// IEEE 754 binary64 samples.
    Float64,
}

impl SampleFormat {
    /// The name the request and the report use.
    pub fn label(self) -> &'static str {
        match self {
            Self::Bits1 => "bit1",
            Self::Bits8 => "uint8",
            Self::Bits10 => "uint10",
            Self::Bits12 => "uint12",
            Self::Bits16 => "uint16",
            Self::Float16 => "float16",
            Self::Float32 => "float32",
            Self::Float64 => "float64",
        }
    }

    /// The sample bit size the header declares.
    pub fn bit_size(self) -> u8 {
        match self {
            Self::Bits1 => 1,
            Self::Bits8 => 8,
            Self::Bits10 => 10,
            Self::Bits12 => 12,
            Self::Bits16 | Self::Float16 => 16,
            Self::Float32 => 32,
            Self::Float64 => 64,
        }
    }

    /// The packing code the header declares.
    pub fn packing(self) -> u16 {
        match self {
            Self::Bits10 | Self::Bits12 => PACKING_METHOD_A,
            _ => PACKING_PACKED,
        }
    }

    /// The data sign the header declares.
    pub fn data_sign(self) -> u32 {
        if self.is_float() {
            DATA_SIGN_FLOAT
        } else {
            DATA_SIGN_UNSIGNED
        }
    }

    /// Whether the samples are IEEE 754 floating-point values.
    pub fn is_float(self) -> bool {
        matches!(self, Self::Float16 | Self::Float32 | Self::Float64)
    }

    /// The largest code an integer sample of this format carries.
    pub fn max_code(self) -> u32 {
        match self {
            Self::Bits1 => 1,
            Self::Bits8 => 255,
            Self::Bits10 => 1_023,
            Self::Bits12 => 4_095,
            _ => 65_535,
        }
    }

    /// The format a request name asks for.
    pub fn from_label(name: &str) -> Option<Self> {
        match name {
            "bit1" => Some(Self::Bits1),
            "uint8" => Some(Self::Bits8),
            "uint10" => Some(Self::Bits10),
            "uint12" => Some(Self::Bits12),
            "uint16" => Some(Self::Bits16),
            "float16" => Some(Self::Float16),
            "float32" => Some(Self::Float32),
            "float64" => Some(Self::Float64),
            _ => None,
        }
    }

    /// The format an image element's bit size, packing and data sign describe.
    ///
    /// Returns `None` for the combinations the container does not define.
    pub fn from_image_element(bit_size: u8, packing: u16, data_sign: u32) -> Option<Self> {
        match (bit_size, data_sign) {
            (1, DATA_SIGN_UNSIGNED) if packing == PACKING_PACKED => Some(Self::Bits1),
            (8, DATA_SIGN_UNSIGNED) if packing == PACKING_PACKED => Some(Self::Bits8),
            (10, DATA_SIGN_UNSIGNED) if packing == PACKING_METHOD_A => Some(Self::Bits10),
            (12, DATA_SIGN_UNSIGNED) if packing == PACKING_METHOD_A => Some(Self::Bits12),
            (16, DATA_SIGN_UNSIGNED) if packing == PACKING_PACKED => Some(Self::Bits16),
            (16, DATA_SIGN_FLOAT) if packing == PACKING_PACKED => Some(Self::Float16),
            (32, DATA_SIGN_FLOAT) if packing == PACKING_PACKED => Some(Self::Float32),
            (64, DATA_SIGN_FLOAT) if packing == PACKING_PACKED => Some(Self::Float64),
            _ => None,
        }
    }
}

/// The image descriptor the DPX header declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Descriptor {
    /// A single luma sample.
    Luma,
    /// Three colour samples.
    Rgb,
    /// Colour plus alpha.
    Rgba,
    /// Alpha, blue, green, red.
    Abgr,
}

impl Descriptor {
    /// The DPX descriptor code.
    pub fn code(self) -> u8 {
        match self {
            Self::Luma => 6,
            Self::Rgb => 50,
            Self::Rgba => 51,
            Self::Abgr => 52,
        }
    }

    /// The number of component datums stored per pixel.
    pub fn channels(self) -> usize {
        match self {
            Self::Luma => 1,
            Self::Rgb => 3,
            Self::Rgba | Self::Abgr => 4,
        }
    }

    /// Whether the descriptor carries an alpha sample.
    pub fn has_alpha(self) -> bool {
        matches!(self, Self::Rgba | Self::Abgr)
    }

    /// The name the request and the report use.
    pub fn label(self) -> &'static str {
        match self {
            Self::Luma => "luma",
            Self::Rgb => "rgb",
            Self::Rgba => "rgba",
            Self::Abgr => "abgr",
        }
    }

    /// The descriptor a code names.
    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            6 => Some(Self::Luma),
            50 => Some(Self::Rgb),
            51 => Some(Self::Rgba),
            52 => Some(Self::Abgr),
            _ => None,
        }
    }
}

/// The byte order the raster samples carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endianness {
    /// Big-endian samples behind the SDPX magic.
    Big,
    /// Little-endian samples behind the XPDS magic.
    Little,
}

impl Endianness {
    /// The name the request and the report use.
    pub fn label(self) -> &'static str {
        match self {
            Self::Big => "big",
            Self::Little => "little",
        }
    }

    /// Whether the samples are stored most-significant byte first.
    pub fn big_endian(self) -> bool {
        matches!(self, Self::Big)
    }
}

/// The transfer characteristic the DPX header declares.
///
/// The linear and BT.709 codes are the ones the product has always written.
/// The two HDR codes name the SMPTE ST 2084 (PQ) and ITU-R BT.2100 (HLG)
/// characteristics this codec writes; the extended HDR block also records the
/// characteristic by name so a round trip never depends on the number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transfer {
    /// Linear data.
    Linear,
    /// ITU-R BT.709 data.
    Bt709,
    /// SMPTE ST 2084 (PQ) data.
    St2084,
    /// ITU-R BT.2100 (HLG) data.
    Bt2100,
}

impl Transfer {
    /// The DPX transfer characteristic code.
    pub fn code(self) -> u8 {
        match self {
            Self::Linear => 2,
            Self::Bt709 => 6,
            Self::St2084 => 16,
            Self::Bt2100 => 18,
        }
    }

    /// The name the request and the report use.
    pub fn label(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Bt709 => "bt709",
            Self::St2084 => "pq",
            Self::Bt2100 => "hlg",
        }
    }

    /// The transfer a code names.
    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            2 => Some(Self::Linear),
            6 => Some(Self::Bt709),
            16 => Some(Self::St2084),
            18 => Some(Self::Bt2100),
            _ => None,
        }
    }
}

/// The colorimetric specification the DPX header declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Colorimetric {
    /// ITU-R BT.709 primaries.
    Bt709,
    /// ITU-R BT.2020 primaries.
    Bt2020,
}

impl Colorimetric {
    /// The DPX colorimetric specification code.
    pub fn code(self) -> u8 {
        match self {
            Self::Bt709 => 6,
            Self::Bt2020 => 9,
        }
    }

    /// The name the request and the report use.
    pub fn label(self) -> &'static str {
        match self {
            Self::Bt709 => "bt709",
            Self::Bt2020 => "bt2020",
        }
    }

    /// The colorimetric a code names.
    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            6 => Some(Self::Bt709),
            9 => Some(Self::Bt2020),
            _ => None,
        }
    }
}

/// The extended HDR metadata the V2.0 user-defined header carries.
#[derive(Clone, Debug, PartialEq)]
pub struct HdrExtended {
    /// The mastering display primaries: red x, red y, green x, green y, blue
    /// x and blue y.
    pub mastering_primaries: [f32; 6],
    /// The mastering display luminance in nits.
    pub mastering_luminance: f32,
    /// The maximum content light level in nits.
    pub max_content_light_level: u16,
    /// The maximum frame average light level in nits.
    pub max_frame_average_light_level: u16,
}

impl Default for HdrExtended {
    fn default() -> Self {
        Self {
            mastering_primaries: [0.708, 0.292, 0.170, 0.797, 0.131, 0.046],
            mastering_luminance: 1_000.0,
            max_content_light_level: 1_000,
            max_frame_average_light_level: 1_000,
        }
    }
}

/// The HDR metadata a DPX file carries.
#[derive(Clone, Debug, PartialEq)]
pub struct HdrMetadata {
    /// The transfer characteristic the image uses.
    pub transfer: Transfer,
    /// The colorimetric specification the image uses.
    pub colorimetric: Colorimetric,
    /// The reference low data code.
    pub reference_low_code: u32,
    /// The reference low quantity.
    pub reference_low_quantity: f32,
    /// The reference high data code.
    pub reference_high_code: u32,
    /// The reference high quantity.
    pub reference_high_quantity: f32,
    /// The extended metadata, which only a V2.0 file with a user-defined
    /// header can carry.
    pub extended: Option<HdrExtended>,
}

impl Default for HdrMetadata {
    fn default() -> Self {
        Self {
            transfer: Transfer::Bt709,
            colorimetric: Colorimetric::Bt709,
            reference_low_code: 0,
            reference_low_quantity: 0.0,
            reference_high_code: 65_535,
            reference_high_quantity: 1.0,
            extended: None,
        }
    }
}

impl HdrMetadata {
    /// Whether the metadata names an HDR transfer characteristic.
    pub fn is_hdr(&self) -> bool {
        matches!(self.transfer, Transfer::St2084 | Transfer::Bt2100)
    }
}

/// The header fields of a DPX image.
#[derive(Clone, Debug, PartialEq)]
pub struct DpxHeader {
    /// The header revision.
    pub version: DpxVersion,
    /// The byte order the raster samples carry.
    pub endianness: Endianness,
    /// The picture width in pixels.
    pub width: u32,
    /// The picture height in pixels.
    pub height: u32,
    /// The image descriptor.
    pub descriptor: Descriptor,
    /// The sample format.
    pub format: SampleFormat,
    /// The HDR metadata.
    pub hdr: HdrMetadata,
}

impl Default for DpxHeader {
    fn default() -> Self {
        Self {
            version: DpxVersion::V2,
            endianness: Endianness::Big,
            width: 0,
            height: 0,
            descriptor: Descriptor::Rgba,
            format: SampleFormat::Bits16,
            hdr: HdrMetadata::default(),
        }
    }
}

/// The raster of a DPX image.
#[derive(Clone, Debug, PartialEq)]
pub enum Raster {
    /// Unsigned integer codes, already scaled to the format's own range.
    Codes(Vec<u32>),
    /// IEEE 754 binary16 bit patterns.
    Halves(Vec<u16>),
    /// IEEE 754 binary32 values.
    Singles(Vec<f32>),
    /// IEEE 754 binary64 values.
    Doubles(Vec<f64>),
}

impl Raster {
    /// The number of component datums the raster carries.
    pub fn len(&self) -> usize {
        match self {
            Self::Codes(values) => values.len(),
            Self::Halves(values) => values.len(),
            Self::Singles(values) => values.len(),
            Self::Doubles(values) => values.len(),
        }
    }

    /// Whether the raster carries no datum.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The datum at `index` as a normalised value in 0..=1.
    ///
    /// Integer codes are read against the format's own full-scale code, so an
    /// 8-bit code of 255 and a 16-bit code of 65535 both read as 1.0.
    pub fn normalised(&self, index: usize, format: SampleFormat) -> Option<f64> {
        match self {
            Self::Codes(values) => values
                .get(index)
                .map(|code| f64::from(*code) / f64::from(format.max_code())),
            Self::Halves(values) => values
                .get(index)
                .map(|bits| f64::from(half_bits_to_f32(*bits))),
            Self::Singles(values) => values.get(index).map(|value| f64::from(*value)),
            Self::Doubles(values) => values.get(index).map(|value| *value),
        }
    }
}

/// A decoded DPX image.
#[derive(Clone, Debug, PartialEq)]
pub struct DpxImage {
    /// The header fields.
    pub header: DpxHeader,
    /// The raster.
    pub raster: Raster,
}

/// One component sample on its way into a scanline.
///
/// Integer formats read [`Datum::Code`], which carries the value already
/// scaled to the format's own range. Floating-point formats read
/// [`Datum::Value`], which carries the sample value itself. Either variant is
/// accepted by either family: a code is understood as a normalised 16-bit code
/// and a value as a normalised 0..=1 quantity, so a conversion never has to
/// branch on the caller's data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Datum {
    /// An unsigned code.
    Code(u32),
    /// A floating-point value.
    Value(f64),
}

/// The normalised value a 16-bit code carries.
#[inline]
pub fn normalise(code: u16) -> f32 {
    f32::from(code) / 65_535.0
}

/// The 16-bit code a normalised value carries.
#[inline]
pub fn quantise(value: f64) -> u16 {
    (value.clamp(0.0, 1.0) * 65_535.0).round() as u16
}

/// Scale one 16-bit sample down to an integer format's code range.
#[inline]
pub fn scale_code(sample: u16, format: SampleFormat) -> u32 {
    let value = u32::from(sample);
    match format {
        SampleFormat::Bits1 => u32::from(sample >= 32_768),
        SampleFormat::Bits8 => (value * 255 + 32_768) / 65_535,
        SampleFormat::Bits10 => (value * 1_023 + 32_767) / 65_535,
        SampleFormat::Bits12 => (value * 4_095 + 32_767) / 65_535,
        _ => value,
    }
}

/// ITU-R BT.709 luma of one 16-bit colour, matching colorimetric code 6.
#[inline]
pub fn luma709(red: u16, green: u16, blue: u16) -> u16 {
    let luma = u32::from(red) * 2_126 + u32::from(green) * 7_152 + u32::from(blue) * 722;
    ((luma + 5_000) / 10_000).min(u32::from(u16::MAX)) as u16
}

/// The ordered component datums one RGBA16 pixel contributes to a scanline.
///
/// Descriptors 50 (RGB) and 51 (RGBA) emit R, G, B, (A) for interoperable
/// SMPTE 268M interchange across every sample format; descriptor 52 (ABGR)
/// emits A, B, G, R; descriptor 6 (Luma) emits ITU-R BT.709 luma.
#[inline]
pub fn pixel_datums(
    rgba16: &[u16],
    has_alpha: bool,
    pixel_index: usize,
    descriptor: Descriptor,
) -> [u16; 4] {
    let base = pixel_index * 4;
    let red = rgba16[base];
    let green = rgba16[base + 1];
    let blue = rgba16[base + 2];
    let alpha = if has_alpha {
        rgba16[base + 3]
    } else {
        u16::MAX
    };
    match descriptor {
        Descriptor::Luma => [luma709(red, green, blue), 0, 0, 0],
        Descriptor::Rgb => [red, green, blue, 0],
        Descriptor::Rgba => [red, green, blue, alpha],
        Descriptor::Abgr => [alpha, blue, green, red],
    }
}

/// The reference high data code an image element of `format` declares.
///
/// An integer format's full scale is the largest code it stores; a
/// floating-point format carries the whole 16-bit code range because its
/// samples are values rather than codes.
pub fn reference_high_code(format: SampleFormat) -> u32 {
    if format.is_float() {
        u32::from(u16::MAX)
    } else {
        format.max_code()
    }
}

/// The byte length of one encoded scanline.
pub fn scanline_bytes(width: u32, descriptor: Descriptor, format: SampleFormat) -> usize {
    let datums = (width as usize) * descriptor.channels();
    match format {
        SampleFormat::Bits1 => datums.div_ceil(8).div_ceil(4) * 4,
        SampleFormat::Bits8 => datums.div_ceil(4) * 4,
        SampleFormat::Bits10 => datums.div_ceil(3) * 4,
        SampleFormat::Bits12 | SampleFormat::Bits16 => datums * 2,
        SampleFormat::Float16 => datums * 2,
        SampleFormat::Float32 => datums * 4,
        SampleFormat::Float64 => datums * 8,
    }
}

/// The byte length of the full encoded raster.
pub fn raster_bytes(
    width: u32,
    height: u32,
    descriptor: Descriptor,
    format: SampleFormat,
) -> usize {
    (height as usize) * scanline_bytes(width, descriptor, format)
}

/// The header layout an image needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeaderLayout {
    /// The total header length in bytes.
    pub length: usize,
    /// The offset the raster starts at.
    pub data_offset: usize,
}

/// The header layout a version and an extended HDR block need.
pub fn header_layout(version: DpxVersion, extended: bool) -> HeaderLayout {
    match (version, extended) {
        (DpxVersion::V1, _) => HeaderLayout {
            length: GENERIC_HEADER_SIZE,
            data_offset: GENERIC_HEADER_SIZE,
        },
        (DpxVersion::V2, false) => HeaderLayout {
            length: GENERIC_HEADER_SIZE,
            data_offset: GENERIC_HEADER_SIZE,
        },
        (DpxVersion::V2, true) => HeaderLayout {
            length: V2_EXTENDED_HEADER_SIZE,
            data_offset: V2_EXTENDED_HEADER_SIZE,
        },
    }
}

/// The integer code one datum contributes to an integer format.
#[inline]
fn integer_code(format: SampleFormat, datum: Datum) -> u32 {
    match datum {
        Datum::Code(code) => code.min(format.max_code()),
        Datum::Value(value) => {
            let scaled = (value.clamp(0.0, 1.0) * f64::from(format.max_code())).round();
            scaled as u32
        }
    }
}

/// The floating-point value one datum contributes to a floating-point format.
#[inline]
fn float_value(datum: Datum) -> f64 {
    match datum {
        Datum::Code(code) => f64::from(code) / 65_535.0,
        Datum::Value(value) => value,
    }
}

/// Pack one scanline of component datums into its on-disk bytes.
///
/// The scanline is padded to a 32-bit word boundary, which leaves the integer
/// formats exactly as SMPTE 268M packs them and pads the floating-point
/// formats, whose datum sizes are already word multiples, with nothing.
pub fn pack_scanline(
    format: SampleFormat,
    endianness: Endianness,
    descriptor: Descriptor,
    datums: &[Datum],
    out: &mut [u8],
) -> Result<(), String> {
    let big = endianness.big_endian();
    match format {
        SampleFormat::Bits1 => {
            let needed = datums.len().div_ceil(8);
            if out.len() < needed {
                return Err(format!(
                    "DPX scanline needs {needed} bytes for {} one-bit datums",
                    datums.len()
                ));
            }
            out[..needed].fill(0);
            for (index, datum) in datums.iter().enumerate() {
                if integer_code(format, *datum) != 0 {
                    out[index / 8] |= 1 << (7 - (index % 8));
                }
            }
        }
        SampleFormat::Bits8 => {
            if out.len() < datums.len() {
                return Err(format!(
                    "DPX scanline needs {} bytes for {} eight-bit datums",
                    out.len(),
                    datums.len()
                ));
            }
            for (index, datum) in datums.iter().enumerate() {
                out[index] = integer_code(format, *datum) as u8;
            }
        }
        SampleFormat::Bits10 => {
            // Method A: three datums per 32-bit word with two trailing zero
            // padding bits in bits 1..0. Multi-component descriptors put datum
            // 0 in bits 31..22, datum 1 in bits 21..12 and datum 2 in bits
            // 11..2; the single-component Luma descriptor packs datum 0 in bits
            // 11..2, datum 1 in bits 21..12 and datum 2 in bits 31..22.
            let luma_order = descriptor == Descriptor::Luma;
            let words = datums.len().div_ceil(3);
            if out.len() < words * 4 {
                return Err(format!(
                    "DPX scanline needs {} bytes for {} ten-bit datums",
                    words * 4,
                    datums.len()
                ));
            }
            out[..words * 4].fill(0);
            for (index, datum) in datums.iter().enumerate() {
                let slot = index % 3;
                let sample = integer_code(format, *datum) & 0x3FF;
                let shift = if luma_order {
                    2 + slot * 10
                } else {
                    22 - slot * 10
                };
                let word = index / 3;
                let offset = word * 4;
                let mut value = if big {
                    u32::from_be_bytes([
                        out[offset],
                        out[offset + 1],
                        out[offset + 2],
                        out[offset + 3],
                    ])
                } else {
                    u32::from_le_bytes([
                        out[offset],
                        out[offset + 1],
                        out[offset + 2],
                        out[offset + 3],
                    ])
                };
                value |= sample << shift;
                let bytes = if big {
                    value.to_be_bytes()
                } else {
                    value.to_le_bytes()
                };
                out[offset..offset + 4].copy_from_slice(&bytes);
            }
        }
        SampleFormat::Bits12 => {
            // Method A: the 12-bit value sits in bits 15..4 with four trailing
            // zero padding bits in bits 3..0.
            if out.len() < datums.len() * 2 {
                return Err(format!(
                    "DPX scanline needs {} bytes for {} twelve-bit datums",
                    datums.len() * 2,
                    datums.len()
                ));
            }
            for (index, datum) in datums.iter().enumerate() {
                let packed = ((integer_code(format, *datum) & 0x0FFF) as u16) << 4;
                let bytes = if big {
                    packed.to_be_bytes()
                } else {
                    packed.to_le_bytes()
                };
                out[index * 2..index * 2 + 2].copy_from_slice(&bytes);
            }
        }
        SampleFormat::Bits16 => {
            if out.len() < datums.len() * 2 {
                return Err(format!(
                    "DPX scanline needs {} bytes for {} sixteen-bit datums",
                    datums.len() * 2,
                    datums.len()
                ));
            }
            for (index, datum) in datums.iter().enumerate() {
                let packed = integer_code(format, *datum) as u16;
                let bytes = if big {
                    packed.to_be_bytes()
                } else {
                    packed.to_le_bytes()
                };
                out[index * 2..index * 2 + 2].copy_from_slice(&bytes);
            }
        }
        SampleFormat::Float16 => {
            if out.len() < datums.len() * 2 {
                return Err(format!(
                    "DPX scanline needs {} bytes for {} half-float datums",
                    datums.len() * 2,
                    datums.len()
                ));
            }
            for (index, datum) in datums.iter().enumerate() {
                let packed = f32_to_half_bits(float_value(*datum) as f32);
                let bytes = if big {
                    packed.to_be_bytes()
                } else {
                    packed.to_le_bytes()
                };
                out[index * 2..index * 2 + 2].copy_from_slice(&bytes);
            }
        }
        SampleFormat::Float32 => {
            if out.len() < datums.len() * 4 {
                return Err(format!(
                    "DPX scanline needs {} bytes for {} single-float datums",
                    datums.len() * 4,
                    datums.len()
                ));
            }
            for (index, datum) in datums.iter().enumerate() {
                let packed = (float_value(*datum) as f32).to_bits();
                let bytes = if big {
                    packed.to_be_bytes()
                } else {
                    packed.to_le_bytes()
                };
                out[index * 4..index * 4 + 4].copy_from_slice(&bytes);
            }
        }
        SampleFormat::Float64 => {
            if out.len() < datums.len() * 8 {
                return Err(format!(
                    "DPX scanline needs {} bytes for {} double-float datums",
                    datums.len() * 8,
                    datums.len()
                ));
            }
            for (index, datum) in datums.iter().enumerate() {
                let packed = float_value(*datum).to_bits();
                let bytes = if big {
                    packed.to_be_bytes()
                } else {
                    packed.to_le_bytes()
                };
                out[index * 8..index * 8 + 8].copy_from_slice(&bytes);
            }
        }
    }
    Ok(())
}

/// Write the DPX header of an image into `header`.
///
/// `header` must be exactly the length [`header_layout`] reports for the
/// image's version and extended HDR block, and `raster_bytes` the byte length
/// of the raster the header introduces.
pub fn write_header(
    header: &mut [u8],
    image: &DpxHeader,
    raster_bytes: usize,
) -> Result<(), String> {
    let extended = image.hdr.extended.is_some() && image.version == DpxVersion::V2;
    let layout = header_layout(image.version, extended);
    if header.len() != layout.length {
        return Err(format!(
            "DPX header needs {} bytes for the {} header, got {}",
            layout.length,
            image.version.label(),
            header.len()
        ));
    }
    header.fill(0);
    let big = image.endianness.big_endian();
    let put_u32 = |header: &mut [u8], offset: usize, value: u32| {
        let bytes = if big {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        header[offset..offset + 4].copy_from_slice(&bytes);
    };
    let put_u16 = |header: &mut [u8], offset: usize, value: u16| {
        let bytes = if big {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        header[offset..offset + 2].copy_from_slice(&bytes);
    };
    let total_size = u32::try_from(layout.length + raster_bytes).unwrap_or(u32::MAX);

    // File Information Header (bytes 0..767).
    header[0..4].copy_from_slice(if big { b"SDPX" } else { b"XPDS" });
    put_u32(header, OFFSET_DATA, layout.data_offset as u32);
    header[OFFSET_VERSION..OFFSET_VERSION + 8].copy_from_slice(image.version.header_version());
    put_u32(header, OFFSET_FILE_SIZE, total_size);
    put_u32(header, OFFSET_DITTO, 1);
    put_u32(header, OFFSET_GENERIC_LENGTH, GENERIC_HEADER_SIZE as u32);
    put_u32(header, OFFSET_INDUSTRY_LENGTH, 0);
    put_u32(
        header,
        OFFSET_USER_DEFINED_LENGTH,
        if extended {
            USER_DEFINED_HEADER_SIZE as u32
        } else {
            0
        },
    );
    put_u32(header, OFFSET_ENCRYPTION, ENCRYPTION_NONE);

    // Image Information Header (bytes 768..1407).
    put_u16(header, OFFSET_ORIENTATION, 0);
    put_u16(header, OFFSET_ELEMENTS, 1);
    put_u32(header, OFFSET_WIDTH, image.width);
    put_u32(header, OFFSET_HEIGHT, image.height);
    put_u32(header, OFFSET_DATA_SIGN, image.format.data_sign());
    put_u32(
        header,
        OFFSET_REFERENCE_LOW_CODE,
        image.hdr.reference_low_code,
    );
    put_u32(
        header,
        OFFSET_REFERENCE_LOW_QUANTITY,
        image.hdr.reference_low_quantity.to_bits(),
    );
    put_u32(
        header,
        OFFSET_REFERENCE_HIGH_CODE,
        image.hdr.reference_high_code,
    );
    put_u32(
        header,
        OFFSET_REFERENCE_HIGH_QUANTITY,
        image.hdr.reference_high_quantity.to_bits(),
    );
    header[OFFSET_DESCRIPTOR] = image.descriptor.code();
    header[OFFSET_TRANSFER] = image.hdr.transfer.code();
    header[OFFSET_COLORIMETRIC] = image.hdr.colorimetric.code();
    header[OFFSET_BIT_SIZE] = image.format.bit_size();
    put_u16(header, OFFSET_PACKING, image.format.packing());
    put_u16(header, OFFSET_ENCODING, 0);
    put_u32(header, OFFSET_ELEMENT_DATA, layout.data_offset as u32);
    put_u32(header, OFFSET_EOL_PADDING, 0);
    put_u32(header, OFFSET_EOI_PADDING, 0);

    // Image Source Information Header (bytes 1408..1663).
    put_u32(header, OFFSET_SOURCE_X, 0);
    put_u32(header, OFFSET_SOURCE_Y, 0);
    put_u32(header, OFFSET_PIXEL_ASPECT_X, 1);
    put_u32(header, OFFSET_PIXEL_ASPECT_Y, 1);

    if let Some(extended) = &image.hdr.extended {
        if image.version == DpxVersion::V2 {
            write_hdr_block(&mut header[GENERIC_HEADER_SIZE..], extended, image, big);
        }
    }
    Ok(())
}

/// Write the extended HDR block into the user-defined header.
fn write_hdr_block(block: &mut [u8], extended: &HdrExtended, image: &DpxHeader, big: bool) {
    block.fill(0);
    block[0..4].copy_from_slice(HDR_BLOCK_MAGIC);
    block[4] = HDR_BLOCK_VERSION;
    block[5] = 0x01;
    let put_f32 = |block: &mut [u8], offset: usize, value: f32| {
        let bytes = if big {
            value.to_bits().to_be_bytes()
        } else {
            value.to_bits().to_le_bytes()
        };
        block[offset..offset + 4].copy_from_slice(&bytes);
    };
    let put_u16 = |block: &mut [u8], offset: usize, value: u16| {
        let bytes = if big {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        block[offset..offset + 2].copy_from_slice(&bytes);
    };
    put_f32(block, HDR_MASTERING_RED_X, extended.mastering_primaries[0]);
    put_f32(block, HDR_MASTERING_RED_Y, extended.mastering_primaries[1]);
    put_f32(
        block,
        HDR_MASTERING_GREEN_X,
        extended.mastering_primaries[2],
    );
    put_f32(
        block,
        HDR_MASTERING_GREEN_Y,
        extended.mastering_primaries[3],
    );
    put_f32(block, HDR_MASTERING_BLUE_X, extended.mastering_primaries[4]);
    put_f32(block, HDR_MASTERING_BLUE_Y, extended.mastering_primaries[5]);
    put_f32(block, HDR_MASTERING_LUMINANCE, extended.mastering_luminance);
    put_u16(
        block,
        HDR_MAX_CONTENT_LIGHT,
        extended.max_content_light_level,
    );
    put_u16(
        block,
        HDR_MAX_FRAME_AVERAGE_LIGHT,
        extended.max_frame_average_light_level,
    );
    let name = image.hdr.transfer.label().as_bytes();
    block[HDR_TRANSFER_NAME..HDR_TRANSFER_NAME + name.len().min(16)]
        .copy_from_slice(&name[..name.len().min(16)]);
    let name = image.hdr.colorimetric.label().as_bytes();
    block[HDR_COLORIMETRIC_NAME..HDR_COLORIMETRIC_NAME + name.len().min(16)]
        .copy_from_slice(&name[..name.len().min(16)]);
}

/// Read the extended HDR block out of the user-defined header.
fn read_hdr_block(block: &[u8], big: bool) -> Option<HdrExtended> {
    if block.len() < HDR_BLOCK_LENGTH || &block[0..4] != HDR_BLOCK_MAGIC {
        return None;
    }
    if block[4] != HDR_BLOCK_VERSION {
        return None;
    }
    let get_f32 = |block: &[u8], offset: usize| -> f32 {
        let bytes = [
            block[offset],
            block[offset + 1],
            block[offset + 2],
            block[offset + 3],
        ];
        let bits = if big {
            u32::from_be_bytes(bytes)
        } else {
            u32::from_le_bytes(bytes)
        };
        f32::from_bits(bits)
    };
    let get_u16 = |block: &[u8], offset: usize| -> u16 {
        let bytes = [block[offset], block[offset + 1]];
        if big {
            u16::from_be_bytes(bytes)
        } else {
            u16::from_le_bytes(bytes)
        }
    };
    Some(HdrExtended {
        mastering_primaries: [
            get_f32(block, HDR_MASTERING_RED_X),
            get_f32(block, HDR_MASTERING_RED_Y),
            get_f32(block, HDR_MASTERING_GREEN_X),
            get_f32(block, HDR_MASTERING_GREEN_Y),
            get_f32(block, HDR_MASTERING_BLUE_X),
            get_f32(block, HDR_MASTERING_BLUE_Y),
        ],
        mastering_luminance: get_f32(block, HDR_MASTERING_LUMINANCE),
        max_content_light_level: get_u16(block, HDR_MAX_CONTENT_LIGHT),
        max_frame_average_light_level: get_u16(block, HDR_MAX_FRAME_AVERAGE_LIGHT),
    })
}

/// Read the DPX header of a file.
pub fn read_header(bytes: &[u8]) -> Result<DpxHeader, String> {
    if bytes.len() < GENERIC_HEADER_SIZE {
        return Err(format!(
            "truncated DPX header: {} bytes, {GENERIC_HEADER_SIZE} needed",
            bytes.len()
        ));
    }
    let endianness = match &bytes[0..4] {
        b"SDPX" => Endianness::Big,
        b"XPDS" => Endianness::Little,
        other => {
            return Err(format!(
                "not a DPX file: the magic is {other:?} instead of SDPX or XPDS"
            ))
        }
    };
    let big = endianness.big_endian();
    let r16 = |offset: usize| -> u16 {
        let raw = [bytes[offset], bytes[offset + 1]];
        if big {
            u16::from_be_bytes(raw)
        } else {
            u16::from_le_bytes(raw)
        }
    };
    let r32 = |offset: usize| -> u32 {
        let raw = [
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ];
        if big {
            u32::from_be_bytes(raw)
        } else {
            u32::from_le_bytes(raw)
        }
    };
    let version = match &bytes[OFFSET_VERSION..OFFSET_VERSION + 8] {
        [b'V', b'1', ..] => DpxVersion::V1,
        [b'V', b'2', ..] => DpxVersion::V2,
        other => {
            return Err(format!(
                "unsupported DPX version identifier {:?}",
                String::from_utf8_lossy(other)
            ))
        }
    };
    let width = r32(OFFSET_WIDTH);
    let height = r32(OFFSET_HEIGHT);
    if width == 0 || height == 0 {
        return Err(format!(
            "invalid DPX dimensions {width} x {height}: both must be positive"
        ));
    }
    let descriptor_code = bytes[OFFSET_DESCRIPTOR];
    let descriptor = Descriptor::from_code(descriptor_code)
        .ok_or_else(|| format!("unsupported DPX image descriptor code {descriptor_code}"))?;
    let bit_size = bytes[OFFSET_BIT_SIZE];
    let packing = r16(OFFSET_PACKING);
    let data_sign = r32(OFFSET_DATA_SIGN);
    let format = SampleFormat::from_image_element(bit_size, packing, data_sign).ok_or_else(|| {
        format!(
            "unsupported DPX sample layout: bit size {bit_size}, packing {packing}, data sign {data_sign}"
        )
    })?;
    let transfer = Transfer::from_code(bytes[OFFSET_TRANSFER]).unwrap_or(Transfer::Bt709);
    let colorimetric =
        Colorimetric::from_code(bytes[OFFSET_COLORIMETRIC]).unwrap_or(Colorimetric::Bt709);
    let mut hdr = HdrMetadata {
        transfer,
        colorimetric,
        reference_low_code: r32(OFFSET_REFERENCE_LOW_CODE),
        reference_low_quantity: f32::from_bits(r32(OFFSET_REFERENCE_LOW_QUANTITY)),
        reference_high_code: r32(OFFSET_REFERENCE_HIGH_CODE),
        reference_high_quantity: f32::from_bits(r32(OFFSET_REFERENCE_HIGH_QUANTITY)),
        extended: None,
    };
    let user_defined_length = r32(OFFSET_USER_DEFINED_LENGTH) as usize;
    if version == DpxVersion::V2 && user_defined_length >= HDR_BLOCK_LENGTH {
        let start = GENERIC_HEADER_SIZE;
        let end = start
            .checked_add(user_defined_length)
            .ok_or("the DPX user-defined header length overflows")?;
        if end <= bytes.len() {
            if let Some(extended) = read_hdr_block(&bytes[start..end], big) {
                hdr.extended = Some(extended);
            }
        }
    }
    Ok(DpxHeader {
        version,
        endianness,
        width,
        height,
        descriptor,
        format,
        hdr,
    })
}

/// Read a DPX file into its header and raster.
pub fn read(bytes: &[u8]) -> Result<DpxImage, String> {
    let header = read_header(bytes)?;
    let big = header.endianness.big_endian();
    let r32 = |offset: usize| -> u32 {
        let raw = [
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ];
        if big {
            u32::from_be_bytes(raw)
        } else {
            u32::from_le_bytes(raw)
        }
    };
    let data_offset = r32(OFFSET_DATA) as usize;
    let element_offset = r32(OFFSET_ELEMENT_DATA) as usize;
    let start = if element_offset != 0 && element_offset != 0xFFFF_FFFF {
        element_offset
    } else {
        data_offset
    };
    if start < GENERIC_HEADER_SIZE {
        return Err(format!(
            "invalid DPX pixel data offset {start}: it points inside the generic header"
        ));
    }
    if start >= bytes.len() {
        return Err(format!(
            "truncated DPX file: the pixel data starts at {start} but the file holds {} bytes",
            bytes.len()
        ));
    }
    let eol_padding = match r32(OFFSET_EOL_PADDING) {
        0xFFFF_FFFF => 0usize,
        value => value as usize,
    };
    let line_bytes = scanline_bytes(header.width, header.descriptor, header.format);
    let stride = line_bytes
        .checked_add(eol_padding)
        .ok_or("the DPX dimensions overflow")?;
    let total = (header.height as usize)
        .checked_mul(stride)
        .ok_or("the DPX dimensions overflow")?;
    let payload = &bytes[start..];
    if payload.len() < total {
        return Err(format!(
            "truncated DPX raster: {} bytes available, {total} needed",
            payload.len()
        ));
    }
    let raster = read_raster(
        payload,
        header.width,
        header.height,
        header.descriptor,
        header.format,
        header.endianness,
        eol_padding,
    )?;
    Ok(DpxImage { header, raster })
}

/// Read the raster of a DPX file.
#[allow(clippy::too_many_arguments)]
fn read_raster(
    payload: &[u8],
    width: u32,
    height: u32,
    descriptor: Descriptor,
    format: SampleFormat,
    endianness: Endianness,
    eol_padding: usize,
) -> Result<Raster, String> {
    let big = endianness.big_endian();
    let channels = descriptor.channels();
    let datums_per_line = (width as usize)
        .checked_mul(channels)
        .ok_or("the DPX dimensions overflow")?;
    let line_bytes = scanline_bytes(width, descriptor, format);
    let stride = line_bytes
        .checked_add(eol_padding)
        .ok_or("the DPX dimensions overflow")?;
    let mut values: Vec<f64> = Vec::with_capacity(
        (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(channels))
            .ok_or("the DPX dimensions overflow")?,
    );
    for row in 0..height as usize {
        let line = &payload[row * stride..row * stride + line_bytes];
        match format {
            SampleFormat::Bits1 => {
                for index in 0..datums_per_line {
                    let byte = line[index / 8];
                    let bit = (byte >> (7 - (index % 8))) & 1;
                    values.push(f64::from(bit));
                }
            }
            SampleFormat::Bits8 => {
                for index in 0..datums_per_line {
                    values.push(f64::from(line[index]));
                }
            }
            SampleFormat::Bits10 => {
                let words = datums_per_line.div_ceil(3);
                for word_index in 0..words {
                    let offset = word_index * 4;
                    let raw = [
                        line[offset],
                        line[offset + 1],
                        line[offset + 2],
                        line[offset + 3],
                    ];
                    let word = if big {
                        u32::from_be_bytes(raw)
                    } else {
                        u32::from_le_bytes(raw)
                    };
                    for slot in 0..3 {
                        let index = word_index * 3 + slot;
                        if index >= datums_per_line {
                            break;
                        }
                        let shift = if descriptor == Descriptor::Luma {
                            2 + slot * 10
                        } else {
                            22 - slot * 10
                        };
                        let code = (word >> shift) & 0x3FF;
                        values.push(f64::from(code) / 1_023.0);
                    }
                }
            }
            SampleFormat::Bits12 => {
                for index in 0..datums_per_line {
                    let offset = index * 2;
                    let raw = [line[offset], line[offset + 1]];
                    let container = if big {
                        u16::from_be_bytes(raw)
                    } else {
                        u16::from_le_bytes(raw)
                    };
                    values.push(f64::from(container >> 4) / 4_095.0);
                }
            }
            SampleFormat::Bits16 => {
                for index in 0..datums_per_line {
                    let offset = index * 2;
                    let raw = [line[offset], line[offset + 1]];
                    let code = if big {
                        u16::from_be_bytes(raw)
                    } else {
                        u16::from_le_bytes(raw)
                    };
                    values.push(f64::from(code) / 65_535.0);
                }
            }
            SampleFormat::Float16 => {
                for index in 0..datums_per_line {
                    let offset = index * 2;
                    let raw = [line[offset], line[offset + 1]];
                    let bits = if big {
                        u16::from_be_bytes(raw)
                    } else {
                        u16::from_le_bytes(raw)
                    };
                    values.push(f64::from(half_bits_to_f32(bits)));
                }
            }
            SampleFormat::Float32 => {
                for index in 0..datums_per_line {
                    let offset = index * 4;
                    let raw = [
                        line[offset],
                        line[offset + 1],
                        line[offset + 2],
                        line[offset + 3],
                    ];
                    let bits = if big {
                        u32::from_be_bytes(raw)
                    } else {
                        u32::from_le_bytes(raw)
                    };
                    values.push(f64::from(f32::from_bits(bits)));
                }
            }
            SampleFormat::Float64 => {
                for index in 0..datums_per_line {
                    let offset = index * 8;
                    let mut raw = [0u8; 8];
                    raw.copy_from_slice(&line[offset..offset + 8]);
                    let bits = if big {
                        u64::from_be_bytes(raw)
                    } else {
                        u64::from_le_bytes(raw)
                    };
                    values.push(f64::from_bits(bits));
                }
            }
        }
    }
    let raster = match format {
        SampleFormat::Bits1 => {
            Raster::Codes(values.iter().map(|value| *value as u32).collect::<Vec<_>>())
        }
        SampleFormat::Bits8
        | SampleFormat::Bits10
        | SampleFormat::Bits12
        | SampleFormat::Bits16 => {
            let max = format.max_code();
            Raster::Codes(
                values
                    .iter()
                    .map(|value| {
                        let scaled = (value * f64::from(max)).round();
                        scaled.clamp(0.0, f64::from(max)) as u32
                    })
                    .collect::<Vec<_>>(),
            )
        }
        SampleFormat::Float16 => Raster::Halves(
            values
                .iter()
                .map(|value| f32_to_half_bits(*value as f32))
                .collect::<Vec<_>>(),
        ),
        SampleFormat::Float32 => {
            Raster::Singles(values.iter().map(|value| *value as f32).collect::<Vec<_>>())
        }
        SampleFormat::Float64 => Raster::Doubles(values),
    };
    Ok(raster)
}

/// Write a DPX image into the bytes of a file.
pub fn write(image: &DpxImage) -> Result<Vec<u8>, String> {
    let header = &image.header;
    let raster_len = raster_bytes(
        header.width,
        header.height,
        header.descriptor,
        header.format,
    );
    let layout = header_layout(header.version, header.hdr.extended.is_some());
    let total = layout
        .length
        .checked_add(raster_len)
        .ok_or("the DPX file size overflows")?;
    let mut out = vec![0u8; total];
    write_header(&mut out[..layout.length], header, raster_len)?;
    let channels = header.descriptor.channels();
    let per_line = (header.width as usize) * channels;
    let needed = per_line
        .checked_mul(header.height as usize)
        .ok_or("the DPX raster size overflows")?;
    if image.raster.len() < needed {
        return Err(format!(
            "the DPX raster holds {} datums but the picture needs {needed}",
            image.raster.len()
        ));
    }
    let mut line = vec![0u8; line_bytes_for(header)];
    let mut offset = layout.length;
    let mut index = 0usize;
    for _ in 0..header.height {
        let mut datums_line = Vec::with_capacity(per_line);
        for _ in 0..per_line {
            let datum = match &image.raster {
                Raster::Codes(values) => Datum::Code(values.get(index).copied().unwrap_or(0)),
                Raster::Halves(values) => Datum::Value(
                    values
                        .get(index)
                        .map(|bits| f64::from(half_bits_to_f32(*bits)))
                        .unwrap_or(0.0),
                ),
                Raster::Singles(values) => Datum::Value(
                    values
                        .get(index)
                        .map(|value| f64::from(*value))
                        .unwrap_or(0.0),
                ),
                Raster::Doubles(values) => Datum::Value(values.get(index).copied().unwrap_or(0.0)),
            };
            datums_line.push(datum);
            index += 1;
        }
        pack_scanline(
            header.format,
            header.endianness,
            header.descriptor,
            &datums_line,
            &mut line,
        )?;
        out[offset..offset + line.len()].copy_from_slice(&line);
        offset += line.len();
    }
    Ok(out)
}

/// The byte length of one scanline of an image.
fn line_bytes_for(header: &DpxHeader) -> usize {
    scanline_bytes(header.width, header.descriptor, header.format)
}

/// Convert an IEEE 754 binary32 value to a binary16 bit pattern.
///
/// The conversion rounds to nearest with ties to even and saturates to the
/// largest finite half rather than to infinity.
pub fn f32_to_half_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x007F_FFFF;
    if exponent == 0xFF {
        // Infinity stays infinity, a NaN stays a NaN.
        return if mantissa == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7C00 | ((mantissa >> 13) as u16) | 0x0200
        };
    }
    let half_exponent = exponent - 112;
    if half_exponent >= 0x1F {
        return sign | 0x7C00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        let full = mantissa | 0x0080_0000;
        let shift = 126 - exponent;
        let mut half_mantissa = (full >> shift) as u16;
        let round_bit = (full >> (shift - 1)) & 1;
        let sticky = full & ((1u32 << (shift - 1)) - 1);
        if round_bit == 1 && (sticky != 0 || (half_mantissa & 1) == 1) {
            half_mantissa += 1;
        }
        return sign | half_mantissa;
    }
    let mut half_mantissa = (mantissa >> 13) as u16;
    let round_bit = (mantissa >> 12) & 1;
    let sticky = mantissa & 0x0FFF;
    if round_bit == 1 && (sticky != 0 || (half_mantissa & 1) == 1) {
        half_mantissa += 1;
        if half_mantissa == 0x400 {
            let next = half_exponent + 1;
            if next >= 0x1F {
                return sign | 0x7C00;
            }
            return sign | ((next as u16) << 10);
        }
    }
    sign | ((half_exponent as u16) << 10) | half_mantissa
}

/// Convert an IEEE 754 binary16 bit pattern to a binary32 value.
pub fn half_bits_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits & 0x8000)) << 16;
    let exponent = u32::from((bits >> 10) & 0x1F);
    let mantissa = u32::from(bits & 0x03FF);
    let out = if exponent == 0 {
        if mantissa == 0 {
            sign
        } else {
            let mut shifted = mantissa;
            let mut steps = 0u32;
            while shifted & 0x400 == 0 {
                shifted <<= 1;
                steps += 1;
            }
            sign | ((113 - steps) << 23) | ((shifted & 0x3FF) << 13)
        }
    } else if exponent == 0x1F {
        sign | 0x7F80_0000 | (mantissa << 13)
    } else {
        sign | ((exponent + 112) << 23) | (mantissa << 13)
    };
    f32::from_bits(out)
}

impl fmt::Display for SampleFormat {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.label())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A two-pixel image with known component codes.
    fn sample_image(format: SampleFormat) -> DpxImage {
        sample_image_with(format, Descriptor::Rgb)
    }

    /// A two-pixel image with known component codes and a chosen descriptor.
    fn sample_image_with(format: SampleFormat, descriptor: Descriptor) -> DpxImage {
        let codes: Vec<u32> = (0..2 * descriptor.channels() as u32)
            .map(|index| match index {
                0 => 0x1234,
                1 => 0x5678,
                2 => 0x9ABC,
                3 => 0x0000,
                4 => 0xFFFF,
                _ => 0x8000,
            })
            .collect();
        let raster = match format {
            SampleFormat::Float16 => Raster::Halves(
                codes
                    .iter()
                    .map(|code| f32_to_half_bits((f64::from(*code) / 65_535.0) as f32))
                    .collect(),
            ),
            SampleFormat::Float32 => Raster::Singles(
                codes
                    .iter()
                    .map(|code| (f64::from(*code) / 65_535.0) as f32)
                    .collect(),
            ),
            SampleFormat::Float64 => Raster::Doubles(
                codes
                    .iter()
                    .map(|code| f64::from(*code) / 65_535.0)
                    .collect(),
            ),
            _ => Raster::Codes(codes),
        };
        DpxImage {
            header: DpxHeader {
                version: DpxVersion::V2,
                endianness: Endianness::Big,
                width: 2,
                height: 1,
                descriptor,
                format,
                hdr: HdrMetadata {
                    reference_high_code: reference_high_code(format),
                    ..HdrMetadata::default()
                },
            },
            raster,
        }
    }

    fn header_u32(bytes: &[u8], offset: usize) -> u32 {
        u32::from_be_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ])
    }

    fn header_u32_le(bytes: &[u8], offset: usize) -> u32 {
        u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ])
    }

    #[test]
    fn a_big_endian_sixteen_bit_file_matches_the_known_byte_sequence() {
        let image = sample_image(SampleFormat::Bits16);
        let bytes = write(&image).expect("the file encodes");
        assert_eq!(&bytes[0..4], b"SDPX");
        assert_eq!(&bytes[8..16], b"V2.0\0\0\0\0");
        assert_eq!(header_u32(&bytes, 4), 1664);
        assert_eq!(header_u32(&bytes, 24), 1664);
        assert_eq!(header_u32(&bytes, 32), 0);
        assert_eq!(header_u32(&bytes, 808), 1664);
        assert_eq!(bytes[800], 50, "the descriptor code is RGB");
        assert_eq!(bytes[801], 6, "the transfer code is BT.709");
        assert_eq!(bytes[802], 6, "the colorimetric code is BT.709");
        assert_eq!(bytes[803], 16, "the bit size is 16");
        assert_eq!(bytes.len(), 1664 + 12);
        assert_eq!(
            &bytes[1664..1676],
            &[0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0x00, 0x00, 0xFF, 0xFF, 0x80, 0x00]
        );
    }

    #[test]
    fn a_little_endian_file_swaps_the_magic_and_the_sample_bytes() {
        let mut image = sample_image(SampleFormat::Bits16);
        image.header.endianness = Endianness::Little;
        let bytes = write(&image).expect("the file encodes");
        assert_eq!(&bytes[0..4], b"XPDS");
        assert_eq!(header_u32_le(&bytes, 4), 1664);
        assert_eq!(
            &bytes[1664..1676],
            &[0x34, 0x12, 0x78, 0x56, 0xBC, 0x9A, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x80]
        );
    }

    #[test]
    fn a_ten_bit_file_uses_the_method_a_word_layout() {
        // Three datums share one 32-bit word: datum 0 in bits 31..22, datum 1
        // in bits 21..12 and datum 2 in bits 11..2.
        let image = DpxImage {
            header: DpxHeader {
                width: 1,
                height: 1,
                descriptor: Descriptor::Rgb,
                format: SampleFormat::Bits10,
                ..DpxHeader::default()
            },
            raster: Raster::Codes(vec![1_023, 0, 512]),
        };
        let bytes = write(&image).expect("the file encodes");
        assert_eq!(bytes[803], 10);
        assert_eq!(u16::from_be_bytes([bytes[804], bytes[805]]), 1);
        let word = header_u32(&bytes, 1664);
        assert_eq!((word >> 22) & 0x3FF, 1_023);
        assert_eq!((word >> 12) & 0x3FF, 0);
        assert_eq!((word >> 2) & 0x3FF, 512);
        assert_eq!(word & 0x3, 0, "the two trailing padding bits are zero");
    }

    #[test]
    fn a_one_bit_file_packs_eight_datums_per_byte() {
        let image = DpxImage {
            header: DpxHeader {
                width: 9,
                height: 1,
                descriptor: Descriptor::Luma,
                format: SampleFormat::Bits1,
                ..DpxHeader::default()
            },
            raster: Raster::Codes(vec![1, 0, 1, 0, 0, 0, 0, 0, 1]),
        };
        let bytes = write(&image).expect("the file encodes");
        assert_eq!(bytes[803], 1);
        assert_eq!(
            bytes[1664], 0b1010_0000,
            "the first byte carries eight datums"
        );
        assert_eq!(
            bytes[1665], 0b1000_0000,
            "the ninth datum opens the second byte"
        );
    }

    #[test]
    fn a_float_thirty_two_bit_file_declares_the_floating_point_data_sign() {
        let image = sample_image(SampleFormat::Float32);
        let bytes = write(&image).expect("the file encodes");
        assert_eq!(header_u32(&bytes, 780), 2, "the data sign declares floats");
        assert_eq!(bytes[803], 32);
        assert_eq!(bytes.len(), 1664 + 24);
        let first = f32::from_bits(header_u32(&bytes, 1664));
        assert!(
            (first - 0x1234_u32 as f32 / 65_535.0).abs() < 1e-7,
            "the first sample is the normalised 0x1234 code"
        );
    }

    #[test]
    fn every_sample_format_round_trips() {
        let descriptor = Descriptor::Rgba;
        for format in [
            SampleFormat::Bits1,
            SampleFormat::Bits8,
            SampleFormat::Bits10,
            SampleFormat::Bits12,
            SampleFormat::Bits16,
            SampleFormat::Float16,
            SampleFormat::Float32,
            SampleFormat::Float64,
        ] {
            for endianness in [Endianness::Big, Endianness::Little] {
                let mut image = sample_image_with(format, descriptor);
                image.header.endianness = endianness;
                let bytes = write(&image).expect("the file encodes");
                let decoded = read(&bytes).expect("the file decodes");
                assert_eq!(decoded.header.format, format);
                assert_eq!(decoded.header.endianness, endianness);
                assert_eq!(decoded.header.width, 2);
                assert_eq!(decoded.header.height, 1);
                assert_eq!(
                    decoded.raster.len(),
                    2 * descriptor.channels(),
                    "{format} keeps every datum"
                );
            }
        }
    }

    #[test]
    fn a_float_round_trip_keeps_the_sample_values() {
        let image = sample_image(SampleFormat::Float64);
        let bytes = write(&image).expect("the file encodes");
        let decoded = read(&bytes).expect("the file decodes");
        let expected = [
            0x1234_u32 as f64 / 65_535.0,
            0x5678_u32 as f64 / 65_535.0,
            0x9ABC_u32 as f64 / 65_535.0,
            0.0,
            1.0,
            0x8000_u32 as f64 / 65_535.0,
        ];
        for (index, value) in expected.iter().enumerate() {
            let actual = decoded.raster.normalised(index, SampleFormat::Float64);
            assert!(
                (actual.unwrap() - value).abs() < 1e-12,
                "sample {index} keeps its value"
            );
        }
    }

    #[test]
    fn a_half_float_conversion_matches_the_known_values() {
        assert_eq!(f32_to_half_bits(0.0), 0x0000);
        assert_eq!(f32_to_half_bits(1.0), 0x3C00);
        assert_eq!(f32_to_half_bits(-2.0), 0xC000);
        assert_eq!(f32_to_half_bits(0.5), 0x3800);
        assert_eq!(f32_to_half_bits(65504.0), 0x7BFF, "the largest finite half");
        assert_eq!(f32_to_half_bits(f32::INFINITY), 0x7C00);
        assert_eq!(
            f32_to_half_bits(70_000.0),
            0x7C00,
            "a value past the half range saturates"
        );
        assert_eq!(half_bits_to_f32(0x3C00), 1.0);
        assert_eq!(half_bits_to_f32(0xC000), -2.0);
        assert_eq!(half_bits_to_f32(0x7BFF), 65_504.0);
        assert_eq!(
            half_bits_to_f32(0x0001),
            5.960_464_5e-8,
            "the smallest subnormal"
        );
        assert_eq!(f32_to_half_bits(half_bits_to_f32(0x3555)), 0x3555);
    }

    #[test]
    fn a_v1_file_uses_the_v1_version_string() {
        let mut image = sample_image(SampleFormat::Bits16);
        image.header.version = DpxVersion::V1;
        let bytes = write(&image).expect("the file encodes");
        assert_eq!(&bytes[8..16], b"V1.0\0\0\0\0");
        assert_eq!(header_u32(&bytes, 4), 1664);
        assert_eq!(header_u32(&bytes, 32), 0);
    }

    #[test]
    fn the_extended_hdr_block_grows_a_v2_file_to_the_user_defined_header() {
        let mut image = sample_image(SampleFormat::Bits16);
        image.header.hdr.transfer = Transfer::St2084;
        image.header.hdr.colorimetric = Colorimetric::Bt2020;
        image.header.hdr.extended = Some(HdrExtended {
            mastering_primaries: [0.708, 0.292, 0.170, 0.797, 0.131, 0.046],
            mastering_luminance: 4_000.0,
            max_content_light_level: 4_000,
            max_frame_average_light_level: 1_200,
        });
        let bytes = write(&image).expect("the file encodes");
        assert_eq!(header_u32(&bytes, 4), 2048);
        assert_eq!(header_u32(&bytes, 32), 384);
        assert_eq!(header_u32(&bytes, 808), 2048);
        assert_eq!(&bytes[1664..1668], HDR_BLOCK_MAGIC);
        assert_eq!(bytes[1668], HDR_BLOCK_VERSION);

        let decoded = read(&bytes).expect("the file decodes");
        assert_eq!(decoded.header.hdr.transfer, Transfer::St2084);
        assert_eq!(decoded.header.hdr.colorimetric, Colorimetric::Bt2020);
        let extended = decoded
            .header
            .hdr
            .extended
            .expect("the extended block survives");
        assert_eq!(extended.mastering_luminance, 4_000.0);
        assert_eq!(extended.max_content_light_level, 4_000);
        assert_eq!(extended.max_frame_average_light_level, 1_200);
        assert_eq!(extended.mastering_primaries[0], 0.708);
    }

    #[test]
    fn a_v1_file_drops_the_extended_hdr_block() {
        let mut image = sample_image(SampleFormat::Bits16);
        image.header.version = DpxVersion::V1;
        image.header.hdr.extended = Some(HdrExtended::default());
        let bytes = write(&image).expect("the file encodes");
        assert_eq!(header_u32(&bytes, 4), 1664);
        assert_eq!(header_u32(&bytes, 32), 0);
        let decoded = read(&bytes).expect("the file decodes");
        assert!(decoded.header.hdr.extended.is_none());
    }

    #[test]
    fn a_malformed_file_is_rejected_with_a_clear_error() {
        let image = sample_image(SampleFormat::Bits16);
        let bytes = write(&image).expect("the file encodes");

        let mut broken = bytes.clone();
        broken[0] = b'X';
        let error = read(&broken).expect_err("the magic is wrong");
        assert!(error.contains("not a DPX file"), "{error}");

        let error = read(&bytes[..100]).expect_err("the header is short");
        assert!(error.contains("truncated DPX header"), "{error}");

        let mut broken = bytes.clone();
        broken[772..776].copy_from_slice(&0_u32.to_be_bytes());
        let error = read(&broken).expect_err("the width is zero");
        assert!(error.contains("invalid DPX dimensions"), "{error}");

        let mut broken = bytes.clone();
        broken[803] = 24;
        let error = read(&broken).expect_err("the bit size is unknown");
        assert!(error.contains("unsupported DPX sample layout"), "{error}");

        let error = read(&bytes[..bytes.len() - 4]).expect_err("the raster is short");
        assert!(error.contains("truncated DPX raster"), "{error}");
    }

    #[test]
    fn the_reference_high_code_follows_the_sample_format() {
        assert_eq!(reference_high_code(SampleFormat::Bits8), 255);
        assert_eq!(reference_high_code(SampleFormat::Bits10), 1_023);
        assert_eq!(reference_high_code(SampleFormat::Bits12), 4_095);
        assert_eq!(reference_high_code(SampleFormat::Bits16), 65_535);
        assert_eq!(reference_high_code(SampleFormat::Float32), 65_535);
    }
}
