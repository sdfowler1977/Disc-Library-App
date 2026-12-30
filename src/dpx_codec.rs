//! DPX image elements and SMPTE ST 268-2 HDR/WCG extensions.
//!
//! The base layouts use a 1664-byte generic header. Binary16, extended
//! transfer or primaries codes, and standards-based metadata select V2.0HDR
//! with a 384-byte industry section and explicit datum mapping direction.
//! Static mastering and content light values use fields 85–87 before the
//! raster. Older private metadata is supported on input only.

use std::fmt;

mod metadata;

pub const GENERIC_HEADER_SIZE: usize = 1664;
const INDUSTRY_HEADER_SIZE: usize = 384;
const HDR_HEADER_SIZE: usize = GENERIC_HEADER_SIZE + INDUSTRY_HEADER_SIZE;
/// A word-aligned region for the XMP packet, including fields 85 and 86.
pub const V2_EXTENDED_HEADER_SIZE: usize = 4096;
const HDR_VERSION: &[u8; 8] = b"V2.0HDR\0";
const OFFSET_METADATA: usize = 664;
const OFFSET_MAPPING: usize = 668;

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
const OFFSET_ENCRYPTION: usize = 660;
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
const PACKING_METHOD_B: u16 = 2;
/// The image element data sign for unsigned integer samples.
const DATA_SIGN_UNSIGNED: u32 = 0;
// Older exports used a private floating-point sign and metadata block.
const LEGACY_FLOAT: u32 = 2;
const LEGACY_HDR_MAGIC: &[u8; 4] = b"DHDR";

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

    /// Physical precision, independent of the extension code on disk.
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

    pub fn depth_code(self) -> u8 {
        if self == Self::Float16 {
            253
        } else {
            self.bit_size()
        }
    }

    /// The packing code for ordinary 268M image elements.
    pub fn packing(self) -> u16 {
        match self {
            Self::Bits10 | Self::Bits12 => PACKING_METHOD_A,
            _ => PACKING_PACKED,
        }
    }

    /// Floating point is specified by the depth code. Field 21.1 is binary.
    pub fn data_sign(self) -> u32 {
        DATA_SIGN_UNSIGNED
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
            (10, DATA_SIGN_UNSIGNED) if packing <= PACKING_METHOD_B => Some(Self::Bits10),
            (12, DATA_SIGN_UNSIGNED) if packing <= PACKING_METHOD_B => Some(Self::Bits12),
            (16, DATA_SIGN_UNSIGNED) if packing == PACKING_PACKED => Some(Self::Bits16),
            (16, LEGACY_FLOAT) | (253, 0..=LEGACY_FLOAT) if packing == PACKING_PACKED => {
                Some(Self::Float16)
            }
            (32, 0..=LEGACY_FLOAT) if packing == PACKING_PACKED => Some(Self::Float32),
            (64, 0..=LEGACY_FLOAT) if packing == PACKING_PACKED => Some(Self::Float64),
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

    /// ST 268-2 Table 10 gives explicit datum orders for RGB, RGBA and ABGR.
    pub fn wire_code(self, extension: bool) -> u8 {
        if extension && self != Self::Luma {
            self.code() + 6
        } else {
            self.code()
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

    fn word(self, bytes: &[u8], offset: usize) -> u32 {
        let raw = bytes[offset..offset + 4].try_into().unwrap();
        if self.big_endian() {
            u32::from_be_bytes(raw)
        } else {
            u32::from_le_bytes(raw)
        }
    }

    fn short(self, bytes: &[u8], offset: usize) -> u16 {
        let raw = bytes[offset..offset + 2].try_into().unwrap();
        if self.big_endian() {
            u16::from_be_bytes(raw)
        } else {
            u16::from_le_bytes(raw)
        }
    }

    fn put_word(self, bytes: &mut [u8], offset: usize, value: u32) {
        let raw = if self.big_endian() {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        bytes[offset..offset + 4].copy_from_slice(&raw);
    }

    /// Whether the samples are stored most-significant byte first.
    pub fn big_endian(self) -> bool {
        matches!(self, Self::Big)
    }
}

/// The transfer characteristic the DPX header declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transfer {
    /// Linear data.
    Linear,
    /// ITU-R BT.709 data.
    Bt709,
    Bt601_625,
    Bt601_525,
    Bt2020,
    Srgb,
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
            Self::Bt601_625 => 7,
            Self::Bt601_525 => 8,
            Self::Bt2020 => 14,
            Self::St2084 => 17,
            Self::Bt2100 => 19,
            Self::Srgb => 22,
        }
    }

    /// The name the request and the report use.
    pub fn label(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Bt709 => "bt709",
            Self::Bt601_625 | Self::Bt601_525 => "bt601",
            Self::Bt2020 => "bt2020",
            Self::Srgb => "srgb",
            Self::St2084 => "pq",
            Self::Bt2100 => "hlg",
        }
    }

    /// The transfer a code names.
    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            2 => Some(Self::Linear),
            6 => Some(Self::Bt709),
            7 => Some(Self::Bt601_625),
            8 => Some(Self::Bt601_525),
            14 => Some(Self::Bt2020),
            17 => Some(Self::St2084),
            19 => Some(Self::Bt2100),
            22 => Some(Self::Srgb),
            _ => None,
        }
    }
}

/// The colorimetric specification the DPX header declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Colorimetric {
    /// ITU-R BT.709 primaries.
    Bt709,
    Bt601_625,
    Bt601_525,
    DisplayP3,
    DciP3,
    /// ITU-R BT.2020 primaries.
    Bt2020,
}

impl Colorimetric {
    /// The DPX colorimetric specification code.
    pub fn code(self) -> u8 {
        match self {
            Self::Bt709 => 6,
            Self::Bt601_625 => 7,
            Self::Bt601_525 => 8,
            Self::Bt2020 => 14,
            Self::DisplayP3 => 15,
            Self::DciP3 => 16,
        }
    }

    /// The name the request and the report use.
    pub fn label(self) -> &'static str {
        match self {
            Self::Bt709 => "bt709",
            Self::Bt601_625 | Self::Bt601_525 => "bt601",
            Self::Bt2020 => "bt2020",
            Self::DisplayP3 => "display_p3",
            Self::DciP3 => "dci_p3",
        }
    }

    /// The colorimetric a code names.
    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            6 => Some(Self::Bt709),
            7 => Some(Self::Bt601_625),
            8 => Some(Self::Bt601_525),
            14 => Some(Self::Bt2020),
            15 => Some(Self::DisplayP3),
            16 => Some(Self::DciP3),
            _ => None,
        }
    }
}

/// Mastering display colour volume and content light levels.
#[derive(Clone, Debug, PartialEq)]
pub struct HdrExtended {
    /// The mastering display primaries: red x, red y, green x, green y, blue
    /// x and blue y.
    pub mastering_primaries: [f32; 6],
    /// Mastering display white point in CIE xy.
    pub mastering_white_point: [f32; 2],
    /// Minimum and maximum display luminance in cd/m².
    pub mastering_min_luminance: f64,
    pub mastering_luminance: f64,
    /// The maximum content light level in nits.
    pub max_content_light_level: u16,
    /// The maximum frame average light level in nits.
    pub max_frame_average_light_level: u16,
}

impl Default for HdrExtended {
    fn default() -> Self {
        Self {
            mastering_primaries: [0.708, 0.292, 0.170, 0.797, 0.131, 0.046],
            mastering_white_point: [0.3127, 0.3290],
            mastering_min_luminance: 0.0,
            mastering_luminance: 1_000.0,
            max_content_light_level: 0,
            max_frame_average_light_level: 0,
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
    /// Static metadata carried in the standards-based metadata section.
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
    pub fn needs_extension(&self, format: SampleFormat) -> bool {
        format == SampleFormat::Float16
            || self.transfer.code() >= 14
            || self.colorimetric.code() >= 14
            || self.extended.is_some()
    }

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
/// The code fields hold R32 values for floating-point samples.
pub fn reference_high_code(format: SampleFormat) -> u32 {
    if format.is_float() {
        1.0f32.to_bits()
    } else {
        format.max_code()
    }
}

fn row_bytes(datums: usize, format: SampleFormat, packing: u16) -> usize {
    let words = match (format, packing) {
        (SampleFormat::Bits10, 1 | 2) => datums.div_ceil(3),
        (SampleFormat::Bits12, 1 | 2) => datums.div_ceil(2),
        _ => (datums * usize::from(format.bit_size())).div_ceil(32),
    };
    words * 4
}

pub fn scanline_bytes(width: u32, descriptor: Descriptor, format: SampleFormat) -> usize {
    row_bytes(
        width as usize * descriptor.channels(),
        format,
        format.packing(),
    )
}

/// The byte length of the full encoded raster.
pub fn raster_bytes(
    width: u32,
    height: u32,
    descriptor: Descriptor,
    format: SampleFormat,
) -> usize {
    (height as usize).saturating_mul(scanline_bytes(width, descriptor, format))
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

/// Pack a base DPX row. The HDR extension explicitly maps datums within
/// 32-bit words, so callers writing a file use DpxHeader::pack_scanline.
pub fn pack_scanline(
    format: SampleFormat,
    endianness: Endianness,
    descriptor: Descriptor,
    datums: &[Datum],
    out: &mut [u8],
) -> Result<(), String> {
    let needed = row_bytes(datums.len(), format, format.packing());
    let row = out
        .get_mut(..needed)
        .ok_or_else(|| format!("DPX scanline needs {needed} bytes"))?;
    row.fill(0);
    match format {
        SampleFormat::Bits1 => {
            for (i, &datum) in datums.iter().enumerate() {
                row[i / 8] |= (integer_code(format, datum) as u8) << (i % 8);
            }
        }
        SampleFormat::Bits8 => {
            for (dst, &datum) in row.iter_mut().zip(datums) {
                *dst = integer_code(format, datum) as u8;
            }
        }
        SampleFormat::Bits10 => {
            for (word, group) in datums.chunks(3).enumerate() {
                let mut bits = 0;
                for (slot, &datum) in group.iter().enumerate() {
                    let shift = if descriptor == Descriptor::Luma {
                        slot * 10
                    } else {
                        20 - slot * 10
                    };
                    bits |= integer_code(format, datum) << shift;
                }
                endianness.put_word(row, word * 4, bits);
            }
        }
        SampleFormat::Bits12 | SampleFormat::Bits16 | SampleFormat::Float16 => {
            for (dst, &datum) in row.chunks_exact_mut(2).zip(datums) {
                let value = if format == SampleFormat::Float16 {
                    f32_to_half_bits(float_value(datum) as f32)
                } else {
                    integer_code(format, datum) as u16
                };
                let bytes = if endianness.big_endian() {
                    value.to_be_bytes()
                } else {
                    value.to_le_bytes()
                };
                dst.copy_from_slice(&bytes);
            }
        }
        SampleFormat::Float32 => {
            for (index, &datum) in datums.iter().enumerate() {
                endianness.put_word(row, index * 4, (float_value(datum) as f32).to_bits());
            }
        }
        SampleFormat::Float64 => {
            for (dst, &datum) in row.chunks_exact_mut(8).zip(datums) {
                let value = float_value(datum);
                let bytes = if endianness.big_endian() {
                    value.to_be_bytes()
                } else {
                    value.to_le_bytes()
                };
                dst.copy_from_slice(&bytes);
            }
        }
    }
    Ok(())
}

impl DpxHeader {
    fn uses_extension(&self) -> bool {
        self.version == DpxVersion::V2 && self.hdr.needs_extension(self.format)
    }

    pub fn layout(&self) -> HeaderLayout {
        if self.uses_extension() && self.hdr.extended.is_none() {
            return HeaderLayout {
                length: HDR_HEADER_SIZE,
                data_offset: HDR_HEADER_SIZE,
            };
        }
        header_layout(self.version, self.hdr.extended.is_some())
    }

    /// ST 268-2 section 8.4 specifies packing 2 for right-justified
    /// 10/12-bit codes. Mapping 1 puts the first datum at the high end.
    fn packing(&self) -> u16 {
        if self.uses_extension()
            && matches!(self.format, SampleFormat::Bits10 | SampleFormat::Bits12)
        {
            PACKING_METHOD_B
        } else {
            self.format.packing()
        }
    }

    pub fn pack_scanline(&self, datums: &[Datum], out: &mut [u8]) -> Result<(), String> {
        if !self.uses_extension() {
            return pack_scanline(self.format, self.endianness, self.descriptor, datums, out);
        }
        // Assemble the row in mapping direction 1, then serialize each U32
        // independently, including the last word with unused zero bits.
        let size = row_bytes(datums.len(), self.format, self.packing());
        let row = out.get_mut(..size).ok_or("truncated DPX row buffer")?;
        pack_scanline(self.format, Endianness::Big, Descriptor::Rgb, datums, row)?;
        if self.format == SampleFormat::Bits1 {
            for byte in row.iter_mut() {
                *byte = byte.reverse_bits();
            }
        }
        if self.endianness == Endianness::Little {
            for word in row.chunks_exact_mut(4) {
                word.reverse();
            }
        }
        Ok(())
    }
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
    let extension = image.uses_extension();
    if image.version == DpxVersion::V1
        && (image.format == SampleFormat::Float16
            || image.hdr.transfer.code() >= 14
            || image.hdr.colorimetric.code() >= 14)
    {
        return Err(
            "DPX V1.0 cannot carry this sample or colour format, choose the v2 version".into(),
        );
    }
    let layout = image.layout();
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
        image.endianness.put_word(header, offset, value)
    };
    let put_u16 = |header: &mut [u8], offset: usize, value: u16| {
        let bytes = if big {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        header[offset..offset + 2].copy_from_slice(&bytes);
    };
    let total_size = layout
        .length
        .checked_add(raster_bytes)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or("DPX file size overflows")?;

    // File Information Header (bytes 0..767).
    header[0..4].copy_from_slice(if big { b"SDPX" } else { b"XPDS" });
    put_u32(header, OFFSET_DATA, layout.data_offset as u32);
    header[OFFSET_VERSION..OFFSET_VERSION + 8].copy_from_slice(if extension {
        HDR_VERSION
    } else {
        image.version.header_version()
    });
    put_u32(header, OFFSET_FILE_SIZE, total_size);
    put_u32(header, OFFSET_DITTO, 1);
    put_u32(header, OFFSET_GENERIC_LENGTH, GENERIC_HEADER_SIZE as u32);
    put_u32(
        header,
        OFFSET_INDUSTRY_LENGTH,
        if extension {
            INDUSTRY_HEADER_SIZE as u32
        } else {
            0
        },
    );
    put_u32(header, OFFSET_USER_DEFINED_LENGTH, 0);
    if extension {
        header[GENERIC_HEADER_SIZE..HDR_HEADER_SIZE].fill(0xff);
        header[OFFSET_MAPPING] = 1;
        put_u32(
            header,
            OFFSET_METADATA,
            if image.hdr.extended.is_some() {
                HDR_HEADER_SIZE as u32
            } else {
                u32::MAX
            },
        );
    }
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
        if image.format.is_float() && image.hdr.reference_high_code == 65_535 {
            reference_high_code(image.format)
        } else {
            image.hdr.reference_high_code
        },
    );
    put_u32(
        header,
        OFFSET_REFERENCE_HIGH_QUANTITY,
        image.hdr.reference_high_quantity.to_bits(),
    );
    header[OFFSET_DESCRIPTOR] = image.descriptor.wire_code(extension);
    header[OFFSET_TRANSFER] = image.hdr.transfer.code();
    header[OFFSET_COLORIMETRIC] = image.hdr.colorimetric.code();
    header[OFFSET_BIT_SIZE] = image.format.depth_code();
    put_u16(header, OFFSET_PACKING, image.packing());
    put_u16(header, OFFSET_ENCODING, 0);
    put_u32(header, OFFSET_ELEMENT_DATA, layout.data_offset as u32);
    put_u32(header, OFFSET_EOL_PADDING, 0);
    put_u32(header, OFFSET_EOI_PADDING, 0);

    // Image Source Information Header (bytes 1408..1663).
    put_u32(header, OFFSET_SOURCE_X, 0);
    put_u32(header, OFFSET_SOURCE_Y, 0);
    put_u32(header, OFFSET_PIXEL_ASPECT_X, 1);
    put_u32(header, OFFSET_PIXEL_ASPECT_Y, 1);

    if extension {
        if let Some(extended) = &image.hdr.extended {
            metadata::write(&mut header[HDR_HEADER_SIZE..], extended, image.endianness)?;
        }
    }
    Ok(())
}

/// Read the DPX header of a file.
pub fn read_header(bytes: &[u8]) -> Result<DpxHeader, String> {
    parse_header(bytes).map(|(header, _)| header)
}

#[derive(Clone, Copy, PartialEq)]
enum Mapping {
    Base,
    Legacy,
    LowFirst,
    HighFirst,
}

struct ImageElement {
    mapping: Mapping,
    packing: u16,
    start: usize,
    stride: usize,
    end: usize,
}

fn parse_header(bytes: &[u8]) -> Result<(DpxHeader, ImageElement), String> {
    if bytes.len() < GENERIC_HEADER_SIZE {
        return Err(format!(
            "truncated DPX header: {} bytes, {GENERIC_HEADER_SIZE} needed",
            bytes.len()
        ));
    }
    let endianness = match &bytes[..4] {
        b"SDPX" => Endianness::Big,
        b"XPDS" => Endianness::Little,
        _ => return Err("not a DPX file: expected SDPX or XPDS".into()),
    };
    let r16 = |offset| endianness.short(bytes, offset);
    let r32 = |offset| endianness.word(bytes, offset);
    let revision = &bytes[OFFSET_VERSION..OFFSET_VERSION + 8];
    let version = match revision {
        [b'V', b'1', ..] => DpxVersion::V1,
        [b'V', b'2', ..] => DpxVersion::V2,
        other => {
            return Err(format!(
                "unsupported DPX version identifier {:?}",
                String::from_utf8_lossy(other)
            ))
        }
    };
    for (offset, expected, name) in [
        (OFFSET_ORIENTATION, 0, "orientation"),
        (OFFSET_ELEMENTS, 1, "image element count"),
        (OFFSET_ENCODING, 0, "encoding"),
    ] {
        let value = r16(offset);
        if value != expected {
            return Err(format!(
                "unsupported DPX {name} {value}, expected {expected}"
            ));
        }
    }
    let width = r32(OFFSET_WIDTH);
    let height = r32(OFFSET_HEIGHT);
    if width == 0 || height == 0 {
        return Err(format!(
            "invalid DPX dimensions {width} x {height}: both must be positive"
        ));
    }
    let extension = revision == HDR_VERSION;
    let start = match r32(OFFSET_ELEMENT_DATA) {
        0 | u32::MAX => r32(OFFSET_DATA),
        value => value,
    } as usize;
    let mut extended = None;
    let mapping = if extension {
        if r32(OFFSET_GENERIC_LENGTH) != GENERIC_HEADER_SIZE as u32
            || r32(OFFSET_INDUSTRY_LENGTH) != INDUSTRY_HEADER_SIZE as u32
            || r32(OFFSET_USER_DEFINED_LENGTH) == u32::MAX
            || start < HDR_HEADER_SIZE + r32(OFFSET_USER_DEFINED_LENGTH) as usize
            || bytes.len() < HDR_HEADER_SIZE
            || start % 4 != 0
        {
            return Err("invalid DPX HDR header lengths or data offset".into());
        }
        match bytes[OFFSET_MAPPING] {
            0 => Mapping::LowFirst,
            1 => Mapping::HighFirst,
            other => return Err(format!("unsupported DPX datum mapping direction {other}")),
        }
    } else if r32(OFFSET_INDUSTRY_LENGTH) == 0
        && ((r32(OFFSET_ENCRYPTION) == 0 && r32(764) == u32::MAX)
            || (r32(OFFSET_USER_DEFINED_LENGTH) == 384
                && bytes.get(1664..1668) == Some(LEGACY_HDR_MAGIC)))
    {
        // The earlier writer placed the encryption sentinel at 764 instead
        // of 660 and used the opposite fill convention and tight halfwords.
        if r32(OFFSET_USER_DEFINED_LENGTH) == 384 && bytes.get(1664..1668) == Some(LEGACY_HDR_MAGIC)
        {
            let block = bytes
                .get(1664..1736)
                .ok_or("truncated legacy DPX metadata")?;
            if block[4] == 1 {
                let float = |offset| f32::from_bits(endianness.word(block, offset));
                let data = HdrExtended {
                    mastering_primaries: std::array::from_fn(|i| float(8 + i * 4)),
                    mastering_luminance: f64::from(float(32)),
                    max_content_light_level: endianness.short(block, 36),
                    max_frame_average_light_level: endianness.short(block, 38),
                    ..HdrExtended::default()
                };
                data.validate()?;
                extended = Some(data);
            }
        }
        Mapping::Legacy
    } else {
        Mapping::Base
    };
    if start < GENERIC_HEADER_SIZE {
        return Err(format!("invalid DPX pixel data offset {start}"));
    }
    let code = bytes[OFFSET_DESCRIPTOR];
    let descriptor = Descriptor::from_code(if extension && (56..=58).contains(&code) {
        code - 6
    } else {
        code
    })
    .ok_or_else(|| format!("unsupported DPX image descriptor code {code}"))?;
    let bit_size = bytes[OFFSET_BIT_SIZE];
    let packing = r16(OFFSET_PACKING);
    let data_sign = r32(OFFSET_DATA_SIGN);
    let format = SampleFormat::from_image_element(bit_size, packing, data_sign).ok_or_else(|| {
        format!("unsupported DPX sample layout: bit size {bit_size}, packing {packing}, data sign {data_sign}")
    })?;
    if bit_size == 253 && !extension {
        return Err("DPX binary16 requires V2.0HDR".into());
    }
    let eol = match r32(OFFSET_EOL_PADDING) {
        u32::MAX => 0,
        value => value as usize,
    };
    if extension && eol % 4 != 0 {
        return Err("invalid DPX HDR end-of-line padding".into());
    }
    let count = width as usize * descriptor.channels();
    let line = if mapping == Mapping::Legacy
        && (matches!(format, SampleFormat::Bits16 | SampleFormat::Float16)
            || (format == SampleFormat::Bits12 && packing != 0))
    {
        count * 2
    } else {
        row_bytes(count, format, packing)
    };
    let stride = line.checked_add(eol).ok_or("DPX row size overflows")?;
    let end = stride
        .checked_mul(height as usize)
        .and_then(|n| start.checked_add(n))
        .ok_or("DPX dimensions overflow")?;
    if extension && r32(OFFSET_METADATA) != u32::MAX {
        extended = metadata::read(bytes, r32(OFFSET_METADATA) as usize, start..end, endianness)?;
    }
    let transfer = match (mapping, bytes[OFFSET_TRANSFER]) {
        (Mapping::Legacy, 16) => Transfer::St2084,
        (Mapping::Legacy, 18) => Transfer::Bt2100,
        (_, code) => Transfer::from_code(code).unwrap_or(Transfer::Bt709),
    };
    let colorimetric = match (mapping, bytes[OFFSET_COLORIMETRIC]) {
        (Mapping::Legacy, 9) => Colorimetric::Bt2020,
        (_, code) => Colorimetric::from_code(code).unwrap_or(Colorimetric::Bt709),
    };
    let hdr = HdrMetadata {
        transfer,
        colorimetric,
        reference_low_code: r32(OFFSET_REFERENCE_LOW_CODE),
        reference_low_quantity: f32::from_bits(r32(OFFSET_REFERENCE_LOW_QUANTITY)),
        reference_high_code: r32(OFFSET_REFERENCE_HIGH_CODE),
        reference_high_quantity: f32::from_bits(r32(OFFSET_REFERENCE_HIGH_QUANTITY)),
        extended,
    };
    Ok((
        DpxHeader {
            version,
            endianness,
            width,
            height,
            descriptor,
            format,
            hdr,
        },
        ImageElement {
            start,
            end,
            stride,
            mapping,
            packing,
        },
    ))
}

/// Extract a packed datum, including a possible split across two U32 words.
/// The bit cursor restarts on every line. Base packed 10/12-bit data begins
/// in the low bits of the first word (268M Annex C).
fn packed(line: &[u8], endian: Endianness, index: usize, depth: usize, high_first: bool) -> u32 {
    let bit = index * depth;
    let offset = bit / 32 * 4;
    let position = bit % 32;
    let a = u64::from(endian.word(line, offset));
    let b = if position + depth > 32 {
        u64::from(endian.word(line, offset + 4))
    } else {
        0
    };
    let value = if high_first {
        ((a << 32) | b) >> (64 - position - depth)
    } else {
        (a | (b << 32)) >> position
    };
    value as u32 & ((1 << depth) - 1)
}

pub fn read(bytes: &[u8]) -> Result<DpxImage, String> {
    let (header, element) = parse_header(bytes)?;
    let payload = bytes.get(element.start..element.end).ok_or_else(|| {
        format!(
            "truncated DPX raster: {} bytes available, {} needed",
            bytes.len().saturating_sub(element.start),
            element.end - element.start
        )
    })?;
    let raster = read_raster(payload, &header, element)?;
    Ok(DpxImage { header, raster })
}

fn read_raster(
    payload: &[u8],
    header: &DpxHeader,
    element: ImageElement,
) -> Result<Raster, String> {
    let endian = header.endianness;
    let format = header.format;
    let ImageElement {
        stride,
        mapping,
        packing,
        ..
    } = element;
    let per_line = header.width as usize * header.descriptor.channels();
    let count = per_line
        .checked_mul(header.height as usize)
        .ok_or("DPX raster size overflows")?;
    let hdr = matches!(mapping, Mapping::LowFirst | Mapping::HighFirst);
    let high = mapping == Mapping::HighFirst;
    let legacy = mapping == Mapping::Legacy;
    let mut raster = match format {
        SampleFormat::Float16 => Raster::Halves(reserved(count)?),
        SampleFormat::Float32 => Raster::Singles(reserved(count)?),
        SampleFormat::Float64 => Raster::Doubles(reserved(count)?),
        _ => Raster::Codes(reserved(count)?),
    };
    for line in payload.chunks_exact(stride) {
        for i in 0..per_line {
            let halfword = || {
                if hdr {
                    packed(line, endian, i, 16, high) as u16
                } else {
                    endian.short(line, i * 2)
                }
            };
            match &mut raster {
                Raster::Codes(codes) => {
                    let code = match format {
                        SampleFormat::Bits1 if !hdr => {
                            let shift = if legacy { 7 - i % 8 } else { i % 8 };
                            u32::from(line[i / 8] >> shift & 1)
                        }
                        SampleFormat::Bits8 if !hdr => u32::from(line[i]),
                        SampleFormat::Bits16 => u32::from(halfword()),
                        _ if packing == PACKING_PACKED => {
                            packed(line, endian, i, usize::from(format.bit_size()), high)
                        }
                        SampleFormat::Bits10 => {
                            let low_first = mapping == Mapping::LowFirst
                                || (!hdr && header.descriptor == Descriptor::Luma);
                            let slot = if low_first { i % 3 } else { 2 - i % 3 };
                            let trailing = (hdr || legacy) == (packing == PACKING_METHOD_A);
                            let shift = slot * 10 + usize::from(trailing) * 2;
                            (endian.word(line, i / 3 * 4) >> shift) & 1023
                        }
                        SampleFormat::Bits12 => {
                            let trailing = (hdr || legacy) == (packing == PACKING_METHOD_A);
                            u32::from(halfword() >> (usize::from(trailing) * 4)) & 4095
                        }
                        _ => unreachable!("validated DPX packing"),
                    };
                    codes.push(code);
                }
                Raster::Halves(values) => values.push(halfword()),
                Raster::Singles(values) => values.push(f32::from_bits(endian.word(line, i * 4))),
                Raster::Doubles(values) => {
                    let first = u64::from(endian.word(line, i * 8));
                    let second = u64::from(endian.word(line, i * 8 + 4));
                    let bits = if high || (!hdr && endian.big_endian()) {
                        (first << 32) | second
                    } else {
                        (second << 32) | first
                    };
                    values.push(f64::from_bits(bits));
                }
            }
        }
    }
    Ok(raster)
}

fn reserved<T>(count: usize) -> Result<Vec<T>, String> {
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(count)
        .map_err(|e| format!("cannot allocate DPX samples: {e}"))?;
    Ok(samples)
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
    let layout = header.layout();
    let total = layout
        .length
        .checked_add(raster_len)
        .ok_or("the DPX file size overflows")?;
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
    if header.width == 0 || header.height == 0 || total > u32::MAX as usize {
        return Err("invalid DPX dimensions or file size".into());
    }
    let mut out = reserved(total)?;
    out.resize(total, 0);
    let (prefix, raster) = out.split_at_mut(layout.length);
    write_header(prefix, header, raster_len)?;
    let mut datums = reserved(per_line)?;
    for (row, line) in raster.chunks_exact_mut(line_bytes_for(header)).enumerate() {
        datums.clear();
        for index in row * per_line..(row + 1) * per_line {
            datums.push(match &image.raster {
                Raster::Codes(values) => Datum::Code(values[index]),
                Raster::Halves(values) => Datum::Value(f64::from(half_bits_to_f32(values[index]))),
                Raster::Singles(values) => Datum::Value(f64::from(values[index])),
                Raster::Doubles(values) => Datum::Value(values[index]),
            });
        }
        header.pack_scanline(&datums, line)?;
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
    fn invalid_mastering_and_overlapping_or_truncated_metadata_are_refused() {
        let mut image = sample_image(SampleFormat::Bits12);
        let mut display = HdrExtended::default();
        display.mastering_primaries[5] = f32::NAN;
        image.header.hdr.extended = Some(display);
        assert!(write(&image).is_err());
        image.header.hdr.extended = Some(HdrExtended::default());
        let good = write(&image).unwrap();
        for (field, value) in [(664, 4096u32), (2176, 2000), (2176, u32::MAX)] {
            let mut bytes = good.clone();
            bytes[field..field + 4].copy_from_slice(&value.to_be_bytes());
            assert!(read(&bytes).is_err());
        }
        let mut data = good.clone();
        data[668] = 2;
        assert!(read_header(&data).unwrap_err().contains("mapping"));
        let mut after = good[..2048].to_vec();
        after.extend_from_slice(&good[4096..]);
        let offset = after.len() as u32;
        after.extend_from_slice(&good[2048..4096]);
        for (field, value) in [(4, 2048u32), (808, 2048), (664, offset)] {
            after[field..field + 4].copy_from_slice(&value.to_be_bytes());
        }
        assert_eq!(read(&good).unwrap(), read(&after).unwrap());
    }

    #[test]
    fn previous_private_metadata_and_tight_rows_can_be_migrated() {
        let mut bytes = vec![0u8; 2054];
        bytes[..4].copy_from_slice(b"SDPX");
        bytes[8..12].copy_from_slice(b"V2.0");
        bytes[764..768].fill(0xff);
        for (field, value) in [(4, 2048u32), (32, 384), (772, 1), (776, 1), (808, 2048)] {
            bytes[field..field + 4].copy_from_slice(&value.to_be_bytes());
        }
        bytes[771] = 1;
        bytes[800..804].copy_from_slice(&[50, 16, 9, 12]);
        bytes[805] = 1;
        bytes[1664..1669].copy_from_slice(b"DHDR\x01");
        for (i, value) in [0.64f32, 0.33, 0.30, 0.60, 0.15, 0.06, 4000.0]
            .iter()
            .enumerate()
        {
            bytes[1672 + i * 4..1676 + i * 4].copy_from_slice(&value.to_be_bytes());
        }
        bytes[2048..].copy_from_slice(&[0xff, 0xf0, 0x12, 0x30, 0, 0]);
        let image = read(&bytes).unwrap();
        assert_eq!(image.raster, Raster::Codes(vec![4095, 291, 0]));
        let converted = write(&image).unwrap();
        assert_eq!(&converted[801..804], &[17, 14, 12]);
        assert_eq!(converted.len(), 4096 + 8);
        assert_eq!(&converted[2048..2052], b"XMP\0");
        assert_eq!(read(&converted).unwrap().raster, image.raster);
    }

    #[test]
    fn packed_words_span_boundaries_and_restart_after_row_padding() {
        for (format, expected, low, high) in [
            (
                SampleFormat::Bits10,
                [837, 291, 597, 938, 15, 1023],
                &[0xa5548f45u32, 0x0ffc0fea][..],
                &[0xd1523957u32, 0xaa03fff0][..],
            ),
            (
                SampleFormat::Bits12,
                [3349, 1165, 2389, 3753, 61, 4093],
                &[0x5548dd15, 0xd03dea99, 0xff],
                &[0xd1548d95, 0x5ea903df, 0xfd000000],
            ),
        ] {
            for endian in [Endianness::Big, Endianness::Little] {
                for mapping in [None, Some(0), Some(1)] {
                    let mut image = sample_image(format);
                    image.header.endianness = endian;
                    if mapping.is_some() {
                        image.header.hdr.transfer = Transfer::Bt2100;
                    }
                    let mut bytes = write(&image).unwrap();
                    bytes.truncate(image.header.layout().length);
                    if let Some(direction) = mapping {
                        bytes[668] = direction;
                    }
                    bytes[804..806].fill(0);
                    endian.put_word(&mut bytes, 776, 2);
                    endian.put_word(&mut bytes, 812, 4);
                    let words = if mapping == Some(1) { high } else { low };
                    for _ in 0..2 {
                        for word in words.iter().copied().chain([0xdeadbeef]) {
                            bytes.extend(if endian.big_endian() {
                                word.to_be_bytes()
                            } else {
                                word.to_le_bytes()
                            });
                        }
                    }
                    let len = bytes.len() as u32;
                    endian.put_word(&mut bytes, 16, len);
                    assert_eq!(
                        read(&bytes).unwrap().raster,
                        Raster::Codes(expected.repeat(2))
                    );
                    assert!(read(&bytes[..bytes.len() - 5]).is_err());
                }
            }
        }
    }

    #[test]
    fn extension_word_order_preserves_samples_in_both_byte_orders() {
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
            let mut image = sample_image(format);
            if let Raster::Codes(codes) = &mut image.raster {
                for value in codes {
                    *value &= format.max_code();
                }
            }
            image.header.hdr.transfer = Transfer::Bt2100;
            let big = write(&image).unwrap();
            image.header.endianness = Endianness::Little;
            let little = write(&image).unwrap();
            assert_eq!(big[801], 19);
            assert_eq!(big[668], 1);
            assert_eq!(read(&big).unwrap().raster, image.raster);
            assert_eq!(read(&little).unwrap().raster, image.raster);
            for (a, b) in big[2048..]
                .chunks_exact(4)
                .zip(little[2048..].chunks_exact(4))
            {
                assert!(a.iter().eq(b.iter().rev()), "{format}");
            }
        }
    }

    #[test]
    fn first_component_and_odd_rows_have_known_wire_bytes() {
        for (format, expected) in [
            (SampleFormat::Bits1, &[1, 0, 0, 0][..]),
            (SampleFormat::Bits10, &[0x3f, 0xf0, 0, 0]),
            (SampleFormat::Bits12, &[0x0f, 0xff, 0, 0, 0, 0, 0, 0]),
            (SampleFormat::Bits16, &[0xff, 0xff, 0, 0, 0, 0, 0, 0]),
            (SampleFormat::Float16, &[0x3c, 0, 0, 0, 0, 0, 0, 0]),
        ] {
            let mut line = [0x55; 8];
            let size = scanline_bytes(1, Descriptor::Rgb, format);
            assert_eq!(size, expected.len(), "{format}");
            pack_scanline(
                format,
                Endianness::Big,
                Descriptor::Rgb,
                &[Datum::Value(1.0), Datum::Value(0.0), Datum::Value(0.0)],
                &mut line[..size],
            )
            .unwrap();
            assert_eq!(&line[..size], expected, "{format}");
        }
    }

    #[test]
    fn unsupported_layouts_fail_before_returning_a_header_or_raster() {
        let good = write(&sample_image(SampleFormat::Bits16)).unwrap();
        for (offset, value, field) in [
            (769, 1, "orientation"),
            (771, 0, "element"),
            (771, 2, "element"),
            (807, 1, "encoding"),
            (800, 100, "descriptor"),
        ] {
            let mut bytes = good.clone();
            bytes[offset] = value;
            assert!(read_header(&bytes).unwrap_err().contains(field));
            assert!(read(&bytes).unwrap_err().contains(field));
        }
    }

    #[test]
    fn half_float_uses_the_hdr_extension_even_without_static_metadata() {
        let bytes = write(&sample_image(SampleFormat::Float16)).unwrap();
        assert_eq!(&bytes[8..16], b"V2.0HDR\0");
        assert_eq!(header_u32(&bytes, 28), 384);
        assert_eq!(header_u32(&bytes, 32), 0);
        assert_eq!(header_u32(&bytes, 664), u32::MAX);
        assert_eq!(bytes[803], 253);
        assert_eq!(header_u32(&bytes, 792), 1.0f32.to_bits());
        assert_eq!(read(&bytes).unwrap().header.format.bit_size(), 16);
    }

    #[test]
    fn a_ten_bit_file_uses_the_method_a_word_layout() {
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
        assert_eq!(word, 0x3ff0_0200);
        assert_eq!(read(&bytes).unwrap().raster, image.raster);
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
            bytes[1664], 0b0000_0101,
            "the first byte carries eight datums"
        );
        assert_eq!(
            bytes[1665], 0b0000_0001,
            "the ninth datum opens the second byte"
        );
    }

    #[test]
    fn a_float_thirty_two_bit_file_uses_the_ieee_depth_code() {
        let image = sample_image(SampleFormat::Float32);
        let bytes = write(&image).expect("the file encodes");
        assert_eq!(header_u32(&bytes, 780), 0, "the depth identifies floats");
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
    fn hdr_static_values_are_in_the_standards_based_metadata_section() {
        let mut image = sample_image(SampleFormat::Bits16);
        image.header.hdr.transfer = Transfer::St2084;
        image.header.hdr.colorimetric = Colorimetric::Bt2020;
        image.header.hdr.extended = Some(HdrExtended {
            mastering_primaries: [0.708, 0.292, 0.170, 0.797, 0.131, 0.046],
            mastering_luminance: 4_000.0,
            max_content_light_level: 4_000,
            max_frame_average_light_level: 1_200,
            mastering_white_point: [0.31, 0.32],
            mastering_min_luminance: 0.005,
        });
        let bytes = write(&image).expect("the file encodes");
        assert_eq!(&bytes[8..16], b"V2.0HDR\0");
        assert_eq!(&bytes[800..804], &[56, 17, 14, 16]);
        assert_eq!(header_u32(&bytes, 4), 4096);
        assert_eq!(header_u32(&bytes, 28), 384);
        assert_eq!(header_u32(&bytes, 32), 0);
        assert_eq!(header_u32(&bytes, 808), 4096);
        assert_eq!(header_u32(&bytes, 664), 2048);
        assert_eq!(&bytes[2048..2052], b"XMP\0");
        let len = header_u32(&bytes, 2176) as usize;
        let packet = std::str::from_utf8(&bytes[2180..2180 + len]).unwrap();
        assert!(packet.contains("MasteringDisplayMinimumLuminance>50<"));
        assert!(packet.contains("MasteringDisplayMaximumLuminance>40000000<"));
        assert!(packet.contains("<r2:X>15500</r2:X><r2:Y>16000</r2:Y>"));
        assert!(packet.contains("<r2:X>35400</r2:X><r2:Y>14600</r2:Y>"));
        assert!(!bytes.windows(4).any(|v| v == b"DHDR"));

        let decoded = read(&bytes).expect("the file decodes");
        assert_eq!(decoded.header.hdr.transfer, Transfer::St2084);
        assert_eq!(decoded.header.hdr.colorimetric, Colorimetric::Bt2020);
        let extended = decoded
            .header
            .hdr
            .extended
            .expect("the extended block survives");
        assert_eq!(extended.mastering_luminance, 4_000.0);
        assert_eq!(extended.mastering_white_point, [0.31, 0.32]);
        assert_eq!(extended.mastering_min_luminance, 0.005);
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
        assert_eq!(reference_high_code(SampleFormat::Float32), 1.0f32.to_bits());
    }
}
