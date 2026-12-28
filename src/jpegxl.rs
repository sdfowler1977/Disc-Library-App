//! JPEG XL picture coding (ISO/IEC 18181).
//!
//! The module owns a complete write and read path for the modular picture
//! coding mode: the codestream signature, the image size and metadata, the
//! frame header, the table of contents, the meta adaptive tree, the entropy
//! coded sample data and the prefix histogram that carries it. Frames are
//! written as raw codestreams and read back from raw codestreams or from an
//! ISO base media container.
//!
//! Colour and any auxiliary channel are carried as separate full resolution
//! planes. A gradient predictor turns each plane into residuals, and the
//! residuals are prefix coded. Lossless coding reproduces the input samples
//! exactly; lossy coding first quantises the samples to a step derived from the
//! requested quality.

use disc_library::media_pipeline::compute::{parallel_map_scheduled, ComputeTopology};
use disc_library::media_pipeline::types::MemoryPolicy;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::ffi::OsStr;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;

/// The name of the operation this module serves.
pub const OPERATION_NAME: &str = "jpeg_xl_sequence_export";

/// Bit depths the coder carries.
pub const BIT_DEPTHS: [u32; 4] = [8, 10, 12, 16];

/// Supported named colour profiles for runtime configuration.
pub const COLOR_PROFILES: [&str; 10] = [
    "auto",
    "srgb",
    "bt709",
    "display_p3",
    "p3_pq",
    "bt2020_sdr",
    "bt2020_pq",
    "bt2020_hlg",
    "linear_srgb",
    "linear_bt2020",
];

/// Default SDR target peak luminance in nits per ISO/IEC 18181-1.
pub const DEFAULT_SDR_INTENSITY_TARGET: f32 = 255.0;

/// Default PQ (SMPTE ST 2084) peak luminance in nits.
pub const DEFAULT_PQ_INTENSITY_TARGET: f32 = 10_000.0;

/// Default HLG (ARIB STD-B67) reference peak luminance in nits.
pub const DEFAULT_HLG_INTENSITY_TARGET: f32 = 1_000.0;

/// Number of entropy contexts in ISO/IEC 18181-1 Annex B ICC streams.
const NUM_ICC_CONTEXTS: u32 = 41;

/// Size of an ICC.1 profile header in bytes.
const ICC_HEADER_SIZE: usize = 128;

/// ISO/IEC 18181-1 Annex B ICC command opcode for inserting literal bytes.
const ICC_CMD_INSERT: u8 = 1;

/// Maximum embedded ICC profile size accepted (64 MiB).
const MAX_ICC_PROFILE_BYTES: usize = 64 * 1024 * 1024;

/// The longest prefix code the format allows.
const MAX_CODE_BITS: usize = 15;

/// Modular group shift (`group_dim = 128 << GROUP_SIZE_SHIFT = 1024`).
const GROUP_SIZE_SHIFT: u32 = 3;

/// Modular group tile dimension in pixels (`128 << 3 = 1024`).
const GROUP_DIM: usize = 128 << GROUP_SIZE_SHIFT;

/// The codestream signature: the bytes `FF 0A`.
const CODESTREAM_SIGNATURE: u32 = 0x0AFF;

// ---------------------------------------------------------------------------
// Bit stream
// ---------------------------------------------------------------------------

/// Writes bits into a byte stream. JPEG XL fills every byte from its least
/// significant bit upward, so the first bit written lands in bit zero.
pub struct BitWriter {
    out: Vec<u8>,
    buffer: u64,
    used: u32,
}

impl BitWriter {
    /// An empty writer.
    pub fn new() -> BitWriter {
        BitWriter {
            out: Vec::new(),
            buffer: 0,
            used: 0,
        }
    }

    /// Appends the low `count` bits of `value`, least significant bit first.
    pub fn write_bits(&mut self, value: u64, count: u32) {
        let mask = if count >= 64 {
            u64::MAX
        } else {
            (1u64 << count) - 1
        };
        self.buffer |= (value & mask) << self.used;
        self.used += count;
        while self.used >= 8 {
            self.out.push((self.buffer & 0xff) as u8);
            self.buffer >>= 8;
            self.used -= 8;
        }
    }

    /// Appends one bit.
    pub fn write_bool(&mut self, value: bool) {
        self.write_bits(u64::from(value), 1);
    }

    /// Fills the rest of the current byte with zeros.
    pub fn pad_to_byte(&mut self) {
        if self.used > 0 {
            self.out.push((self.buffer & 0xff) as u8);
            self.buffer = 0;
            self.used = 0;
        }
    }

    /// The number of bits written so far.
    #[cfg(test)]
    pub fn position(&self) -> usize {
        self.out.len() * 8 + self.used as usize
    }

    /// Ends the stream on a byte boundary and returns it.
    pub fn into_bytes(mut self) -> Vec<u8> {
        self.pad_to_byte();
        self.out
    }

    /// The four alternatives a `U32` field may take.
    fn write_u32(&mut self, value: u32, options: [(u32, u32); 4]) -> Result<(), String> {
        for (selector, (offset, bits)) in options.into_iter().enumerate() {
            let fits = if bits == 0 {
                value == offset
            } else {
                value >= offset && value - offset < (1u32 << bits)
            };
            if fits {
                self.write_bits(selector as u64, 2);
                if bits > 0 {
                    self.write_bits(u64::from(value - offset), bits);
                }
                return Ok(());
            }
        }
        Err(format!("the value {value} does not fit a U32 field"))
    }

    /// Writes a `U64` field.
    fn write_u64(&mut self, value: u64) {
        if value == 0 {
            self.write_bits(0, 2);
        } else if value <= 16 {
            self.write_bits(1, 2);
            self.write_bits(value - 1, 4);
        } else if value <= 272 {
            self.write_bits(2, 2);
            self.write_bits(value - 17, 8);
        } else {
            self.write_bits(3, 2);
            self.write_bits(value & 0xfff, 12);
            let mut rest = value >> 12;
            let mut shift = 12u32;
            loop {
                if shift >= 60 {
                    self.write_bits(1, 1);
                    self.write_bits(rest & 0xf, 4);
                    return;
                }
                let chunk = rest & 0xff;
                rest >>= 8;
                if rest == 0 {
                    self.write_bits(0, 1);
                    return;
                }
                self.write_bits(1, 1);
                self.write_bits(chunk, 8);
                shift += 8;
            }
        }
    }

    /// Writes a length prefixed name.
    fn write_name(&mut self, name: &str) -> Result<(), String> {
        let bytes = name.as_bytes();
        self.write_u32(
            bytes.len() as u32,
            [(0, 0), (0, 4), (16, 5), (48, 10)],
        )?;
        for &byte in bytes {
            self.write_bits(u64::from(byte), 8);
        }
        Ok(())
    }
}

/// Reads bits from a byte stream, least significant bit of each byte first.
#[cfg(test)]
pub struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

#[cfg(test)]
impl<'a> BitReader<'a> {
    /// A reader over `data`.
    pub fn new(data: &'a [u8]) -> BitReader<'a> {
        BitReader { data, pos: 0 }
    }

    /// Reads `count` bits, least significant bit first.
    pub fn read_bits(&mut self, count: u32) -> Result<u32, String> {
        let mut value = 0u32;
        for index in 0..count {
            let at = self.pos + index as usize;
            let byte = *self
                .data
                .get(at / 8)
                .ok_or_else(|| "the codestream ended in the middle of a field".to_owned())?;
            value |= (((byte >> (at % 8)) & 1) as u32) << index;
        }
        self.pos += count as usize;
        Ok(value)
    }

    /// Reads one bit.
    pub fn read_bool(&mut self) -> Result<bool, String> {
        Ok(self.read_bits(1)? != 0)
    }

    /// The number of bits consumed so far.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Moves to the next byte boundary.
    pub fn skip_to_byte(&mut self) {
        self.pos = (self.pos + 7) / 8 * 8;
    }

    /// The four alternatives a `U32` field may take.
    fn read_u32(&mut self, options: [(u32, u32); 4]) -> Result<u32, String> {
        let selector = self.read_bits(2)? as usize;
        let (offset, bits) = options[selector];
        if bits == 0 {
            Ok(offset)
        } else {
            Ok(offset.wrapping_add(self.read_bits(bits)?))
        }
    }

    /// Reads a `U64` field.
    fn read_u64(&mut self) -> Result<u64, String> {
        match self.read_bits(2)? {
            0 => Ok(0),
            1 => Ok(u64::from(self.read_bits(4)?) + 1),
            2 => Ok(u64::from(self.read_bits(8)?) + 17),
            _ => {
                let mut value = u64::from(self.read_bits(12)?);
                let mut shift = 12u32;
                while self.read_bits(1)? == 1 {
                    if shift == 60 {
                        value |= u64::from(self.read_bits(4)?) << shift;
                        break;
                    }
                    value |= u64::from(self.read_bits(8)?) << shift;
                    shift += 8;
                }
                Ok(value)
            }
        }
    }

    /// Reads a length prefixed name.
    fn read_name(&mut self) -> Result<String, String> {
        let len = self.read_u32([(0, 0), (0, 4), (16, 5), (48, 10)])? as usize;
        let mut bytes = vec![0u8; len];
        for byte in &mut bytes {
            *byte = self.read_bits(8)? as u8;
        }
        String::from_utf8(bytes).map_err(|_| "a name was not valid UTF-8".to_owned())
    }
}

/// Packs a signed value the way the format does: even for non negative, odd
/// negative.
fn pack_signed(value: i64) -> u32 {
    if value < 0 {
        ((-value) * 2 - 1) as u32
    } else {
        (value * 2) as u32
    }
}

/// Unpacks a value packed by [`pack_signed`].
#[cfg(test)]
fn unpack_signed(value: u32) -> i32 {
    ((value >> 1) as i32) ^ -((value & 1) as i32)
}

// ---------------------------------------------------------------------------
// Colour encoding, tone mapping, and ICC profile coding (ISO/IEC 18181-1)
// ---------------------------------------------------------------------------

/// White point in ISO/IEC 18181-1 `ColourEncoding`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum WhitePoint {
    /// CIE Standard Illuminant D65 (`x = 0.3127, y = 0.3290`).
    D65,
    /// Custom CIE xy chromaticity scaled by `1_000_000`.
    Custom { x: i32, y: i32 },
    /// CIE Standard Illuminant E (`x = 1/3, y = 1/3`).
    E,
    /// SMPTE ST 428-1 DCI white point (`x = 0.314, y = 0.351`).
    Dci,
}

/// RGB chromaticity primaries in ISO/IEC 18181-1 `ColourEncoding`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Primaries {
    /// ITU-R BT.709 / sRGB primaries.
    Srgb,
    /// Custom CIE xy chromaticities scaled by `1_000_000`.
    Custom {
        red: (i32, i32),
        green: (i32, i32),
        blue: (i32, i32),
    },
    /// ITU-R BT.2020 / BT.2100 wide-gamut primaries.
    Bt2100,
    /// SMPTE RP 431-2 / EG 432-1 P3 primaries.
    P3,
}

/// Transfer function in ISO/IEC 18181-1 `ColourEncoding`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferFunction {
    /// ITU-R BT.709 transfer characteristic.
    Bt709,
    /// Linear light transfer characteristic.
    Linear,
    /// IEC 61966-2-1 sRGB transfer characteristic.
    Srgb,
    /// SMPTE ST 2084 Perceptual Quantizer (HDR PQ).
    Pq,
    /// SMPTE ST 428-1 DCI gamma 2.6 transfer characteristic.
    Dci,
    /// ARIB STD-B67 Hybrid Log-Gamma (HDR HLG).
    Hlg,
    /// Explicit power-law encoding gamma scaled by `10_000_000` (valid in `1..=10_000_000`).
    Gamma(u32),
}

/// ICC colorimetric rendering intent in ISO/IEC 18181-1 `ColourEncoding`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum RenderingIntent {
    Perceptual,
    Relative,
    Saturation,
    Absolute,
}

/// Colour interpretation written into `ImageMetadata.colour_encoding` (and
/// optional codestream `ICCProfile` when `ColourProfile::Icc` is used).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ColourProfile {
    /// Parametric CICP/enumerated colour encoding (`want_icc = false`).
    Enumerated {
        white_point: WhitePoint,
        primaries: Primaries,
        transfer: TransferFunction,
        rendering_intent: RenderingIntent,
    },
    /// Embedded ICC profile (`want_icc = true`) carried verbatim in the codestream.
    Icc(Vec<u8>),
}

impl ColourProfile {
    /// Default sRGB profile (represented as `colour_encoding.all_default = true`).
    pub fn srgb() -> Self {
        Self::Enumerated {
            white_point: WhitePoint::D65,
            primaries: Primaries::Srgb,
            transfer: TransferFunction::Srgb,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    pub fn bt709() -> Self {
        Self::Enumerated {
            white_point: WhitePoint::D65,
            primaries: Primaries::Srgb,
            transfer: TransferFunction::Bt709,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    pub fn display_p3() -> Self {
        Self::Enumerated {
            white_point: WhitePoint::D65,
            primaries: Primaries::P3,
            transfer: TransferFunction::Srgb,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    pub fn p3_pq() -> Self {
        Self::Enumerated {
            white_point: WhitePoint::D65,
            primaries: Primaries::P3,
            transfer: TransferFunction::Pq,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    pub fn bt2020_sdr() -> Self {
        Self::Enumerated {
            white_point: WhitePoint::D65,
            primaries: Primaries::Bt2100,
            transfer: TransferFunction::Bt709,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    pub fn bt2020_pq() -> Self {
        Self::Enumerated {
            white_point: WhitePoint::D65,
            primaries: Primaries::Bt2100,
            transfer: TransferFunction::Pq,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    pub fn bt2020_hlg() -> Self {
        Self::Enumerated {
            white_point: WhitePoint::D65,
            primaries: Primaries::Bt2100,
            transfer: TransferFunction::Hlg,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    pub fn linear_srgb() -> Self {
        Self::Enumerated {
            white_point: WhitePoint::D65,
            primaries: Primaries::Srgb,
            transfer: TransferFunction::Linear,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    pub fn linear_bt2020() -> Self {
        Self::Enumerated {
            white_point: WhitePoint::D65,
            primaries: Primaries::Bt2100,
            transfer: TransferFunction::Linear,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    /// True when this profile matches ISO/IEC 18181-1's `colour_encoding.all_default`.
    pub fn is_all_default(&self) -> bool {
        matches!(
            self,
            Self::Enumerated {
                white_point: WhitePoint::D65,
                primaries: Primaries::Srgb,
                transfer: TransferFunction::Srgb,
                rendering_intent: RenderingIntent::Relative,
            }
        )
    }

    /// Maps ISO/IEC 23091-2 (CICP / MP4 `nclx`) colourimetry into a JPEG XL
    /// `ColourProfile`, descriptive label, and default target luminance in nits.
    pub fn from_cicp(meta: disc_library::time_remap::ColorMetadata) -> (Self, &'static str, f32) {
        let (white_point, primaries) = match meta.primaries {
            9 => (WhitePoint::D65, Primaries::Bt2100),
            11 => (WhitePoint::Dci, Primaries::P3),
            12 => (WhitePoint::D65, Primaries::P3),
            6 | 7 => (
                WhitePoint::D65,
                Primaries::Custom {
                    red: (630_000, 340_000),
                    green: (310_000, 595_000),
                    blue: (155_000, 70_000),
                },
            ),
            5 => (
                WhitePoint::D65,
                Primaries::Custom {
                    red: (640_000, 330_000),
                    green: (290_000, 600_000),
                    blue: (150_000, 60_000),
                },
            ),
            _ => (WhitePoint::D65, Primaries::Srgb),
        };
        let (transfer, default_nits) = match meta.transfer_characteristics {
            1 | 6 | 14 | 15 => (TransferFunction::Bt709, DEFAULT_SDR_INTENSITY_TARGET),
            8 => (TransferFunction::Linear, DEFAULT_SDR_INTENSITY_TARGET),
            13 => (TransferFunction::Srgb, DEFAULT_SDR_INTENSITY_TARGET),
            16 => (TransferFunction::Pq, DEFAULT_PQ_INTENSITY_TARGET),
            17 => (TransferFunction::Dci, DEFAULT_SDR_INTENSITY_TARGET),
            18 => (TransferFunction::Hlg, DEFAULT_HLG_INTENSITY_TARGET),
            4 => (TransferFunction::Gamma(4_545_455), DEFAULT_SDR_INTENSITY_TARGET),
            5 => (TransferFunction::Gamma(3_571_429), DEFAULT_SDR_INTENSITY_TARGET),
            _ => (TransferFunction::Srgb, DEFAULT_SDR_INTENSITY_TARGET),
        };
        let label = match (primaries, transfer) {
            (Primaries::Bt2100, TransferFunction::Pq) => "bt2020_pq",
            (Primaries::Bt2100, TransferFunction::Hlg) => "bt2020_hlg",
            (Primaries::Bt2100, TransferFunction::Linear) => "linear_bt2020",
            (Primaries::Bt2100, _) => "bt2020_sdr",
            (Primaries::P3, TransferFunction::Pq) => "p3_pq",
            (Primaries::P3, TransferFunction::Hlg) => "p3_hlg",
            (Primaries::P3, _) => "display_p3",
            (Primaries::Srgb, TransferFunction::Srgb) => "srgb",
            (Primaries::Srgb, TransferFunction::Bt709) => "bt709",
            (Primaries::Srgb, TransferFunction::Linear) => "linear_srgb",
            (Primaries::Srgb, TransferFunction::Pq) => "bt709_pq",
            (Primaries::Srgb, TransferFunction::Hlg) => "bt709_hlg",
            (Primaries::Custom { .. }, _) => "bt601",
            _ => "custom",
        };
        (
            Self::Enumerated {
                white_point,
                primaries,
                transfer,
                rendering_intent: RenderingIntent::Relative,
            },
            label,
            default_nits,
        )
    }

    /// Maps a named runtime profile into `(ColourProfile, default_intensity_target)`.
    pub fn from_name(name: &str) -> Option<(Self, f32)> {
        match name {
            "srgb" => Some((Self::srgb(), DEFAULT_SDR_INTENSITY_TARGET)),
            "bt709" => Some((Self::bt709(), DEFAULT_SDR_INTENSITY_TARGET)),
            "display_p3" => Some((Self::display_p3(), DEFAULT_SDR_INTENSITY_TARGET)),
            "p3_pq" => Some((Self::p3_pq(), DEFAULT_PQ_INTENSITY_TARGET)),
            "bt2020_sdr" => Some((Self::bt2020_sdr(), DEFAULT_SDR_INTENSITY_TARGET)),
            "bt2020_pq" => Some((Self::bt2020_pq(), DEFAULT_PQ_INTENSITY_TARGET)),
            "bt2020_hlg" => Some((Self::bt2020_hlg(), DEFAULT_HLG_INTENSITY_TARGET)),
            "linear_srgb" => Some((Self::linear_srgb(), DEFAULT_SDR_INTENSITY_TARGET)),
            "linear_bt2020" => Some((Self::linear_bt2020(), DEFAULT_SDR_INTENSITY_TARGET)),
            _ => None,
        }
    }

    fn primaries_label(&self) -> Option<&'static str> {
        match self {
            Self::Enumerated { primaries, .. } => Some(match primaries {
                Primaries::Srgb => "srgb",
                Primaries::P3 => "p3",
                Primaries::Bt2100 => "bt2100",
                Primaries::Custom { .. } => "custom",
            }),
            Self::Icc(_) => None,
        }
    }

    fn transfer_label(&self) -> Option<&'static str> {
        match self {
            Self::Enumerated { transfer, .. } => Some(match transfer {
                TransferFunction::Bt709 => "bt709",
                TransferFunction::Linear => "linear",
                TransferFunction::Srgb => "srgb",
                TransferFunction::Pq => "pq",
                TransferFunction::Dci => "dci",
                TransferFunction::Hlg => "hlg",
                TransferFunction::Gamma(_) => "gamma",
            }),
            Self::Icc(_) => None,
        }
    }

    fn is_hdr_transfer(&self) -> bool {
        matches!(
            self,
            Self::Enumerated {
                transfer: TransferFunction::Pq | TransferFunction::Hlg,
                ..
            }
        )
    }
}

/// HDR/SDR tone mapping metadata carried in `ImageMetadata.tone_mapping`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToneMapping {
    /// Upper bound on peak luminance in nits (`255.0` for SDR, `10000.0` for PQ, `1000.0` for HLG).
    pub intensity_target: f32,
    /// Lower bound on luminance in nits.
    pub min_nits: f32,
    /// Whether `linear_below` is relative to display maximum luminance.
    pub relative_to_max_display: bool,
    /// Threshold below which transfer stays linear.
    pub linear_below: f32,
}

impl ToneMapping {
    pub fn sdr_default() -> Self {
        Self {
            intensity_target: DEFAULT_SDR_INTENSITY_TARGET,
            min_nits: 0.0,
            relative_to_max_display: false,
            linear_below: 0.0,
        }
    }

    pub fn with_intensity_target(intensity_target: f32) -> Self {
        Self {
            intensity_target,
            ..Self::sdr_default()
        }
    }

    pub fn is_default(&self) -> bool {
        self.intensity_target == DEFAULT_SDR_INTENSITY_TARGET
            && self.min_nits == 0.0
            && !self.relative_to_max_display
            && self.linear_below == 0.0
    }
}

/// Validates an ICC.1 profile byte slice (header size, `'acsp'` magic, declared
/// profile length, and bounded size).
pub fn validate_icc_profile(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() < ICC_HEADER_SIZE {
        return Err(format!(
            "{OPERATION_NAME}: ICC profile is too short ({} bytes; minimum {ICC_HEADER_SIZE} bytes)",
            bytes.len()
        ));
    }
    if bytes.len() > MAX_ICC_PROFILE_BYTES {
        return Err(format!(
            "{OPERATION_NAME}: ICC profile is too large ({} bytes; maximum {MAX_ICC_PROFILE_BYTES} bytes)",
            bytes.len()
        ));
    }
    if &bytes[36..40] != b"acsp" {
        return Err(format!(
            "{OPERATION_NAME}: ICC profile is missing the required 'acsp' signature"
        ));
    }
    let declared_size = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    if declared_size != bytes.len() {
        return Err(format!(
            "{OPERATION_NAME}: ICC profile header declares {declared_size} bytes but file holds {} bytes",
            bytes.len()
        ));
    }
    Ok(())
}

/// Encodes a finite `f32` into ISO/IEC 18181-1 `F16` (IEEE-754 binary16,
/// rejecting NaN, infinity, and overflow above 65504.0).
fn f32_to_f16(value: f32) -> Result<u16, String> {
    if !value.is_finite() || value.abs() > 65_504.0 {
        return Err(format!("F16 value {value} is out of finite binary16 range"));
    }
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x007f_ffff;
    if exp < -24 {
        return Ok(sign);
    }
    if exp < -14 {
        let mantissa = 0x0080_0000 | frac;
        let shift = (-14 - exp) as u32 + 13;
        let half = 1u32 << (shift - 1);
        let low_mask = (1u32 << shift) - 1;
        let mut rounded = mantissa >> shift;
        let rem = mantissa & low_mask;
        if rem > half || (rem == half && (rounded & 1) != 0) {
            rounded += 1;
        }
        return Ok(sign | (rounded as u16));
    }
    let mut h_exp = (exp + 15) as u32;
    let mut h_frac = frac >> 13;
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0) {
        h_frac += 1;
        if h_frac == 0x400 {
            h_frac = 0;
            h_exp += 1;
        }
    }
    if h_exp >= 31 {
        return Err(format!("F16 value {value} overflows finite binary16"));
    }
    Ok(sign | ((h_exp as u16) << 10) | (h_frac as u16))
}

/// Decodes an ISO/IEC 18181-1 `F16` bit pattern back to `f32`.
#[cfg(test)]
fn f16_to_f32(bits: u16) -> Result<f32, String> {
    let sign = if (bits & 0x8000) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (bits >> 10) & 0x1f;
    let mant = bits & 0x03ff;
    if exp == 31 {
        return Err("F16 field carries NaN or infinity".to_owned());
    }
    if exp == 0 {
        Ok(sign * (f32::from(mant) / 16_777_216.0))
    } else {
        let scale = 2.0f32.powi(i32::from(exp) - 15);
        Ok(sign * scale * (1.0 + f32::from(mant) / 1024.0))
    }
}

fn write_enum(writer: &mut BitWriter, value: u32) -> Result<(), String> {
    writer.write_u32(value, [(0, 0), (1, 0), (2, 4), (18, 6)])
}

fn write_custom_xy(writer: &mut BitWriter, x: i32, y: i32) -> Result<(), String> {
    const XY_DIST: [(u32, u32); 4] = [
        (0, 19),
        (524_288, 19),
        (1_048_576, 20),
        (2_097_152, 21),
    ];
    writer.write_u32(pack_signed(i64::from(x)), XY_DIST)?;
    writer.write_u32(pack_signed(i64::from(y)), XY_DIST)
}

fn write_colour_encoding(writer: &mut BitWriter, profile: &ColourProfile) -> Result<(), String> {
    if profile.is_all_default() {
        writer.write_bool(true); // all_default = true (sRGB, D65, Relative, no ICC)
        return Ok(());
    }
    writer.write_bool(false); // all_default = false
    match profile {
        ColourProfile::Icc(_) => {
            writer.write_bool(true); // want_icc = true
            write_enum(writer, 0)?; // colour_space = RGB (0)
            Ok(())
        }
        ColourProfile::Enumerated {
            white_point,
            primaries,
            transfer,
            rendering_intent,
        } => {
            writer.write_bool(false); // want_icc = false
            write_enum(writer, 0)?; // colour_space = RGB (0)
            match *white_point {
                WhitePoint::D65 => write_enum(writer, 1)?,
                WhitePoint::Custom { x, y } => {
                    write_enum(writer, 2)?;
                    write_custom_xy(writer, x, y)?;
                }
                WhitePoint::E => write_enum(writer, 10)?,
                WhitePoint::Dci => write_enum(writer, 11)?,
            }
            match *primaries {
                Primaries::Srgb => write_enum(writer, 1)?,
                Primaries::Custom { red, green, blue } => {
                    write_enum(writer, 2)?;
                    write_custom_xy(writer, red.0, red.1)?;
                    write_custom_xy(writer, green.0, green.1)?;
                    write_custom_xy(writer, blue.0, blue.1)?;
                }
                Primaries::Bt2100 => write_enum(writer, 9)?,
                Primaries::P3 => write_enum(writer, 11)?,
            }
            match *transfer {
                TransferFunction::Gamma(gamma) => {
                    if gamma == 0 || gamma > 10_000_000 {
                        return Err(format!("invalid JPEG XL gamma {gamma}"));
                    }
                    writer.write_bool(true); // have_gamma = true
                    writer.write_bits(u64::from(gamma), 24);
                }
                other => {
                    writer.write_bool(false); // have_gamma = false
                    let code = match other {
                        TransferFunction::Bt709 => 1,
                        TransferFunction::Linear => 8,
                        TransferFunction::Srgb => 13,
                        TransferFunction::Pq => 16,
                        TransferFunction::Dci => 17,
                        TransferFunction::Hlg => 18,
                        TransferFunction::Gamma(_) => unreachable!(),
                    };
                    write_enum(writer, code)?;
                }
            }
            let intent_code = match *rendering_intent {
                RenderingIntent::Perceptual => 0,
                RenderingIntent::Relative => 1,
                RenderingIntent::Saturation => 2,
                RenderingIntent::Absolute => 3,
            };
            write_enum(writer, intent_code)
        }
    }
}

fn write_tone_mapping(writer: &mut BitWriter, tm: &ToneMapping) -> Result<(), String> {
    if tm.is_default() {
        writer.write_bool(true); // all_default = true
        return Ok(());
    }
    if !tm.intensity_target.is_finite() || tm.intensity_target <= 0.0 {
        return Err(format!("invalid intensity_target {}", tm.intensity_target));
    }
    if !tm.min_nits.is_finite() || tm.min_nits < 0.0 || tm.min_nits > tm.intensity_target {
        return Err(format!("invalid min_nits {}", tm.min_nits));
    }
    if !tm.linear_below.is_finite()
        || tm.linear_below < 0.0
        || (tm.relative_to_max_display && tm.linear_below > 1.0)
    {
        return Err(format!("invalid linear_below {}", tm.linear_below));
    }
    writer.write_bool(false); // all_default = false
    writer.write_bits(u64::from(f32_to_f16(tm.intensity_target)?), 16);
    writer.write_bits(u64::from(f32_to_f16(tm.min_nits)?), 16);
    writer.write_bool(tm.relative_to_max_display);
    writer.write_bits(u64::from(f32_to_f16(tm.linear_below)?), 16);
    Ok(())
}

/// Base-128 unsigned varint used by ISO/IEC 18181-1 Annex B ICC streams.
fn encode_icc_varint(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

/// Initial 128-byte ICC header prediction template per ISO/IEC 18181-1 Annex B.
fn icc_initial_header_prediction(size: u32) -> [u8; ICC_HEADER_SIZE] {
    let mut header = [0u8; ICC_HEADER_SIZE];
    header[0..4].copy_from_slice(&size.to_be_bytes());
    header[8] = 4;
    header[12..16].copy_from_slice(b"mntr");
    header[16..20].copy_from_slice(b"RGB ");
    header[20..24].copy_from_slice(b"XYZ ");
    header[36..40].copy_from_slice(b"acsp");
    header[70] = 246;
    header[71] = 214;
    header[73] = 1;
    header[78] = 211;
    header[79] = 45;
    header
}

/// Updates the adaptive ICC header prediction table at byte offset `pos`.
fn icc_predict_header(icc_prefix: &[u8], header: &mut [u8; ICC_HEADER_SIZE], pos: usize) {
    if pos == 8 && icc_prefix.len() >= 8 {
        header[80..84].copy_from_slice(&icc_prefix[4..8]);
    }
    if pos == 41 && icc_prefix.len() >= 41 {
        if icc_prefix[40] == b'A' {
            header[41..44].copy_from_slice(b"PPL");
        }
        if icc_prefix[40] == b'M' {
            header[41..44].copy_from_slice(b"SFT");
        }
    }
    if pos == 42 && icc_prefix.len() >= 42 {
        if icc_prefix[40] == b'S' && icc_prefix[41] == b'G' {
            header[42..44].copy_from_slice(b"I ");
        }
        if icc_prefix[40] == b'S' && icc_prefix[41] == b'U' {
            header[42..44].copy_from_slice(b"NW");
        }
    }
}

/// Encodes raw ICC profile bytes into the ISO/IEC 18181-1 Annex B predicted
/// byte stream (`output_size`, `commands_size`, `commands`, `data`).
fn predict_icc(icc: &[u8]) -> Result<Vec<u8>, String> {
    if icc.is_empty() {
        return Err("an embedded ICC profile must not be empty".to_owned());
    }
    let size_u32 = u32::try_from(icc.len())
        .map_err(|_| "ICC profile length exceeds 32-bit limit".to_owned())?;
    let mut header = icc_initial_header_prediction(size_u32);
    let header_len = icc.len().min(ICC_HEADER_SIZE);
    let mut data = Vec::with_capacity(icc.len());
    for i in 0..header_len {
        icc_predict_header(&icc[..i], &mut header, i);
        data.push(icc[i].wrapping_sub(header[i]));
    }
    let mut commands = Vec::new();
    if icc.len() > ICC_HEADER_SIZE {
        // `numtags = 0` bypasses tag-table compression and proceeds straight to
        // main content where `kCommandInsert` inserts all remaining bytes verbatim.
        encode_icc_varint(0, &mut commands);
        commands.push(ICC_CMD_INSERT);
        encode_icc_varint((icc.len() - ICC_HEADER_SIZE) as u64, &mut commands);
        data.extend_from_slice(&icc[ICC_HEADER_SIZE..]);
    }
    let mut enc = Vec::with_capacity(20 + commands.len() + data.len());
    encode_icc_varint(icc.len() as u64, &mut enc);
    encode_icc_varint(commands.len() as u64, &mut enc);
    enc.extend_from_slice(&commands);
    enc.extend_from_slice(&data);
    Ok(enc)
}

/// Writes an ISO/IEC 18181-1 Annex B `ICCProfile` stream directly into the
/// codestream bitstream right after `CustomTransformData`.
fn write_icc_profile(writer: &mut BitWriter, icc: &[u8]) -> Result<(), String> {
    let enc = predict_icc(icc)?;
    writer.write_u64(enc.len() as u64);
    let tokens: Vec<u32> = enc.iter().map(|&b| u32::from(b)).collect();
    let config = IntegerConfig::standard();
    let mut coder = EntropyWriter::new(writer, NUM_ICC_CONTEXTS, &tokens, config)?;
    for &token in &tokens {
        coder.write_token(token);
    }
    Ok(())
}

#[cfg(test)]
fn read_enum(reader: &mut BitReader) -> Result<u32, String> {
    reader.read_u32([(0, 0), (1, 0), (2, 4), (18, 6)])
}

#[cfg(test)]
fn read_custom_xy(reader: &mut BitReader) -> Result<(i32, i32), String> {
    const XY_DIST: [(u32, u32); 4] = [
        (0, 19),
        (524_288, 19),
        (1_048_576, 20),
        (2_097_152, 21),
    ];
    let x = unpack_signed(reader.read_u32(XY_DIST)?);
    let y = unpack_signed(reader.read_u32(XY_DIST)?);
    Ok((x, y))
}

#[cfg(test)]
fn read_colour_encoding(reader: &mut BitReader) -> Result<(ColourProfile, bool), String> {
    if reader.read_bool()? {
        return Ok((ColourProfile::srgb(), false));
    }
    let want_icc = reader.read_bool()?;
    let colour_space = read_enum(reader)?;
    if colour_space != 0 {
        return Err(format!("unsupported colour_space enum {colour_space}"));
    }
    if want_icc {
        return Ok((ColourProfile::Icc(Vec::new()), true));
    }
    let white_point = match read_enum(reader)? {
        1 => WhitePoint::D65,
        2 => {
            let (x, y) = read_custom_xy(reader)?;
            WhitePoint::Custom { x, y }
        }
        10 => WhitePoint::E,
        11 => WhitePoint::Dci,
        other => return Err(format!("unsupported white_point enum {other}")),
    };
    let primaries = match read_enum(reader)? {
        1 => Primaries::Srgb,
        2 => {
            let red = read_custom_xy(reader)?;
            let green = read_custom_xy(reader)?;
            let blue = read_custom_xy(reader)?;
            Primaries::Custom { red, green, blue }
        }
        9 => Primaries::Bt2100,
        11 => Primaries::P3,
        other => return Err(format!("unsupported primaries enum {other}")),
    };
    let transfer = if reader.read_bool()? {
        TransferFunction::Gamma(reader.read_bits(24)?)
    } else {
        match read_enum(reader)? {
            1 => TransferFunction::Bt709,
            8 => TransferFunction::Linear,
            13 => TransferFunction::Srgb,
            16 => TransferFunction::Pq,
            17 => TransferFunction::Dci,
            18 => TransferFunction::Hlg,
            other => return Err(format!("unsupported transfer_function enum {other}")),
        }
    };
    let rendering_intent = match read_enum(reader)? {
        0 => RenderingIntent::Perceptual,
        1 => RenderingIntent::Relative,
        2 => RenderingIntent::Saturation,
        3 => RenderingIntent::Absolute,
        other => return Err(format!("unsupported rendering_intent enum {other}")),
    };
    Ok((
        ColourProfile::Enumerated {
            white_point,
            primaries,
            transfer,
            rendering_intent,
        },
        false,
    ))
}

#[cfg(test)]
fn read_tone_mapping(reader: &mut BitReader) -> Result<ToneMapping, String> {
    if reader.read_bool()? {
        return Ok(ToneMapping::sdr_default());
    }
    let intensity_target = f16_to_f32(reader.read_bits(16)? as u16)?;
    let min_nits = f16_to_f32(reader.read_bits(16)? as u16)?;
    let relative_to_max_display = reader.read_bool()?;
    let linear_below = f16_to_f32(reader.read_bits(16)? as u16)?;
    Ok(ToneMapping {
        intensity_target,
        min_nits,
        relative_to_max_display,
        linear_below,
    })
}

#[cfg(test)]
fn decode_icc_varint(input: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut out = 0u64;
    for i in 0..10 {
        let byte = *input
            .get(*pos)
            .ok_or_else(|| "truncated ICC varint".to_owned())?;
        *pos += 1;
        if i == 9 {
            if (byte & 0xfe) != 0 {
                return Err("ICC varint overflows u64".to_owned());
            }
            out |= u64::from(byte & 1) << 63;
            return Ok(out);
        }
        out |= u64::from(byte & 0x7f) << (7 * i);
        if (byte & 0x80) == 0 {
            return Ok(out);
        }
    }
    Err("ICC varint exceeds 10 bytes".to_owned())
}

#[cfg(test)]
fn unpredict_icc(enc: &[u8]) -> Result<Vec<u8>, String> {
    let mut pos = 0usize;
    let osize = decode_icc_varint(enc, &mut pos)? as usize;
    let csize = decode_icc_varint(enc, &mut pos)? as usize;
    let cend = pos
        .checked_add(csize)
        .filter(|&e| e <= enc.len())
        .ok_or_else(|| "ICC command stream out of bounds".to_owned())?;
    let mut cpos = pos;
    let mut dpos = cend;
    let mut result = Vec::with_capacity(osize);
    let mut header = icc_initial_header_prediction(
        u32::try_from(osize).map_err(|_| "ICC output size exceeds u32".to_owned())?,
    );
    for i in 0..=ICC_HEADER_SIZE {
        if result.len() == osize {
            if cpos != cend || dpos != enc.len() {
                return Err("unconsumed bytes in ICC stream".to_owned());
            }
            return Ok(result);
        }
        if i == ICC_HEADER_SIZE {
            break;
        }
        icc_predict_header(&result, &mut header, i);
        let delta = *enc
            .get(dpos)
            .ok_or_else(|| "ICC header data truncated".to_owned())?;
        dpos += 1;
        result.push(delta.wrapping_add(header[i]));
    }
    let numtags = decode_icc_varint(&enc[..cend], &mut cpos)?;
    if numtags != 0 {
        return Err("test decoder only handles numtags == 0 ICC command streams".to_owned());
    }
    while cpos < cend {
        let cmd = enc[cpos];
        cpos += 1;
        if cmd == ICC_CMD_INSERT {
            let num = decode_icc_varint(&enc[..cend], &mut cpos)? as usize;
            let next = dpos
                .checked_add(num)
                .filter(|&e| e <= enc.len())
                .ok_or_else(|| "ICC insert data out of bounds".to_owned())?;
            result.extend_from_slice(&enc[dpos..next]);
            dpos = next;
        } else {
            return Err(format!("unsupported ICC command {cmd}"));
        }
    }
    if dpos != enc.len() || result.len() != osize {
        return Err("ICC stream size mismatch".to_owned());
    }
    Ok(result)
}

#[cfg(test)]
fn read_icc_profile<'a>(mut reader: BitReader<'a>) -> Result<(Vec<u8>, BitReader<'a>), String> {
    let enc_size = reader.read_u64()? as usize;
    let mut coder = EntropyReader::new(reader, NUM_ICC_CONTEXTS)?;
    let mut enc = Vec::with_capacity(enc_size);
    for _ in 0..enc_size {
        let token = coder.read_token()?;
        if token > 255 {
            return Err(format!("ICC byte token {token} exceeds 255"));
        }
        enc.push(token as u8);
    }
    let icc = unpredict_icc(&enc)?;
    Ok((icc, coder.into_reader()))
}

// ---------------------------------------------------------------------------
// Prefix code
// ---------------------------------------------------------------------------

/// A complete canonical prefix code over a fixed alphabet.
///
/// Precomputes canonical bit patterns for fast encoding and, in test builds,
/// holds the decode table. A single-symbol alphabet (`lengths == [0]`) is
/// represented as a zero-bit degenerate code for symbol zero.
struct PrefixCode {
    codes: Vec<u32>,
    degenerate: bool,
    #[cfg(test)]
    table: Vec<(u32, u8)>,
    #[cfg(test)]
    table_bits: usize,
}

impl PrefixCode {
    /// Builds the code from one code length per symbol. A zero length leaves a
    /// symbol out of the code, except when `lengths.len() == 1`, which
    /// represents the JPEG XL single-symbol zero-bit code for symbol zero.
    fn new(lengths: &[u8]) -> Result<PrefixCode, String> {
        if lengths.len() == 1 && lengths[0] == 0 {
            return Ok(PrefixCode {
                codes: vec![0],
                degenerate: true,
                #[cfg(test)]
                table: vec![(0, 0)],
                #[cfg(test)]
                table_bits: 0,
            });
        }
        let symbols: Vec<usize> = (0..lengths.len()).filter(|&s| lengths[s] > 0).collect();
        if symbols.is_empty() {
            return Err("a prefix code needs at least one symbol".to_owned());
        }
        let table_bits = lengths
            .iter()
            .map(|&l| l as usize)
            .max()
            .unwrap_or(1)
            .max(1)
            .min(MAX_CODE_BITS);
        if lengths.iter().any(|&l| l as usize > table_bits) {
            return Err("a prefix code is longer than the format allows".to_owned());
        }
        let size = 1usize << table_bits;
        let mut table = vec![(u32::MAX, 0u8); size];
        let mut codes = vec![0u32; lengths.len()];
        let mut code = 0u32;
        let mut previous = 0u8;
        let mut ordered: Vec<(u8, usize)> = symbols.iter().map(|&s| (lengths[s], s)).collect();
        ordered.sort_unstable();
        for &(length, symbol) in &ordered {
            if length > previous {
                code <<= length - previous;
                previous = length;
            }
            codes[symbol] = code;
            let start = (code << (table_bits - length as usize)) as usize;
            let span = 1usize << (table_bits - length as usize);
            if start + span > size {
                return Err("the prefix code does not fit the decode table".to_owned());
            }
            for slot in &mut table[start..start + span] {
                *slot = (symbol as u32, length);
            }
            code += 1;
        }
        // A complete code fills the whole table.
        if table.iter().any(|&(slot, _)| slot == u32::MAX) {
            return Err("the prefix code is not complete".to_owned());
        }
        Ok(PrefixCode {
            codes,
            degenerate: false,
            #[cfg(test)]
            table,
            #[cfg(test)]
            table_bits,
        })
    }

    /// The canonical code of `symbol`, most significant bit first.
    #[inline]
    fn code_of(&self, symbol: usize) -> u32 {
        self.codes[symbol]
    }

    /// Reads one symbol, one bit at a time.
    #[cfg(test)]
    fn read_symbol(&self, reader: &mut BitReader) -> Result<u32, String> {
        if self.degenerate {
            return Ok(0);
        }
        let mut code = 0u32;
        let mut length = 0usize;
        loop {
            code = (code << 1) | reader.read_bits(1)?;
            length += 1;
            if length > self.table_bits {
                return Err("the prefix code ran past its longest code".to_owned());
            }
            let index = (code << (self.table_bits - length)) as usize;
            let (symbol, code_length) = self.table[index];
            // A partial code zero-pads into a longer code's slot, so the slot
            // ends a symbol only when its stored length matches the bits read.
            if symbol != u32::MAX && code_length as usize == length {
                return Ok(symbol);
            }
        }
    }
}

/// Counts symbol occurrences.
fn count_symbols(values: &[u32], alphabet: usize) -> Vec<u64> {
    let mut counts = vec![0u64; alphabet];
    for &value in values {
        if (value as usize) < alphabet {
            counts[value as usize] += 1;
        }
    }
    counts
}

/// Builds the code lengths of one histogram without activating symbols above
/// the largest symbol present.
///
/// When only symbol zero is present, returns `[0]` so JPEG XL's zero-bit
/// single-symbol alphabet is emitted. When one nonzero symbol is present, pairs
/// it with symbol zero at length 1. When two or more symbols are present,
/// constructs a Huffman code and falls back to a complete length-limited code
/// strictly over the present symbols if Huffman exceeds `MAX_CODE_BITS`.
fn code_lengths_from_counts(counts: &[u64]) -> Vec<u8> {
    let used: Vec<usize> = (0..counts.len()).filter(|&s| counts[s] > 0).collect();
    match used.len() {
        0 => vec![0],
        1 => {
            let sym = used[0];
            if sym == 0 {
                vec![0]
            } else {
                let mut lengths = vec![0u8; sym + 1];
                lengths[0] = 1;
                lengths[sym] = 1;
                lengths
            }
        }
        _ => {
            let lengths = huffman_lengths(counts, &used);
            if lengths.iter().copied().max().unwrap_or(0) as usize <= MAX_CODE_BITS {
                return lengths;
            }
            // Complete length-limited code strictly over `used` symbols:
            // let k = ceil(log2(m)); give the first (2^k - m) symbols length
            // k - 1 and the remaining symbols length k. Kraft sum is exact 1.
            let m = used.len();
            let k = m.next_power_of_two().trailing_zeros() as u8;
            let short_count = (1usize << k) - m;
            let max_sym = *used.last().unwrap_or(&0);
            let mut bounded = vec![0u8; max_sym + 1];
            for (idx, &sym) in used.iter().enumerate() {
                bounded[sym] = if idx < short_count { k - 1 } else { k };
            }
            bounded
        }
    }
}

/// An unconstrained Huffman code over the symbols with positive counts. Every
/// merge raises the depth of its members by one, so replaying the merges gives
/// the final depth of each symbol. The result is a complete code.
fn huffman_lengths(counts: &[u64], used: &[usize]) -> Vec<u8> {
    let mut increments = vec![0u16; counts.len()];
    let mut heap: Vec<(u64, Vec<u32>)> =
        used.iter().map(|&s| (counts[s], vec![s as u32])).collect();
    heap.sort_unstable_by_key(|entry| entry.0);
    while heap.len() > 1 {
        let first = heap.remove(0);
        let second = heap.remove(0);
        for &symbol in &first.1 {
            increments[symbol as usize] += 1;
        }
        for &symbol in &second.1 {
            increments[symbol as usize] += 1;
        }
        let mut members = first.1;
        members.extend_from_slice(&second.1);
        let weight = first.0 + second.0;
        let mut position = 0;
        while position < heap.len() && heap[position].0 <= weight {
            position += 1;
        }
        heap.insert(position, (weight, members));
    }
    increments.iter().map(|&depth| depth as u8).collect()
}

/// Writes a prefix histogram: the code length code lengths, then the code
/// lengths themselves.
fn write_histogram(writer: &mut BitWriter, lengths: &[u8]) -> Result<(), String> {
    // The code length code lengths are fixed and always complete. They must
    // cover every code length the histogram can carry (0 through 15), so the
    // code spans sixteen symbols: unused entries stay one bit wide, the
    // shortest present code length stays four bits, and the rest five.
    const CLCL: [u8; 18] = [1, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 0, 0];
    // The format reads the code length codes in this order.
    const CODE_LENGTH_ORDER: [usize; 18] =
        [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    writer.write_bits(0, 2);
    // Write code length codes in the format order, stopping once their Kraft
    // sum is complete.
    let mut accumulated = 0u32;
    for &index in CODE_LENGTH_ORDER.iter() {
        let length = CLCL[index];
        write_code_length_code(writer, length)?;
        if length != 0 {
            accumulated += 32 >> length;
            if accumulated >= 32 {
                break;
            }
        }
    }
    let code = PrefixCode::new(&CLCL)?;
    let last = lengths
        .iter()
        .rposition(|&length| length > 0)
        .unwrap_or(0);
    for index in 0..=last {
        let symbol = lengths[index] as usize;
        write_prefix_symbol(writer, &code, &CLCL, symbol);
    }
    Ok(())
}

/// Writes one code length code with the fixed code length code lengths.
fn write_code_length_code(writer: &mut BitWriter, length: u8) -> Result<(), String> {
    match length {
        0 => writer.write_bits(0, 2),
        4 => writer.write_bits(1, 2),
        3 => writer.write_bits(2, 2),
        2 => {
            writer.write_bits(3, 2);
            writer.write_bits(0, 1);
        }
        1 => {
            writer.write_bits(3, 2);
            writer.write_bits(1, 1);
            writer.write_bits(0, 1);
        }
        5 => {
            writer.write_bits(3, 2);
            writer.write_bits(1, 1);
            writer.write_bits(1, 1);
        }
        other => return Err(format!("the code length code {other} does not fit the header")),
    }
    Ok(())
}

/// Writes one symbol of a prefix code.
#[inline]
fn write_prefix_symbol(writer: &mut BitWriter, code: &PrefixCode, lengths: &[u8], symbol: usize) {
    if code.degenerate {
        return;
    }
    let length = lengths[symbol];
    let value = code.code_of(symbol);
    for bit in (0..length).rev() {
        writer.write_bits(u64::from((value >> bit) & 1), 1);
    }
}

// ---------------------------------------------------------------------------
// Entropy coded integers
// ---------------------------------------------------------------------------

/// The integer configuration of one entropy coded stream.
///
/// A token below `split` is the value itself and needs no extra bits. A token
/// at or above `split` carries, in its prefix symbol, the number of extra bits
/// that follow; those extra bits together with the token rebuild the value.
/// This coder packs no extra bits into the token itself, so the split exponent
/// is four and the token low and high masks are zero.
struct IntegerConfig {
    split_exponent: u32,
    split: u32,
}

impl IntegerConfig {
    /// The configuration every stream in this coder uses.
    fn standard() -> IntegerConfig {
        IntegerConfig {
            split_exponent: 4,
            split: 1 << 4,
        }
    }

    /// The number of extra bits that follow the prefix symbol for `token`.
    fn extra_bits(&self, token: u32) -> u32 {
        if token < self.split {
            0
        } else {
            32 - token.leading_zeros() - 1
        }
    }

    /// The prefix symbol that carries `token`.
    fn symbol_of(&self, token: u32) -> u32 {
        if token < self.split {
            token
        } else {
            self.split + self.extra_bits(token) - self.split_exponent
        }
    }

    /// Writes the extra bits that follow the symbol for `token`.
    fn write_extra(&self, writer: &mut BitWriter, token: u32) {
        let extra = self.extra_bits(token);
        if extra == 0 {
            return;
        }
        writer.write_bits(u64::from(token & ((1u32 << extra) - 1)), extra);
    }

    /// Rebuilds the value a `token` symbol carries, consuming its extra bits.
    #[cfg(test)]
    fn read(&self, reader: &mut BitReader, token: u32) -> Result<u32, String> {
        if token < self.split {
            return Ok(token);
        }
        let extra = self.split_exponent + (token - self.split);
        if extra > 31 {
            return Err("an integer token asked for too many extra bits".to_owned());
        }
        let rest = reader.read_bits(extra)?;
        Ok((1u32 << extra) | rest)
    }
}

/// The entropy coder that carries the tokens of one stream.
///
/// The coder writes its header and then its tokens into a shared bit stream, so
/// the tree coder and the sample coder stay bit contiguous. `num_dist` is the
/// number of context distributions the format expects for this stream: six for
/// the meta adaptive tree, one for the sample stream of a single leaf tree.
struct EntropyWriter<'a> {
    writer: &'a mut BitWriter,
    code: PrefixCode,
    lengths: Vec<u8>,
    config: IntegerConfig,
}

impl<'a> EntropyWriter<'a> {
    /// Creates a coder writing into `writer` for the packed tokens `values`.
    fn new(
        writer: &'a mut BitWriter,
        num_dist: u32,
        values: &[u32],
        config: IntegerConfig,
    ) -> Result<EntropyWriter<'a>, String> {
        // The prefix symbol of every token; the alphabet covers the largest.
        let symbols: Vec<u32> = values.iter().map(|&token| config.symbol_of(token)).collect();
        let alphabet = symbols
            .iter()
            .copied()
            .max()
            .map_or(1, |symbol| symbol as usize + 1)
            .max(1);
        let counts = count_symbols(&symbols, alphabet);
        let lengths = code_lengths_from_counts(&counts);
        let code = PrefixCode::new(&lengths)?;

        // LZ77 is disabled.
        writer.write_bool(false);
        // A simple cluster map with one cluster and no clustering bits. The
        // format reads one (possibly empty) cluster value per distribution.
        if num_dist > 1 {
            writer.write_bool(true);
            writer.write_bits(0, 2);
        }
        // Prefix coding.
        writer.write_bool(true);
        // The integer configuration: a split exponent of four and no bits
        // packed into the token.
        writer.write_bits(u64::from(config.split_exponent), 4);
        writer.write_bits(0, add_log2_ceil(config.split_exponent));
        writer.write_bits(0, add_log2_ceil(config.split_exponent));
        // The alphabet size, then the histogram (omitted when size == 1).
        write_alphabet_size(writer, lengths.len())?;
        if lengths.len() > 1 {
            write_histogram(writer, &lengths)?;
        }
        Ok(EntropyWriter {
            writer,
            code,
            lengths,
            config,
        })
    }

    /// Writes one already packed token.
    fn write_token(&mut self, token: u32) {
        let symbol = self.config.symbol_of(token);
        write_prefix_symbol(self.writer, &self.code, &self.lengths, symbol as usize);
        self.config.write_extra(self.writer, token);
    }

}

/// Writes the number of symbols a histogram carries.
fn write_alphabet_size(writer: &mut BitWriter, size: usize) -> Result<(), String> {
    if size <= 1 {
        writer.write_bool(false);
        return Ok(());
    }
    let base = size - 1;
    // floor(log2(base)): the extra bits fill the gap below the next power of two.
    let exponent = (usize::BITS - base.leading_zeros() - 1) as u32;
    let extra = base - (1usize << exponent);
    writer.write_bool(true);
    writer.write_bits(u64::from(exponent), 4);
    writer.write_bits(extra as u64, exponent);
    Ok(())
}

/// Reads the entropy coded stream written by [`EntropyWriter`].
#[cfg(test)]
struct EntropyReader<'a> {
    reader: BitReader<'a>,
    code: PrefixCode,
    config: IntegerConfig,
}

#[cfg(test)]
impl<'a> EntropyReader<'a> {
    /// Reads a coder header from the owned `reader`.
    fn new(mut reader: BitReader<'a>, num_dist: u32) -> Result<EntropyReader<'a>, String> {
        // LZ77 is disabled.
        if reader.read_bool()? {
            return Err("the entropy stream uses LZ77".to_owned());
        }
        // A simple cluster map with one cluster and no clustering bits.
        if num_dist > 1 {
            if !reader.read_bool()? {
                return Err("the entropy stream uses a cluster map".to_owned());
            }
            let cluster_bits = reader.read_bits(2)?;
            for _ in 0..num_dist {
                let _ = reader.read_bits(cluster_bits)?;
            }
        }
        if !reader.read_bool()? {
            return Err("the entropy stream is not prefix coded".to_owned());
        }
        let split_exponent = reader.read_bits(4)?;
        let msb_bits = add_log2_ceil(split_exponent);
        let msb = reader.read_bits(msb_bits)?;
        let lsb_bits = add_log2_ceil(split_exponent - msb);
        let lsb = reader.read_bits(lsb_bits)?;
        if msb != 0 || lsb != 0 {
            return Err("the entropy stream packs bits into the token".to_owned());
        }
        let config = IntegerConfig {
            split_exponent,
            split: 1u32 << split_exponent,
        };
        let size = read_alphabet_size(&mut reader)?;
        let lengths = if size == 1 {
            vec![0]
        } else {
            read_histogram(&mut reader, size)?
        };
        let code = PrefixCode::new(&lengths)?;
        Ok(EntropyReader {
            reader,
            code,
            config,
        })
    }

    /// Reads one already packed token.
    fn read_token(&mut self) -> Result<u32, String> {
        let symbol = self.code.read_symbol(&mut self.reader)?;
        self.config.read(&mut self.reader, symbol)
    }

    /// Reads one residual, unpacking its token.
    fn read_value(&mut self) -> Result<i64, String> {
        let token = self.read_token()?;
        Ok(unpack_signed(token) as i64)
    }

    /// Gives back the underlying reader, positioned after this stream.
    fn into_reader(self) -> BitReader<'a> {
        self.reader
    }
}

/// Reads the number of symbols a histogram carries.
#[cfg(test)]
fn read_alphabet_size(reader: &mut BitReader) -> Result<usize, String> {
    if !reader.read_bool()? {
        return Ok(1);
    }
    let exponent = reader.read_bits(4)? as usize;
    let extra = reader.read_bits(exponent as u32)? as usize;
    Ok(1 + (1usize << exponent) + extra)
}

/// Reads a prefix histogram.
#[cfg(test)]
fn read_histogram(reader: &mut BitReader, alphabet: usize) -> Result<Vec<u8>, String> {
    const CODE_LENGTH_ORDER: [usize; 18] =
        [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let hskip = reader.read_bits(2)? as usize;
    let mut code_length_code_lengths = [0u8; 18];
    let mut accumulated = 0usize;
    for &index in CODE_LENGTH_ORDER.iter().skip(hskip) {
        let selector = reader.read_bits(2)?;
        let length = match selector {
            0 => 0,
            1 => 4,
            2 => 3,
            _ => {
                let first = reader.read_bool()?;
                if first {
                    if reader.read_bool()? {
                        5
                    } else {
                        1
                    }
                } else {
                    2
                }
            }
        };
        code_length_code_lengths[index] = length;
        if length != 0 {
            accumulated += 32usize >> length;
            if accumulated >= 32 {
                break;
            }
        }
    }
    let code = PrefixCode::new(&code_length_code_lengths)?;
    let mut lengths = vec![0u8; alphabet];
    let mut accumulated = 0usize;
    for slot in lengths.iter_mut() {
        let symbol = code.read_symbol(reader)? as usize;
        let length = match symbol {
            0 => 0,
            1..=15 => symbol as u8,
            other => return Err(format!("a code length symbol {other} is out of range")),
        };
        *slot = length;
        if length != 0 {
            accumulated += 1usize << (MAX_CODE_BITS - length as usize);
            if accumulated >= 1usize << MAX_CODE_BITS {
                break;
            }
        }
    }
    Ok(lengths)
}

/// The number of bits needed to hold values up to `value`.
fn add_log2_ceil(value: u32) -> u32 {
    (value + 1).next_power_of_two().trailing_zeros()
}

// ---------------------------------------------------------------------------
// Predictors
// ---------------------------------------------------------------------------

/// The predictor state of one plane. `west`, `north` and `north west` follow
/// the format's own update rule.
struct PredictorState {
    width: usize,
    previous_row: Vec<u32>,
    current_row: Vec<u32>,
    west: u32,
    north: u32,
    north_west: u32,
    x: usize,
}

impl PredictorState {
    fn new(width: usize) -> PredictorState {
        PredictorState {
            width,
            previous_row: Vec::new(),
            current_row: Vec::new(),
            west: 0,
            north: 0,
            north_west: 0,
            x: 0,
        }
    }

    /// The gradient prediction for the next sample.
    fn predict(&self) -> i64 {
        let north = self.north as i64;
        let west = self.west as i64;
        let north_west = self.north_west as i64;
        (north + west - north_west).clamp(west.min(north), west.max(north))
    }

    /// Records a decoded sample and advances the state.
    fn record(&mut self, sample: u32) {
        if self.x < self.current_row.len() {
            self.current_row[self.x] = sample;
        } else {
            self.current_row.push(sample);
        }
        self.x += 1;
        if self.x >= self.width {
            self.x = 0;
            std::mem::swap(&mut self.previous_row, &mut self.current_row);
            let first = self.previous_row[0];
            self.north = first;
            self.west = first;
            self.north_west = first;
        } else {
            self.west = sample;
            if self.previous_row.is_empty() {
                self.north_west = sample;
                self.north = sample;
            } else {
                self.north_west = self.north;
                self.north = self.previous_row[self.x];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Picture coding
// ---------------------------------------------------------------------------

/// A picture held as planar samples at a fixed bit depth.
pub struct Picture {
    /// The image width in samples.
    pub width: usize,
    /// The image height in samples.
    pub height: usize,
    /// The number of channels: three colour channels plus any auxiliary one.
    pub channels: usize,
    /// The bit depth of every sample.
    pub bit_depth: u32,
    /// Planar samples in channel, then row, then column order.
    pub planes: Vec<Vec<u32>>,
    /// Colour encoding / embedded ICC profile carried in the codestream.
    #[allow(dead_code)]
    pub colour_profile: ColourProfile,
    /// HDR/SDR tone-mapping metadata carried in `ImageMetadata.tone_mapping`.
    #[allow(dead_code)]
    pub tone_mapping: ToneMapping,
}

impl Picture {
    /// A picture from interleaved samples.
    pub fn from_interleaved(
        width: usize,
        height: usize,
        bit_depth: u32,
        channels: usize,
        samples: &[u32],
    ) -> Picture {
        let mut planes = vec![vec![0u32; width * height]; channels];
        for y in 0..height {
            for x in 0..width {
                for channel in 0..channels {
                    planes[channel][y * width + x] =
                        samples[(y * width + x) * channels + channel];
                }
            }
        }
        Picture {
            width,
            height,
            channels,
            bit_depth,
            planes,
            colour_profile: ColourProfile::srgb(),
            tone_mapping: ToneMapping::sdr_default(),
        }
    }

    /// The sample at `channel`, `x`, `y`.
    #[cfg(test)]
    pub fn sample(&self, channel: usize, x: usize, y: usize) -> u32 {
        self.planes[channel][y * self.width + x]
    }

    /// The interleaved samples.
    #[cfg(test)]
    pub fn to_interleaved(&self) -> Vec<u32> {
        let mut out = vec![0u32; self.width * self.height * self.channels];
        for y in 0..self.height {
            for x in 0..self.width {
                for channel in 0..self.channels {
                    out[(y * self.width + x) * self.channels + channel] =
                        self.planes[channel][y * self.width + x];
                }
            }
        }
        out
    }
}

/// How a picture is coded.
#[derive(Debug, Clone, PartialEq)]
pub struct CodingOptions {
    /// The bit depth written into the codestream.
    pub bit_depth: u32,
    /// When set, the samples are quantised to this step before coding.
    pub quantisation_step: u32,
    /// Colour profile / ICC profile written into `ImageMetadata.colour_encoding`.
    pub colour_profile: ColourProfile,
    /// Tone mapping metadata written into `ImageMetadata.tone_mapping`.
    pub tone_mapping: ToneMapping,
}

impl CodingOptions {
    /// Standard lossless sRGB coding options for `bit_depth`.
    #[cfg(test)]
    pub fn lossless(bit_depth: u32) -> Self {
        Self {
            bit_depth,
            quantisation_step: 1,
            colour_profile: ColourProfile::srgb(),
            tone_mapping: ToneMapping::sdr_default(),
        }
    }
}

/// Writes a picture as a JPEG XL codestream (ISO/IEC 18181-1 Modular mode).
pub fn encode(picture: &Picture, options: &CodingOptions) -> Result<Vec<u8>, String> {
    let width = picture.width as u32;
    let height = picture.height as u32;
    if width == 0 || height == 0 {
        return Err("a JPEG XL picture needs a size".to_owned());
    }
    if picture.channels < 3 {
        return Err("a JPEG XL picture needs three colour channels".to_owned());
    }
    if picture.planes.len() != picture.channels {
        return Err(format!(
            "the picture declares {} channels but carries {} planes",
            picture.channels,
            picture.planes.len()
        ));
    }
    let expected_samples = picture
        .width
        .checked_mul(picture.height)
        .ok_or_else(|| "the picture dimensions overflow".to_owned())?;
    for (idx, plane) in picture.planes.iter().enumerate() {
        if plane.len() != expected_samples {
            return Err(format!(
                "plane {idx} carries {} samples, expected {expected_samples}",
                plane.len()
            ));
        }
    }
    if picture.bit_depth != options.bit_depth {
        return Err(format!(
            "the picture carries {}-bit samples but {} bits were requested for coding",
            picture.bit_depth, options.bit_depth
        ));
    }
    if options.bit_depth == 0 || options.bit_depth > 24 {
        return Err(format!(
            "unsupported JPEG XL integer bit depth {}",
            options.bit_depth
        ));
    }

    let extra_channels = picture.channels - 3;
    let mut writer = BitWriter::new();
    writer.write_bits(u64::from(CODESTREAM_SIGNATURE), 16);

    // SizeHeader (ISO/IEC 18181-1): small=false, explicit height, ratio=0, explicit width.
    writer.write_bool(false);
    writer.write_u32(height, [(1, 9), (1, 13), (1, 18), (1, 30)])?;
    writer.write_bits(0, 3);
    writer.write_u32(width, [(1, 9), (1, 13), (1, 18), (1, 30)])?;

    // ImageMetadata: integer samples at the requested bit depth, 32-bit
    // modular buffers (`modular_16bit_sufficient = false`), full-precision
    // straight alpha for any auxiliary channel, original RGB colour space,
    // and full colour profile / ICC / HDR tone-mapping preservation.
    let need_extra_fields = !options.tone_mapping.is_default();
    writer.write_bool(false); // all_default = false
    writer.write_bool(need_extra_fields); // extra_fields
    if need_extra_fields {
        writer.write_bits(0, 3); // orientation_minus_1 = 0 (identity)
        writer.write_bool(false); // have_intrinsic_size = false
        writer.write_bool(false); // have_preview = false
        writer.write_bool(false); // have_animation = false
    }
    write_bit_depth(&mut writer, options.bit_depth)?;
    writer.write_bool(false); // modular_16bit_sufficient = false (safe for 8/10/12/16-bit)
    writer.write_u32(extra_channels as u32, [(0, 0), (1, 0), (2, 4), (1, 12)])?;
    for _ in 0..extra_channels {
        write_extra_channel_alpha(&mut writer, options.bit_depth)?;
    }
    writer.write_bool(false); // xyb_encoded = false (original RGB)
    write_colour_encoding(&mut writer, &options.colour_profile)?;
    if need_extra_fields {
        write_tone_mapping(&mut writer, &options.tone_mapping)?;
    }
    writer.write_u64(0); // ImageMetadata.extensions = 0

    // CustomTransformData (OpsinInverseMatrix + upsampling weights): all_default = true.
    writer.write_bool(true);

    // Embedded ICC profile stream (ISO/IEC 18181-1 Annex B) immediately after
    // CustomTransformData when colour_encoding.want_icc == true.
    if let ColourProfile::Icc(ref icc) = options.colour_profile {
        write_icc_profile(&mut writer, icc)?;
    }

    // ISO/IEC 18181-1 Clause 11.1: ZeroPadToByte() before FrameHeader.
    writer.pad_to_byte();

    // FrameHeader: RegularFrame, Modular encoding, flags=0, no YCbCr,
    // upsampling=1, group_size_shift=3 (1024x1024), 1 pass, full frame,
    // replace blending, is_last=true, empty name, restoration filter disabled
    // (gab=false, epf_iters=0) for exact lossless sample reconstruction.
    writer.write_bool(false); // all_default = false
    writer.write_bits(0, 2); // frame_type = kRegularFrame (0)
    writer.write_bits(1, 1); // encoding = kModular (1)
    writer.write_u64(0); // flags = 0
    writer.write_bool(false); // do_YCbCr = false
    writer.write_u32(1, [(1, 0), (2, 0), (4, 0), (8, 0)])?; // upsampling = 1
    for _ in 0..extra_channels {
        writer.write_u32(1, [(1, 0), (2, 0), (4, 0), (8, 0)])?; // ec_upsampling = 1
    }
    writer.write_bits(u64::from(GROUP_SIZE_SHIFT), 2); // group_size_shift = 3 (1024)
    writer.write_u32(1, [(1, 0), (2, 0), (3, 0), (4, 3)])?; // passes.num_passes = 1
    writer.write_bool(false); // custom_size_or_origin = false
    writer.write_bits(0, 2); // blending_info.mode = kReplace (0)
    for _ in 0..extra_channels {
        writer.write_bits(0, 2); // ec_blending_info[i].mode = kReplace (0)
    }
    writer.write_bool(true); // is_last = true
    writer.write_name("")?; // name = ""
    // LoopFilter (restoration_filter): disable Gaborish & EPF so pixels are
    // never blurred on decode.
    writer.write_bool(false); // loop_filter.all_default = false
    writer.write_bool(false); // gab = false
    writer.write_bits(0, 2); // epf_iters = 0
    writer.write_u64(0); // loop_filter.extensions = 0
    writer.write_u64(0); // frame_header.extensions = 0

    // Frame sections: single section when the picture fits in one group
    // (width <= 1024 && height <= 1024), or multi-section TOC (LfGlobal +
    // empty DCGroups + empty HfGlobal + per-tile PassGroups) for larger frames.
    let xsize_groups = picture.width.div_ceil(GROUP_DIM);
    let ysize_groups = picture.height.div_ceil(GROUP_DIM);
    let num_groups = xsize_groups * ysize_groups;

    let mut sections: Vec<Vec<u8>> = Vec::new();
    if num_groups == 1 {
        let mut body = BitWriter::new();
        // LfGlobal: DequantMatrices::DecodeDC (all_default = true) is always
        // present even in Modular frames, followed by GlobalModular has_tree.
        body.write_bool(true); // DequantMatrices::DecodeDC all_default = true
        body.write_bool(false); // GlobalModular has_tree = false
        encode_modular_tile(&mut body, picture, 0, 0, picture.width, picture.height)?;
        sections.push(body.into_bytes());
    } else {
        let xsize_blocks = picture.width.div_ceil(8);
        let ysize_blocks = picture.height.div_ceil(8);
        let num_dc_groups = xsize_blocks.div_ceil(GROUP_DIM) * ysize_blocks.div_ceil(GROUP_DIM);

        // Section 0 (LfGlobal): DecodeDC all_default=true, GlobalModular
        // has_tree=false, empty GroupHeader (no channels fit <= group_dim).
        let mut lf_global = BitWriter::new();
        lf_global.write_bool(true); // DequantMatrices::DecodeDC all_default = true
        lf_global.write_bool(false); // GlobalModular has_tree = false
        lf_global.write_bool(false); // GroupHeader.use_global_tree = false
        lf_global.write_bool(true); // GroupHeader.wp_header.all_default = true
        lf_global.write_u32(0, [(0, 0), (1, 0), (2, 4), (18, 8)])?; // nb_transforms = 0
        sections.push(lf_global.into_bytes());

        // DC groups (empty: no channels have shift >= 3) + HfGlobal (empty in Modular).
        for _ in 0..num_dc_groups {
            sections.push(Vec::new());
        }
        sections.push(Vec::new());

        // PassGroups: one per spatial tile (gx, gy).
        for gy in 0..ysize_groups {
            let y0 = gy * GROUP_DIM;
            let th = GROUP_DIM.min(picture.height - y0);
            for gx in 0..xsize_groups {
                let x0 = gx * GROUP_DIM;
                let tw = GROUP_DIM.min(picture.width - x0);
                let mut group = BitWriter::new();
                encode_modular_tile(&mut group, picture, x0, y0, tw, th)?;
                sections.push(group.into_bytes());
            }
        }
    }

    // Table of contents: non-permuted section byte lengths.
    writer.write_bool(false); // permutated_toc = false
    writer.pad_to_byte();
    for section in &sections {
        writer.write_u32(
            section.len() as u32,
            [(0, 10), (1024, 14), (17408, 22), (4211712, 30)],
        )?;
    }
    writer.pad_to_byte();
    for section in &sections {
        writer.out_extend(section);
    }
    Ok(writer.into_bytes())
}

/// Encodes one modular group (GroupHeader + local single-leaf Gradient MA tree
/// + entropy-coded channel planes for the rectangle `[x0..x0+tw, y0..y0+th)`).
fn encode_modular_tile(
    writer: &mut BitWriter,
    picture: &Picture,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
) -> Result<(), String> {
    let mut tokens: Vec<u32> = Vec::with_capacity(picture.channels * tw * th);
    for plane in &picture.planes {
        let mut state = PredictorState::new(tw);
        for dy in 0..th {
            let row = (y0 + dy) * picture.width + x0;
            for dx in 0..tw {
                let sample = plane[row + dx];
                let residual = sample as i64 - state.predict();
                tokens.push(pack_signed(residual));
                state.record(sample);
            }
        }
    }
    // GroupHeader: local tree, default WP header, zero transforms.
    writer.write_bool(false); // use_global_tree = false
    writer.write_bool(true); // wp_header.all_default = true
    writer.write_u32(0, [(0, 0), (1, 0), (2, 4), (18, 8)])?; // nb_transforms = 0
    write_tree(writer)?;
    let config = IntegerConfig::standard();
    let mut coder = EntropyWriter::new(writer, 1, &tokens, config)?;
    for &token in &tokens {
        coder.write_token(token);
    }
    Ok(())
}

/// Writes an alpha `ExtraChannelInfo` matching `bit_depth`.
///
/// The compact `d_alpha = true` shorthand specifies 8-bit straight alpha.
/// Higher bit depths (10, 12, 16) must write the explicit bundle so decoders
/// preserve full alpha precision instead of scaling by 255.
fn write_extra_channel_alpha(writer: &mut BitWriter, bit_depth: u32) -> Result<(), String> {
    if bit_depth == 8 {
        writer.write_bool(true); // d_alpha = true (8-bit straight alpha)
        return Ok(());
    }
    writer.write_bool(false); // d_alpha = false
    writer.write_u32(0, [(0, 0), (1, 0), (2, 4), (18, 6)])?; // type = ExtraChannel::kAlpha (0)
    write_bit_depth(writer, bit_depth)?;
    writer.write_u32(0, [(0, 0), (3, 0), (4, 0), (1, 3)])?; // dim_shift = 0
    writer.write_name("")?; // name = ""
    writer.write_bool(false); // alpha_associated = false (straight alpha)
    Ok(())
}

/// Writes the bit depth bundle: integer samples at `bit_depth`.
fn write_bit_depth(writer: &mut BitWriter, bit_depth: u32) -> Result<(), String> {
    writer.write_bool(false);
    writer.write_u32(bit_depth, [(8, 0), (10, 0), (12, 0), (1, 6)])
}

impl BitWriter {
    fn out_extend(&mut self, bytes: &[u8]) {
        self.out.extend_from_slice(bytes);
    }
}

/// Writes the single leaf meta adaptive tree.
fn write_tree(writer: &mut BitWriter) -> Result<(), String> {
    // The tree coder carries a small alphabet of tokens and uses six context
    // distributions.
    let config = IntegerConfig::standard();
    let tokens = [0u32, 5, 0, 0, 0];
    let mut coder = EntropyWriter::new(writer, 6, &tokens, config)?;
    for &token in &tokens {
        coder.write_token(token);
    }
    Ok(())
}

/// Reads a JPEG XL codestream, or the codestream inside a container.
#[cfg(test)]
pub fn decode(data: &[u8]) -> Result<Picture, String> {
    let mut reader = BitReader::new(data);
    if reader.read_bits(16)? != CODESTREAM_SIGNATURE {
        // Try an ISO base media container.
        return decode_container(data);
    }
    // SizeHeader.
    let div8 = reader.read_bool()?;
    let height = if div8 {
        (reader.read_bits(5)? + 1) * 8
    } else {
        reader.read_u32([(1, 9), (1, 13), (1, 18), (1, 30)])?
    };
    let ratio = reader.read_bits(3)?;
    let width = if ratio == 0 {
        if div8 {
            (reader.read_bits(5)? + 1) * 8
        } else {
            reader.read_u32([(1, 9), (1, 13), (1, 18), (1, 30)])?
        }
    } else {
        0
    };
    if width == 0 || height == 0 {
        return Err("the codestream carries no picture size".to_owned());
    }

    // ImageMetadata.
    let all_default = reader.read_bool()?;
    let mut extra_fields = false;
    if !all_default {
        extra_fields = reader.read_bool()?;
    }
    if extra_fields {
        let _orientation_minus_1 = reader.read_bits(3)?;
        if reader.read_bool()? {
            return Err("the codestream carries intrinsic_size".to_owned());
        }
        if reader.read_bool()? {
            return Err("the codestream carries a preview".to_owned());
        }
        if reader.read_bool()? {
            return Err("the codestream carries animation metadata".to_owned());
        }
    }
    let mut extra_channels = 0;
    let mut colour_profile = ColourProfile::srgb();
    let mut want_icc = false;
    let mut tone_mapping = ToneMapping::sdr_default();
    let bit_depth = if all_default {
        8
    } else {
        let depth = read_bit_depth(&mut reader)?;
        let _modular_buffers = reader.read_bool()?;
        extra_channels = reader.read_u32([(0, 0), (1, 0), (2, 4), (1, 12)])? as usize;
        for _ in 0..extra_channels {
            let default_alpha = reader.read_bool()?;
            if !default_alpha {
                let ec_type = reader.read_u32([(0, 0), (1, 0), (2, 4), (18, 6)])?;
                if ec_type != 0 {
                    return Err(format!("unsupported extra channel type {ec_type}"));
                }
                let ec_depth = read_bit_depth(&mut reader)?;
                if ec_depth != depth {
                    return Err(format!(
                        "extra channel depth {ec_depth} disagrees with colour depth {depth}"
                    ));
                }
                let dim_shift = reader.read_u32([(0, 0), (3, 0), (4, 0), (1, 3)])?;
                if dim_shift != 0 {
                    return Err(format!("unsupported extra channel dim_shift {dim_shift}"));
                }
                let _ec_name = reader.read_name()?;
                let _alpha_associated = reader.read_bool()?;
            }
        }
        let _xyb_encoded = reader.read_bool()?;
        let (parsed_profile, parsed_want_icc) = read_colour_encoding(&mut reader)?;
        colour_profile = parsed_profile;
        want_icc = parsed_want_icc;
        if extra_fields {
            tone_mapping = read_tone_mapping(&mut reader)?;
        }
        let _extensions = reader.read_u64()?;
        depth
    };
    // CustomTransformData.
    let default_transform = reader.read_bool()?;
    if !default_transform {
        return Err("the codestream carries custom transform data".to_owned());
    }
    if want_icc {
        let (icc, next_reader) = read_icc_profile(reader)?;
        reader = next_reader;
        colour_profile = ColourProfile::Icc(icc);
    }
    // ZeroPadToByte() before FrameHeader: verify all skipped padding bits are 0.
    let rem = reader.position() % 8;
    if rem != 0 {
        let pad = reader.read_bits((8 - rem) as u32)?;
        if pad != 0 {
            return Err("non-zero padding bits before FrameHeader".to_owned());
        }
    }

    // FrameHeader.
    let mut group_size_shift = 1u32;
    let frame_all_default = reader.read_bool()?;
    if !frame_all_default {
        let _frame_type = reader.read_bits(2)?;
        let encoding = reader.read_bits(1)?;
        if encoding != 1 {
            return Err("the codestream is not Modular encoded".to_owned());
        }
        let _flags = reader.read_u64()?;
        let _do_ycbcr = reader.read_bool()?;
        let _upsampling = reader.read_u32([(1, 0), (2, 0), (4, 0), (8, 0)])?;
        for _ in 0..extra_channels {
            let _ec_upsampling = reader.read_u32([(1, 0), (2, 0), (4, 0), (8, 0)])?;
        }
        group_size_shift = reader.read_bits(2)?;
        let _passes = reader.read_u32([(1, 0), (2, 0), (3, 0), (4, 3)])?;
        let _have_crop = reader.read_bool()?;
        let _blending = reader.read_bits(2)?;
        for _ in 0..extra_channels {
            let _ec_blending = reader.read_bits(2)?;
        }
        let _is_last = reader.read_bool()?;
        let _name = reader.read_name()?;
        let rf_all_default = reader.read_bool()?;
        if !rf_all_default {
            let gab = reader.read_bool()?;
            if gab {
                return Err("unexpected Gaborish filter enabled in lossless frame".to_owned());
            }
            let epf_iters = reader.read_bits(2)?;
            if epf_iters != 0 {
                return Err("unexpected EPF enabled in lossless frame".to_owned());
            }
            let _rf_extensions = reader.read_u64()?;
        }
        let _extensions = reader.read_u64()?;
    }

    let group_dim = 128usize << group_size_shift;
    let xsize_groups = (width as usize).div_ceil(group_dim);
    let ysize_groups = (height as usize).div_ceil(group_dim);
    let num_groups = xsize_groups * ysize_groups;
    let xsize_blocks = (width as usize).div_ceil(8);
    let ysize_blocks = (height as usize).div_ceil(8);
    let num_dc_groups = xsize_blocks.div_ceil(group_dim) * ysize_blocks.div_ceil(group_dim);
    let toc_entries = if num_groups == 1 {
        1
    } else {
        1 + num_dc_groups + 1 + num_groups
    };

    // Table of contents.
    let permutated = reader.read_bool()?;
    if permutated {
        return Err("permuted TOC is not supported by test decoder".to_owned());
    }
    reader.skip_to_byte();
    let mut section_sizes = Vec::with_capacity(toc_entries);
    for _ in 0..toc_entries {
        section_sizes.push(reader.read_u32([(0, 10), (1024, 14), (17408, 22), (4211712, 30)])? as usize);
    }
    reader.skip_to_byte();
    let mut offset = reader.position() / 8;
    let mut section_slices = Vec::with_capacity(toc_entries);
    for &size in &section_sizes {
        let end = offset + size;
        if end > data.len() {
            return Err("the codestream is shorter than its table of contents".to_owned());
        }
        section_slices.push(&data[offset..end]);
        offset = end;
    }

    let channels = 3 + extra_channels;
    let mut planes = vec![vec![0u32; width as usize * height as usize]; channels];

    // Section 0 (LfGlobal).
    let mut lf_global = BitReader::new(section_slices[0]);
    let dc_quant_default = lf_global.read_bool()?;
    if !dc_quant_default {
        return Err("DequantMatrices::DecodeDC all_default must be true".to_owned());
    }
    let has_global_tree = lf_global.read_bool()?;
    if has_global_tree {
        return Err("global modular tree is not supported by test decoder".to_owned());
    }

    if num_groups == 1 {
        decode_modular_tile(
            lf_global,
            &mut planes,
            width as usize,
            0,
            0,
            width as usize,
            height as usize,
            bit_depth,
        )?;
    } else {
        let use_global_tree = lf_global.read_bool()?;
        if use_global_tree {
            return Err("the global modular header requested a global tree".to_owned());
        }
        let _default_wp = lf_global.read_bool()?;
        let transforms = lf_global.read_u32([(0, 0), (1, 0), (2, 4), (18, 8)])?;
        if transforms != 0 {
            return Err("the modular header carries transforms".to_owned());
        }
        let pass_group_base = 1 + num_dc_groups + 1;
        for gy in 0..ysize_groups {
            let y0 = gy * group_dim;
            let th = group_dim.min(height as usize - y0);
            for gx in 0..xsize_groups {
                let x0 = gx * group_dim;
                let tw = group_dim.min(width as usize - x0);
                let g = gy * xsize_groups + gx;
                decode_modular_tile(
                    BitReader::new(section_slices[pass_group_base + g]),
                    &mut planes,
                    width as usize,
                    x0,
                    y0,
                    tw,
                    th,
                    bit_depth,
                )?;
            }
        }
    }

    Ok(Picture {
        width: width as usize,
        height: height as usize,
        channels,
        bit_depth,
        planes,
        colour_profile,
        tone_mapping,
    })
}

/// Decodes one modular tile into `planes`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn decode_modular_tile(
    mut body: BitReader,
    planes: &mut [Vec<u32>],
    stride: usize,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    bit_depth: u32,
) -> Result<(), String> {
    let use_global_tree = body.read_bool()?;
    if use_global_tree {
        return Err("the modular tree is not local".to_owned());
    }
    let _default_wp = body.read_bool()?;
    let transforms = body.read_u32([(0, 0), (1, 0), (2, 4), (18, 8)])?;
    if transforms != 0 {
        return Err("the modular tree carries transforms".to_owned());
    }
    let body = read_tree(body)?;
    let mut coder = EntropyReader::new(body, 1)?;
    let modulus = 1i64 << bit_depth;
    for plane in planes.iter_mut() {
        let mut state = PredictorState::new(tw);
        for dy in 0..th {
            let row = (y0 + dy) * stride + x0;
            for dx in 0..tw {
                let residual = coder.read_value()?;
                let sample = (state.predict() + residual).rem_euclid(modulus) as u32;
                plane[row + dx] = sample;
                state.record(sample);
            }
        }
    }
    Ok(())
}

/// Reads the single leaf meta adaptive tree, giving the stream back positioned
/// after it.
#[cfg(test)]
fn read_tree(reader: BitReader) -> Result<BitReader, String> {
    let mut coder = EntropyReader::new(reader, 6)?;
    // The leaf marker, the predictor, the offset, the multiplier scale and the
    // multiplier shift.
    let _marker = coder.read_token()?;
    let _predictor = coder.read_token()?;
    let _offset = coder.read_token()?;
    let _scale = coder.read_token()?;
    let _shift = coder.read_token()?;
    Ok(coder.into_reader())
}

/// Reads the bit depth bundle.
#[cfg(test)]
fn read_bit_depth(reader: &mut BitReader) -> Result<u32, String> {
    if reader.read_bool()? {
        return Err("the codestream carries float samples".to_owned());
    }
    reader.read_u32([(8, 0), (10, 0), (12, 0), (1, 6)])
}

/// Reads a codestream wrapped in an ISO base media container.
#[cfg(test)]
fn decode_container(data: &[u8]) -> Result<Picture, String> {
    const CONTAINER_SIGNATURE: [u8; 8] = [0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', 0x20];
    if data.len() < 16 || data[..8] != CONTAINER_SIGNATURE {
        return Err("the data is not a JPEG XL codestream or container".to_owned());
    }
    let mut position = 8usize;
    while position + 8 <= data.len() {
        let size = u32::from_be_bytes([
            data[position],
            data[position + 1],
            data[position + 2],
            data[position + 3],
        ]) as usize;
        let kind = &data[position + 4..position + 8];
        if size < 8 || position + size > data.len() {
            break;
        }
        if kind == b"JXL " {
            return decode(&data[position + 8..position + size]);
        }
        position += size;
    }
    Err("the container holds no codestream".to_owned())
}

// ---------------------------------------------------------------------------
// Operation
// ---------------------------------------------------------------------------

/// One requested export.
#[derive(Debug, Clone)]
pub struct SequenceOptions {
    /// The picture source.
    pub source: PathBuf,
    /// The directory the frames are written into.
    pub output: PathBuf,
    /// The file name pattern; `%d` and `%0Nd` expand to the frame number.
    pub name: String,
    /// The first frame written.
    pub first_frame: u64,
    /// The last frame written, inclusive.
    pub last_frame: u64,
    /// The step between written frames.
    pub frame_step: u64,
    /// The bit depth, or zero to follow the source.
    pub bit_depth: u32,
    /// When set, the samples are quantised before coding.
    pub quality: Option<u32>,
    /// Requested CPU worker count (`0` = automatic multicore default; uncapped in YOLO mode).
    pub workers: usize,
    /// Lift software worker and memory caps for this export.
    pub yolo: bool,
    /// Colour profile mode (`"auto"` preserves source ICC/HDR/CICP, or an explicit preset).
    pub color_profile: String,
    /// Optional external `.icc`/`.icm` profile path to embed verbatim.
    pub icc_profile: Option<PathBuf>,
    /// Optional peak luminance target in nits (`None` = automatic for the selected transfer).
    pub intensity_target: Option<f32>,
}

/// One written frame.
struct WrittenFrame {
    index: u64,
    name: String,
    bytes: usize,
    checksum: u64,
}

/// One planned frame job dispatched to the multicore scheduler.
struct FrameJob {
    index: u64,
    name: String,
    path: PathBuf,
}

/// The result of an export.
pub struct SequenceReport {
    options: SequenceOptions,
    width: usize,
    height: usize,
    bit_depth: u32,
    workers: usize,
    yolo: bool,
    scheduler_engine: String,
    color_profile_label: String,
    color_source: String,
    colour_profile: ColourProfile,
    tone_mapping: ToneMapping,
    frames: Vec<WrittenFrame>,
    bytes: usize,
}

impl SequenceReport {
    fn to_json(&self) -> Value {
        let icc_bytes = match &self.colour_profile {
            ColourProfile::Icc(bytes) => bytes.len(),
            ColourProfile::Enumerated { .. } => 0,
        };
        let is_hdr = self.colour_profile.is_hdr_transfer()
            || self.tone_mapping.intensity_target > DEFAULT_SDR_INTENSITY_TARGET;
        json!({
            "operation": OPERATION_NAME,
            "source": self.options.source.display().to_string(),
            "output": self.options.output.display().to_string(),
            "name": self.options.name,
            "first_frame": self.options.first_frame,
            "last_frame": self.options.last_frame,
            "frame_step": self.options.frame_step,
            "width": self.width,
            "height": self.height,
            "bit_depth": self.bit_depth,
            "lossless": self.options.quality.is_none(),
            "quality": self.options.quality,
            "color_profile": self.color_profile_label,
            "color_source": self.color_source,
            "has_icc_profile": icc_bytes > 0,
            "icc_profile_bytes": icc_bytes,
            "primaries": self.colour_profile.primaries_label(),
            "transfer_function": self.colour_profile.transfer_label(),
            "intensity_target": self.tone_mapping.intensity_target,
            "hdr": is_hdr,
            "workers": self.workers,
            "requested_workers": self.options.workers,
            "yolo": self.yolo,
            "scheduler_engine": self.scheduler_engine,
            "frame_count": self.frames.len(),
            "bytes_written": self.bytes,
            "frames": self.frames.iter().map(|frame| json!({
                "index": frame.index,
                "name": frame.name,
                "bytes": frame.bytes,
                "checksum": format!("{:016x}", frame.checksum),
            })).collect::<Vec<_>>(),
        })
    }
}

/// Validates a user-supplied filename pattern so no frame can traverse or
/// escape the chosen output directory on POSIX or Windows.
pub fn validate_name_pattern(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{OPERATION_NAME}: name must not be empty"));
    }
    if trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains(':')
        || trimmed.contains('\0')
        || trimmed.chars().any(|ch| ch.is_control())
    {
        return Err(format!(
            "{OPERATION_NAME}: invalid name {raw:?}: filename pattern must stay inside the output directory without path separators, drive prefixes, or control characters"
        ));
    }
    if trimmed == "." || trimmed == ".." || trimmed.contains("..") {
        return Err(format!(
            "{OPERATION_NAME}: invalid name {raw:?}: path traversal is not allowed"
        ));
    }
    let mut components = Path::new(trimmed).components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(_)), None) => Ok(trimmed.to_owned()),
        _ => Err(format!(
            "{OPERATION_NAME}: invalid name {raw:?}: filename pattern must be a single file name inside the output directory"
        )),
    }
}

/// Validates and returns the expanded `.jxl` filename for one frame index.
fn safe_frame_filename(pattern: &str, index: u64) -> Result<String, String> {
    let base = expand_name(pattern, index);
    if base.is_empty()
        || base.contains('/')
        || base.contains('\\')
        || base.contains(':')
        || base.contains('\0')
        || base == "."
        || base == ".."
        || base.contains("..")
    {
        return Err(format!(
            "{OPERATION_NAME}: expanded name {base:?} escapes the output directory"
        ));
    }
    let file_name = format!("{base}.jxl");
    let path = Path::new(&file_name);
    let mut components = path.components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(part)), None) if part == OsStr::new(&file_name) => Ok(file_name),
        _ => Err(format!(
            "{OPERATION_NAME}: expanded name {file_name:?} is not a single file name inside the output directory"
        )),
    }
}

/// Resolves the compute topology and effective YOLO mode for this export.
fn resolve_export_topology(
    requested_workers: usize,
    yolo: bool,
    work_items: usize,
) -> (ComputeTopology, bool, usize) {
    let mut topology = disc_library::media_pipeline::active_topology(
        disc_library::overrides::accelerators_enabled(),
    );
    let effective_mode = disc_library::memory_budget::effective_config().mode;
    let effective_yolo = yolo
        || effective_mode.is_yolo()
        || topology.memory.policy == MemoryPolicy::Yolo;
    if effective_yolo {
        topology.memory.policy = MemoryPolicy::Yolo;
        topology.memory.resident_ceiling_bytes = u64::MAX;
    } else if matches!(
        effective_mode,
        disc_library::memory_budget::ResourceMode::Performance
    ) {
        topology.memory.policy = MemoryPolicy::Performance;
    }
    let resolved_workers = topology.resolve_workers(requested_workers, work_items);
    topology.default_workers = resolved_workers;
    (topology, effective_yolo, resolved_workers)
}

/// Expands a name pattern into a file name while preserving all UTF-8 Unicode
/// characters verbatim.
fn expand_name(pattern: &str, index: u64) -> String {
    let mut out = String::with_capacity(pattern.len() + 8);
    let bytes = pattern.as_bytes();
    let mut position = 0;
    while position < pattern.len() {
        if bytes[position] == b'%' && position + 1 < bytes.len() {
            let mut cursor = position + 1;
            let mut width = String::new();
            while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
                width.push(bytes[cursor] as char);
                cursor += 1;
            }
            if cursor < bytes.len() && bytes[cursor] == b'd' {
                let pad: usize = if width.is_empty() {
                    0
                } else {
                    width.parse().unwrap_or(0)
                };
                let number = index.to_string();
                out.push_str(&format!("{number:0>pad$}"));
                position = cursor + 1;
                continue;
            }
        }
        let ch = pattern[position..].chars().next().unwrap();
        out.push(ch);
        position += ch.len_utf8();
    }
    out
}

/// A checksum over the written bytes.
fn checksum(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Reads a required string field.
fn field_str<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
}

/// Reads an optional unsigned field. A panel choice control answers with
/// text and the command line and RPC answer with a number, so both spellings
/// are honoured.
fn field_u64(value: &Value, key: &str) -> Option<u64> {
    match value.get(key) {
        None | Some(Value::Null) => None,
        Some(Value::Number(number)) => number.as_u64(),
        Some(Value::String(text)) => text.trim().parse::<u64>().ok(),
        Some(_) => None,
    }
}

/// Strictly parses an optional unsigned integer field, rejecting invalid types
/// or negative values with a scoped error.
fn parse_optional_usize(value: &Value, key: &str) -> Result<usize, String> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(0),
        Some(Value::Number(number)) => {
            let n = number
                .as_u64()
                .ok_or_else(|| format!("{OPERATION_NAME}: {key} must be a non-negative integer"))?;
            usize::try_from(n)
                .map_err(|_| format!("{OPERATION_NAME}: {key} {n} exceeds platform limits"))
        }
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Ok(0);
            }
            let n = trimmed
                .parse::<u64>()
                .map_err(|_| format!("{OPERATION_NAME}: {key} must be a non-negative integer"))?;
            usize::try_from(n)
                .map_err(|_| format!("{OPERATION_NAME}: {key} {n} exceeds platform limits"))
        }
        Some(_) => Err(format!(
            "{OPERATION_NAME}: {key} must be a non-negative integer"
        )),
    }
}

/// Strictly parses an optional boolean field.
fn parse_optional_bool(value: &Value, key: &str) -> Result<bool, String> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(Value::String(text)) => match text.trim().to_ascii_lowercase().as_str() {
            "" | "false" => Ok(false),
            "true" => Ok(true),
            _ => Err(format!("{OPERATION_NAME}: {key} must be a boolean")),
        },
        Some(_) => Err(format!("{OPERATION_NAME}: {key} must be a boolean")),
    }
}

/// Strictly parses an optional positive `intensity_target` in nits (`0` or
/// absent selects the automatic target for the active transfer function).
fn parse_optional_intensity_target(value: &Value, key: &str) -> Result<Option<f32>, String> {
    let parsed: Option<f64> = match value.get(key) {
        None | Some(Value::Null) => None,
        Some(Value::Number(number)) => Some(
            number
                .as_f64()
                .ok_or_else(|| format!("{OPERATION_NAME}: {key} must be a finite number"))?,
        ),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(
                    trimmed
                        .parse::<f64>()
                        .map_err(|_| format!("{OPERATION_NAME}: {key} must be a finite number"))?,
                )
            }
        }
        Some(_) => {
            return Err(format!("{OPERATION_NAME}: {key} must be a finite number"));
        }
    };
    let Some(nits) = parsed else {
        return Ok(None);
    };
    if !nits.is_finite() || nits < 0.0 || nits > 65_504.0 {
        return Err(format!(
            "{OPERATION_NAME}: {key} {nits} must be between 0 and 65504 nits"
        ));
    }
    if nits == 0.0 {
        return Ok(None);
    }
    Ok(Some(nits as f32))
}

/// Validates a named colour profile value.
fn parse_color_profile_name(value: &Value) -> Result<String, String> {
    match value.get("color_profile") {
        None | Some(Value::Null) => Ok("auto".to_owned()),
        Some(Value::String(text)) => {
            let norm = text.trim().to_ascii_lowercase();
            if norm.is_empty() {
                return Ok("auto".to_owned());
            }
            if COLOR_PROFILES.contains(&norm.as_str()) {
                Ok(norm)
            } else {
                Err(format!(
                    "{OPERATION_NAME}: color_profile {text:?} is not one of {}",
                    COLOR_PROFILES.join(", ")
                ))
            }
        }
        Some(_) => Err(format!("{OPERATION_NAME}: color_profile must be a string")),
    }
}

/// Builds the options of one export from a request.
pub fn options_from_request(request: &Value) -> Result<SequenceOptions, String> {
    let source = field_str(request, "source")
        .ok_or_else(|| format!("{OPERATION_NAME}: needs a source"))?;
    let output = field_str(request, "output")
        .ok_or_else(|| format!("{OPERATION_NAME}: needs an output directory"))?;
    let name = match request.get("name") {
        None | Some(Value::Null) => "frame_%04d".to_owned(),
        Some(Value::String(raw)) => {
            if raw.is_empty() {
                "frame_%04d".to_owned()
            } else {
                validate_name_pattern(raw)?
            }
        }
        Some(_) => {
            return Err(format!("{OPERATION_NAME}: name must be a string"));
        }
    };
    let first_frame = field_u64(request, "first_frame").unwrap_or(0);
    let last_frame = field_u64(request, "last_frame");
    let frame_step = field_u64(request, "frame_step").unwrap_or(1);
    if frame_step == 0 {
        return Err(format!("{OPERATION_NAME}: the frame step must not be zero"));
    }
    let bit_depth = match field_u64(request, "bit_depth") {
        None | Some(0) => 0,
        Some(depth) => {
            if BIT_DEPTHS.contains(&(depth as u32)) {
                depth as u32
            } else {
                return Err(format!(
                    "{OPERATION_NAME}: the bit depth {depth} is not one of {}",
                    BIT_DEPTHS
                        .iter()
                        .map(u32::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
        }
    };
    let quality = match field_u64(request, "quality") {
        None | Some(0) => None,
        Some(quality) => {
            if (1..=100).contains(&quality) {
                Some(quality as u32)
            } else {
                return Err(format!(
                    "{OPERATION_NAME}: the quality {quality} is outside 1 to 100"
                ));
            }
        }
    };
    let workers = parse_optional_usize(request, "workers")?;
    let yolo = parse_optional_bool(request, "yolo")?;
    let color_profile = parse_color_profile_name(request)?;
    let icc_profile = match request.get("icc_profile") {
        None | Some(Value::Null) => None,
        Some(Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(PathBuf::from(trimmed))
            }
        }
        Some(_) => {
            return Err(format!("{OPERATION_NAME}: icc_profile must be a file path string"));
        }
    };
    let intensity_target = parse_optional_intensity_target(request, "intensity_target")?;
    Ok(SequenceOptions {
        source: PathBuf::from(source),
        output: PathBuf::from(output),
        name,
        first_frame,
        last_frame: last_frame.unwrap_or(u64::MAX),
        frame_step,
        bit_depth,
        quality,
        workers,
        yolo,
        color_profile,
        icc_profile,
        intensity_target,
    })
}

/// The quantisation step a quality selects.
fn quantisation_step(bit_depth: u32, quality: u32) -> u32 {
    let span = (1u32 << bit_depth).saturating_sub(1);
    1 + (span * (100 - quality)) / 400
}

/// Scales a sixteen bit sample to the requested bit depth.
fn scale_sample(sample: u16, bit_depth: u32) -> u32 {
    if bit_depth >= 16 {
        u32::from(sample)
    } else {
        let span = (1u32 << bit_depth) - 1;
        (u32::from(sample) * span + 32767) / 65535
    }
}

/// Resolves the output colour profile, descriptive label, provenance source,
/// and HDR/SDR tone mapping from explicit options and probed source metadata.
fn resolve_export_color(
    options: &SequenceOptions,
    header: &crate::footage::PrecisionHeader,
) -> Result<(ColourProfile, String, String, ToneMapping), String> {
    let (profile, label, source_kind, default_nits) = if let Some(ref icc_path) =
        options.icc_profile
    {
        let bytes = std::fs::read(icc_path).map_err(|error| {
            format!(
                "{OPERATION_NAME}: failed to read icc_profile {}: {error}",
                icc_path.display()
            )
        })?;
        validate_icc_profile(&bytes)?;
        (
            ColourProfile::Icc(bytes),
            "icc".to_owned(),
            "explicit_icc".to_owned(),
            DEFAULT_SDR_INTENSITY_TARGET,
        )
    } else if !options.color_profile.is_empty() && options.color_profile != "auto" {
        let (profile, default_nits) = ColourProfile::from_name(&options.color_profile)
            .ok_or_else(|| {
                format!(
                    "{OPERATION_NAME}: color_profile {:?} is not one of {}",
                    options.color_profile,
                    COLOR_PROFILES.join(", ")
                )
            })?;
        (
            profile,
            options.color_profile.clone(),
            "explicit_profile".to_owned(),
            default_nits,
        )
    } else if let Some(ref source_icc) = header.icc_profile {
        validate_icc_profile(source_icc)?;
        (
            ColourProfile::Icc(source_icc.clone()),
            "icc".to_owned(),
            "source_icc".to_owned(),
            DEFAULT_SDR_INTENSITY_TARGET,
        )
    } else if header.color_explicit {
        let (profile, label, default_nits) = ColourProfile::from_cicp(header.color);
        (
            profile,
            label.to_owned(),
            "source_cicp".to_owned(),
            default_nits,
        )
    } else {
        (
            ColourProfile::srgb(),
            "srgb".to_owned(),
            "default_srgb".to_owned(),
            DEFAULT_SDR_INTENSITY_TARGET,
        )
    };

    let target_nits = options.intensity_target.unwrap_or(default_nits);
    if !target_nits.is_finite() || target_nits <= 0.0 || target_nits > 65_504.0 {
        return Err(format!(
            "{OPERATION_NAME}: intensity_target {target_nits} must be in (0, 65504] nits"
        ));
    }
    let _ = f32_to_f16(target_nits)?;
    let tone_mapping = ToneMapping::with_intensity_target(target_nits);
    Ok((profile, label, source_kind, tone_mapping))
}

/// Writes the frames of one source across the product's multicore scheduler
/// with deterministic output order.
pub fn export(options: &SequenceOptions) -> Result<SequenceReport, String> {
    let validated_name = validate_name_pattern(&options.name)?;
    if options.frame_step == 0 {
        return Err(format!("{OPERATION_NAME}: the frame step must not be zero"));
    }

    let reader = crate::footage::PrecisionVideoReader::open(&options.source, 4)
        .map_err(|error| format!("{}: {error}", options.source.display()))?;
    let header = reader.header();
    let width = header.width;
    let height = header.height;
    let frame_count = header.frame_count;
    let header_bit_depth = header.bit_depth;
    let source_alpha = header.has_alpha;
    if width == 0 || height == 0 || frame_count == 0 {
        return Err(format!("{}: the source carries no picture", options.source.display()));
    }
    let (colour_profile, color_profile_label, color_source, tone_mapping) =
        resolve_export_color(options, header)?;
    let bit_depth = if options.bit_depth == 0 {
        match header_bit_depth {
            8 | 10 | 12 | 16 => u32::from(header_bit_depth),
            other => other.max(8) as u32,
        }
    } else {
        options.bit_depth
    };
    let bit_depth = BIT_DEPTHS
        .iter()
        .copied()
        .find(|depth| *depth >= bit_depth)
        .unwrap_or(16);
    let channels = if source_alpha { 4 } else { 3 };
    let last_frame = if options.last_frame == u64::MAX {
        frame_count.saturating_sub(1) as u64
    } else {
        options.last_frame.min(frame_count.saturating_sub(1) as u64)
    };
    if options.first_frame > last_frame {
        return Err(format!(
            "{OPERATION_NAME}: the frame range {} to {} is empty",
            options.first_frame, last_frame
        ));
    }

    // Build and validate every output path before creating the directory or
    // writing any file.
    let mut jobs = Vec::new();
    let mut seen_names = HashSet::new();
    let mut index = options.first_frame;
    while index <= last_frame {
        let file_name = safe_frame_filename(&validated_name, index)?;
        if !seen_names.insert(file_name.clone()) {
            return Err(format!(
                "{OPERATION_NAME}: name pattern {:?} collides on {file_name:?}; include a frame placeholder such as %04d",
                options.name
            ));
        }
        let path = options.output.join(&file_name);
        jobs.push(FrameJob {
            index,
            name: file_name,
            path,
        });
        match index.checked_add(options.frame_step) {
            Some(next) => index = next,
            None => break,
        }
    }

    std::fs::create_dir_all(&options.output)
        .map_err(|error| format!("{}: {error}", options.output.display()))?;

    let quantisation = options
        .quality
        .map(|quality| quantisation_step(bit_depth, quality));
    let coding = CodingOptions {
        bit_depth,
        quantisation_step: quantisation.unwrap_or(1),
        colour_profile: colour_profile.clone(),
        tone_mapping,
    };

    let (topology, effective_yolo, _resolved_workers) =
        resolve_export_topology(options.workers, options.yolo, jobs.len());
    let reader_pool: Mutex<Vec<crate::footage::PrecisionVideoReader>> = Mutex::new(vec![reader]);
    let source_path = &options.source;

    let (outcomes, receipt) = parallel_map_scheduled(
        &topology,
        "jpeg-xl-sequence-export",
        options.workers,
        &jobs,
        |job| -> Result<WrittenFrame, String> {
            let mut local_reader = {
                let mut guard = reader_pool.lock().unwrap_or_else(|e| e.into_inner());
                guard.pop()
            };
            if local_reader.is_none() {
                local_reader = Some(
                    crate::footage::PrecisionVideoReader::open(source_path, 4)
                        .map_err(|error| format!("{}: {error}", source_path.display()))?,
                );
            }
            let mut active_reader = local_reader.unwrap();
            let frame_result = active_reader
                .load_frame(job.index as usize)
                .map_err(|error| format!("frame {}: {error}", job.index));
            {
                let mut guard = reader_pool.lock().unwrap_or_else(|e| e.into_inner());
                guard.push(active_reader);
            }
            let frame = frame_result?;
            let picture = match &frame {
                crate::footage::PrecisionFrame::Rgb16(picture) => picture.clone(),
                crate::footage::PrecisionFrame::Yuv(picture) => picture.to_picture16(),
            };
            let picture = build_picture(&picture, source_alpha, channels, bit_depth, quantisation);
            let encoded = encode(&picture, &coding)?;
            std::fs::write(&job.path, &encoded)
                .map_err(|error| format!("{}: {error}", job.path.display()))?;
            Ok(WrittenFrame {
                index: job.index,
                name: job.name.clone(),
                bytes: encoded.len(),
                checksum: checksum(&encoded),
            })
        },
    );

    let mut frames = Vec::with_capacity(outcomes.len());
    let mut bytes = 0usize;
    for outcome in outcomes {
        let written = outcome?;
        bytes += written.bytes;
        frames.push(written);
    }

    Ok(SequenceReport {
        options: SequenceOptions {
            name: validated_name,
            last_frame,
            ..Clone::clone(options)
        },
        width,
        height,
        bit_depth,
        workers: receipt.threads.max(1),
        yolo: effective_yolo,
        scheduler_engine: receipt.engine,
        color_profile_label,
        color_source,
        colour_profile,
        tone_mapping,
        frames,
        bytes,
    })
}

/// Builds the picture the coder carries from a decoded frame.
fn build_picture(
    picture: &disc_library::time_remap::Picture,
    source_alpha: bool,
    channels: usize,
    bit_depth: u32,
    quantisation: Option<u32>,
) -> Picture {
    let width = picture.width() as usize;
    let height = picture.height() as usize;
    let pixels = picture.pixels();
    let alpha = if source_alpha { picture.alpha() } else { None };
    let mut samples = vec![0u32; width * height * channels];
    for (index, colour) in pixels.iter().enumerate() {
        let base = index * channels;
        samples[base] = scale_sample(colour.r, bit_depth);
        samples[base + 1] = scale_sample(colour.g, bit_depth);
        samples[base + 2] = scale_sample(colour.b, bit_depth);
        if channels == 4 {
            let value = alpha.map_or(0xffff, |plane| plane[index]);
            samples[base + 3] = scale_sample(value, bit_depth);
        }
    }
    if let Some(step) = quantisation {
        if step > 1 {
            for sample in samples.iter_mut() {
                let span = (1u32 << bit_depth) - 1;
                let quantised = (*sample / step) * step + step / 2;
                *sample = quantised.min(span);
            }
        }
    }
    Picture::from_interleaved(width, height, bit_depth, channels, &samples)
}

/// Runs the operation.
pub fn operation(request: &Value) -> Result<Value, String> {
    let options = options_from_request(request)?;
    export(&options).map(|report| report.to_json())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A residual survives the round trip through its packed token.
    #[test]
    fn signed_tokens_round_trip() {
        for value in [-70000i64, -65535, -1024, -1, 0, 1, 1023, 65535, 70000] {
            let token = pack_signed(value);
            assert_eq!(
                unpack_signed(token) as i64,
                value,
                "the residual {value} did not survive its token"
            );
        }
    }

    /// BitWriter::position tracks the bits written and the byte padding.
    #[test]
    fn bit_writer_position_tracks_written_bits() {
        let mut writer = BitWriter::new();
        assert_eq!(writer.position(), 0);
        writer.write_bits(0b1, 1);
        assert_eq!(writer.position(), 1);
        writer.write_bits(0b101, 3);
        assert_eq!(writer.position(), 4);
        writer.write_bits(0xff, 8);
        assert_eq!(writer.position(), 12);
        writer.pad_to_byte();
        assert_eq!(writer.position(), 16);
        let bytes = writer.into_bytes();
        assert_eq!(bytes.len(), 2);
    }

    /// A lossless RGB picture decodes back to exactly the samples it carried.
    #[test]
    fn lossless_round_trip_reconstructs_the_picture() {
        let width = 8usize;
        let height = 5usize;
        let bit_depth = 8u32;
        let channels = 3usize;
        let span = 1u32 << bit_depth;
        let samples: Vec<u32> = (0..width * height * channels)
            .map(|index| (index as u32 * 37 + 11) % span)
            .collect();
        let picture = Picture::from_interleaved(width, height, bit_depth, channels, &samples);
        let options = CodingOptions::lossless(bit_depth);
        let encoded = encode(&picture, &options).expect("the picture encodes");
        let decoded = decode(&encoded).expect("the codestream decodes");
        assert_eq!(decoded.width, width);
        assert_eq!(decoded.height, height);
        assert_eq!(decoded.channels, channels);
        assert_eq!(decoded.bit_depth, bit_depth);
        assert_eq!(decoded.to_interleaved(), samples);
        // The accessor reads the same sample the planar storage holds.
        assert_eq!(
            decoded.sample(0, 3, 2),
            samples[(2 * width + 3) * channels]
        );
    }

    /// A picture with an alpha plane round trips at a deeper bit depth.
    #[test]
    fn lossless_round_trip_carries_an_alpha_plane() {
        let width = 6usize;
        let height = 6usize;
        let bit_depth = 12u32;
        let channels = 4usize;
        let span = 1u32 << bit_depth;
        let samples: Vec<u32> = (0..width * height * channels)
            .map(|index| (index as u32 * 977 + 5) % span)
            .collect();
        let picture = Picture::from_interleaved(width, height, bit_depth, channels, &samples);
        let options = CodingOptions::lossless(bit_depth);
        let encoded = encode(&picture, &options).expect("the picture encodes");
        let decoded = decode(&encoded).expect("the codestream decodes");
        assert_eq!(decoded.channels, channels);
        assert_eq!(decoded.bit_depth, bit_depth);
        assert_eq!(decoded.to_interleaved(), samples);
    }

    /// A sixteen bit picture round trips as well.
    #[test]
    fn lossless_round_trip_at_sixteen_bits() {
        let width = 5usize;
        let height = 4usize;
        let bit_depth = 16u32;
        let channels = 3usize;
        let span = 1u32 << bit_depth;
        let samples: Vec<u32> = (0..width * height * channels)
            .map(|index| (index as u32 * 4093 + 7) % span)
            .collect();
        let picture = Picture::from_interleaved(width, height, bit_depth, channels, &samples);
        let options = CodingOptions::lossless(bit_depth);
        let encoded = encode(&picture, &options).expect("the picture encodes");
        let decoded = decode(&encoded).expect("the codestream decodes");
        assert_eq!(decoded.bit_depth, bit_depth);
        assert_eq!(decoded.to_interleaved(), samples);
    }

    /// A codestream wrapped in an ISO base media container decodes back.
    #[test]
    fn a_container_wrapped_codestream_decodes() {
        let width = 4usize;
        let height = 3usize;
        let bit_depth = 8u32;
        let channels = 3usize;
        let samples: Vec<u32> = (0..width * height * channels)
            .map(|index| (index as u32 * 53 + 3) % 256)
            .collect();
        let picture = Picture::from_interleaved(width, height, bit_depth, channels, &samples);
        let options = CodingOptions::lossless(bit_depth);
        let codestream = encode(&picture, &options).expect("the picture encodes");
        // Wrap the codestream in the container signature and one JXL box.
        let mut container = vec![0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', 0x20];
        let box_size = (8 + codestream.len()) as u32;
        container.extend_from_slice(&box_size.to_be_bytes());
        container.extend_from_slice(b"JXL ");
        container.extend_from_slice(&codestream);
        let decoded = decode(&container).expect("the container decodes");
        assert_eq!(decoded.to_interleaved(), samples);
    }

    // -----------------------------------------------------------------------
    // Independent ISO/IEC 18181-1 codestream verifier (does not call
    // `jpegxl::decode`, `BitReader`, `PrefixCode`, `EntropyReader`, or
    // `PredictorState`). Directly validates every normative bitstream rule
    // checked by reference decoders (including byte alignment before
    // FrameHeader, LoopFilter disabled for lossless, ExtraChannelInfo depth,
    // DequantMatrices::DecodeDC all_default=1, GlobalModular has_tree, and
    // RFC 7932 bit-reversed canonical Huffman table decoding).
    // -----------------------------------------------------------------------

    struct SpecBitCursor<'a> {
        bytes: &'a [u8],
        bit_pos: usize,
    }

    impl<'a> SpecBitCursor<'a> {
        fn new(bytes: &'a [u8]) -> Self {
            Self { bytes, bit_pos: 0 }
        }

        fn read(&mut self, n: u32) -> Result<u64, String> {
            let mut out = 0u64;
            for i in 0..n {
                let idx = self.bit_pos + i as usize;
                let b = *self
                    .bytes
                    .get(idx / 8)
                    .ok_or_else(|| format!("unexpected EOF at bit {idx}"))?;
                out |= u64::from((b >> (idx % 8)) & 1) << i;
            }
            self.bit_pos += n as usize;
            Ok(out)
        }

        fn peek(&self, n: u32) -> u32 {
            let mut out = 0u32;
            for i in 0..n {
                let idx = self.bit_pos + i as usize;
                let b = self.bytes.get(idx / 8).copied().unwrap_or(0);
                out |= u32::from((b >> (idx % 8)) & 1) << i;
            }
            out
        }

        fn consume(&mut self, n: usize) -> Result<(), String> {
            let next = self.bit_pos + n;
            if next > self.bytes.len() * 8 {
                return Err(format!("consumed past EOF at bit {next}"));
            }
            self.bit_pos = next;
            Ok(())
        }

        fn zero_pad_to_byte(&mut self) -> Result<(), String> {
            let rem = self.bit_pos % 8;
            if rem != 0 {
                let pad = self.read((8 - rem) as u32)?;
                if pad != 0 {
                    return Err(format!("non-zero ZeroPadToByte bits: {pad:#x}"));
                }
            }
            Ok(())
        }

        fn u32_dist(&mut self, dist: [(u32, u32); 4]) -> Result<u32, String> {
            let sel = self.read(2)? as usize;
            let (base, bits) = dist[sel];
            let extra = if bits > 0 { self.read(bits)? as u32 } else { 0 };
            Ok(base + extra)
        }

        fn u64_val(&mut self) -> Result<u64, String> {
            match self.read(2)? {
                0 => Ok(0),
                1 => Ok(self.read(4)? + 1),
                2 => Ok(self.read(8)? + 17),
                _ => {
                    let mut v = self.read(12)?;
                    let mut shift = 12u32;
                    while self.read(1)? == 1 {
                        if shift == 60 {
                            v |= self.read(4)? << shift;
                            break;
                        }
                        v |= self.read(8)? << shift;
                        shift += 8;
                    }
                    Ok(v)
                }
            }
        }

        fn varlen_u16(&mut self) -> Result<usize, String> {
            if self.read(1)? == 0 {
                return Ok(0);
            }
            let nbits = self.read(4)? as u32;
            if nbits == 0 {
                Ok(1)
            } else {
                Ok((self.read(nbits)? as usize) + (1usize << nbits))
            }
        }
    }

    /// Reverses the low `len` bits of `v`, matching Brotli/ISO 18181-1 Huffman lookup.
    fn reverse_bits(mut v: u32, len: u8) -> usize {
        let mut r = 0u32;
        for _ in 0..len {
            r = (r << 1) | (v & 1);
            v >>= 1;
        }
        r as usize
    }

    fn build_brotli_huff_table(lengths: &[u8], max_bits: u8) -> Result<Vec<(u16, u8)>, String> {
        let size = 1usize << max_bits;
        let mut table = vec![(u16::MAX, 0u8); size];
        let mut bl_count = [0u32; 16];
        let mut used = 0usize;
        let mut single_sym = 0u16;
        for (sym, &len) in lengths.iter().enumerate() {
            if len > max_bits {
                return Err(format!("huffman length {len} exceeds {max_bits}"));
            }
            if len > 0 {
                bl_count[len as usize] += 1;
                used += 1;
                single_sym = sym as u16;
            }
        }
        if used == 0 {
            return Err("empty huffman code".to_owned());
        }
        if used == 1 {
            table.fill((single_sym, 0));
            return Ok(table);
        }
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..=max_bits as usize {
            code = (code + bl_count[bits - 1]) << 1;
            next_code[bits] = code;
        }
        for (sym, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let c = next_code[len as usize];
            next_code[len as usize] += 1;
            let rev = reverse_bits(c, len);
            let step = 1usize << len;
            let mut slot = rev;
            while slot < size {
                table[slot] = (sym as u16, len);
                slot += step;
            }
        }
        if table.iter().any(|&(s, _)| s == u16::MAX) {
            return Err("incomplete huffman table".to_owned());
        }
        Ok(table)
    }

    struct SpecEntropyStream {
        split_exponent: u32,
        msb: u32,
        lsb: u32,
        alphabet_size: usize,
        table: Vec<(u16, u8)>,
    }

    impl SpecEntropyStream {
        fn parse(cur: &mut SpecBitCursor, num_contexts: usize) -> Result<Self, String> {
            let lz77_enabled = cur.read(1)? != 0;
            if lz77_enabled {
                return Err("unexpected LZ77 enabled".to_owned());
            }
            if num_contexts > 1 {
                let is_simple = cur.read(1)? != 0;
                if !is_simple {
                    return Err("expected simple context map".to_owned());
                }
                let bits_per_entry = cur.read(2)? as u32;
                for _ in 0..num_contexts {
                    if bits_per_entry > 0 {
                        let _ = cur.read(bits_per_entry)?;
                    }
                }
            }
            let use_prefix = cur.read(1)? != 0;
            if !use_prefix {
                return Err("expected prefix coding".to_owned());
            }
            // log_alpha_size == PREFIX_MAX_BITS == 15 -> CeilLog2Nonzero(16) == 4 bits.
            let split_exponent = cur.read(4)? as u32;
            let mut msb = 0u32;
            let mut lsb = 0u32;
            if split_exponent != 15 {
                let msb_bits = (split_exponent + 1).next_power_of_two().trailing_zeros();
                msb = cur.read(msb_bits)? as u32;
                let lsb_bits = (split_exponent - msb + 1)
                    .next_power_of_two()
                    .trailing_zeros();
                lsb = cur.read(lsb_bits)? as u32;
            }
            let alphabet_size = cur.varlen_u16()? + 1;
            let table = if alphabet_size == 1 {
                vec![(0u16, 0u8); 1 << 15]
            } else {
                let hskip = cur.read(2)? as usize;
                if hskip == 1 {
                    return Err("unexpected simple prefix code".to_owned());
                }
                // Static RFC 7932 code-length-code-length table (4-bit LSB peek).
                const CL_ORDER: [usize; 18] =
                    [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
                const STATIC_HUFF: [(u8, u8); 16] = [
                    (2, 0), (2, 4), (2, 3), (3, 2), (2, 0), (2, 4), (2, 3), (4, 1),
                    (2, 0), (2, 4), (2, 3), (3, 2), (2, 0), (2, 4), (2, 3), (4, 5),
                ];
                let mut clcl = [0u8; 18];
                let mut space = 32i32;
                for &idx in CL_ORDER.iter().skip(hskip) {
                    if space <= 0 {
                        break;
                    }
                    let (bits, val) = STATIC_HUFF[cur.peek(4) as usize];
                    cur.consume(bits as usize)?;
                    clcl[idx] = val;
                    if val != 0 {
                        space -= 32 >> val;
                    }
                }
                if space != 0 {
                    return Err(format!("CLCL Kraft sum incomplete: space={space}"));
                }
                let cl_table = build_brotli_huff_table(&clcl, 5)?;
                let mut code_lengths = vec![0u8; alphabet_size];
                let mut sym = 0usize;
                let mut rem_space = 32768i32;
                while sym < alphabet_size && rem_space > 0 {
                    let (val, bits) = cl_table[cur.peek(5) as usize];
                    cur.consume(bits as usize)?;
                    if val >= 16 {
                        return Err(format!("unexpected repeat code {val}"));
                    }
                    code_lengths[sym] = val as u8;
                    sym += 1;
                    if val != 0 {
                        rem_space -= 32768 >> val;
                    }
                }
                if rem_space != 0 {
                    return Err(format!("histogram Kraft sum incomplete: rem={rem_space}"));
                }
                build_brotli_huff_table(&code_lengths, 15)?
            };
            Ok(Self {
                split_exponent,
                msb,
                lsb,
                alphabet_size,
                table,
            })
        }

        fn read_hybrid_uint(&self, cur: &mut SpecBitCursor) -> Result<u32, String> {
            let token = if self.alphabet_size == 1 {
                0u32
            } else {
                let (sym, bits) = self.table[cur.peek(15) as usize];
                cur.consume(bits as usize)?;
                u32::from(sym)
            };
            let split_token = 1u32 << self.split_exponent;
            if token < split_token {
                return Ok(token);
            }
            let nbits = self.split_exponent - (self.msb + self.lsb)
                + ((token - split_token) >> (self.msb + self.lsb));
            let low = token & ((1u32 << self.lsb) - 1);
            let shifted = token >> self.lsb;
            let extra = cur.read(nbits)? as u32;
            let hi = (1u32 << self.msb) | (shifted & ((1u32 << self.msb) - 1));
            Ok((((hi << nbits) | extra) << self.lsb) | low)
        }
    }

    struct SpecVerifiedFrame {
        width: usize,
        height: usize,
        bit_depth: u32,
        channels: usize,
        planes: Vec<Vec<u32>>,
        colour_profile: ColourProfile,
        tone_mapping: ToneMapping,
    }

    fn spec_read_enum(cur: &mut SpecBitCursor) -> Result<u32, String> {
        cur.u32_dist([(0, 0), (1, 0), (2, 4), (18, 6)])
    }

    fn spec_read_custom_xy(cur: &mut SpecBitCursor) -> Result<(i32, i32), String> {
        const DIST: [(u32, u32); 4] = [
            (0, 19),
            (524_288, 19),
            (1_048_576, 20),
            (2_097_152, 21),
        ];
        let ux = cur.u32_dist(DIST)?;
        let uy = cur.u32_dist(DIST)?;
        let unpack = |v: u32| -> i32 { ((v >> 1) as i32) ^ -((v & 1) as i32) };
        Ok((unpack(ux), unpack(uy)))
    }

    fn spec_f16_to_f32(bits: u16) -> Result<f32, String> {
        let sign = if (bits & 0x8000) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (bits >> 10) & 0x1f;
        let mant = bits & 0x03ff;
        if exp == 31 {
            return Err("F16 NaN or Inf".to_owned());
        }
        if exp == 0 {
            Ok(sign * (f32::from(mant) / 16_777_216.0))
        } else {
            Ok(sign * 2.0f32.powi(i32::from(exp) - 15) * (1.0 + f32::from(mant) / 1024.0))
        }
    }

    fn spec_decode_varint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
        let mut v = 0u64;
        for i in 0..10 {
            let b = *buf.get(*pos).ok_or_else(|| "truncated varint".to_owned())?;
            *pos += 1;
            if i == 9 {
                if (b & 0xfe) != 0 {
                    return Err("varint overflow".to_owned());
                }
                v |= u64::from(b & 1) << 63;
                return Ok(v);
            }
            v |= u64::from(b & 0x7f) << (7 * i);
            if (b & 0x80) == 0 {
                return Ok(v);
            }
        }
        Err("varint too long".to_owned())
    }

    fn spec_unpredict_icc(enc: &[u8]) -> Result<Vec<u8>, String> {
        let mut pos = 0usize;
        let osize = spec_decode_varint(enc, &mut pos)? as usize;
        let csize = spec_decode_varint(enc, &mut pos)? as usize;
        let cend = pos
            .checked_add(csize)
            .filter(|&e| e <= enc.len())
            .ok_or_else(|| "ICC commands OOB".to_owned())?;
        let mut cpos = pos;
        let mut dpos = cend;
        let mut out = Vec::with_capacity(osize);
        let mut hdr = [0u8; 128];
        hdr[0..4].copy_from_slice(&(osize as u32).to_be_bytes());
        hdr[8] = 4;
        hdr[12..16].copy_from_slice(b"mntr");
        hdr[16..20].copy_from_slice(b"RGB ");
        hdr[20..24].copy_from_slice(b"XYZ ");
        hdr[36..40].copy_from_slice(b"acsp");
        hdr[70] = 246;
        hdr[71] = 214;
        hdr[73] = 1;
        hdr[78] = 211;
        hdr[79] = 45;
        for i in 0..=128 {
            if out.len() == osize {
                if cpos != cend || dpos != enc.len() {
                    return Err("unconsumed ICC stream".to_owned());
                }
                return Ok(out);
            }
            if i == 128 {
                break;
            }
            if i == 8 && out.len() >= 8 {
                hdr[80..84].copy_from_slice(&out[4..8]);
            }
            if i == 41 && out.len() >= 41 {
                if out[40] == b'A' {
                    hdr[41..44].copy_from_slice(b"PPL");
                }
                if out[40] == b'M' {
                    hdr[41..44].copy_from_slice(b"SFT");
                }
            }
            if i == 42 && out.len() >= 42 {
                if out[40] == b'S' && out[41] == b'G' {
                    hdr[42..44].copy_from_slice(b"I ");
                }
                if out[40] == b'S' && out[41] == b'U' {
                    hdr[42..44].copy_from_slice(b"NW");
                }
            }
            let d = *enc.get(dpos).ok_or_else(|| "ICC header truncated".to_owned())?;
            dpos += 1;
            out.push(d.wrapping_add(hdr[i]));
        }
        let numtags = spec_decode_varint(&enc[..cend], &mut cpos)?;
        if numtags != 0 {
            return Err("unexpected nonzero ICC numtags".to_owned());
        }
        while cpos < cend {
            let cmd = enc[cpos];
            cpos += 1;
            if cmd != 1 {
                return Err(format!("unexpected ICC command {cmd}"));
            }
            let n = spec_decode_varint(&enc[..cend], &mut cpos)? as usize;
            let end = dpos
                .checked_add(n)
                .filter(|&e| e <= enc.len())
                .ok_or_else(|| "ICC insert OOB".to_owned())?;
            out.extend_from_slice(&enc[dpos..end]);
            dpos = end;
        }
        if dpos != enc.len() || out.len() != osize {
            return Err("ICC output size mismatch".to_owned());
        }
        Ok(out)
    }

    fn spec_verify_codestream(bytes: &[u8]) -> Result<SpecVerifiedFrame, String> {
        if bytes.len() < 2 || bytes[0] != 0xFF || bytes[1] != 0x0A {
            return Err("missing JPEG XL codestream signature FF 0A".to_owned());
        }
        let mut cur = SpecBitCursor::new(bytes);
        cur.consume(16)?;

        // SizeHeader
        let small = cur.read(1)? != 0;
        let height = if small {
            ((cur.read(5)? as u32) + 1) * 8
        } else {
            cur.u32_dist([(1, 9), (1, 13), (1, 18), (1, 30)])?
        } as usize;
        let ratio = cur.read(3)? as u32;
        if ratio != 0 {
            return Err(format!("unexpected aspect ratio selector {ratio}"));
        }
        let width = if small {
            ((cur.read(5)? as u32) + 1) * 8
        } else {
            cur.u32_dist([(1, 9), (1, 13), (1, 18), (1, 30)])?
        } as usize;

        // ImageMetadata
        let im_all_default = cur.read(1)? != 0;
        if im_all_default {
            return Err("unexpected all_default ImageMetadata".to_owned());
        }
        let extra_fields = cur.read(1)? != 0;
        if extra_fields {
            let _orientation = cur.read(3)?;
            if cur.read(1)? != 0 || cur.read(1)? != 0 || cur.read(1)? != 0 {
                return Err("unexpected intrinsic_size/preview/animation in extra_fields".to_owned());
            }
        }
        let fp = cur.read(1)? != 0;
        if fp {
            return Err("unexpected floating point samples".to_owned());
        }
        let bit_depth = cur.u32_dist([(8, 0), (10, 0), (12, 0), (1, 6)])?;
        let mod16_ok = cur.read(1)? != 0;
        if bit_depth > 12 && mod16_ok {
            return Err("modular_16bit_sufficient must be false for >12-bit".to_owned());
        }
        let num_extra = cur.u32_dist([(0, 0), (1, 0), (2, 4), (1, 12)])? as usize;
        for _ in 0..num_extra {
            let d_alpha = cur.read(1)? != 0;
            if d_alpha {
                if bit_depth != 8 {
                    return Err(format!(
                        "d_alpha=true declares 8-bit alpha for {bit_depth}-bit image"
                    ));
                }
            } else {
                let ec_type = cur.u32_dist([(0, 0), (1, 0), (2, 4), (18, 6)])?;
                if ec_type != 0 {
                    return Err(format!("expected alpha extra channel (0), got {ec_type}"));
                }
                let ec_fp = cur.read(1)? != 0;
                if ec_fp {
                    return Err("unexpected float alpha".to_owned());
                }
                let ec_bits = cur.u32_dist([(8, 0), (10, 0), (12, 0), (1, 6)])?;
                if ec_bits != bit_depth {
                    return Err(format!(
                        "alpha bit_depth {ec_bits} != colour bit_depth {bit_depth}"
                    ));
                }
                let dim_shift = cur.u32_dist([(0, 0), (3, 0), (4, 0), (1, 3)])?;
                if dim_shift != 0 {
                    return Err(format!("unexpected dim_shift {dim_shift}"));
                }
                let name_len = cur.u32_dist([(0, 0), (0, 4), (16, 5), (48, 10)])?;
                cur.consume(name_len as usize * 8)?;
                let _alpha_associated = cur.read(1)?;
            }
        }
        let xyb_encoded = cur.read(1)? != 0;
        if xyb_encoded {
            return Err("expected original RGB (xyb_encoded=false)".to_owned());
        }
        let ce_all_default = cur.read(1)? != 0;
        let mut want_icc = false;
        let mut colour_profile = if ce_all_default {
            ColourProfile::srgb()
        } else {
            want_icc = cur.read(1)? != 0;
            let cs = spec_read_enum(&mut cur)?;
            if cs != 0 {
                return Err(format!("expected RGB colour_space (0), got {cs}"));
            }
            if want_icc {
                ColourProfile::Icc(Vec::new())
            } else {
                let white_point = match spec_read_enum(&mut cur)? {
                    1 => WhitePoint::D65,
                    2 => {
                        let (x, y) = spec_read_custom_xy(&mut cur)?;
                        WhitePoint::Custom { x, y }
                    }
                    10 => WhitePoint::E,
                    11 => WhitePoint::Dci,
                    other => return Err(format!("unexpected white_point {other}")),
                };
                let primaries = match spec_read_enum(&mut cur)? {
                    1 => Primaries::Srgb,
                    2 => Primaries::Custom {
                        red: spec_read_custom_xy(&mut cur)?,
                        green: spec_read_custom_xy(&mut cur)?,
                        blue: spec_read_custom_xy(&mut cur)?,
                    },
                    9 => Primaries::Bt2100,
                    11 => Primaries::P3,
                    other => return Err(format!("unexpected primaries {other}")),
                };
                let transfer = if cur.read(1)? != 0 {
                    TransferFunction::Gamma(cur.read(24)? as u32)
                } else {
                    match spec_read_enum(&mut cur)? {
                        1 => TransferFunction::Bt709,
                        8 => TransferFunction::Linear,
                        13 => TransferFunction::Srgb,
                        16 => TransferFunction::Pq,
                        17 => TransferFunction::Dci,
                        18 => TransferFunction::Hlg,
                        other => return Err(format!("unexpected transfer_function {other}")),
                    }
                };
                let rendering_intent = match spec_read_enum(&mut cur)? {
                    0 => RenderingIntent::Perceptual,
                    1 => RenderingIntent::Relative,
                    2 => RenderingIntent::Saturation,
                    3 => RenderingIntent::Absolute,
                    other => return Err(format!("unexpected rendering_intent {other}")),
                };
                ColourProfile::Enumerated {
                    white_point,
                    primaries,
                    transfer,
                    rendering_intent,
                }
            }
        };
        let tone_mapping = if extra_fields {
            if cur.read(1)? != 0 {
                ToneMapping::sdr_default()
            } else {
                let intensity_target = spec_f16_to_f32(cur.read(16)? as u16)?;
                let min_nits = spec_f16_to_f32(cur.read(16)? as u16)?;
                let relative_to_max_display = cur.read(1)? != 0;
                let linear_below = spec_f16_to_f32(cur.read(16)? as u16)?;
                ToneMapping {
                    intensity_target,
                    min_nits,
                    relative_to_max_display,
                    linear_below,
                }
            }
        } else {
            ToneMapping::sdr_default()
        };
        let im_ext = cur.u64_val()?;
        if im_ext != 0 {
            return Err("unexpected ImageMetadata extensions".to_owned());
        }

        // CustomTransformData
        let default_transform = cur.read(1)? != 0;
        if !default_transform {
            return Err("expected default CustomTransformData".to_owned());
        }

        // Embedded ICCProfile (ISO/IEC 18181-1 Annex B)
        if want_icc {
            let enc_size = cur.u64_val()? as usize;
            let icc_stream = SpecEntropyStream::parse(&mut cur, 41)?;
            let mut enc = Vec::with_capacity(enc_size);
            for _ in 0..enc_size {
                let v = icc_stream.read_hybrid_uint(&mut cur)?;
                if v > 255 {
                    return Err(format!("ICC byte token {v} > 255"));
                }
                enc.push(v as u8);
            }
            let icc = spec_unpredict_icc(&enc)?;
            colour_profile = ColourProfile::Icc(icc);
        }

        // Normative ZeroPadToByte before FrameHeader
        cur.zero_pad_to_byte()?;

        // FrameHeader
        if cur.read(1)? != 0 {
            return Err("expected explicit Modular FrameHeader".to_owned());
        }
        let frame_type = cur.read(2)?;
        if frame_type != 0 {
            return Err(format!("expected RegularFrame (0), got {frame_type}"));
        }
        let encoding = cur.read(1)?;
        if encoding != 1 {
            return Err("expected Modular encoding (1)".to_owned());
        }
        let flags = cur.u64_val()?;
        if flags != 0 {
            return Err(format!("unexpected frame flags {flags}"));
        }
        let do_ycbcr = cur.read(1)? != 0;
        if do_ycbcr {
            return Err("unexpected YCbCr in RGB Modular frame".to_owned());
        }
        let upsampling = cur.u32_dist([(1, 0), (2, 0), (4, 0), (8, 0)])?;
        if upsampling != 1 {
            return Err(format!("unexpected upsampling {upsampling}"));
        }
        for _ in 0..num_extra {
            let ec_up = cur.u32_dist([(1, 0), (2, 0), (4, 0), (8, 0)])?;
            if ec_up != 1 {
                return Err(format!("unexpected ec_upsampling {ec_up}"));
            }
        }
        let group_size_shift = cur.read(2)? as u32;
        let num_passes = cur.u32_dist([(1, 0), (2, 0), (3, 0), (4, 3)])?;
        if num_passes != 1 {
            return Err(format!("expected 1 pass, got {num_passes}"));
        }
        if cur.read(1)? != 0 {
            return Err("unexpected custom_size_or_origin".to_owned());
        }
        let blend_mode = cur.u32_dist([(0, 0), (1, 0), (2, 0), (3, 2)])?;
        if blend_mode != 0 {
            return Err(format!("expected kReplace blend mode, got {blend_mode}"));
        }
        for _ in 0..num_extra {
            let ec_blend = cur.u32_dist([(0, 0), (1, 0), (2, 0), (3, 2)])?;
            if ec_blend != 0 {
                return Err(format!("expected kReplace ec blend mode, got {ec_blend}"));
            }
        }
        let is_last = cur.read(1)? != 0;
        if !is_last {
            return Err("expected is_last=true".to_owned());
        }
        let frame_name_len = cur.u32_dist([(0, 0), (0, 4), (16, 5), (48, 10)])?;
        cur.consume(frame_name_len as usize * 8)?;
        let lf_all_default = cur.read(1)? != 0;
        if lf_all_default {
            return Err("LoopFilter all_default=true enables Gaborish and EPF".to_owned());
        }
        let gab = cur.read(1)? != 0;
        let epf_iters = cur.read(2)?;
        let lf_ext = cur.u64_val()?;
        if gab || epf_iters != 0 || lf_ext != 0 {
            return Err(format!(
                "lossless frame must disable restoration filters (gab={gab}, epf={epf_iters})"
            ));
        }
        let fh_ext = cur.u64_val()?;
        if fh_ext != 0 {
            return Err("unexpected FrameHeader extensions".to_owned());
        }

        // TOC
        let group_dim = 128usize << group_size_shift;
        let xg = width.div_ceil(group_dim);
        let yg = height.div_ceil(group_dim);
        let num_groups = xg * yg;
        let num_dc_groups = width.div_ceil(8).div_ceil(group_dim)
            * height.div_ceil(8).div_ceil(group_dim);
        let toc_entries = if num_groups == 1 {
            1
        } else {
            1 + num_dc_groups + 1 + num_groups
        };
        if cur.read(1)? != 0 {
            return Err("unexpected permuted TOC".to_owned());
        }
        cur.zero_pad_to_byte()?;
        let mut sizes = Vec::with_capacity(toc_entries);
        for _ in 0..toc_entries {
            sizes.push(cur.u32_dist([(0, 10), (1024, 14), (17408, 22), (4211712, 30)])? as usize);
        }
        cur.zero_pad_to_byte()?;
        let mut pos = cur.bit_pos / 8;
        let mut sections = Vec::with_capacity(toc_entries);
        for sz in sizes {
            let end = pos + sz;
            if end > bytes.len() {
                return Err("TOC section extends past EOF".to_owned());
            }
            sections.push(&bytes[pos..end]);
            pos = end;
        }
        if pos != bytes.len() {
            return Err(format!(
                "trailing bytes after TOC sections: consumed {pos}, len {}",
                bytes.len()
            ));
        }

        // Decode LfGlobal (DequantMatrices::DecodeDC + GlobalModular)
        let channels = 3 + num_extra;
        let mut planes = vec![vec![0u32; width * height]; channels];
        let mut s0 = SpecBitCursor::new(sections[0]);
        let dc_quant_default = s0.read(1)? != 0;
        if !dc_quant_default {
            return Err("Invalid dc_quant: DecodeDC all_default was false".to_owned());
        }
        let has_global_tree = s0.read(1)? != 0;
        if has_global_tree {
            return Err("unexpected global tree".to_owned());
        }

        let decode_tile = |cur: &mut SpecBitCursor,
                           planes: &mut [Vec<u32>],
                           x0: usize,
                           y0: usize,
                           tw: usize,
                           th: usize|
         -> Result<(), String> {
            if cur.read(1)? != 0 {
                return Err("expected local tree".to_owned());
            }
            if cur.read(1)? != 1 {
                return Err("expected default WP header".to_owned());
            }
            let nb_transforms = cur.u32_dist([(0, 0), (1, 0), (2, 4), (18, 8)])?;
            if nb_transforms != 0 {
                return Err(format!("unexpected transforms {nb_transforms}"));
            }
            // MA tree (single leaf, Gradient predictor = 5, offset = 0, mul = 1)
            let tree_stream = SpecEntropyStream::parse(cur, 6)?;
            let prop1 = tree_stream.read_hybrid_uint(cur)?;
            if prop1 != 0 {
                return Err(format!("expected single-leaf MA tree, got prop1={prop1}"));
            }
            let predictor = tree_stream.read_hybrid_uint(cur)?;
            if predictor != 5 {
                return Err(format!("expected Gradient predictor (5), got {predictor}"));
            }
            let offset_tok = tree_stream.read_hybrid_uint(cur)?;
            let mul_log = tree_stream.read_hybrid_uint(cur)?;
            let mul_bits = tree_stream.read_hybrid_uint(cur)?;
            if offset_tok != 0 || mul_log != 0 || mul_bits != 0 {
                return Err("expected zero offset and unit multiplier".to_owned());
            }
            // Channel samples
            let sample_stream = SpecEntropyStream::parse(cur, 1)?;
            for plane in planes.iter_mut() {
                for dy in 0..th {
                    for dx in 0..tw {
                        let left = if dx > 0 {
                            plane[(y0 + dy) * width + (x0 + dx - 1)] as i64
                        } else if dy > 0 {
                            plane[(y0 + dy - 1) * width + x0] as i64
                        } else {
                            0
                        };
                        let top = if dy > 0 {
                            plane[(y0 + dy - 1) * width + (x0 + dx)] as i64
                        } else {
                            left
                        };
                        let topleft = if dx > 0 && dy > 0 {
                            plane[(y0 + dy - 1) * width + (x0 + dx - 1)] as i64
                        } else {
                            left
                        };
                        let guess = (left + top - topleft).clamp(left.min(top), left.max(top));
                        let tok = sample_stream.read_hybrid_uint(cur)?;
                        let diff = (((tok >> 1) as i32) ^ -((tok & 1) as i32)) as i64;
                        let val = guess + diff;
                        if val < 0 || val >= (1i64 << bit_depth) {
                            return Err(format!("sample {val} out of {bit_depth}-bit range"));
                        }
                        plane[(y0 + dy) * width + (x0 + dx)] = val as u32;
                    }
                }
            }
            cur.zero_pad_to_byte()?;
            Ok(())
        };

        if num_groups == 1 {
            decode_tile(&mut s0, &mut planes, 0, 0, width, height)?;
        } else {
            // Empty global GroupHeader
            if s0.read(1)? != 0 || s0.read(1)? != 1 {
                return Err("invalid global GroupHeader".to_owned());
            }
            if s0.u32_dist([(0, 0), (1, 0), (2, 4), (18, 8)])? != 0 {
                return Err("unexpected global transforms".to_owned());
            }
            s0.zero_pad_to_byte()?;
            let base = 1 + num_dc_groups + 1;
            for gy in 0..yg {
                let y0 = gy * group_dim;
                let th = group_dim.min(height - y0);
                for gx in 0..xg {
                    let x0 = gx * group_dim;
                    let tw = group_dim.min(width - x0);
                    let mut gc = SpecBitCursor::new(sections[base + gy * xg + gx]);
                    decode_tile(&mut gc, &mut planes, x0, y0, tw, th)?;
                }
            }
        }
        Ok(SpecVerifiedFrame {
            width,
            height,
            bit_depth,
            channels,
            planes,
            colour_profile,
            tone_mapping,
        })
    }

    /// Independent ISO/IEC 18181-1 verifier validates all bit depths (8, 10, 12,
    /// 16), RGB and RGBA alpha precision, constant planes, 1x1, and multi-group
    /// dimensions (> 1024px) without relying on `jpegxl::decode`.
    #[test]
    fn independent_spec_verifier_validates_all_depths_alpha_and_multigroup() {
        for &bit_depth in &BIT_DEPTHS {
            for channels in [3usize, 4usize] {
                let width = 32usize;
                let height = 24usize;
                let span = 1u32 << bit_depth;
                let samples: Vec<u32> = (0..width * height * channels)
                    .map(|i| (i as u32 * 4093 + 17) % span)
                    .collect();
                let picture = Picture::from_interleaved(width, height, bit_depth, channels, &samples);
                let encoded = encode(&picture, &CodingOptions::lossless(bit_depth))
                    .expect("encode succeeds");
                let verified = spec_verify_codestream(&encoded)
                    .unwrap_or_else(|e| panic!("depth={bit_depth} ch={channels}: {e}"));
                assert_eq!(
                    (verified.width, verified.height, verified.bit_depth, verified.channels),
                    (width, height, bit_depth, channels)
                );
                assert_eq!(verified.planes, picture.planes);
                assert_eq!(verified.colour_profile, ColourProfile::srgb());
                assert_eq!(verified.tone_mapping, ToneMapping::sdr_default());
            }
        }

        // Solid constant zero plane (degenerate 1-symbol alphabet) and 1x1 frame.
        for (w, h, fill) in [(16usize, 8usize, 0u32), (1, 1, 12345)] {
            let picture = Picture::from_interleaved(w, h, 16, 4, &vec![fill; w * h * 4]);
            let encoded = encode(&picture, &CodingOptions::lossless(16))
                .expect("encode edge frame");
            let verified = spec_verify_codestream(&encoded).expect("spec verify edge");
            assert_eq!(verified.planes, picture.planes);
        }

        // Multi-group frame (> 1024px wide) exercising multi-section TOC.
        let width = 1040usize;
        let height = 12usize;
        let samples: Vec<u32> = (0..width * height * 4)
            .map(|i| (i as u32 * 257 + 3) % 65536)
            .collect();
        let picture = Picture::from_interleaved(width, height, 16, 4, &samples);
        let encoded = encode(&picture, &CodingOptions::lossless(16))
            .expect("encode multi-group frame");
        let verified = spec_verify_codestream(&encoded).expect("spec verify multi-group frame");
        assert_eq!(
            (verified.width, verified.height, verified.bit_depth, verified.channels),
            (width, height, 16, 4)
        );
        assert_eq!(verified.planes, picture.planes);
    }

    /// Constructs a valid minimal ICC v4 RGB display profile for regression tests.
    fn build_valid_test_icc(platform: &[u8; 4], description: &str) -> Vec<u8> {
        let mut tag_data = Vec::new();
        tag_data.extend_from_slice(b"desc");
        tag_data.extend_from_slice(&0u32.to_be_bytes());
        let desc_bytes = description.as_bytes();
        tag_data.extend_from_slice(&((desc_bytes.len() + 1) as u32).to_be_bytes());
        tag_data.extend_from_slice(desc_bytes);
        tag_data.push(0);
        while tag_data.len() % 4 != 0 {
            tag_data.push(0);
        }
        let total_size = 128 + 4 + 12 + tag_data.len();
        let mut icc = vec![0u8; 128];
        icc[0..4].copy_from_slice(&(total_size as u32).to_be_bytes());
        icc[4..8].copy_from_slice(b"ADBE");
        icc[8] = 4;
        icc[9] = 0x30;
        icc[12..16].copy_from_slice(b"mntr");
        icc[16..20].copy_from_slice(b"RGB ");
        icc[20..24].copy_from_slice(b"XYZ ");
        icc[36..40].copy_from_slice(b"acsp");
        icc[40..44].copy_from_slice(platform);
        icc[68..80].copy_from_slice(&[0, 0, 246, 214, 0, 1, 0, 0, 0, 0, 211, 45]);
        icc[80..84].copy_from_slice(b"ADBE");
        icc.extend_from_slice(&1u32.to_be_bytes()); // tag count = 1
        icc.extend_from_slice(b"desc");
        icc.extend_from_slice(&(144u32).to_be_bytes()); // offset
        icc.extend_from_slice(&(tag_data.len() as u32).to_be_bytes()); // size
        icc.extend_from_slice(&tag_data);
        assert_eq!(icc.len(), total_size);
        icc
    }

    /// Wide-gamut, HDR (PQ/HLG + ToneMapping), custom primaries, and embedded
    /// ICC profiles round-trip losslessly and pass independent ISO/IEC 18181-1
    /// verification.
    #[test]
    fn hdr_wide_gamut_and_icc_profiles_round_trip_and_pass_spec_verifier() {
        let width = 16usize;
        let height = 12usize;
        let bit_depth = 16u32;
        let channels = 4usize;
        let samples: Vec<u32> = (0..width * height * channels)
            .map(|i| (i as u32 * 4093 + 29) % 65_536)
            .collect();
        let picture = Picture::from_interleaved(width, height, bit_depth, channels, &samples);

        let cases = [
            (ColourProfile::srgb(), ToneMapping::sdr_default()),
            (ColourProfile::bt709(), ToneMapping::sdr_default()),
            (ColourProfile::display_p3(), ToneMapping::sdr_default()),
            (
                ColourProfile::bt2020_pq(),
                ToneMapping::with_intensity_target(DEFAULT_PQ_INTENSITY_TARGET),
            ),
            (
                ColourProfile::bt2020_hlg(),
                ToneMapping::with_intensity_target(DEFAULT_HLG_INTENSITY_TARGET),
            ),
            (
                ColourProfile::p3_pq(),
                ToneMapping::with_intensity_target(4_000.0),
            ),
            (ColourProfile::linear_bt2020(), ToneMapping::sdr_default()),
            (
                ColourProfile::from_cicp(disc_library::time_remap::ColorMetadata::bt601()).0,
                ToneMapping::sdr_default(),
            ),
            (
                ColourProfile::Icc(build_valid_test_icc(b"APPL", "Display P3 Test Profile")),
                ToneMapping::sdr_default(),
            ),
            (
                ColourProfile::Icc(build_valid_test_icc(b"MSFT", "BT.2020 HDR ICC")),
                ToneMapping::with_intensity_target(1_000.0),
            ),
        ];

        for (profile, tm) in cases {
            let options = CodingOptions {
                bit_depth,
                quantisation_step: 1,
                colour_profile: profile.clone(),
                tone_mapping: tm,
            };
            let encoded = encode(&picture, &options).expect("encode with colour profile");
            let decoded = decode(&encoded).expect("decode with colour profile");
            assert_eq!(decoded.to_interleaved(), samples, "lossless pixels preserved");
            assert_eq!(decoded.colour_profile, profile, "colour profile preserved");
            assert_eq!(decoded.tone_mapping, tm, "tone mapping preserved");

            let verified = spec_verify_codestream(&encoded)
                .expect("independent ISO/IEC 18181-1 verifier accepts profile");
            assert_eq!(verified.planes, picture.planes);
            assert_eq!(verified.colour_profile, profile);
            assert_eq!(verified.tone_mapping, tm);
        }
    }

    /// Unicode filename patterns preserve UTF-8 characters without mojibake.
    #[test]
    fn unicode_name_pattern_preserves_utf8_characters_without_mojibake() {
        assert_eq!(expand_name("café_%04d", 7), "café_0007");
        assert_eq!(
            safe_frame_filename("café_%04d", 12).expect("valid café filename"),
            "café_0012.jxl"
        );
        assert_eq!(
            safe_frame_filename("日本語_résumé_Über_%03d", 5).expect("valid multi-script filename"),
            "日本語_résumé_Über_005.jxl"
        );
        assert_eq!(
            validate_name_pattern("café_%04d").expect("validate_name_pattern accepts Unicode"),
            "café_%04d"
        );
        let opts = options_from_request(&json!({
            "source": "input.mov",
            "output": "out",
            "name": "café_%04d",
        }))
        .expect("options_from_request accepts Unicode name");
        assert_eq!(opts.name, "café_%04d");
    }

    /// Colour profile and intensity target options validate cleanly and reject
    /// invalid inputs with scoped errors.
    #[test]
    fn color_profile_and_intensity_target_options_validate_cleanly() {
        let opts = options_from_request(&json!({
            "source": "input.mov",
            "output": "out",
            "color_profile": "bt2020_pq",
            "intensity_target": 4000,
        }))
        .expect("valid HDR options");
        assert_eq!(opts.color_profile, "bt2020_pq");
        assert_eq!(opts.intensity_target, Some(4000.0));

        let bad_profile = options_from_request(&json!({
            "source": "input.mov",
            "output": "out",
            "color_profile": "cmyk_invalid",
        }))
        .expect_err("unknown color_profile rejected");
        assert!(bad_profile.contains("color_profile"));

        let bad_nits = options_from_request(&json!({
            "source": "input.mov",
            "output": "out",
            "intensity_target": 100000,
        }))
        .expect_err("out-of-range intensity_target rejected");
        assert!(bad_nits.contains("intensity_target"));

        assert!(validate_icc_profile(b"not an icc profile").is_err());
        let good_icc = build_valid_test_icc(b"APPL", "Valid Test ICC");
        assert!(validate_icc_profile(&good_icc).is_ok());
    }

    /// Rejects path traversal and escaping filename patterns without creating files.
    #[test]
    fn name_pattern_rejects_path_traversal_and_escaping_filenames() {
        for bad in [
            "../escaped_%04d",
            "..\\escaped_%04d",
            "sub/frame_%04d",
            "sub\\frame_%04d",
            "/etc/frame_%04d",
            "C:escaped_%04d",
            "C:\\escaped_%04d",
            "..",
            ".",
            "foo..bar_%04d",
            "frame\0_%04d",
            "   ",
        ] {
            let err = validate_name_pattern(bad)
                .expect_err(&format!("expected traversal/escaping pattern {bad:?} to be rejected"));
            assert!(
                err.contains(OPERATION_NAME),
                "error should be scoped to {OPERATION_NAME}: {err}"
            );
            let req = json!({
                "source": "input.mov",
                "output": "out",
                "name": bad,
            });
            assert!(
                options_from_request(&req).is_err(),
                "options_from_request must reject {bad:?}"
            );
        }
        assert_eq!(
            validate_name_pattern("shot_%04d").unwrap(),
            "shot_%04d"
        );
    }

    /// Worker settings parse cleanly and YOLO lifts host-core caps.
    #[test]
    fn workers_and_yolo_settings_honor_requested_counts_in_yolo_mode() {
        let req = json!({
            "source": "input.mov",
            "output": "out",
            "workers": 6,
            "yolo": true,
        });
        let opts = options_from_request(&req).expect("valid workers + yolo");
        assert_eq!(opts.workers, 6);
        assert!(opts.yolo);

        let bad_workers = options_from_request(&json!({
            "source": "input.mov",
            "output": "out",
            "workers": -2,
        }))
        .expect_err("negative workers rejected");
        assert!(bad_workers.contains("workers"));

        let bad_yolo = options_from_request(&json!({
            "source": "input.mov",
            "output": "out",
            "yolo": "maybe",
        }))
        .expect_err("invalid yolo rejected");
        assert!(bad_yolo.contains("yolo"));

        let std_topo = ComputeTopology::discover(MemoryPolicy::Standard, true);
        let over = std_topo.cpu_cores.saturating_add(6);
        assert_eq!(
            std_topo.resolve_workers(over, over * 2),
            std_topo.cpu_cores,
            "Standard mode bounds explicit workers to host CPU cores"
        );
        let yolo_topo = ComputeTopology::discover(MemoryPolicy::Yolo, true);
        assert_eq!(
            yolo_topo.resolve_workers(over, over * 2),
            over,
            "YOLO mode honors user-requested worker counts without artificial caps"
        );
    }
}
