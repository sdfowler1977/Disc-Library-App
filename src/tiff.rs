//! Pure-Rust TIFF picture codec: an encoder for classic and BigTIFF files and
//! a reader that reads back what was written.
//!
//! The encoder and decoder cover baseline and extended TIFF (Tag Image File
//! Format revision 6.0) and BigTIFF (revision 5.0): arbitrary integer bit
//! widths from 1 through 64 bits per sample, 16/24/32/64-bit IEEE floating
//! point, uniform or mixed per-channel `BitsPerSample` and `SampleFormat`,
//! grayscale, palette/indexed, RGB, RGBA and separated (CMYK) colour layouts,
//! contiguous or planar storage, stripped or tiled decoding, one strip or many,
//! little or big endian byte order, `FillOrder` 1 and 2, and uncompressed,
//! PackBits, LZW, and Deflate compressions with or without integer or
//! floating-point horizontal differencing prediction.
//!
//! Pixel conversion, row prediction, bit packing, and multi-strip/multi-tile
//! compression/decompression schedule across available CPU cores by default
//! (R4) while reserving allocations against the R16 memory budget and honouring
//! cancellation promptly.
//!
//! 100% pure Rust, zero `unsafe`, zero external crates or binaries (R1).

mod compress;

pub use compress::{adler32, lzw_encode, packbits_encode, zlib_encode, zlib_inflate};

use crate::memory_budget::{reserve_host_memory, shared_mode, HostMemoryLease};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

/// The storage a TIFF sample uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFormat {
    /// Unsigned integer samples.
    Unsigned,
    /// Signed integer samples (two's complement).
    Signed,
    /// IEEE floating-point samples (16, 24, 32, or 64-bit).
    Float,
}

impl SampleFormat {
    /// TIFF tag 339 (`SampleFormat`) integer code.
    pub fn tag(self) -> u16 {
        match self {
            Self::Unsigned => 1,
            Self::Signed => 2,
            Self::Float => 3,
        }
    }

    /// Canonical lowercase label for schemas and receipts.
    pub fn label(self) -> &'static str {
        match self {
            Self::Unsigned => "unsigned",
            Self::Signed => "signed",
            Self::Float => "float",
        }
    }
}

/// Validate a `(bits_per_sample, sample_format)` pair against the TIFF 6.0
/// specification and TIFF Technical Note 3.
///
/// - Unsigned integers support every width from 1 through 64 bits.
/// - Two's complement signed integers support every width from 2 through 64 bits.
/// - Floating-point samples support 16 (binary16), 24 (s1e7m16), 32 (binary32),
///   and 64 (binary64) bits.
pub fn validate_sample_layout(bits: u16, sample_format: SampleFormat) -> Result<(), String> {
    let valid = match sample_format {
        SampleFormat::Unsigned => (1..=64).contains(&bits),
        SampleFormat::Signed => (2..=64).contains(&bits),
        SampleFormat::Float => matches!(bits, 16 | 24 | 32 | 64),
    };
    if valid {
        return Ok(());
    }
    let detail = match sample_format {
        SampleFormat::Unsigned => "unsigned TIFF samples support 1 through 64 bits",
        SampleFormat::Signed => "signed TIFF samples support 2 through 64 bits",
        SampleFormat::Float => "floating-point TIFF samples support 16, 24, 32, or 64 bits",
    };
    Err(format!(
        "Unsupported TIFF sample layout ({bits}-bit {:?}); {detail}",
        sample_format
    ))
}

/// Validate per-channel `(BitsPerSample, SampleFormat)` arrays.
pub fn validate_channel_layouts(
    channel_bits: &[u16],
    channel_formats: &[SampleFormat],
) -> Result<(), String> {
    if channel_bits.is_empty() {
        return Err("TIFF channel layout must contain at least one channel".into());
    }
    if channel_bits.len() != channel_formats.len() {
        return Err(format!(
            "TIFF per-channel BitsPerSample length ({}) does not match SampleFormat length ({})",
            channel_bits.len(),
            channel_formats.len()
        ));
    }
    for (idx, (&bits, &fmt)) in channel_bits.iter().zip(channel_formats.iter()).enumerate() {
        validate_sample_layout(bits, fmt).map_err(|err| format!("channel {idx}: {err}"))?;
    }
    Ok(())
}

/// True when every channel width is a non-zero multiple of 8 bits.
pub fn is_byte_aligned_channels(channel_bits: &[u16]) -> bool {
    !channel_bits.is_empty() && channel_bits.iter().all(|&b| b >= 8 && b % 8 == 0)
}

/// Convert an IEEE 754 binary32 value to IEEE 754 binary16 (round to nearest,
/// ties to even).
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if frac == 0 {
            return sign | 0x7C00;
        }
        let payload = ((frac >> 13) as u16).max(1);
        return sign | 0x7C00 | payload;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased >= -14 {
        let h_exp = ((unbiased + 15) as u16) << 10;
        let round_bit = frac & 0x0000_1000;
        let sticky = frac & 0x0000_0FFF;
        let mut h_frac = (frac >> 13) as u16;
        if round_bit != 0 && (sticky != 0 || (h_frac & 1) != 0) {
            h_frac += 1;
            if h_frac == 0x0400 {
                return sign | (h_exp + 0x0400);
            }
        }
        return sign | h_exp | h_frac;
    }
    if unbiased >= -25 {
        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let h_frac = (mant >> shift) as u16;
        let half = 1u32 << (shift - 1);
        let rem = mant & ((1u32 << shift) - 1);
        let rounded = if rem > half || (rem == half && (h_frac & 1) != 0) {
            h_frac + 1
        } else {
            h_frac
        };
        return sign | rounded;
    }
    sign
}

/// Convert an IEEE 754 binary16 bit pattern to IEEE 754 binary32.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);

    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        if frac == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (frac << 13)
        }
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// Convert an IEEE 754 binary32 value to 24-bit floating point (TIFF Technical
/// Note 3: 1 sign bit, 7 exponent bits with bias 63, 16 significand bits).
pub fn f32_to_f24(value: f32) -> u32 {
    let bits = value.to_bits();
    let sign = (bits >> 8) & 0x0080_0000;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if frac == 0 {
            return sign | 0x007F_0000;
        }
        let payload = (frac >> 7).max(1) & 0xFFFF;
        return sign | 0x007F_0000 | payload;
    }

    let unbiased = exp - 127;
    if unbiased > 63 {
        return sign | 0x007F_0000;
    }
    if unbiased >= -62 {
        let f_exp = ((unbiased + 63) as u32) << 16;
        let round_bit = frac & 0x0000_0040;
        let sticky = frac & 0x0000_003F;
        let mut f_frac = frac >> 7;
        if round_bit != 0 && (sticky != 0 || (f_frac & 1) != 0) {
            f_frac += 1;
            if f_frac == 0x0001_0000 {
                return sign | (f_exp + 0x0001_0000);
            }
        }
        return sign | f_exp | f_frac;
    }
    if unbiased >= -79 {
        let mant = frac | 0x0080_0000;
        let shift = (-62 - unbiased) as u32 + 7;
        let f_frac = mant >> shift;
        let half = 1u32 << (shift - 1);
        let rem = mant & ((1u32 << shift) - 1);
        let rounded = if rem > half || (rem == half && (f_frac & 1) != 0) {
            f_frac + 1
        } else {
            f_frac
        };
        return sign | (rounded & 0x00FF_FFFF);
    }
    sign
}

/// Convert a 24-bit floating-point bit pattern (s1e7m16, bias 63) to binary32.
pub fn f24_to_f32(bits: u32) -> f32 {
    let sign = (bits & 0x0080_0000) << 8;
    let exp = (bits >> 16) & 0x7F;
    let frac = bits & 0xFFFF;

    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127i32 - 62;
            while (m & 0x0001_0000) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0xFFFF;
            sign | ((e as u32) << 23) | (m << 7)
        }
    } else if exp == 0x7F {
        if frac == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (frac << 7)
        }
    } else {
        sign | ((exp + (127 - 63)) << 23) | (frac << 7)
    };
    f32::from_bits(f32_bits)
}

/// The compression a strip or tile table uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    /// No compression (tag 1).
    None,
    /// The TIFF LZW variant (tag 5).
    Lzw,
    /// Standard Deflate over a zlib stream (tag 8).
    Deflate,
    /// Legacy Deflate registration over a zlib stream (tag 32946).
    DeflateLegacy,
    /// PackBits run-length encoding (tag 32773).
    PackBits,
}

impl Compression {
    /// The Compression tag value.
    pub fn tag(self) -> u16 {
        match self {
            Self::None => 1,
            Self::Lzw => 5,
            Self::Deflate => 8,
            Self::DeflateLegacy => 32_946,
            Self::PackBits => 32_773,
        }
    }

    /// The name a request or setting uses.
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Lzw => "lzw",
            Self::Deflate => "deflate",
            Self::DeflateLegacy => "deflate_legacy",
            Self::PackBits => "packbits",
        }
    }

    /// Parse a compression name.
    pub fn parse(text: &str) -> Result<Self, String> {
        let lowered = text.trim().to_ascii_lowercase();
        let found = match lowered.as_str() {
            "" | "none" | "uncompressed" | "raw" => Self::None,
            "lzw" | "tiff_lzw" => Self::Lzw,
            "deflate" | "zip" | "zlib" => Self::Deflate,
            "deflate_legacy" | "legacy_deflate" => Self::DeflateLegacy,
            "packbits" | "pack_bits" => Self::PackBits,
            other => {
                return Err(format!(
                    "Unknown TIFF compression {other:?}; expected one of none, lzw, \
deflate, deflate_legacy and packbits"
                ))
            }
        };
        Ok(found)
    }

    /// Every compression name, for the published schema.
    pub fn labels() -> Vec<&'static str> {
        vec!["none", "lzw", "deflate", "deflate_legacy", "packbits"]
    }

    /// Whether readers decode horizontal differencing prediction over this
    /// compression scheme.
    pub fn predicts(self) -> bool {
        matches!(self, Self::Lzw | Self::Deflate | Self::DeflateLegacy)
    }
}

/// The colour layout of a TIFF picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    /// One luma sample per pixel.
    Gray,
    /// Three colour samples per pixel.
    Rgb,
    /// Three colour samples and one alpha sample per pixel.
    Rgba,
    /// Four separated (CMYK) samples per pixel.
    Cmyk,
}

impl PixelFormat {
    /// The SamplesPerPixel value.
    pub fn samples(self) -> usize {
        match self {
            Self::Gray => 1,
            Self::Rgb => 3,
            Self::Rgba => 4,
            Self::Cmyk => 4,
        }
    }

    /// The PhotometricInterpretation value.
    pub fn photometric(self) -> u16 {
        match self {
            Self::Gray => 1,
            Self::Rgb | Self::Rgba => 2,
            Self::Cmyk => 5,
        }
    }

    /// The name a request or setting uses.
    pub fn label(self) -> &'static str {
        match self {
            Self::Gray => "gray",
            Self::Rgb => "rgb",
            Self::Rgba => "rgba",
            Self::Cmyk => "cmyk",
        }
    }

    /// Parse a pixel format name.
    pub fn parse(text: &str) -> Result<Self, String> {
        let lowered = text.trim().to_ascii_lowercase();
        let found = match lowered.as_str() {
            "" | "source" | "auto" => Self::Rgb,
            "gray" | "greyscale" | "grayscale" | "l" => Self::Gray,
            "rgb" | "rgb24" => Self::Rgb,
            "rgba" | "rgba32" | "rgba64" => Self::Rgba,
            "cmyk" => Self::Cmyk,
            other => {
                return Err(format!(
                    "Unknown TIFF pixel format {other:?}; the operation answers gray, rgb, \
rgba and cmyk"
                ))
            }
        };
        Ok(found)
    }

    /// Every pixel format name, for the published schema.
    pub fn labels() -> Vec<&'static str> {
        vec!["gray", "rgb", "rgba", "cmyk"]
    }
}

/// The encoder options of one TIFF picture.
#[derive(Clone, Debug)]
pub struct EncodeOptions {
    /// The strip compression.
    pub compression: Compression,
    /// The LZ77 search effort of the Deflate compressions, 0 stores the data.
    pub compression_level: u32,
    /// Store each sample as the difference from the previous sample.
    pub predictor: bool,
    /// The rows one strip holds; zero holds the whole picture.
    pub rows_per_strip: u32,
    /// Store each plane in its own strip section.
    pub planar: bool,
    /// Write BigTIFF instead of classic TIFF.
    pub big_tiff: bool,
    /// Write most-significant-byte-first samples and offsets.
    pub big_endian: bool,
    /// Horizontal resolution in the chosen unit.
    pub resolution_x: f64,
    /// Vertical resolution in the chosen unit.
    pub resolution_y: f64,
    /// The TIFF ResolutionUnit tag (296): 1 = none, 2 = inches (TIFF default),
    /// 3 = centimetres.
    pub resolution_unit: u16,
    /// Optional per-channel `BitsPerSample` override (must match channel count
    /// when set).
    pub channel_bits: Option<Vec<u16>>,
    /// Optional per-channel `SampleFormat` override (must match channel count
    /// when set).
    pub channel_sample_formats: Option<Vec<SampleFormat>>,
    /// Intra-frame worker threads; `0` uses the measured CPU topology (R4).
    pub workers: usize,
}

impl EncodeOptions {
    /// Resolve the effective per-channel `BitsPerSample` array for `channels`.
    pub fn resolve_channel_bits(
        &self,
        channels: usize,
        default_bits: u16,
    ) -> Result<Vec<u16>, String> {
        match &self.channel_bits {
            None => Ok(vec![default_bits; channels]),
            Some(bits) => {
                if bits.len() == 1 && channels > 1 {
                    Ok(vec![bits[0]; channels])
                } else if bits.len() == channels {
                    Ok(bits.clone())
                } else {
                    Err(format!(
                        "TIFF channel_bits specifies {} widths for a {}-channel layout",
                        bits.len(),
                        channels
                    ))
                }
            }
        }
    }

    /// Resolve the effective per-channel `SampleFormat` array for `channels`.
    pub fn resolve_channel_formats(
        &self,
        channels: usize,
        default_format: SampleFormat,
    ) -> Result<Vec<SampleFormat>, String> {
        match &self.channel_sample_formats {
            None => Ok(vec![default_format; channels]),
            Some(formats) => {
                if formats.len() == 1 && channels > 1 {
                    Ok(vec![formats[0]; channels])
                } else if formats.len() == channels {
                    Ok(formats.clone())
                } else {
                    Err(format!(
                        "TIFF channel_sample_formats specifies {} formats for a {}-channel layout",
                        formats.len(),
                        channels
                    ))
                }
            }
        }
    }

    /// The TIFF Predictor tag (317) that will actually be encoded for a uniform
    /// sample width and format.
    pub fn effective_predictor_tag(&self, bits: u16, sample_format: SampleFormat) -> u16 {
        self.effective_predictor_tag_for_channels(&[bits], &[sample_format])
    }

    /// The TIFF Predictor tag (317) that will actually be encoded for the
    /// resolved per-channel sample widths and formats.
    pub fn effective_predictor_tag_for_channels(
        &self,
        channel_bits: &[u16],
        channel_formats: &[SampleFormat],
    ) -> u16 {
        if !self.predictor || !self.compression.predicts() || channel_bits.is_empty() {
            return 1;
        }
        if !is_byte_aligned_channels(channel_bits) {
            return 1;
        }
        let all_float = channel_formats.iter().all(|&f| f == SampleFormat::Float);
        if all_float {
            let uniform_bits = channel_bits.iter().all(|&b| b == channel_bits[0]);
            if self.planar || uniform_bits {
                return 3;
            }
            return 1;
        }
        let all_int = channel_formats
            .iter()
            .all(|&f| matches!(f, SampleFormat::Unsigned | SampleFormat::Signed));
        if all_int {
            return 2;
        }
        1
    }

    /// Whether a predictor will actually be applied and recorded in tag 317.
    pub fn effective_predictor(&self, bits: u16, sample_format: SampleFormat) -> bool {
        self.effective_predictor_tag(bits, sample_format) != 1
    }
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            compression: Compression::None,
            compression_level: 6,
            predictor: false,
            rows_per_strip: 0,
            planar: false,
            big_tiff: false,
            big_endian: false,
            resolution_x: 0.0,
            resolution_y: 0.0,
            resolution_unit: 2,
            channel_bits: None,
            channel_sample_formats: None,
            workers: 0,
        }
    }
}

/// One stored sample of a picture, held wide enough for every sample format.
///
/// Unsigned and signed formats carry the stored integer; the floating-point
/// format carries the IEEE bit pattern.
type Sample = u64;

/// Resolve the bounded multicore CPU worker count (R4 / R16).
pub fn resolve_workers(requested: usize) -> usize {
    let measured = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .max(1);
    if requested == 0 {
        return measured;
    }
    if shared_mode().is_yolo() {
        requested.max(1)
    } else {
        requested.clamp(1, measured)
    }
}

fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<(), String> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        Err("TIFF operation cancelled".into())
    } else {
        Ok(())
    }
}

fn reserve_tiff_memory(bytes: usize) -> Result<HostMemoryLease, String> {
    reserve_host_memory(bytes as u64, 0)
}

fn try_alloc_vec_zeroed<T: Copy + Default>(len: usize) -> Result<Vec<T>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|err| format!("TIFF buffer allocation failed ({len} elements): {err}"))?;
    out.resize(len, T::default());
    Ok(out)
}

/// Execute `f` over every item in `items` across up to `workers` scoped CPU
/// threads, with graceful caller-thread drain if OS thread creation fails.
fn parallel_for_each<T: Send>(
    workers: usize,
    items: Vec<T>,
    f: impl Fn(T) -> Result<(), String> + Sync,
) -> Result<(), String> {
    if items.len() <= 1 || workers <= 1 {
        for item in items {
            f(item)?;
        }
        return Ok(());
    }
    let count = workers.min(items.len());
    let queue = Mutex::new(std::collections::VecDeque::from(items));
    let failure: Mutex<Option<String>> = Mutex::new(None);
    let abort = AtomicBool::new(false);
    let drain = || loop {
        if abort.load(Ordering::Acquire) {
            break;
        }
        let next = queue.lock().unwrap_or_else(|p| p.into_inner()).pop_front();
        let Some(item) = next else { break };
        if let Err(err) = f(item) {
            abort.store(true, Ordering::Release);
            let mut guard = failure.lock().unwrap_or_else(|p| p.into_inner());
            if guard.is_none() {
                *guard = Some(err);
            }
            break;
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..count {
            if std::thread::Builder::new()
                .spawn_scoped(scope, &drain)
                .is_err()
            {
                break;
            }
        }
        drain();
    });
    if let Some(err) = failure.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(err);
    }
    Ok(())
}

/// The mask of the stored value range of a sample width.
fn sample_mask(bits: u16) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// Quantise one 16-bit channel sample to the stored sample width and format.
fn quantise(channel: u16, bits: u16, sample_format: SampleFormat) -> Sample {
    match sample_format {
        SampleFormat::Float => match bits {
            16 => u64::from(f32_to_f16(f32::from(channel) / 65_535.0)),
            24 => u64::from(f32_to_f24(f32::from(channel) / 65_535.0)),
            32 => u64::from(f32::to_bits(f32::from(channel) / 65_535.0)),
            64 => f64::to_bits(f64::from(channel) / 65_535.0),
            _ => 0,
        },
        SampleFormat::Unsigned => match bits {
            1 => u64::from(channel >= 32_768),
            8 => u64::from((u32::from(channel) * 255 + 32_767) / 65_535),
            16 => u64::from(channel),
            32 => u64::from(channel) * 65_537,
            64 => u64::from(channel) * 0x0001_0001_0001_0001u64,
            _ => {
                let mask = sample_mask(bits);
                ((u128::from(channel) * u128::from(mask) + 32_767) / 65_535) as u64 & mask
            }
        },
        SampleFormat::Signed => {
            // Map unsigned [0, 2^bits - 1] bijectively to two's complement
            // [-2^(bits-1), 2^(bits-1) - 1] by flipping the sign bit.
            let unsigned = match bits {
                8 => u64::from((u32::from(channel) * 255 + 32_767) / 65_535),
                16 => u64::from(channel),
                32 => u64::from(channel) * 65_537,
                64 => u64::from(channel) * 0x0001_0001_0001_0001u64,
                _ => {
                    let mask = sample_mask(bits);
                    ((u128::from(channel) * u128::from(mask) + 32_767) / 65_535) as u64 & mask
                }
            };
            let sign_bit = 1u64 << (bits.saturating_sub(1));
            (unsigned ^ sign_bit) & sample_mask(bits)
        }
    }
}

/// Build the quantised sample raster for uniform `bits` and `sample_format`.
pub fn raster(
    width: u32,
    height: u32,
    rgba16: &[u16],
    alpha: bool,
    format: PixelFormat,
    bits: u16,
    sample_format: SampleFormat,
) -> Result<Vec<Sample>, String> {
    let channels = format.samples();
    let channel_bits = vec![bits; channels];
    let channel_formats = vec![sample_format; channels];
    let (samples, _lease) = raster_channels_leased(
        width,
        height,
        rgba16,
        alpha,
        format,
        &channel_bits,
        &channel_formats,
        0,
        None,
    )?;
    Ok(samples)
}

/// Build the quantised sample raster for arbitrary per-channel widths and
/// formats, scheduled across CPU cores (R4) and accounted in the R16 budget.
pub fn raster_channels(
    width: u32,
    height: u32,
    rgba16: &[u16],
    alpha: bool,
    format: PixelFormat,
    channel_bits: &[u16],
    channel_formats: &[SampleFormat],
    workers: usize,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<Sample>, String> {
    let (samples, _lease) = raster_channels_leased(
        width,
        height,
        rgba16,
        alpha,
        format,
        channel_bits,
        channel_formats,
        workers,
        cancel,
    )?;
    Ok(samples)
}

fn raster_channels_leased(
    width: u32,
    height: u32,
    rgba16: &[u16],
    alpha: bool,
    format: PixelFormat,
    channel_bits: &[u16],
    channel_formats: &[SampleFormat],
    workers: usize,
    cancel: Option<&AtomicBool>,
) -> Result<(Vec<Sample>, HostMemoryLease), String> {
    check_cancelled(cancel)?;
    let channels = format.samples();
    if channel_bits.len() != channels || channel_formats.len() != channels {
        return Err(format!(
            "TIFF channel layout length ({}/{}) does not match {} channels",
            channel_bits.len(),
            channel_formats.len(),
            channels
        ));
    }
    validate_channel_layouts(channel_bits, channel_formats)?;
    if width == 0 || height == 0 {
        return Err("The TIFF picture geometry must be non-zero".into());
    }
    let width_usize = width as usize;
    let height_usize = height as usize;
    let pixels = width_usize
        .checked_mul(height_usize)
        .ok_or("The TIFF picture size overflows")?;
    let required_rgba = pixels
        .checked_mul(4)
        .ok_or("The TIFF RGBA16 input size overflows")?;
    if rgba16.len() < required_rgba {
        return Err(format!(
            "TIFF input buffer has {} u16 samples; expected at least {required_rgba}",
            rgba16.len()
        ));
    }
    let total_samples = pixels
        .checked_mul(channels)
        .ok_or("The TIFF picture sample count overflows")?;
    let raster_bytes = total_samples
        .checked_mul(std::mem::size_of::<Sample>())
        .ok_or("The TIFF raster byte size overflows")?;
    let lease = reserve_tiff_memory(raster_bytes)?;
    let mut samples: Vec<Sample> = try_alloc_vec_zeroed(total_samples)?;

    let row_samples = width_usize
        .checked_mul(channels)
        .ok_or("The TIFF row sample count overflows")?;
    let row_rgba = width_usize
        .checked_mul(4)
        .ok_or("The TIFF RGBA row size overflows")?;
    let active_workers = resolve_workers(workers).min(height_usize).max(1);

    let convert_band = |dst: &mut [Sample], src: &[u16]| -> Result<(), String> {
        let band_rows = dst.len() / row_samples;
        for r in 0..band_rows {
            check_cancelled(cancel)?;
            let src_row = &src[r * row_rgba..(r + 1) * row_rgba];
            let dst_row = &mut dst[r * row_samples..(r + 1) * row_samples];
            for col in 0..width_usize {
                let p = col * 4;
                let red = src_row[p];
                let green = src_row[p + 1];
                let blue = src_row[p + 2];
                let coverage = if alpha { src_row[p + 3] } else { 65_535 };
                let out = &mut dst_row[col * channels..(col + 1) * channels];
                match format {
                    PixelFormat::Gray => {
                        let luma =
                            (u32::from(red) * 299 + u32::from(green) * 587 + u32::from(blue) * 114)
                                / 1000;
                        out[0] = quantise(luma as u16, channel_bits[0], channel_formats[0]);
                    }
                    PixelFormat::Rgb => {
                        out[0] = quantise(red, channel_bits[0], channel_formats[0]);
                        out[1] = quantise(green, channel_bits[1], channel_formats[1]);
                        out[2] = quantise(blue, channel_bits[2], channel_formats[2]);
                    }
                    PixelFormat::Rgba => {
                        out[0] = quantise(red, channel_bits[0], channel_formats[0]);
                        out[1] = quantise(green, channel_bits[1], channel_formats[1]);
                        out[2] = quantise(blue, channel_bits[2], channel_formats[2]);
                        out[3] = quantise(coverage, channel_bits[3], channel_formats[3]);
                    }
                    PixelFormat::Cmyk => {
                        let rf = f64::from(red) / 65_535.0;
                        let gf = f64::from(green) / 65_535.0;
                        let bf = f64::from(blue) / 65_535.0;
                        let key = 1.0 - rf.max(gf).max(bf);
                        let scale = if key >= 1.0 {
                            (0.0, 0.0, 0.0)
                        } else {
                            (
                                (1.0 - rf - key) / (1.0 - key),
                                (1.0 - gf - key) / (1.0 - key),
                                (1.0 - bf - key) / (1.0 - key),
                            )
                        };
                        out[0] = quantise(
                            (scale.0 * 65_535.0) as u16,
                            channel_bits[0],
                            channel_formats[0],
                        );
                        out[1] = quantise(
                            (scale.1 * 65_535.0) as u16,
                            channel_bits[1],
                            channel_formats[1],
                        );
                        out[2] = quantise(
                            (scale.2 * 65_535.0) as u16,
                            channel_bits[2],
                            channel_formats[2],
                        );
                        out[3] =
                            quantise((key * 65_535.0) as u16, channel_bits[3], channel_formats[3]);
                    }
                }
            }
        }
        Ok(())
    };

    if active_workers == 1 {
        convert_band(&mut samples, &rgba16[..required_rgba])?;
    } else {
        let rows_per_band = height_usize.div_ceil(active_workers);
        let bands: Vec<(&mut [Sample], &[u16])> = samples
            .chunks_mut(rows_per_band * row_samples)
            .zip(rgba16[..required_rgba].chunks(rows_per_band * row_rgba))
            .collect();
        parallel_for_each(active_workers, bands, |(dst_band, src_band)| {
            convert_band(dst_band, src_band)
        })?;
    }

    Ok((samples, lease))
}

/// Horizontal differencing predictor (Predictor = 2) supporting both uniform
/// and mixed per-channel sample widths.
///
/// Each row resets independently, so horizontal bands are parallelizable.
fn apply_predictor_channels(
    samples: &mut [Sample],
    rows: usize,
    width: usize,
    channel_bits: &[u16],
    workers: usize,
    cancel: Option<&AtomicBool>,
) -> Result<(), String> {
    let channels = channel_bits.len();
    let row_samples = width * channels;
    if row_samples == 0 || width <= 1 {
        return Ok(());
    }
    let masks: Vec<u64> = channel_bits.iter().map(|&b| sample_mask(b)).collect();
    let active_workers = resolve_workers(workers).min(rows).max(1);

    let process_band = |band: &mut [Sample]| -> Result<(), String> {
        let mut original = vec![0u64; row_samples];
        for row_slice in band.chunks_exact_mut(row_samples) {
            check_cancelled(cancel)?;
            original.copy_from_slice(row_slice);
            for col in 1..width {
                let base = col * channels;
                let prev = (col - 1) * channels;
                for c in 0..channels {
                    row_slice[base + c] =
                        row_slice[base + c].wrapping_sub(original[prev + c]) & masks[c];
                }
            }
        }
        Ok(())
    };

    if active_workers == 1 {
        process_band(samples)
    } else {
        let rows_per_band = rows.div_ceil(active_workers);
        let bands: Vec<&mut [Sample]> = samples.chunks_mut(rows_per_band * row_samples).collect();
        parallel_for_each(active_workers, bands, process_band)
    }
}

/// Write a single byte-aligned sample (`byte_width` in `1..=8`) into `dst`.
fn write_sample_slice(dst: &mut [u8], sample: Sample, byte_width: usize, big_endian: bool) {
    let bytes = if big_endian {
        sample.to_be_bytes()
    } else {
        sample.to_le_bytes()
    };
    let start = if big_endian { 8 - byte_width } else { 0 };
    dst[..byte_width].copy_from_slice(&bytes[start..start + byte_width]);
}

/// The compressed payload of one strip.
fn compress_strip(data: &[u8], options: &EncodeOptions) -> Vec<u8> {
    match options.compression {
        Compression::None => data.to_vec(),
        Compression::PackBits => compress::packbits_encode(data),
        Compression::Lzw => compress::lzw_encode(data),
        Compression::Deflate | Compression::DeflateLegacy => {
            compress::zlib_encode(data, options.compression_level)
        }
    }
}

/// One IFD entry awaiting layout.
struct Entry {
    tag: u16,
    kind: u16,
    payload: Vec<u8>,
}

/// The number of bytes one packed scanline occupies for `row_samples` uniform
/// samples at `bits` bits per sample.
pub fn packed_row_bytes(row_samples: usize, bits: u16) -> Result<usize, String> {
    let row_bits = row_samples
        .checked_mul(usize::from(bits))
        .ok_or_else(|| "The TIFF row byte size overflows".to_owned())?;
    Ok(row_bits.div_ceil(8))
}

/// The number of bytes one packed scanline occupies for `width` pixels with
/// per-channel bit widths `channel_bits`.
pub fn packed_row_bytes_channels(width: usize, channel_bits: &[u16]) -> Result<usize, String> {
    let mut pixel_bits = 0usize;
    for &bits in channel_bits {
        pixel_bits = pixel_bits
            .checked_add(usize::from(bits))
            .ok_or_else(|| "The TIFF pixel bit size overflows".to_owned())?;
    }
    let row_bits = width
        .checked_mul(pixel_bits)
        .ok_or_else(|| "The TIFF row byte size overflows".to_owned())?;
    Ok(row_bits.div_ceil(8))
}

/// Pack a row-major sample slice into canonical little-endian (for byte-aligned
/// channels) or MSB-first bit-packed (for non-byte-aligned channels) bytes.
pub fn pack_raster(
    samples: &[Sample],
    width: u32,
    height: u32,
    channels: usize,
    bits: u16,
) -> Result<Vec<u8>, String> {
    let channel_bits = vec![bits; channels];
    pack_raster_channels(samples, width, height, &channel_bits, 0, None)
}

/// Pack a row-major sample slice with arbitrary per-channel bit widths into
/// canonical bytes (little-endian for byte-aligned channels, MSB-first bit
/// packed for sub-byte or non-byte-multiple widths).
pub fn pack_raster_channels(
    samples: &[Sample],
    width: u32,
    height: u32,
    channel_bits: &[u16],
    workers: usize,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<u8>, String> {
    let (bytes, _lease) = pack_rows_channels_leased(
        samples,
        height as usize,
        width as usize,
        channel_bits,
        false,
        workers,
        cancel,
    )?;
    Ok(bytes)
}

/// Pack one scanline of `width` pixels with per-channel widths `channel_bits`
/// into `dst_row` (which has length `packed_row_bytes_channels(width, channel_bits)`).
fn pack_single_row(
    src_row: &[Sample],
    dst_row: &mut [u8],
    width: usize,
    channel_bits: &[u16],
    big_endian: bool,
    byte_aligned: bool,
) {
    let channels = channel_bits.len();
    if byte_aligned {
        let mut cursor = 0usize;
        for col in 0..width {
            let base = col * channels;
            for (c, &bits) in channel_bits.iter().enumerate() {
                let bw = usize::from(bits / 8);
                write_sample_slice(
                    &mut dst_row[cursor..cursor + bw],
                    src_row[base + c],
                    bw,
                    big_endian,
                );
                cursor += bw;
            }
        }
        return;
    }
    dst_row.fill(0);
    let mut bit_pos = 0usize;
    for col in 0..width {
        let base = col * channels;
        for (c, &bits) in channel_bits.iter().enumerate() {
            let b = usize::from(bits);
            let value = src_row[base + c] & sample_mask(bits);
            let mut remaining = b;
            while remaining > 0 {
                let byte_idx = bit_pos / 8;
                let bit_in_byte = bit_pos % 8;
                let avail = 8 - bit_in_byte;
                let take = remaining.min(avail);
                let shift = remaining - take;
                let chunk = ((value >> shift) & ((1u64 << take) - 1)) as u8;
                dst_row[byte_idx] |= chunk << (avail - take);
                bit_pos += take;
                remaining -= take;
            }
        }
    }
}

/// Unpack one scanline of `width` pixels with per-channel widths `channel_bits`
/// from bit-packed MSB-first `src_row` into `out_row` (`width * channels` samples).
fn unpack_single_row_bits(
    src_row: &[u8],
    out_row: &mut [Sample],
    width: usize,
    channel_bits: &[u16],
) {
    let channels = channel_bits.len();
    let mut bit_pos = 0usize;
    for col in 0..width {
        let base = col * channels;
        for (c, &bits) in channel_bits.iter().enumerate() {
            let b = usize::from(bits);
            let mut value = 0u64;
            let mut remaining = b;
            while remaining > 0 {
                let byte_idx = bit_pos / 8;
                let bit_in_byte = bit_pos % 8;
                let avail = 8 - bit_in_byte;
                let take = remaining.min(avail);
                let byte = src_row.get(byte_idx).copied().unwrap_or(0);
                let chunk = (byte >> (avail - take)) & (((1u16 << take) - 1) as u8);
                value = (value << take) | u64::from(chunk);
                bit_pos += take;
                remaining -= take;
            }
            out_row[base + c] = value;
        }
    }
}

/// Serialize `rows` rows of `width` pixels with `channel_bits` into bytes,
/// scheduled across CPU cores when `workers > 1 && rows >= 2`.
fn pack_rows_channels_leased(
    samples: &[Sample],
    rows: usize,
    width: usize,
    channel_bits: &[u16],
    big_endian: bool,
    workers: usize,
    cancel: Option<&AtomicBool>,
) -> Result<(Vec<u8>, HostMemoryLease), String> {
    check_cancelled(cancel)?;
    let channels = channel_bits.len();
    let row_samples = width
        .checked_mul(channels)
        .ok_or("The TIFF row sample count overflows")?;
    let row_bytes = packed_row_bytes_channels(width, channel_bits)?;
    let total_bytes = rows
        .checked_mul(row_bytes)
        .ok_or("The TIFF strip byte size overflows")?;
    let lease = reserve_tiff_memory(total_bytes)?;
    let mut out = try_alloc_vec_zeroed::<u8>(total_bytes)?;
    let byte_aligned = is_byte_aligned_channels(channel_bits);
    let active_workers = resolve_workers(workers).min(rows).max(1);

    let pack_band = |dst: &mut [u8], src: &[Sample]| -> Result<(), String> {
        for (dst_row, src_row) in dst
            .chunks_exact_mut(row_bytes)
            .zip(src.chunks_exact(row_samples))
        {
            check_cancelled(cancel)?;
            pack_single_row(
                src_row,
                dst_row,
                width,
                channel_bits,
                big_endian,
                byte_aligned,
            );
        }
        Ok(())
    };

    if active_workers == 1 || row_bytes == 0 {
        pack_band(&mut out, samples)?;
    } else {
        let rows_per_band = rows.div_ceil(active_workers);
        let bands: Vec<(&mut [u8], &[Sample])> = out
            .chunks_mut(rows_per_band * row_bytes)
            .zip(samples.chunks(rows_per_band * row_samples))
            .collect();
        parallel_for_each(active_workers, bands, |(dst_band, src_band)| {
            pack_band(dst_band, src_band)
        })?;
    }

    Ok((out, lease))
}

/// Apply TIFF Technical Note 3 floating-point horizontal differencing
/// (Predictor = 3), parallelized across row bands.
fn apply_fp_predictor(
    samples: &[Sample],
    rows: usize,
    row_samples: usize,
    stride: usize,
    bits: u16,
    workers: usize,
    cancel: Option<&AtomicBool>,
) -> Result<(Vec<u8>, HostMemoryLease), String> {
    check_cancelled(cancel)?;
    let byte_width = usize::from(bits / 8);
    let row_bytes = row_samples
        .checked_mul(byte_width)
        .ok_or("The TIFF floating-point row size overflows")?;
    let total = rows
        .checked_mul(row_bytes)
        .ok_or("The TIFF floating-point strip size overflows")?;
    let lease = reserve_tiff_memory(total)?;
    let mut out = try_alloc_vec_zeroed::<u8>(total)?;
    let step = stride.min(row_bytes);
    let active_workers = resolve_workers(workers).min(rows).max(1);

    let process_band = |dst: &mut [u8], src: &[Sample]| -> Result<(), String> {
        let offset = 8 - byte_width;
        for (dst_row, src_row) in dst
            .chunks_exact_mut(row_bytes)
            .zip(src.chunks_exact(row_samples))
        {
            check_cancelled(cancel)?;
            for (s, &sample) in src_row.iter().enumerate() {
                let be = sample.to_be_bytes();
                for b in 0..byte_width {
                    dst_row[b * row_samples + s] = be[offset + b];
                }
            }
            for i in (step..row_bytes).rev() {
                dst_row[i] = dst_row[i].wrapping_sub(dst_row[i - step]);
            }
        }
        Ok(())
    };

    if active_workers == 1 || row_bytes == 0 {
        process_band(&mut out, samples)?;
    } else {
        let rows_per_band = rows.div_ceil(active_workers);
        let bands: Vec<(&mut [u8], &[Sample])> = out
            .chunks_mut(rows_per_band * row_bytes)
            .zip(samples.chunks(rows_per_band * row_samples))
            .collect();
        parallel_for_each(active_workers, bands, |(dst_band, src_band)| {
            process_band(dst_band, src_band)
        })?;
    }
    Ok((out, lease))
}

/// Encode a 16-bit RGBA picture into a TIFF file.
pub fn encode(
    width: u32,
    height: u32,
    rgba16: &[u16],
    alpha: bool,
    format: PixelFormat,
    bits: u16,
    sample_format: SampleFormat,
    options: &EncodeOptions,
) -> Result<Vec<u8>, String> {
    encode_with_cancel(
        width,
        height,
        rgba16,
        alpha,
        format,
        bits,
        sample_format,
        options,
        None,
    )
}

/// Encode a 16-bit RGBA picture into a TIFF file with R4 multicore scheduling,
/// R16 memory budgeting, and clean cancellation support.
#[allow(clippy::too_many_arguments)]
pub fn encode_with_cancel(
    width: u32,
    height: u32,
    rgba16: &[u16],
    alpha: bool,
    format: PixelFormat,
    bits: u16,
    sample_format: SampleFormat,
    options: &EncodeOptions,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<u8>, String> {
    check_cancelled(cancel)?;
    let channels = format.samples();
    let channel_bits = options.resolve_channel_bits(channels, bits)?;
    let channel_formats = options.resolve_channel_formats(channels, sample_format)?;
    validate_channel_layouts(&channel_bits, &channel_formats)?;

    let active_workers = resolve_workers(options.workers);
    let (samples, raster_lease) = raster_channels_leased(
        width,
        height,
        rgba16,
        alpha,
        format,
        &channel_bits,
        &channel_formats,
        active_workers,
        cancel,
    )?;

    let width_usize = width as usize;
    let row_samples = width_usize
        .checked_mul(channels)
        .ok_or("The TIFF row sample count overflows")?;
    let rows = height as usize;
    let strip_rows = if options.rows_per_strip == 0 {
        rows
    } else {
        usize::try_from(options.rows_per_strip)
            .unwrap_or(usize::MAX)
            .max(1)
            .min(rows)
    };
    let strip_count = rows.div_ceil(strip_rows);
    let planes = if options.planar { channels } else { 1 };
    let total_strips = strip_count
        .checked_mul(planes)
        .ok_or("The TIFF strip count overflows")?;
    let predictor_tag =
        options.effective_predictor_tag_for_channels(&channel_bits, &channel_formats);

    let encode_one_strip = |strip_idx: usize, row_workers: usize| -> Result<Vec<u8>, String> {
        check_cancelled(cancel)?;
        let plane = strip_idx / strip_count;
        let strip = strip_idx % strip_count;
        let first_row = strip * strip_rows;
        let last_row = (first_row + strip_rows).min(rows);
        let strip_row_count = last_row - first_row;

        let strip_channel_bits: &[u16] = if options.planar {
            &channel_bits[plane..plane + 1]
        } else {
            &channel_bits
        };
        let stored_row_samples = width_usize * strip_channel_bits.len();
        let stride = if options.planar { 1 } else { channels };

        let stored_len = strip_row_count
            .checked_mul(stored_row_samples)
            .ok_or("The TIFF strip sample count overflows")?;
        let stored_bytes = stored_len
            .checked_mul(std::mem::size_of::<Sample>())
            .ok_or("The TIFF strip memory size overflows")?;
        let _stored_lease = reserve_tiff_memory(stored_bytes)?;
        let mut stored = Vec::new();
        stored
            .try_reserve_exact(stored_len)
            .map_err(|err| format!("TIFF strip buffer allocation failed: {err}"))?;
        if options.planar {
            for row in first_row..last_row {
                check_cancelled(cancel)?;
                let base = row * row_samples;
                for column in 0..width_usize {
                    stored.push(samples[base + column * channels + plane]);
                }
            }
        } else {
            for row in first_row..last_row {
                check_cancelled(cancel)?;
                stored.extend_from_slice(&samples[row * row_samples..(row + 1) * row_samples]);
            }
        }

        let (payload, _payload_lease) = match predictor_tag {
            3 => apply_fp_predictor(
                &stored,
                strip_row_count,
                stored_row_samples,
                stride,
                strip_channel_bits[0],
                row_workers,
                cancel,
            )?,
            2 => {
                apply_predictor_channels(
                    &mut stored,
                    strip_row_count,
                    width_usize,
                    strip_channel_bits,
                    row_workers,
                    cancel,
                )?;
                pack_rows_channels_leased(
                    &stored,
                    strip_row_count,
                    width_usize,
                    strip_channel_bits,
                    options.big_endian,
                    row_workers,
                    cancel,
                )?
            }
            _ => pack_rows_channels_leased(
                &stored,
                strip_row_count,
                width_usize,
                strip_channel_bits,
                options.big_endian,
                row_workers,
                cancel,
            )?,
        };
        drop(stored);
        drop(_stored_lease);
        check_cancelled(cancel)?;
        let compressed = compress_strip(&payload, options);
        Ok(compressed)
    };

    let mut strips_lease = HostMemoryLease::empty();
    let strips: Vec<Vec<u8>> = if total_strips <= 1 || active_workers == 1 {
        let mut out = Vec::with_capacity(total_strips);
        for strip_idx in 0..total_strips {
            let compressed = encode_one_strip(strip_idx, active_workers)?;
            strips_lease.expand(compressed.len() as u64, 0)?;
            out.push(compressed);
        }
        out
    } else {
        let strip_workers = active_workers.min(total_strips);
        let row_workers = (active_workers / strip_workers).max(1);
        let next_idx = AtomicUsize::new(0);
        let abort = AtomicBool::new(false);
        let slots: Mutex<Vec<Option<Vec<u8>>>> = Mutex::new(vec![None; total_strips]);
        let lease_guard: Mutex<HostMemoryLease> = Mutex::new(HostMemoryLease::empty());
        let failure: Mutex<Option<String>> = Mutex::new(None);

        let worker_loop = || loop {
            if abort.load(Ordering::Acquire) || check_cancelled(cancel).is_err() {
                abort.store(true, Ordering::Release);
                break;
            }
            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= total_strips {
                break;
            }
            match encode_one_strip(idx, row_workers) {
                Ok(compressed) => {
                    let expand_res = lease_guard
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .expand(compressed.len() as u64, 0);
                    if let Err(err) = expand_res {
                        abort.store(true, Ordering::Release);
                        let mut fail = failure.lock().unwrap_or_else(|p| p.into_inner());
                        if fail.is_none() {
                            *fail = Some(err);
                        }
                        break;
                    }
                    slots.lock().unwrap_or_else(|p| p.into_inner())[idx] = Some(compressed);
                }
                Err(err) => {
                    abort.store(true, Ordering::Release);
                    let mut fail = failure.lock().unwrap_or_else(|p| p.into_inner());
                    if fail.is_none() {
                        *fail = Some(err);
                    }
                    break;
                }
            }
        };

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(strip_workers.saturating_sub(1));
            for _ in 1..strip_workers {
                if let Ok(h) = std::thread::Builder::new().spawn_scoped(scope, worker_loop) {
                    handles.push(h);
                }
            }
            worker_loop();
            for handle in handles {
                let _ = handle.join();
            }
        });

        strips_lease = lease_guard.into_inner().unwrap_or_else(|p| p.into_inner());
        if let Some(err) = failure.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(err);
        }
        check_cancelled(cancel)?;
        let filled = slots.into_inner().unwrap_or_else(|p| p.into_inner());
        let mut out = Vec::with_capacity(total_strips);
        for maybe in filled {
            out.push(maybe.ok_or("TIFF strip encoding terminated before all strips finished")?);
        }
        out
    };

    // Release the full sample raster and its R16 lease before allocating the
    // final serialized TIFF file buffer.
    drop(samples);
    drop(raster_lease);
    check_cancelled(cancel)?;

    let out = assemble(
        width,
        height,
        channels,
        &channel_bits,
        &channel_formats,
        format,
        strip_rows,
        strips,
        predictor_tag,
        options,
    );
    drop(strips_lease);
    out
}

/// Convert a non-negative finite resolution value into a TIFF RATIONAL
/// `(numerator, denominator)` without overflowing `u32`.
fn resolution_rational(value: f64) -> Result<(u32, u32), String> {
    if !value.is_finite() || value < 0.0 {
        return Err(format!(
            "Invalid TIFF resolution {value}; resolution must be finite and non-negative"
        ));
    }
    if value == 0.0 {
        return Ok((0, 1));
    }
    let scaled = (value * 65_536.0).round();
    if scaled <= f64::from(u32::MAX) {
        return Ok((scaled as u32, 65_536));
    }
    let whole = value.round();
    if whole <= f64::from(u32::MAX) {
        return Ok((whole as u32, 1));
    }
    Err(format!(
        "TIFF resolution {value} overflows 32-bit RATIONAL numerator"
    ))
}

/// Lay out the file: header, IFD, strip data, then out-of-line tag values.
#[allow(clippy::too_many_arguments)]
fn assemble(
    width: u32,
    height: u32,
    channels: usize,
    channel_bits: &[u16],
    channel_formats: &[SampleFormat],
    format: PixelFormat,
    strip_rows: usize,
    strips: Vec<Vec<u8>>,
    predictor_tag: u16,
    options: &EncodeOptions,
) -> Result<Vec<u8>, String> {
    let big = options.big_tiff;
    let field = if big { 8usize } else { 4usize };
    let offset_width = field;
    let mut entries: Vec<Entry> = Vec::new();

    let short = |value: u16| -> Entry {
        Entry {
            tag: 0,
            kind: 3,
            payload: if options.big_endian {
                value.to_be_bytes().to_vec()
            } else {
                value.to_le_bytes().to_vec()
            },
        }
    };
    let wide = |value: u64| -> Entry {
        let (kind, payload) = if value > u64::from(u32::MAX) {
            (
                16u16,
                if options.big_endian {
                    value.to_be_bytes().to_vec()
                } else {
                    value.to_le_bytes().to_vec()
                },
            )
        } else {
            let narrow = value as u32;
            (
                4u16,
                if options.big_endian {
                    narrow.to_be_bytes().to_vec()
                } else {
                    narrow.to_le_bytes().to_vec()
                },
            )
        };
        Entry {
            tag: 0,
            kind,
            payload,
        }
    };
    let shorts = |values: &[u16]| -> Entry {
        let mut payload = Vec::with_capacity(values.len() * 2);
        for &value in values {
            let bytes = if options.big_endian {
                value.to_be_bytes()
            } else {
                value.to_le_bytes()
            };
            payload.extend_from_slice(&bytes);
        }
        Entry {
            tag: 0,
            kind: 3,
            payload,
        }
    };

    let mut width_entry = if u64::from(width) <= 65_535 {
        short(width as u16)
    } else {
        wide(u64::from(width))
    };
    width_entry.tag = 256;
    entries.push(width_entry);
    let mut length_entry = if u64::from(height) <= 65_535 {
        short(height as u16)
    } else {
        wide(u64::from(height))
    };
    length_entry.tag = 257;
    entries.push(length_entry);

    let mut bits_entry = shorts(channel_bits);
    bits_entry.tag = 258;
    entries.push(bits_entry);

    let mut compression_entry = short(options.compression.tag());
    compression_entry.tag = 259;
    entries.push(compression_entry);

    let mut photometric_entry = short(format.photometric());
    photometric_entry.tag = 262;
    entries.push(photometric_entry);

    let mut offsets: Vec<u64> = Vec::with_capacity(strips.len());
    let mut counts: Vec<u64> = Vec::with_capacity(strips.len());
    for strip in strips.iter() {
        offsets.push(0);
        counts.push(u64::try_from(strip.len()).unwrap_or(u64::MAX));
    }
    let offset_entry = if big {
        let mut payload = Vec::with_capacity(strips.len() * 8);
        for _ in &strips {
            payload.extend_from_slice(&0u64.to_le_bytes());
        }
        if options.big_endian {
            for chunk in payload.chunks_exact_mut(8) {
                let value = u64::from_le_bytes(chunk.try_into().unwrap_or([0; 8]));
                chunk.copy_from_slice(&value.to_be_bytes());
            }
        }
        Entry {
            tag: 273,
            kind: 16,
            payload,
        }
    } else {
        let mut payload = Vec::with_capacity(strips.len() * 4);
        for _ in &strips {
            payload.extend_from_slice(&0u32.to_le_bytes());
        }
        if options.big_endian {
            for chunk in payload.chunks_exact_mut(4) {
                let value = u32::from_le_bytes(chunk.try_into().unwrap_or([0; 4]));
                chunk.copy_from_slice(&value.to_be_bytes());
            }
        }
        Entry {
            tag: 273,
            kind: 4,
            payload,
        }
    };
    entries.push(offset_entry);

    let mut per_pixel_entry = short(channels as u16);
    per_pixel_entry.tag = 277;
    entries.push(per_pixel_entry);

    let strip_rows_u32 =
        u32::try_from(strip_rows).map_err(|_| "TIFF RowsPerStrip overflows 32-bit range")?;
    let mut strip_rows_entry = if strip_rows_u32 <= 65_535 {
        short(strip_rows_u32 as u16)
    } else {
        wide(u64::from(strip_rows_u32))
    };
    strip_rows_entry.tag = 278;
    entries.push(strip_rows_entry);

    let count_entry = if big {
        let mut payload = Vec::with_capacity(strips.len() * 8);
        for &count in counts.iter() {
            payload.extend_from_slice(&count.to_le_bytes());
        }
        if options.big_endian {
            for chunk in payload.chunks_exact_mut(8) {
                let value = u64::from_le_bytes(chunk.try_into().unwrap_or([0; 8]));
                chunk.copy_from_slice(&value.to_be_bytes());
            }
        }
        Entry {
            tag: 279,
            kind: 16,
            payload,
        }
    } else {
        let mut payload = Vec::with_capacity(strips.len() * 4);
        for &count in counts.iter() {
            let narrow = u32::try_from(count).map_err(|_| {
                "Classic TIFF strip byte count exceeds 32-bit limit; enable big_tiff"
            })?;
            payload.extend_from_slice(&narrow.to_le_bytes());
        }
        if options.big_endian {
            for chunk in payload.chunks_exact_mut(4) {
                let value = u32::from_le_bytes(chunk.try_into().unwrap_or([0; 4]));
                chunk.copy_from_slice(&value.to_be_bytes());
            }
        }
        Entry {
            tag: 279,
            kind: 4,
            payload,
        }
    };
    entries.push(count_entry);

    if options.planar {
        let mut planar_entry = short(2);
        planar_entry.tag = 284;
        entries.push(planar_entry);
    }
    if predictor_tag != 1 {
        let mut predictor_entry = short(predictor_tag);
        predictor_entry.tag = 317;
        entries.push(predictor_entry);
    }
    if format == PixelFormat::Rgba {
        let mut extra_entry = short(2);
        extra_entry.tag = 338;
        entries.push(extra_entry);
    }
    let format_codes: Vec<u16> = channel_formats.iter().map(|f| f.tag()).collect();
    let mut sample_format_entry = shorts(&format_codes);
    sample_format_entry.tag = 339;
    entries.push(sample_format_entry);

    if !options.resolution_x.is_finite()
        || !options.resolution_y.is_finite()
        || options.resolution_x < 0.0
        || options.resolution_y < 0.0
    {
        return Err("TIFF resolution values must be finite and non-negative".into());
    }
    if options.resolution_x > 0.0 || options.resolution_y > 0.0 {
        if !matches!(options.resolution_unit, 1..=3) {
            return Err(format!(
                "Invalid TIFF resolution unit {}; expected 1 (none), 2 (inches), or 3 (centimetres)",
                options.resolution_unit
            ));
        }
        let mut unit_entry = short(options.resolution_unit);
        unit_entry.tag = 296;
        entries.push(unit_entry);
        for (tag, value) in [(282u16, options.resolution_x), (283, options.resolution_y)] {
            let (numerator, denominator) = resolution_rational(value)?;
            let mut payload = Vec::with_capacity(8);
            payload.extend_from_slice(&numerator.to_le_bytes());
            payload.extend_from_slice(&denominator.to_le_bytes());
            if options.big_endian {
                for chunk in payload.chunks_exact_mut(4) {
                    let part = u32::from_le_bytes(chunk.try_into().unwrap_or([0; 4]));
                    chunk.copy_from_slice(&part.to_be_bytes());
                }
            }
            entries.push(Entry {
                tag,
                kind: 5,
                payload,
            });
        }
    }

    entries.sort_by_key(|entry| entry.tag);

    let header_size = if big { 16usize } else { 8usize };
    let ifd_size = if big {
        entries
            .len()
            .checked_mul(20)
            .and_then(|v| v.checked_add(16))
            .ok_or("The BigTIFF directory size overflows")?
    } else {
        entries
            .len()
            .checked_mul(12)
            .and_then(|v| v.checked_add(6))
            .ok_or("The TIFF directory size overflows")?
    };
    let mut cursor = header_size
        .checked_add(ifd_size)
        .ok_or("The TIFF layout offset overflows")?;
    let align = |cursor: &mut usize, boundary: usize| -> Result<(), String> {
        let remainder = *cursor % boundary;
        if remainder != 0 {
            *cursor = cursor
                .checked_add(boundary - remainder)
                .ok_or("The TIFF layout offset overflows")?;
        }
        Ok(())
    };
    let offset_entry_index = entries
        .iter()
        .position(|entry| entry.tag == 273)
        .ok_or("The TIFF strip offset table is missing")?;
    for (index, strip) in strips.iter().enumerate() {
        align(&mut cursor, 2)?;
        let value = u64::try_from(cursor).map_err(|_| "The TIFF file is too large")?;
        offsets[index] = value;
        let start = index
            .checked_mul(offset_width)
            .ok_or("The TIFF strip offset table index overflows")?;
        let end = start
            .checked_add(offset_width)
            .ok_or("The TIFF strip offset table index overflows")?;
        if end > entries[offset_entry_index].payload.len() {
            return Err("The TIFF strip offset table is too short".into());
        }
        let mut bytes = if big {
            value.to_le_bytes().to_vec()
        } else {
            let narrow = u32::try_from(value)
                .map_err(|_| "Classic TIFF strip offset exceeds 32-bit limit; enable big_tiff")?;
            narrow.to_le_bytes().to_vec()
        };
        if options.big_endian {
            bytes.reverse();
        }
        entries[offset_entry_index].payload[start..end].copy_from_slice(&bytes);
        cursor = cursor
            .checked_add(strip.len())
            .ok_or("The TIFF file offset overflows")?;
    }
    let mut placed: Vec<Option<usize>> = vec![None; entries.len()];
    for (index, entry) in entries.iter().enumerate() {
        if entry.payload.len() <= field {
            continue;
        }
        align(&mut cursor, 2)?;
        if !big {
            let _ = u32::try_from(cursor).map_err(|_| {
                "Classic TIFF tag value offset exceeds 32-bit limit; enable big_tiff"
            })?;
        }
        placed[index] = Some(cursor);
        cursor = cursor
            .checked_add(entry.payload.len())
            .ok_or("The TIFF file offset overflows")?;
    }

    let word = |value: u64, width: usize| -> Vec<u8> {
        let mask = if width >= 8 {
            u64::MAX
        } else {
            (1u64 << (width * 8)) - 1
        };
        let low = value & mask;
        if options.big_endian {
            low.to_be_bytes()[8 - width..].to_vec()
        } else {
            low.to_le_bytes()[..width].to_vec()
        }
    };
    let out_cap = cursor
        .checked_add(64)
        .ok_or("The TIFF output buffer size overflows")?;
    let _out_lease = reserve_tiff_memory(out_cap)?;
    let mut out = Vec::new();
    out.try_reserve_exact(out_cap)
        .map_err(|err| format!("TIFF output allocation failed ({out_cap} bytes): {err}"))?;
    out.extend_from_slice(if options.big_endian { b"MM" } else { b"II" });
    out.extend_from_slice(&word(if big { 43 } else { 42 }, 2));
    if big {
        out.extend_from_slice(&word(8, 2));
        out.extend_from_slice(&word(0, 2));
        out.extend_from_slice(&word(u64::try_from(header_size).unwrap_or(0), 8));
    } else {
        out.extend_from_slice(&word(header_size as u64, 4));
    }

    let count = u64::try_from(entries.len()).map_err(|_| "Too many TIFF tags")?;
    if big {
        out.extend_from_slice(&word(count, 8));
    } else {
        let number_of_entries = u16::try_from(count).map_err(|_| "Too many TIFF tags")?;
        out.extend_from_slice(&word(u64::from(number_of_entries), 2));
    }
    for (index, entry) in entries.iter().enumerate() {
        out.extend_from_slice(&word(u64::from(entry.tag), 2));
        out.extend_from_slice(&word(u64::from(entry.kind), 2));
        let number = u64::try_from(entry.payload.len() / type_size(entry.kind)).unwrap_or(0);
        if big {
            out.extend_from_slice(&word(number, 8));
        } else {
            out.extend_from_slice(&word(number, 4));
        }
        match placed[index] {
            Some(offset) => {
                out.extend_from_slice(&word(u64::try_from(offset).unwrap_or(0), field));
            }
            None => {
                let mut buffer = [0u8; 8];
                let take = entry.payload.len().min(field);
                buffer[..take].copy_from_slice(&entry.payload[..take]);
                out.extend_from_slice(&buffer[..field]);
            }
        }
    }
    out.extend_from_slice(&word(0, if big { 8 } else { 4 }));

    for (index, strip) in strips.iter().enumerate() {
        while out.len() < offsets[index] as usize {
            out.push(0);
        }
        out.extend_from_slice(strip);
    }
    for (index, entry) in entries.iter().enumerate() {
        if let Some(offset) = placed[index] {
            while out.len() < offset {
                out.push(0);
            }
            out.extend_from_slice(&entry.payload);
        }
    }
    Ok(out)
}

/// One decoded TIFF picture.
#[derive(Debug)]
pub struct TiffPicture {
    /// The picture width in pixels.
    pub width: u32,
    /// The picture height in pixels.
    pub height: u32,
    /// The samples each pixel holds.
    pub samples_per_pixel: usize,
    /// The first channel's sample width (equals every channel when uniform).
    pub bits_per_sample: u16,
    /// Per-channel `BitsPerSample` values (`len == samples_per_pixel`).
    pub bits_per_sample_per_channel: Vec<u16>,
    /// The first channel's sample format (equals every channel when uniform).
    pub sample_format: SampleFormat,
    /// Per-channel `SampleFormat` values (`len == samples_per_pixel`).
    pub sample_format_per_channel: Vec<SampleFormat>,
    /// The PhotometricInterpretation value.
    pub photometric: u16,
    /// The strip/tile compression.
    pub compression: Compression,
    /// Whether a predictor (tag 317 = 2 or 3) was applied.
    pub predictor: bool,
    /// The raw TIFF Predictor tag value (1 = none, 2 = horizontal differencing,
    /// 3 = floating-point horizontal differencing).
    pub predictor_tag: u16,
    /// Whether the planes are stored separately.
    pub planar: bool,
    /// Whether the image used tiled storage (tags 322..325).
    pub tiled: bool,
    /// Whether the file is a BigTIFF.
    pub big_tiff: bool,
    /// Whether an ExtraSamples tag declares an alpha channel.
    pub extra_samples_alpha: bool,
    /// Palette entries from tag 320 (`ColorMap`) when `photometric == 3`.
    pub color_map: Vec<u16>,
    /// Horizontal resolution from tag 282 (`XResolution`), when present.
    pub resolution_x: Option<f64>,
    /// Vertical resolution from tag 283 (`YResolution`), when present.
    pub resolution_y: Option<f64>,
    /// Resolution unit from tag 296 (`ResolutionUnit`: 1 = none, 2 = inches,
    /// 3 = centimetres), when present.
    pub resolution_unit: Option<u16>,
    /// The decoded sample bytes in contiguous order: little-endian per channel
    /// when every channel is byte-aligned, or MSB-first bit-packed per row
    /// when any channel has a non-byte-multiple width.
    pub samples: Vec<u8>,
}

fn normalise_sample_value(stored: u64, bits: u16, format: SampleFormat) -> f64 {
    let mask = sample_mask(bits);
    let sign_bit = 1u64 << (bits.saturating_sub(1));
    match format {
        SampleFormat::Float => match bits {
            16 => f64::from(f16_to_f32(stored as u16)),
            24 => f64::from(f24_to_f32(stored as u32)),
            32 => f64::from(f32::from_bits(stored as u32)),
            64 => f64::from_bits(stored),
            _ => 0.0,
        },
        SampleFormat::Signed => {
            let unsigned = (stored ^ sign_bit) & mask;
            if bits == 64 {
                (unsigned as f64) / (u64::MAX as f64)
            } else {
                (unsigned as f64) / (mask as f64)
            }
        }
        SampleFormat::Unsigned => {
            if bits == 64 {
                (stored as f64) / (u64::MAX as f64)
            } else {
                (stored as f64) / (mask as f64)
            }
        }
    }
}

impl TiffPicture {
    /// The picture as 16-bit RGBA samples, rescaling every per-channel stored
    /// sample width and format across CPU cores (R4) under the R16 budget.
    pub fn to_rgba16(&self) -> Result<Vec<u16>, String> {
        let channels = self.samples_per_pixel.max(1);
        let channel_bits: Vec<u16> = if self.bits_per_sample_per_channel.len() == channels {
            self.bits_per_sample_per_channel.clone()
        } else {
            vec![self.bits_per_sample; channels]
        };
        let channel_formats: Vec<SampleFormat> = if self.sample_format_per_channel.len() == channels
        {
            self.sample_format_per_channel.clone()
        } else {
            vec![self.sample_format; channels]
        };
        validate_channel_layouts(&channel_bits, &channel_formats)?;

        let width_usize = self.width as usize;
        let height_usize = self.height as usize;
        let pixels = width_usize
            .checked_mul(height_usize)
            .ok_or("The TIFF picture size overflows")?;
        let rgba_len = pixels
            .checked_mul(4)
            .ok_or("The TIFF RGBA16 output size overflows")?;
        let rgba_bytes = rgba_len
            .checked_mul(2)
            .ok_or("The TIFF RGBA16 byte size overflows")?;
        let _lease = reserve_tiff_memory(rgba_bytes)?;
        let mut rgba = try_alloc_vec_zeroed::<u16>(rgba_len)?;

        let row_bytes = packed_row_bytes_channels(width_usize, &channel_bits)?;
        let byte_aligned = is_byte_aligned_channels(&channel_bits);
        let mut channel_byte_offsets = Vec::with_capacity(channels);
        let mut pixel_bytes = 0usize;
        if byte_aligned {
            for &b in &channel_bits {
                channel_byte_offsets.push((pixel_bytes, usize::from(b / 8)));
                pixel_bytes += usize::from(b / 8);
            }
        }

        let photometric = self.photometric;
        let extra_alpha = self.extra_samples_alpha;
        let color_map = &self.color_map;
        let samples_bytes = &self.samples;

        let scale = |value: f64| -> u16 {
            if !value.is_finite() {
                return 0;
            }
            let scaled = (value * 65_535.0).round();
            scaled.clamp(0.0, 65_535.0) as u16
        };

        let convert_rows = |start_row: usize, dst_band: &mut [u16]| {
            let band_rows = dst_band.len() / (width_usize * 4);
            let mut unpacked = if byte_aligned {
                Vec::new()
            } else {
                vec![0u64; width_usize * channels]
            };
            for r in 0..band_rows {
                let row = start_row + r;
                let row_start = row * row_bytes;
                let row_end = (row_start + row_bytes).min(samples_bytes.len());
                let src_row = samples_bytes.get(row_start..row_end).unwrap_or(&[]);
                if !byte_aligned {
                    unpacked.fill(0);
                    unpack_single_row_bits(src_row, &mut unpacked, width_usize, &channel_bits);
                }
                let dst_row = &mut dst_band[r * width_usize * 4..(r + 1) * width_usize * 4];
                for col in 0..width_usize {
                    let read_chan = |c: usize| -> u64 {
                        if c >= channels {
                            return 0;
                        }
                        if byte_aligned {
                            let (off, bw) = channel_byte_offsets[c];
                            let at = col * pixel_bytes + off;
                            let end = (at + bw).min(src_row.len());
                            let raw = src_row.get(at..end).unwrap_or(&[]);
                            let mut buf = [0u8; 8];
                            buf[..raw.len().min(8)].copy_from_slice(raw);
                            u64::from_le_bytes(buf) & sample_mask(channel_bits[c])
                        } else {
                            unpacked[col * channels + c]
                        }
                    };
                    let norm = |c: usize| -> f64 {
                        if c >= channels {
                            return 0.0;
                        }
                        normalise_sample_value(read_chan(c), channel_bits[c], channel_formats[c])
                    };
                    let (r16, g16, b16, a16) = match photometric {
                        0 => {
                            let v = scale(1.0 - norm(0));
                            let a = if channels >= 2 {
                                scale(norm(1))
                            } else {
                                65_535
                            };
                            (v, v, v, a)
                        }
                        1 => {
                            let v = scale(norm(0));
                            let a = if channels >= 2 {
                                scale(norm(1))
                            } else {
                                65_535
                            };
                            (v, v, v, a)
                        }
                        3 if !color_map.is_empty() => {
                            let entries = color_map.len() / 3;
                            let idx = (read_chan(0) as usize).min(entries.saturating_sub(1));
                            let r_val = color_map.get(idx).copied().unwrap_or(0);
                            let g_val = color_map.get(entries + idx).copied().unwrap_or(0);
                            let b_val = color_map.get(entries * 2 + idx).copied().unwrap_or(0);
                            let a_val = if channels >= 2 {
                                scale(norm(1))
                            } else {
                                65_535
                            };
                            (r_val, g_val, b_val, a_val)
                        }
                        5 => {
                            let cyan = norm(0);
                            let magenta = norm(1);
                            let yellow = norm(2);
                            let key = norm(3);
                            (
                                scale((1.0 - cyan) * (1.0 - key)),
                                scale((1.0 - magenta) * (1.0 - key)),
                                scale((1.0 - yellow) * (1.0 - key)),
                                65_535,
                            )
                        }
                        _ => (
                            scale(norm(0)),
                            scale(norm(1)),
                            scale(norm(2)),
                            if channels >= 4 || extra_alpha {
                                scale(norm(3))
                            } else {
                                65_535
                            },
                        ),
                    };
                    dst_row[col * 4] = r16;
                    dst_row[col * 4 + 1] = g16;
                    dst_row[col * 4 + 2] = b16;
                    dst_row[col * 4 + 3] = a16;
                }
            }
        };

        let active_workers = resolve_workers(0).min(height_usize).max(1);
        if active_workers == 1 || width_usize == 0 {
            convert_rows(0, &mut rgba);
        } else {
            let rows_per_band = height_usize.div_ceil(active_workers);
            let band_u16 = rows_per_band * width_usize * 4;
            let bands: Vec<(usize, &mut [u16])> = rgba
                .chunks_mut(band_u16)
                .enumerate()
                .map(|(i, slice)| (i * rows_per_band, slice))
                .collect();
            let _ = parallel_for_each(active_workers, bands, |(start_row, band)| {
                convert_rows(start_row, band);
                Ok(())
            });
        }
        Ok(rgba)
    }
}

/// The width of one TIFF field type.
fn type_size(kind: u16) -> usize {
    match kind {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 | 13 => 4,
        5 | 10 | 12 | 16 | 17 | 18 => 8,
        other => other.max(1) as usize,
    }
}

/// Read a TIFF file, classic or BigTIFF, little or big endian, stripped or
/// tiled, uniform or mixed per-channel sample widths/formats.
pub fn decode(data: &[u8]) -> Result<TiffPicture, String> {
    decode_with_workers(data, 0, None)
}

/// Read a TIFF file with bounded multicore strip/tile decoding (R4), R16
/// memory accounting, and cancellation support.
pub fn decode_with_workers(
    data: &[u8],
    workers: usize,
    cancel: Option<&AtomicBool>,
) -> Result<TiffPicture, String> {
    check_cancelled(cancel)?;
    if data.len() < 8 {
        return Err("Truncated TIFF header".into());
    }
    let big_endian = match &data[0..2] {
        b"II" => false,
        b"MM" => true,
        other => return Err(format!("Unknown TIFF byte order {:?}", other)),
    };
    let read_u16 = |at: usize| -> Result<u16, String> {
        let end = at.checked_add(2).ok_or("TIFF offset overflow")?;
        let slice = data.get(at..end).ok_or("Truncated TIFF field")?;
        Ok(if big_endian {
            u16::from_be_bytes([slice[0], slice[1]])
        } else {
            u16::from_le_bytes([slice[0], slice[1]])
        })
    };
    let read_u32 = |at: usize| -> Result<u32, String> {
        let end = at.checked_add(4).ok_or("TIFF offset overflow")?;
        let slice = data.get(at..end).ok_or("Truncated TIFF field")?;
        Ok(if big_endian {
            u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]])
        } else {
            u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])
        })
    };
    let read_u64 = |at: usize| -> Result<u64, String> {
        let end = at.checked_add(8).ok_or("TIFF offset overflow")?;
        let slice = data.get(at..end).ok_or("Truncated TIFF field")?;
        let mut buffer = [0u8; 8];
        buffer.copy_from_slice(slice);
        Ok(if big_endian {
            u64::from_be_bytes(buffer)
        } else {
            u64::from_le_bytes(buffer)
        })
    };
    let read_rational = |at: usize| -> Result<f64, String> {
        let num = read_u32(at)?;
        let den_at = at.checked_add(4).ok_or("TIFF RATIONAL offset overflow")?;
        let den = read_u32(den_at)?;
        if den == 0 {
            return Err("TIFF RATIONAL tag has a zero denominator".into());
        }
        Ok(f64::from(num) / f64::from(den))
    };

    let magic = read_u16(2)?;
    let big_tiff = match magic {
        42 => false,
        43 => true,
        other => return Err(format!("Unknown TIFF magic {other}")),
    };
    let ifd_offset = if big_tiff {
        read_u64(8)?
    } else {
        u64::from(read_u32(4)?)
    };
    let ifd_offset = usize::try_from(ifd_offset).map_err(|_| "The TIFF IFD offset overflows")?;
    let count_width = if big_tiff { 8usize } else { 2usize };
    let body = ifd_offset
        .checked_add(count_width)
        .ok_or("The TIFF IFD offset overflows")?;
    if body > data.len() {
        return Err("The TIFF directory lies past the end of the file".into());
    }
    let count = if big_tiff {
        usize::try_from(read_u64(ifd_offset)?).map_err(|_| "The BigTIFF entry count overflows")?
    } else {
        usize::from(read_u16(ifd_offset)?)
    };
    let entry_size = if big_tiff { 20usize } else { 12usize };

    let mut width = 0u32;
    let mut height = 0u32;
    let mut samples_per_pixel = 1usize;
    let mut raw_bits_per_sample: Vec<u16> = Vec::new();
    let mut raw_sample_formats: Vec<SampleFormat> = Vec::new();
    let mut compression = Compression::None;
    let mut photometric = 1u16;
    let mut fill_order = 1u16;
    let mut rows_per_strip = 0usize;
    let mut planar = false;
    let mut predictor_tag = 1u16;
    let mut strip_offsets: Vec<u64> = Vec::new();
    let mut strip_counts: Vec<u64> = Vec::new();
    let mut tile_width = 0usize;
    let mut tile_length = 0usize;
    let mut tile_offsets: Vec<u64> = Vec::new();
    let mut tile_counts: Vec<u64> = Vec::new();
    let mut color_map: Vec<u16> = Vec::new();
    let mut extra_alpha = false;
    let mut resolution_x: Option<f64> = None;
    let mut resolution_y: Option<f64> = None;
    let mut resolution_unit: Option<u16> = None;

    for index in 0..count {
        let entry_offset = index
            .checked_mul(entry_size)
            .ok_or("The TIFF directory entry offset overflows")?;
        let at = body
            .checked_add(entry_offset)
            .ok_or("The TIFF directory entry offset overflows")?;
        let entry_end = at
            .checked_add(entry_size)
            .ok_or("The TIFF directory entry offset overflows")?;
        if entry_end > data.len() {
            return Err("Truncated TIFF IFD entry".into());
        }
        let tag = read_u16(at)?;
        let kind = read_u16(at + 2)?;
        let number = if big_tiff {
            read_u64(at + 4)?
        } else {
            u64::from(read_u32(at + 4)?)
        };
        let size = type_size(kind);
        let total = number
            .checked_mul(size as u64)
            .ok_or("The TIFF tag count overflows")?;
        let inline_limit = if big_tiff { 8usize } else { 4usize };
        let inline_at = at + if big_tiff { 12 } else { 8 };
        let value_at = if usize::try_from(total).is_ok_and(|t| t <= inline_limit) {
            inline_at
        } else {
            usize::try_from(if big_tiff {
                read_u64(inline_at)?
            } else {
                u64::from(read_u32(inline_at)?)
            })
            .map_err(|_| "The TIFF tag offset overflows")?
        };
        let read_value = |position: usize| -> Result<u64, String> {
            match size {
                1 => Ok(u64::from(
                    *data.get(position).ok_or("Truncated TIFF value")?,
                )),
                2 => Ok(u64::from(read_u16(position)?)),
                4 => Ok(u64::from(read_u32(position)?)),
                8 => read_u64(position),
                other => {
                    let end = position
                        .checked_add(other)
                        .ok_or("TIFF value offset overflow")?;
                    let slice = data.get(position..end).ok_or("Truncated TIFF value")?;
                    let mut buffer = [0u8; 8];
                    let take = slice.len().min(8);
                    buffer[..take].copy_from_slice(&slice[..take]);
                    Ok(if big_endian {
                        u64::from_be_bytes(buffer)
                    } else {
                        u64::from_le_bytes(buffer)
                    })
                }
            }
        };
        let element_pos = |item: u64| -> Result<usize, String> {
            let idx = usize::try_from(item).map_err(|_| "TIFF tag element index overflows")?;
            let off = idx
                .checked_mul(size)
                .ok_or("TIFF tag element offset overflows")?;
            value_at
                .checked_add(off)
                .ok_or_else(|| "TIFF tag element offset overflows".to_owned())
        };
        match tag {
            256 => {
                width = u32::try_from(read_value(value_at)?)
                    .map_err(|_| "TIFF ImageWidth overflows 32-bit range")?;
            }
            257 => {
                height = u32::try_from(read_value(value_at)?)
                    .map_err(|_| "TIFF ImageLength overflows 32-bit range")?;
            }
            258 => {
                if number == 0 {
                    return Err("TIFF BitsPerSample tag is empty".into());
                }
                let n =
                    usize::try_from(number).map_err(|_| "TIFF BitsPerSample count overflows")?;
                raw_bits_per_sample.clear();
                raw_bits_per_sample.reserve(n);
                for item in 0..number {
                    let b = u16::try_from(read_value(element_pos(item)?)?)
                        .map_err(|_| "TIFF BitsPerSample overflows 16-bit range")?;
                    raw_bits_per_sample.push(b);
                }
            }
            259 => {
                compression = match read_value(value_at)? {
                    1 => Compression::None,
                    5 => Compression::Lzw,
                    8 => Compression::Deflate,
                    32_946 => Compression::DeflateLegacy,
                    32_773 => Compression::PackBits,
                    other => return Err(format!("Unsupported TIFF compression {other}")),
                };
            }
            262 => {
                photometric = u16::try_from(read_value(value_at)?)
                    .map_err(|_| "TIFF PhotometricInterpretation overflows 16-bit range")?;
            }
            266 => {
                fill_order = u16::try_from(read_value(value_at)?)
                    .map_err(|_| "TIFF FillOrder overflows 16-bit range")?;
                if !matches!(fill_order, 1 | 2) {
                    return Err(format!("Unsupported TIFF FillOrder {fill_order}"));
                }
            }
            273 => {
                let n = usize::try_from(number).map_err(|_| "TIFF StripOffsets count overflows")?;
                strip_offsets.clear();
                strip_offsets.reserve(n);
                for item in 0..number {
                    strip_offsets.push(read_value(element_pos(item)?)?);
                }
            }
            277 => {
                samples_per_pixel = usize::try_from(read_value(value_at)?)
                    .map_err(|_| "TIFF SamplesPerPixel overflows")?
                    .max(1);
            }
            278 => {
                rows_per_strip = usize::try_from(read_value(value_at)?)
                    .map_err(|_| "TIFF RowsPerStrip overflows")?
                    .max(1);
            }
            279 => {
                let n =
                    usize::try_from(number).map_err(|_| "TIFF StripByteCounts count overflows")?;
                strip_counts.clear();
                strip_counts.reserve(n);
                for item in 0..number {
                    strip_counts.push(read_value(element_pos(item)?)?);
                }
            }
            282 => {
                if kind == 5 && number >= 1 {
                    resolution_x = Some(read_rational(value_at)?);
                }
            }
            283 => {
                if kind == 5 && number >= 1 {
                    resolution_y = Some(read_rational(value_at)?);
                }
            }
            284 => planar = read_value(value_at)? == 2,
            296 => {
                let unit = u16::try_from(read_value(value_at)?)
                    .map_err(|_| "TIFF ResolutionUnit overflows 16-bit range")?;
                resolution_unit = Some(unit);
            }
            317 => {
                let code = read_value(value_at)?;
                predictor_tag = match code {
                    1 => 1,
                    2 => 2,
                    3 => 3,
                    other => return Err(format!("Unsupported TIFF predictor {other}")),
                };
            }
            320 => {
                let n = usize::try_from(number).map_err(|_| "TIFF ColorMap count overflows")?;
                color_map.clear();
                color_map.reserve(n);
                for item in 0..number {
                    color_map.push(
                        u16::try_from(read_value(element_pos(item)?)?)
                            .map_err(|_| "TIFF ColorMap entry overflows 16-bit range")?,
                    );
                }
            }
            322 => {
                tile_width = usize::try_from(read_value(value_at)?)
                    .map_err(|_| "TIFF TileWidth overflows")?;
            }
            323 => {
                tile_length = usize::try_from(read_value(value_at)?)
                    .map_err(|_| "TIFF TileLength overflows")?;
            }
            324 => {
                let n = usize::try_from(number).map_err(|_| "TIFF TileOffsets count overflows")?;
                tile_offsets.clear();
                tile_offsets.reserve(n);
                for item in 0..number {
                    tile_offsets.push(read_value(element_pos(item)?)?);
                }
            }
            325 => {
                let n =
                    usize::try_from(number).map_err(|_| "TIFF TileByteCounts count overflows")?;
                tile_counts.clear();
                tile_counts.reserve(n);
                for item in 0..number {
                    tile_counts.push(read_value(element_pos(item)?)?);
                }
            }
            338 => extra_alpha = matches!(read_value(value_at)?, 1 | 2),
            339 => {
                if number == 0 {
                    return Err("TIFF SampleFormat tag is empty".into());
                }
                let n = usize::try_from(number).map_err(|_| "TIFF SampleFormat count overflows")?;
                raw_sample_formats.clear();
                raw_sample_formats.reserve(n);
                for item in 0..number {
                    let fmt = match read_value(element_pos(item)?)? {
                        1 => SampleFormat::Unsigned,
                        2 => SampleFormat::Signed,
                        3 => SampleFormat::Float,
                        other => return Err(format!("Unsupported TIFF SampleFormat {other}")),
                    };
                    raw_sample_formats.push(fmt);
                }
            }
            _ => {}
        }
    }

    let tiled = !tile_offsets.is_empty();
    if width == 0 || height == 0 || (!tiled && strip_offsets.is_empty()) {
        return Err("The TIFF picture has no geometry or no strip/tile table".into());
    }
    if tiled && (tile_width == 0 || tile_length == 0) {
        return Err("Tiled TIFF is missing valid TileWidth/TileLength".into());
    }

    let channels = samples_per_pixel.max(1);
    let channel_bits: Vec<u16> = if raw_bits_per_sample.is_empty() {
        vec![1; channels]
    } else if raw_bits_per_sample.len() == 1 && channels > 1 {
        vec![raw_bits_per_sample[0]; channels]
    } else if raw_bits_per_sample.len() >= channels {
        raw_bits_per_sample[..channels].to_vec()
    } else {
        return Err(format!(
            "TIFF BitsPerSample has {} entries for {channels} SamplesPerPixel",
            raw_bits_per_sample.len()
        ));
    };
    let channel_formats: Vec<SampleFormat> = if raw_sample_formats.is_empty() {
        vec![SampleFormat::Unsigned; channels]
    } else if raw_sample_formats.len() == 1 && channels > 1 {
        vec![raw_sample_formats[0]; channels]
    } else if raw_sample_formats.len() >= channels {
        raw_sample_formats[..channels].to_vec()
    } else {
        return Err(format!(
            "TIFF SampleFormat has {} entries for {channels} SamplesPerPixel",
            raw_sample_formats.len()
        ));
    };
    validate_channel_layouts(&channel_bits, &channel_formats)?;

    let bits_per_sample = channel_bits[0];
    let sample_format = channel_formats[0];
    if predictor_tag != 1 && !is_byte_aligned_channels(&channel_bits) {
        return Err(format!(
            "Unsupported TIFF predictor {predictor_tag} for non-byte-aligned channels {channel_bits:?}"
        ));
    }

    let width_usize = width as usize;
    let rows = height as usize;
    let row_bytes = packed_row_bytes_channels(width_usize, &channel_bits)?;
    let total_output_bytes = row_bytes
        .checked_mul(rows)
        .ok_or("The TIFF raster byte size overflows")?;
    let _out_lease = reserve_tiff_memory(total_output_bytes)?;
    let planes = if planar { channels } else { 1 };
    let byte_aligned_all = is_byte_aligned_channels(&channel_bits);
    let active_workers = resolve_workers(workers);

    let decode_unit_bytes = |offset_u64: u64,
                             count_opt: Option<u64>,
                             unit_width: usize,
                             unit_rows: usize,
                             unit_channel_bits: &[u16]|
     -> Result<Vec<u8>, String> {
        check_cancelled(cancel)?;
        let offset =
            usize::try_from(offset_u64).map_err(|_| "The TIFF strip/tile offset overflows")?;
        let length_u64 = match count_opt {
            Some(c) => c,
            None => u64::try_from(
                data.len()
                    .checked_sub(offset)
                    .ok_or("The TIFF strip/tile offset lies past the end of the file")?,
            )
            .map_err(|_| "The TIFF strip/tile length overflows")?,
        };
        let length =
            usize::try_from(length_u64).map_err(|_| "The TIFF strip/tile length overflows")?;
        let end = offset
            .checked_add(length)
            .ok_or("The TIFF strip/tile offset plus length overflows")?;
        let slice = data.get(offset..end).ok_or("Truncated TIFF strip/tile")?;
        let unit_row_bytes = packed_row_bytes_channels(unit_width, unit_channel_bits)?;
        let expected = unit_rows
            .checked_mul(unit_row_bytes)
            .ok_or("The TIFF strip/tile byte size overflows")?;
        let _unit_lease = reserve_tiff_memory(expected)?;
        let mut raw = match compression {
            Compression::None => {
                let mut v = Vec::new();
                v.try_reserve_exact(slice.len().max(expected))
                    .map_err(|err| format!("TIFF decode allocation failed: {err}"))?;
                v.extend_from_slice(slice);
                v
            }
            Compression::PackBits => crate::preview_stills::packbits_decode(slice, expected),
            Compression::Lzw => crate::preview_stills::tiff_lzw_decode(slice, expected)?,
            Compression::Deflate | Compression::DeflateLegacy => {
                let mut out = Vec::new();
                out.try_reserve_exact(expected)
                    .map_err(|err| format!("TIFF inflate allocation failed: {err}"))?;
                crate::preview_media_io::inflate_zlib_into_public(slice, &mut out, expected)?;
                out
            }
        };
        raw.resize(expected, 0);

        let unit_byte_aligned = is_byte_aligned_channels(unit_channel_bits);
        if fill_order == 2 && !unit_byte_aligned {
            for b in &mut raw {
                *b = b.reverse_bits();
            }
        }
        if predictor_tag == 3 {
            let uniform_bits = unit_channel_bits[0];
            if !unit_channel_bits.iter().all(|&b| b == uniform_bits) {
                return Err(format!(
                    "Floating-point predictor (3) requires uniform channel width per plane, got {unit_channel_bits:?}"
                ));
            }
            raw = undo_fp_predictor(
                &raw,
                unit_rows,
                unit_width * unit_channel_bits.len(),
                unit_channel_bits.len(),
                uniform_bits,
            )?;
        } else if unit_byte_aligned {
            if big_endian {
                normalize_row_endianness(&mut raw, unit_rows, unit_width, unit_channel_bits);
            }
            if predictor_tag == 2 {
                undo_predictor_channels(&mut raw, unit_rows, unit_width, unit_channel_bits);
            }
        }
        Ok(raw)
    };

    let samples: Vec<u8> = if !tiled {
        let strip_rows = if rows_per_strip == 0 {
            rows
        } else {
            rows_per_strip.min(rows)
        };
        let strip_count = rows.div_ceil(strip_rows);

        let decode_one_strip = |strip: usize| -> Result<Vec<u8>, String> {
            let first_row = strip * strip_rows;
            let last_row = (first_row + strip_rows).min(rows);
            let plane_rows = last_row - first_row;
            let mut decoded_planes: Vec<Vec<u8>> = Vec::with_capacity(planes);
            for plane in 0..planes {
                let entry = plane
                    .checked_mul(strip_count)
                    .and_then(|v| v.checked_add(strip))
                    .ok_or("The TIFF strip table index overflows")?;
                let offset_u64 = strip_offsets
                    .get(entry)
                    .copied()
                    .ok_or("The TIFF strip table is shorter than the plane count")?;
                let unit_bits: &[u16] = if planar {
                    &channel_bits[plane..plane + 1]
                } else {
                    &channel_bits
                };
                let raw = decode_unit_bytes(
                    offset_u64,
                    strip_counts.get(entry).copied(),
                    width_usize,
                    plane_rows,
                    unit_bits,
                )?;
                decoded_planes.push(raw);
            }
            if !planar {
                Ok(decoded_planes.into_iter().next().unwrap_or_default())
            } else {
                interleave_planes(
                    &decoded_planes,
                    width_usize,
                    plane_rows,
                    &channel_bits,
                    byte_aligned_all,
                )
            }
        };

        if strip_count <= 1 || active_workers == 1 {
            let mut out = Vec::new();
            out.try_reserve_exact(total_output_bytes)
                .map_err(|err| format!("TIFF output allocation failed: {err}"))?;
            for strip in 0..strip_count {
                out.extend_from_slice(&decode_one_strip(strip)?);
            }
            out
        } else {
            let strip_workers = active_workers.min(strip_count);
            let next_strip = AtomicUsize::new(0);
            let abort = AtomicBool::new(false);
            let slots: Mutex<Vec<Option<Vec<u8>>>> = Mutex::new(vec![None; strip_count]);
            let failure: Mutex<Option<String>> = Mutex::new(None);
            let worker = || loop {
                if abort.load(Ordering::Acquire) || check_cancelled(cancel).is_err() {
                    abort.store(true, Ordering::Release);
                    break;
                }
                let s = next_strip.fetch_add(1, Ordering::Relaxed);
                if s >= strip_count {
                    break;
                }
                match decode_one_strip(s) {
                    Ok(chunk) => {
                        slots.lock().unwrap_or_else(|p| p.into_inner())[s] = Some(chunk);
                    }
                    Err(err) => {
                        abort.store(true, Ordering::Release);
                        let mut fail = failure.lock().unwrap_or_else(|p| p.into_inner());
                        if fail.is_none() {
                            *fail = Some(err);
                        }
                        break;
                    }
                }
            };
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(strip_workers.saturating_sub(1));
                for _ in 1..strip_workers {
                    if let Ok(h) = std::thread::Builder::new().spawn_scoped(scope, worker) {
                        handles.push(h);
                    }
                }
                worker();
                for handle in handles {
                    let _ = handle.join();
                }
            });
            if let Some(err) = failure.into_inner().unwrap_or_else(|p| p.into_inner()) {
                return Err(err);
            }
            check_cancelled(cancel)?;
            let mut out = Vec::new();
            out.try_reserve_exact(total_output_bytes)
                .map_err(|err| format!("TIFF output allocation failed: {err}"))?;
            for chunk in slots.into_inner().unwrap_or_else(|p| p.into_inner()) {
                out.extend_from_slice(&chunk.ok_or("TIFF strip decoding terminated early")?);
            }
            out
        }
    } else {
        // Tiled TIFF decoding (contiguous or planar).
        let tiles_across = width_usize.div_ceil(tile_width);
        let tiles_down = rows.div_ceil(tile_length);
        let tiles_per_plane = tiles_across
            .checked_mul(tiles_down)
            .ok_or("The TIFF tile count overflows")?;

        let decode_one_tile = |tile_idx: usize| -> Result<Vec<u8>, String> {
            let mut decoded_planes: Vec<Vec<u8>> = Vec::with_capacity(planes);
            for plane in 0..planes {
                let entry = plane
                    .checked_mul(tiles_per_plane)
                    .and_then(|v| v.checked_add(tile_idx))
                    .ok_or("The TIFF tile table index overflows")?;
                let offset_u64 = tile_offsets
                    .get(entry)
                    .copied()
                    .ok_or("The TIFF tile table is shorter than expected")?;
                let unit_bits: &[u16] = if planar {
                    &channel_bits[plane..plane + 1]
                } else {
                    &channel_bits
                };
                let raw = decode_unit_bytes(
                    offset_u64,
                    tile_counts.get(entry).copied(),
                    tile_width,
                    tile_length,
                    unit_bits,
                )?;
                decoded_planes.push(raw);
            }
            if !planar {
                Ok(decoded_planes.into_iter().next().unwrap_or_default())
            } else {
                interleave_planes(
                    &decoded_planes,
                    tile_width,
                    tile_length,
                    &channel_bits,
                    byte_aligned_all,
                )
            }
        };

        let decoded_tiles: Vec<Vec<u8>> = if tiles_per_plane <= 1 || active_workers == 1 {
            let mut list = Vec::with_capacity(tiles_per_plane);
            for t in 0..tiles_per_plane {
                list.push(decode_one_tile(t)?);
            }
            list
        } else {
            let tile_workers = active_workers.min(tiles_per_plane);
            let next_tile = AtomicUsize::new(0);
            let abort = AtomicBool::new(false);
            let slots: Mutex<Vec<Option<Vec<u8>>>> = Mutex::new(vec![None; tiles_per_plane]);
            let failure: Mutex<Option<String>> = Mutex::new(None);
            let worker = || loop {
                if abort.load(Ordering::Acquire) || check_cancelled(cancel).is_err() {
                    abort.store(true, Ordering::Release);
                    break;
                }
                let t = next_tile.fetch_add(1, Ordering::Relaxed);
                if t >= tiles_per_plane {
                    break;
                }
                match decode_one_tile(t) {
                    Ok(chunk) => {
                        slots.lock().unwrap_or_else(|p| p.into_inner())[t] = Some(chunk);
                    }
                    Err(err) => {
                        abort.store(true, Ordering::Release);
                        let mut fail = failure.lock().unwrap_or_else(|p| p.into_inner());
                        if fail.is_none() {
                            *fail = Some(err);
                        }
                        break;
                    }
                }
            };
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(tile_workers.saturating_sub(1));
                for _ in 1..tile_workers {
                    if let Ok(h) = std::thread::Builder::new().spawn_scoped(scope, worker) {
                        handles.push(h);
                    }
                }
                worker();
                for handle in handles {
                    let _ = handle.join();
                }
            });
            if let Some(err) = failure.into_inner().unwrap_or_else(|p| p.into_inner()) {
                return Err(err);
            }
            check_cancelled(cancel)?;
            let mut list = Vec::with_capacity(tiles_per_plane);
            for chunk in slots.into_inner().unwrap_or_else(|p| p.into_inner()) {
                list.push(chunk.ok_or("TIFF tile decoding terminated early")?);
            }
            list
        };

        let mut out = try_alloc_vec_zeroed::<u8>(total_output_bytes)?;
        let tile_row_bytes = packed_row_bytes_channels(tile_width, &channel_bits)?;
        if byte_aligned_all {
            let pixel_bytes: usize = channel_bits.iter().map(|&b| usize::from(b / 8)).sum();
            for ty in 0..tiles_down {
                for tx in 0..tiles_across {
                    let tile = &decoded_tiles[ty * tiles_across + tx];
                    let x0 = tx * tile_width;
                    let y0 = ty * tile_length;
                    let copy_cols = tile_width.min(width_usize - x0);
                    let copy_rows = tile_length.min(rows - y0);
                    let copy_bytes = copy_cols * pixel_bytes;
                    for r in 0..copy_rows {
                        let src_off = r * tile_row_bytes;
                        let dst_off = (y0 + r) * row_bytes + x0 * pixel_bytes;
                        out[dst_off..dst_off + copy_bytes]
                            .copy_from_slice(&tile[src_off..src_off + copy_bytes]);
                    }
                }
            }
        } else {
            let mut full_row_samples = vec![0u64; width_usize * channels];
            let mut tile_samples = vec![0u64; tile_width * channels];
            for y in 0..rows {
                let ty = y / tile_length;
                let r = y % tile_length;
                full_row_samples.fill(0);
                for tx in 0..tiles_across {
                    let tile = &decoded_tiles[ty * tiles_across + tx];
                    let x0 = tx * tile_width;
                    let copy_cols = tile_width.min(width_usize - x0);
                    let src_row = &tile[r * tile_row_bytes..(r + 1) * tile_row_bytes];
                    unpack_single_row_bits(src_row, &mut tile_samples, tile_width, &channel_bits);
                    full_row_samples[x0 * channels..(x0 + copy_cols) * channels]
                        .copy_from_slice(&tile_samples[..copy_cols * channels]);
                }
                pack_single_row(
                    &full_row_samples,
                    &mut out[y * row_bytes..(y + 1) * row_bytes],
                    width_usize,
                    &channel_bits,
                    false,
                    false,
                );
            }
        }
        out
    };

    Ok(TiffPicture {
        width,
        height,
        samples_per_pixel: channels,
        bits_per_sample,
        bits_per_sample_per_channel: channel_bits,
        sample_format,
        sample_format_per_channel: channel_formats,
        photometric,
        compression,
        predictor: predictor_tag != 1,
        predictor_tag,
        planar,
        tiled,
        big_tiff,
        extra_samples_alpha: extra_alpha,
        color_map,
        resolution_x,
        resolution_y,
        resolution_unit,
        samples,
    })
}

/// Interleave separate planar buffers (each with its own channel bit width)
/// into the canonical contiguous raster layout.
fn interleave_planes(
    decoded_planes: &[Vec<u8>],
    width: usize,
    rows: usize,
    channel_bits: &[u16],
    byte_aligned_all: bool,
) -> Result<Vec<u8>, String> {
    let channels = channel_bits.len();
    let row_bytes = packed_row_bytes_channels(width, channel_bits)?;
    let total = rows
        .checked_mul(row_bytes)
        .ok_or("The TIFF interleaved strip size overflows")?;
    let mut out = try_alloc_vec_zeroed::<u8>(total)?;
    if byte_aligned_all {
        let mut plane_row_bytes = Vec::with_capacity(channels);
        let mut plane_widths = Vec::with_capacity(channels);
        for &b in channel_bits {
            let bw = usize::from(b / 8);
            plane_widths.push(bw);
            plane_row_bytes.push(width * bw);
        }
        let mut cursor = 0usize;
        for row in 0..rows {
            for col in 0..width {
                for p in 0..channels {
                    let bw = plane_widths[p];
                    let from = row * plane_row_bytes[p] + col * bw;
                    let end = (from + bw).min(decoded_planes[p].len());
                    let take = end.saturating_sub(from);
                    out[cursor..cursor + take].copy_from_slice(&decoded_planes[p][from..end]);
                    cursor += bw;
                }
            }
        }
    } else {
        let mut plane_samples: Vec<Vec<Sample>> = vec![vec![0u64; width]; channels];
        let mut row_interleaved = vec![0u64; width * channels];
        for row in 0..rows {
            for p in 0..channels {
                let pb = channel_bits[p];
                let prb = packed_row_bytes(width, pb)?;
                let src = &decoded_planes[p][row * prb..(row + 1) * prb];
                if pb >= 8 && pb % 8 == 0 {
                    let bw = usize::from(pb / 8);
                    for col in 0..width {
                        plane_samples[p][col] =
                            u64_from_le_bytes_slice(&src[col * bw..(col + 1) * bw], bw);
                    }
                } else {
                    unpack_single_row_bits(src, &mut plane_samples[p], width, &[pb]);
                }
            }
            for col in 0..width {
                for p in 0..channels {
                    row_interleaved[col * channels + p] = plane_samples[p][col];
                }
            }
            pack_single_row(
                &row_interleaved,
                &mut out[row * row_bytes..(row + 1) * row_bytes],
                width,
                channel_bits,
                false,
                false,
            );
        }
    }
    Ok(out)
}

/// Convert big-endian byte-aligned per-channel samples in `raw` to
/// little-endian in place.
fn normalize_row_endianness(raw: &mut [u8], rows: usize, width: usize, channel_bits: &[u16]) {
    let pixel_bytes: usize = channel_bits.iter().map(|&b| usize::from(b / 8)).sum();
    let row_bytes = width * pixel_bytes;
    for row in 0..rows {
        let row_base = row * row_bytes;
        for col in 0..width {
            let mut cursor = row_base + col * pixel_bytes;
            for &bits in channel_bits {
                let bw = usize::from(bits / 8);
                if bw >= 2 && cursor + bw <= raw.len() {
                    raw[cursor..cursor + bw].reverse();
                }
                cursor += bw;
            }
        }
    }
}

/// Restore the horizontal differencing predictor (Predictor = 2) for uniform
/// or mixed byte-aligned per-channel widths.
fn undo_predictor_channels(raw: &mut [u8], rows: usize, width: usize, channel_bits: &[u16]) {
    if width <= 1 {
        return;
    }
    let channels = channel_bits.len();
    let mut offsets = Vec::with_capacity(channels);
    let mut pixel_bytes = 0usize;
    for &bits in channel_bits {
        let bw = usize::from(bits / 8);
        offsets.push((pixel_bytes, bw, sample_mask(bits)));
        pixel_bytes += bw;
    }
    let row_bytes = width * pixel_bytes;
    for row in 0..rows {
        let row_base = row * row_bytes;
        for col in 1..width {
            let cur_px = row_base + col * pixel_bytes;
            let prev_px = row_base + (col - 1) * pixel_bytes;
            for &(off, bw, mask) in &offsets {
                let at = cur_px + off;
                let prev = prev_px + off;
                if at + bw > raw.len() || prev + bw > raw.len() {
                    continue;
                }
                let current = u64_from_le_bytes_slice(&raw[at..at + bw], bw);
                let before = u64_from_le_bytes_slice(&raw[prev..prev + bw], bw);
                let bytes = (current.wrapping_add(before) & mask).to_le_bytes();
                raw[at..at + bw].copy_from_slice(&bytes[..bw]);
            }
        }
    }
}

/// Restore TIFF Technical Note 3 floating-point horizontal differencing
/// (Predictor = 3) into little-endian normalized sample bytes.
fn undo_fp_predictor(
    raw: &[u8],
    rows: usize,
    row_samples: usize,
    stride: usize,
    bits: u16,
) -> Result<Vec<u8>, String> {
    let byte_width = usize::from(bits / 8);
    let row_bytes = row_samples
        .checked_mul(byte_width)
        .ok_or("The TIFF floating-point row size overflows")?;
    let total = rows
        .checked_mul(row_bytes)
        .ok_or("The TIFF floating-point strip size overflows")?;
    let mut out = try_alloc_vec_zeroed::<u8>(total)?;
    let step = stride.min(row_bytes);
    let mut scratch = vec![0u8; row_bytes];
    for row in 0..rows {
        let src_start = row * row_bytes;
        let src_end = (src_start + row_bytes).min(raw.len());
        scratch.fill(0);
        let take = src_end.saturating_sub(src_start);
        scratch[..take].copy_from_slice(&raw[src_start..src_end]);
        for i in step..row_bytes {
            scratch[i] = scratch[i].wrapping_add(scratch[i - step]);
        }
        let dst_row = &mut out[row * row_bytes..(row + 1) * row_bytes];
        for s in 0..row_samples {
            for b in 0..byte_width {
                dst_row[s * byte_width + (byte_width - 1 - b)] = scratch[b * row_samples + s];
            }
        }
    }
    Ok(out)
}

fn u64_from_le_bytes_slice(slice: &[u8], width: usize) -> u64 {
    let mut buffer = [0u8; 8];
    buffer[..width.min(8)].copy_from_slice(&slice[..slice.len().min(8)]);
    u64::from_le_bytes(buffer)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(width: u32, height: u32) -> Vec<u16> {
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                rgba.push(((x * 977 + y * 31) % 65_536) as u16);
                rgba.push(((x * 613 + y * 197) % 65_536) as u16);
                rgba.push(((x * 271 + y * 811) % 65_536) as u16);
                rgba.push(((x + y) % 65_536) as u16);
            }
        }
        rgba
    }

    fn round_trip(
        width: u32,
        height: u32,
        format: PixelFormat,
        bits: u16,
        sample_format: SampleFormat,
        configure: impl Fn(&mut EncodeOptions),
    ) {
        let rgba = fixture(width, height);
        let alpha = format == PixelFormat::Rgba;
        let mut options = EncodeOptions::default();
        configure(&mut options);
        let file = encode(
            width,
            height,
            &rgba,
            alpha,
            format,
            bits,
            sample_format,
            &options,
        )
        .expect("the picture encodes");
        let read = decode(&file).expect("the picture decodes");
        assert_eq!(read.width, width);
        assert_eq!(read.height, height);
        assert_eq!(read.samples_per_pixel, format.samples());
        assert_eq!(read.bits_per_sample, bits);
        assert_eq!(
            read.bits_per_sample_per_channel,
            vec![bits; format.samples()]
        );
        assert_eq!(read.sample_format, sample_format);
        assert_eq!(
            read.sample_format_per_channel,
            vec![sample_format; format.samples()]
        );
        let expected = raster(width, height, &rgba, alpha, format, bits, sample_format)
            .expect("the raster builds");
        let expected_bytes = pack_raster(&expected, width, height, format.samples(), bits)
            .expect("the raster packs");
        assert_eq!(read.samples, expected_bytes);
        assert_eq!(
            read.predictor_tag,
            options.effective_predictor_tag(bits, sample_format)
        );
        assert_eq!(
            read.predictor,
            options.effective_predictor(bits, sample_format)
        );
    }

    #[test]
    fn every_compression_round_trips() {
        for compression in [
            Compression::None,
            Compression::PackBits,
            Compression::Lzw,
            Compression::Deflate,
            Compression::DeflateLegacy,
        ] {
            round_trip(
                17,
                13,
                PixelFormat::Rgba,
                16,
                SampleFormat::Unsigned,
                |options| {
                    options.compression = compression;
                },
            );
        }
        assert_eq!(Compression::DeflateLegacy.tag(), 32_946);
        assert_eq!(Compression::DeflateLegacy.label(), "deflate_legacy");
        assert_eq!(
            Compression::parse("deflate_legacy").unwrap(),
            Compression::DeflateLegacy
        );
    }

    #[test]
    fn every_bit_depth_and_format_round_trips() {
        for format in [
            PixelFormat::Gray,
            PixelFormat::Rgb,
            PixelFormat::Rgba,
            PixelFormat::Cmyk,
        ] {
            for (bits, sample_format) in [
                (1u16, SampleFormat::Unsigned),
                (2, SampleFormat::Unsigned),
                (4, SampleFormat::Unsigned),
                (8, SampleFormat::Unsigned),
                (10, SampleFormat::Unsigned),
                (12, SampleFormat::Unsigned),
                (16, SampleFormat::Unsigned),
                (24, SampleFormat::Unsigned),
                (32, SampleFormat::Unsigned),
                (64, SampleFormat::Unsigned),
                (8, SampleFormat::Signed),
                (12, SampleFormat::Signed),
                (16, SampleFormat::Signed),
                (32, SampleFormat::Signed),
                (64, SampleFormat::Signed),
                (16, SampleFormat::Float),
                (24, SampleFormat::Float),
                (32, SampleFormat::Float),
                (64, SampleFormat::Float),
            ] {
                round_trip(11, 7, format, bits, sample_format, |options| {
                    options.compression = Compression::Deflate;
                });
            }
        }
    }

    #[test]
    fn mixed_per_channel_bits_and_sample_formats_round_trip_contiguous_and_planar() {
        let rgba = fixture(13, 9);
        // TIFF 6.0 mixed component widths: 5/6/5 RGB, 10/12/10 RGB, 16/8/16 RGB,
        // and mixed float RGB + unsigned 16-bit alpha.
        let cases: Vec<(PixelFormat, Vec<u16>, Vec<SampleFormat>, bool, bool, bool)> = vec![
            (
                PixelFormat::Rgb,
                vec![5, 6, 5],
                vec![SampleFormat::Unsigned; 3],
                false,
                false,
                false,
            ),
            (
                PixelFormat::Rgb,
                vec![5, 6, 5],
                vec![SampleFormat::Unsigned; 3],
                true,
                false,
                false,
            ),
            (
                PixelFormat::Rgb,
                vec![10, 12, 10],
                vec![SampleFormat::Unsigned; 3],
                false,
                false,
                true,
            ),
            (
                PixelFormat::Rgb,
                vec![16, 8, 16],
                vec![SampleFormat::Unsigned; 3],
                false,
                true,
                true,
            ),
            (
                PixelFormat::Rgb,
                vec![16, 8, 16],
                vec![SampleFormat::Unsigned; 3],
                true,
                true,
                true,
            ),
            (
                PixelFormat::Rgba,
                vec![32, 32, 32, 16],
                vec![
                    SampleFormat::Float,
                    SampleFormat::Float,
                    SampleFormat::Float,
                    SampleFormat::Unsigned,
                ],
                false,
                false,
                true,
            ),
            (
                PixelFormat::Rgba,
                vec![16, 16, 16, 8],
                vec![
                    SampleFormat::Signed,
                    SampleFormat::Signed,
                    SampleFormat::Signed,
                    SampleFormat::Unsigned,
                ],
                true,
                true,
                false,
            ),
        ];
        for (fmt, bits, fmts, planar, predictor, big_endian) in cases {
            let alpha = fmt == PixelFormat::Rgba;
            let mut opts = EncodeOptions::default();
            opts.compression = Compression::Deflate;
            opts.planar = planar;
            opts.predictor = predictor;
            opts.big_endian = big_endian;
            opts.rows_per_strip = 4;
            opts.channel_bits = Some(bits.clone());
            opts.channel_sample_formats = Some(fmts.clone());

            let encoded = encode(13, 9, &rgba, alpha, fmt, bits[0], fmts[0], &opts)
                .expect("mixed per-channel TIFF encodes");
            let decoded = decode(&encoded).expect("mixed per-channel TIFF decodes");
            assert_eq!(decoded.bits_per_sample_per_channel, bits);
            assert_eq!(decoded.sample_format_per_channel, fmts);
            let expected =
                raster_channels(13, 9, &rgba, alpha, fmt, &bits, &fmts, 0, None).unwrap();
            let expected_bytes = pack_raster_channels(&expected, 13, 9, &bits, 0, None).unwrap();
            assert_eq!(decoded.samples, expected_bytes);
            let converted = decoded.to_rgba16().expect("mixed TIFF converts to rgba16");
            assert_eq!(converted.len(), 13 * 9 * 4);
            // The product still decoder must also read mixed-channel TIFFs.
            let still = crate::preview_stills::decode_tiff_bytes(&encoded, 1 << 30)
                .expect("product still decoder reads mixed-channel TIFF");
            assert_eq!(still.width, 13);
            assert_eq!(still.height, 9);
            assert_eq!(still.rgba16, converted);
        }
    }

    #[test]
    fn multicore_single_frame_matches_serial_bit_for_bit() {
        let rgba = fixture(64, 48);
        for (rows_per_strip, planar, predictor) in [
            (0u32, false, false),
            (0, false, true),
            (8, false, true),
            (8, true, true),
        ] {
            let mut serial_opts = EncodeOptions::default();
            serial_opts.compression = Compression::Deflate;
            serial_opts.rows_per_strip = rows_per_strip;
            serial_opts.planar = planar;
            serial_opts.predictor = predictor;
            serial_opts.workers = 1;

            let mut parallel_opts = serial_opts.clone();
            parallel_opts.workers = 4;

            let serial_bytes = encode(
                64,
                48,
                &rgba,
                true,
                PixelFormat::Rgba,
                16,
                SampleFormat::Unsigned,
                &serial_opts,
            )
            .unwrap();
            let parallel_bytes = encode(
                64,
                48,
                &rgba,
                true,
                PixelFormat::Rgba,
                16,
                SampleFormat::Unsigned,
                &parallel_opts,
            )
            .unwrap();
            assert_eq!(
                serial_bytes, parallel_bytes,
                "multicore single-frame encode must be deterministic"
            );
            let dec_serial = decode_with_workers(&serial_bytes, 1, None).unwrap();
            let dec_parallel = decode_with_workers(&parallel_bytes, 4, None).unwrap();
            assert_eq!(dec_serial.samples, dec_parallel.samples);
        }
    }

    #[test]
    fn encode_and_decode_honour_cancellation() {
        let rgba = fixture(32, 32);
        let cancel = AtomicBool::new(true);
        let err = encode_with_cancel(
            32,
            32,
            &rgba,
            true,
            PixelFormat::Rgba,
            16,
            SampleFormat::Unsigned,
            &EncodeOptions::default(),
            Some(&cancel),
        )
        .unwrap_err();
        assert!(err.to_ascii_lowercase().contains("cancel"), "{err}");

        let valid = encode(
            16,
            16,
            &fixture(16, 16),
            false,
            PixelFormat::Rgb,
            8,
            SampleFormat::Unsigned,
            &EncodeOptions::default(),
        )
        .unwrap();
        let dec_err = decode_with_workers(&valid, 0, Some(&cancel)).unwrap_err();
        assert!(dec_err.to_ascii_lowercase().contains("cancel"), "{dec_err}");
    }

    #[test]
    fn tiled_tiff_decodes_cleanly() {
        // Construct a minimal valid classic little-endian tiled 10x10 8-bit RGB
        // TIFF with 8x8 tiles (2x2 = 4 tiles).
        let width = 10u32;
        let height = 10u32;
        let tile_w = 8usize;
        let tile_h = 8usize;
        let mut expected = vec![0u8; (width * height * 3) as usize];
        for y in 0..height as usize {
            for x in 0..width as usize {
                let p = (y * width as usize + x) * 3;
                expected[p] = (x * 23) as u8;
                expected[p + 1] = (y * 25) as u8;
                expected[p + 2] = ((x + y) * 11) as u8;
            }
        }
        let mut tiles: Vec<Vec<u8>> = Vec::new();
        for ty in 0..2 {
            for tx in 0..2 {
                let mut buf = vec![0u8; tile_w * tile_h * 3];
                for r in 0..tile_h {
                    let y = ty * tile_h + r;
                    if y >= height as usize {
                        continue;
                    }
                    for c in 0..tile_w {
                        let x = tx * tile_w + c;
                        if x >= width as usize {
                            continue;
                        }
                        let src = (y * width as usize + x) * 3;
                        let dst = (r * tile_w + c) * 3;
                        buf[dst..dst + 3].copy_from_slice(&expected[src..src + 3]);
                    }
                }
                tiles.push(buf);
            }
        }
        // Build classic TIFF with 10 IFD entries (tags 256, 257, 258, 259, 262, 277, 322, 323, 324, 325).
        let mut file = Vec::new();
        file.extend_from_slice(b"II");
        file.extend_from_slice(&42u16.to_le_bytes());
        file.extend_from_slice(&8u32.to_le_bytes()); // IFD at 8
        let ifd_entries = 10u16;
        file.extend_from_slice(&ifd_entries.to_le_bytes());
        let after_ifd = 8 + 2 + (ifd_entries as usize) * 12 + 4;
        let bps_off = after_ifd as u32;
        let tile_offs_off = bps_off + 6;
        let tile_cnts_off = tile_offs_off + 16;
        let data_start = tile_cnts_off + 16;

        let push_entry = |f: &mut Vec<u8>, tag: u16, kind: u16, count: u32, val: u32| {
            f.extend_from_slice(&tag.to_le_bytes());
            f.extend_from_slice(&kind.to_le_bytes());
            f.extend_from_slice(&count.to_le_bytes());
            f.extend_from_slice(&val.to_le_bytes());
        };
        push_entry(&mut file, 256, 3, 1, width);
        push_entry(&mut file, 257, 3, 1, height);
        push_entry(&mut file, 258, 3, 3, bps_off);
        push_entry(&mut file, 259, 3, 1, 1);
        push_entry(&mut file, 262, 3, 1, 2);
        push_entry(&mut file, 277, 3, 1, 3);
        push_entry(&mut file, 322, 3, 1, tile_w as u32);
        push_entry(&mut file, 323, 3, 1, tile_h as u32);
        push_entry(&mut file, 324, 4, 4, tile_offs_off);
        push_entry(&mut file, 325, 4, 4, tile_cnts_off);
        file.extend_from_slice(&0u32.to_le_bytes());
        for _ in 0..3 {
            file.extend_from_slice(&8u16.to_le_bytes());
        }
        let mut cursor = data_start;
        for tile in &tiles {
            file.extend_from_slice(&cursor.to_le_bytes());
            cursor += tile.len() as u32;
        }
        for tile in &tiles {
            file.extend_from_slice(&(tile.len() as u32).to_le_bytes());
        }
        for tile in &tiles {
            file.extend_from_slice(tile);
        }
        let pic = decode(&file).expect("tiled TIFF decodes");
        assert!(pic.tiled);
        assert_eq!(pic.width, width);
        assert_eq!(pic.height, height);
        assert_eq!(pic.samples, expected);
    }

    #[test]
    fn predictor_strips_and_planar_round_trip() {
        round_trip(
            23,
            19,
            PixelFormat::Rgba,
            16,
            SampleFormat::Unsigned,
            |options| {
                options.predictor = true;
                options.compression = Compression::Lzw;
            },
        );
        round_trip(
            23,
            19,
            PixelFormat::Rgb,
            8,
            SampleFormat::Unsigned,
            |options| {
                options.rows_per_strip = 4;
                options.compression = Compression::PackBits;
            },
        );
        round_trip(
            23,
            19,
            PixelFormat::Rgba,
            16,
            SampleFormat::Unsigned,
            |options| {
                options.planar = true;
                options.compression = Compression::Deflate;
            },
        );
        round_trip(
            23,
            19,
            PixelFormat::Rgba,
            16,
            SampleFormat::Unsigned,
            |options| {
                options.planar = true;
                options.predictor = true;
                options.rows_per_strip = 5;
                options.compression = Compression::Deflate;
            },
        );
    }

    #[test]
    fn big_tiff_and_big_endian_round_trip() {
        round_trip(
            19,
            11,
            PixelFormat::Rgba,
            16,
            SampleFormat::Unsigned,
            |options| {
                options.big_tiff = true;
                options.compression = Compression::Deflate;
            },
        );
        round_trip(
            19,
            11,
            PixelFormat::Rgba,
            16,
            SampleFormat::Unsigned,
            |options| {
                options.big_endian = true;
                options.compression = Compression::Lzw;
            },
        );
        round_trip(
            19,
            11,
            PixelFormat::Gray,
            32,
            SampleFormat::Float,
            |options| {
                options.big_tiff = true;
                options.big_endian = true;
                options.predictor = true;
            },
        );
    }

    #[test]
    fn the_product_still_decoder_reads_the_written_files() {
        let rgba = fixture(32, 24);
        for compression in [
            Compression::None,
            Compression::PackBits,
            Compression::Lzw,
            Compression::Deflate,
            Compression::DeflateLegacy,
        ] {
            let mut options = EncodeOptions::default();
            options.compression = compression;
            let file = encode(
                32,
                24,
                &rgba,
                true,
                PixelFormat::Rgba,
                16,
                SampleFormat::Unsigned,
                &options,
            )
            .expect("the picture encodes");
            let frame = crate::preview_stills::decode_tiff_bytes(&file, 1 << 30)
                .expect("the product still decoder reads the file");
            assert_eq!(frame.width, 32);
            assert_eq!(frame.height, 24);
            assert_eq!(frame.rgba16, rgba);
        }
    }

    #[test]
    fn the_reader_reports_the_written_header() {
        let rgba = fixture(9, 5);
        let mut options = EncodeOptions::default();
        options.compression = Compression::Deflate;
        options.predictor = true;
        options.rows_per_strip = 2;
        let file = encode(
            9,
            5,
            &rgba,
            true,
            PixelFormat::Rgba,
            16,
            SampleFormat::Unsigned,
            &options,
        )
        .expect("the picture encodes");
        let read = decode(&file).expect("the picture decodes");
        assert!(!read.big_tiff);
        assert!(read.predictor);
        assert_eq!(read.compression, Compression::Deflate);
        let converted = read.to_rgba16().expect("the picture converts");
        assert_eq!(converted, rgba);
    }

    #[test]
    fn signed_samples_preserve_tonal_range_and_sample_format_tag() {
        let rgba: Vec<u16> = vec![
            0, 0, 0, 65_535, 32_768, 32_768, 32_768, 65_535, 65_535, 65_535, 65_535, 65_535,
        ];
        for bits in [8u16, 16, 32, 64] {
            let file = encode(
                3,
                1,
                &rgba,
                false,
                PixelFormat::Gray,
                bits,
                SampleFormat::Signed,
                &EncodeOptions::default(),
            )
            .expect("signed encodes");
            let read = decode(&file).expect("signed decodes");
            assert_eq!(read.sample_format, SampleFormat::Signed);
            assert_eq!(read.bits_per_sample, bits);
            match bits {
                8 => {
                    assert_eq!(read.samples[0] as i8, i8::MIN);
                    assert_eq!(read.samples[1] as i8, 0i8);
                    assert_eq!(read.samples[2] as i8, i8::MAX);
                }
                16 => {
                    assert_eq!(
                        i16::from_le_bytes([read.samples[0], read.samples[1]]),
                        i16::MIN
                    );
                    assert_eq!(i16::from_le_bytes([read.samples[2], read.samples[3]]), 0i16);
                    assert_eq!(
                        i16::from_le_bytes([read.samples[4], read.samples[5]]),
                        i16::MAX
                    );
                }
                32 => {
                    assert_eq!(
                        i32::from_le_bytes(read.samples[0..4].try_into().unwrap()),
                        i32::MIN
                    );
                    assert_eq!(
                        i32::from_le_bytes(read.samples[8..12].try_into().unwrap()),
                        i32::MAX
                    );
                }
                64 => {
                    assert_eq!(
                        i64::from_le_bytes(read.samples[0..8].try_into().unwrap()),
                        i64::MIN
                    );
                    assert_eq!(
                        i64::from_le_bytes(read.samples[16..24].try_into().unwrap()),
                        i64::MAX
                    );
                }
                _ => unreachable!(),
            }
            let back = read.to_rgba16().expect("signed converts back");
            assert_eq!(back[0], 0, "{bits}-bit signed black");
            assert!(
                (i32::from(back[4]) - 32_768).abs() <= 257,
                "{bits}-bit signed mid"
            );
            assert_eq!(back[8], 65_535, "{bits}-bit signed white");

            let still = crate::preview_stills::decode_tiff_bytes(&file, 1 << 30)
                .expect("still decoder reads signed TIFF");
            assert_eq!(still.rgba16[0], 0, "{bits}-bit still decoder black");
            assert_eq!(still.rgba16[8], 65_535, "{bits}-bit still decoder white");
        }
    }

    #[test]
    fn bit_depths_pack_1bit_and_preserve_64bit_int_and_16_32_64_float() {
        let mut bw = Vec::with_capacity(11 * 3 * 4);
        for y in 0..3u32 {
            for x in 0..11u32 {
                let on = ((x + y) % 2 == 0) as u16 * 65_535;
                bw.extend_from_slice(&[on, on, on, 65_535]);
            }
        }
        let file1 = encode(
            11,
            3,
            &bw,
            false,
            PixelFormat::Gray,
            1,
            SampleFormat::Unsigned,
            &EncodeOptions::default(),
        )
        .expect("1-bit encodes");
        let read1 = decode(&file1).expect("1-bit decodes");
        assert_eq!(read1.bits_per_sample, 1);
        assert_eq!(read1.samples.len(), 3 * 2);
        assert_eq!(read1.samples[0], 0b1010_1010);
        assert_eq!(read1.samples[1], 0b1010_0000);
        assert_eq!(read1.to_rgba16().unwrap(), bw);
        round_trip(
            11,
            5,
            PixelFormat::Rgba,
            1,
            SampleFormat::Unsigned,
            |opts| {
                opts.planar = true;
                opts.compression = Compression::Deflate;
            },
        );

        let bw2 = vec![0u16, 0, 0, 65_535, 65_535, 65_535, 65_535, 65_535];
        let file64u = encode(
            2,
            1,
            &bw2,
            false,
            PixelFormat::Gray,
            64,
            SampleFormat::Unsigned,
            &EncodeOptions::default(),
        )
        .expect("64-bit unsigned encodes");
        let read64u = decode(&file64u).expect("64-bit unsigned decodes");
        assert_eq!(
            u64::from_le_bytes(read64u.samples[0..8].try_into().unwrap()),
            0
        );
        assert_eq!(
            u64::from_le_bytes(read64u.samples[8..16].try_into().unwrap()),
            u64::MAX
        );
        assert_eq!(read64u.to_rgba16().unwrap(), bw2);

        for bits in [16u16, 24, 32, 64] {
            for predict in [false, true] {
                let mut opts = EncodeOptions::default();
                opts.compression = Compression::Deflate;
                opts.predictor = predict;
                let file = encode(
                    2,
                    1,
                    &bw2,
                    false,
                    PixelFormat::Gray,
                    bits,
                    SampleFormat::Float,
                    &opts,
                )
                .expect("float encodes");
                let read = decode(&file).expect("float decodes");
                assert_eq!(read.sample_format, SampleFormat::Float);
                assert_eq!(read.bits_per_sample, bits);
                assert_eq!(read.predictor_tag, if predict { 3 } else { 1 });
                match bits {
                    16 => {
                        assert_eq!(
                            u16::from_le_bytes([read.samples[0], read.samples[1]]),
                            0x0000
                        );
                        assert_eq!(
                            u16::from_le_bytes([read.samples[2], read.samples[3]]),
                            0x3C00
                        );
                    }
                    24 => {
                        assert_eq!(&read.samples[0..3], &[0, 0, 0]);
                        assert_eq!(
                            f24_to_f32(u32::from_le_bytes([
                                read.samples[3],
                                read.samples[4],
                                read.samples[5],
                                0
                            ])),
                            1.0
                        );
                    }
                    32 => {
                        assert_eq!(
                            f32::from_le_bytes(read.samples[0..4].try_into().unwrap()),
                            0.0
                        );
                        assert_eq!(
                            f32::from_le_bytes(read.samples[4..8].try_into().unwrap()),
                            1.0
                        );
                    }
                    64 => {
                        assert_eq!(
                            f64::from_le_bytes(read.samples[0..8].try_into().unwrap()),
                            0.0
                        );
                        assert_eq!(
                            f64::from_le_bytes(read.samples[8..16].try_into().unwrap()),
                            1.0
                        );
                    }
                    _ => unreachable!(),
                }
                assert_eq!(read.to_rgba16().unwrap(), bw2);
            }
        }

        // Unsupported combinations are refused cleanly.
        assert!(encode(
            2,
            1,
            &bw2,
            false,
            PixelFormat::Gray,
            1,
            SampleFormat::Signed,
            &EncodeOptions::default()
        )
        .is_err());
        assert!(encode(
            2,
            1,
            &bw2,
            false,
            PixelFormat::Gray,
            1,
            SampleFormat::Float,
            &EncodeOptions::default()
        )
        .is_err());
        assert!(encode(
            2,
            1,
            &bw2,
            false,
            PixelFormat::Gray,
            8,
            SampleFormat::Float,
            &EncodeOptions::default()
        )
        .is_err());
        assert!(encode(
            2,
            1,
            &bw2,
            false,
            PixelFormat::Gray,
            0,
            SampleFormat::Unsigned,
            &EncodeOptions::default()
        )
        .is_err());
        assert!(encode(
            2,
            1,
            &bw2,
            false,
            PixelFormat::Gray,
            65,
            SampleFormat::Unsigned,
            &EncodeOptions::default()
        )
        .is_err());
    }

    #[test]
    fn resolution_units_follow_tiff_tag_296_spec() {
        assert_eq!(EncodeOptions::default().resolution_unit, 2);
        let rgba = fixture(4, 4);
        for unit in [1u16, 2, 3] {
            let mut opts = EncodeOptions::default();
            opts.resolution_x = 300.0;
            opts.resolution_y = 150.0;
            opts.resolution_unit = unit;
            let file = encode(
                4,
                4,
                &rgba,
                false,
                PixelFormat::Rgb,
                8,
                SampleFormat::Unsigned,
                &opts,
            )
            .expect("resolution unit encodes");
            let read = decode(&file).expect("resolution unit decodes");
            assert_eq!(read.resolution_unit, Some(unit));
            assert!((read.resolution_x.unwrap() - 300.0).abs() < 1e-3);
            assert!((read.resolution_y.unwrap() - 150.0).abs() < 1e-3);
        }
        for bad in [0u16, 4] {
            let mut opts = EncodeOptions::default();
            opts.resolution_x = 72.0;
            opts.resolution_y = 72.0;
            opts.resolution_unit = bad;
            assert!(encode(
                4,
                4,
                &rgba,
                false,
                PixelFormat::Rgb,
                8,
                SampleFormat::Unsigned,
                &opts
            )
            .is_err());
        }
    }

    #[test]
    fn effective_predictor_matches_encoded_tag_317() {
        let rgba = fixture(8, 4);
        for (compression, bits, sample_format, want_tag) in [
            (Compression::None, 16u16, SampleFormat::Unsigned, 1u16),
            (Compression::PackBits, 16, SampleFormat::Unsigned, 1),
            (Compression::Deflate, 1, SampleFormat::Unsigned, 1),
            (Compression::Lzw, 16, SampleFormat::Unsigned, 2),
            (Compression::Deflate, 64, SampleFormat::Signed, 2),
            (Compression::Deflate, 64, SampleFormat::Float, 3),
        ] {
            let mut opts = EncodeOptions::default();
            opts.compression = compression;
            opts.predictor = true;
            let file = encode(
                8,
                4,
                &rgba,
                false,
                PixelFormat::Rgb,
                bits,
                sample_format,
                &opts,
            )
            .expect("encodes");
            let read = decode(&file).expect("decodes");
            assert_eq!(read.predictor_tag, want_tag);
            assert_eq!(read.predictor, want_tag != 1);
            assert_eq!(opts.effective_predictor_tag(bits, sample_format), want_tag);
            assert_eq!(opts.effective_predictor(bits, sample_format), want_tag != 1);
        }
    }

    #[test]
    fn decode_refuses_overflowing_offsets_instead_of_wrapping() {
        let mut big = Vec::new();
        big.extend_from_slice(b"II");
        big.extend_from_slice(&43u16.to_le_bytes());
        big.extend_from_slice(&8u16.to_le_bytes());
        big.extend_from_slice(&0u16.to_le_bytes());
        big.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(decode(&big).is_err());

        let rgba = fixture(4, 4);
        let mut valid = encode(
            4,
            4,
            &rgba,
            false,
            PixelFormat::Gray,
            8,
            SampleFormat::Unsigned,
            &EncodeOptions::default(),
        )
        .unwrap();
        valid.truncate(valid.len() - 4);
        assert!(decode(&valid).is_err());
    }
}
