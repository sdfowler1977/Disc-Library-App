//! Pure-Rust TIFF picture codec: an encoder for classic and BigTIFF files and
//! a reader that reads back what was written.
//!
//! The encoder writes baseline TIFF (Tag Image File Format revision 6.0) and
//! BigTIFF (revision 5.0) files with 1, 8, 16, 32 and 64-bit samples, unsigned,
//! signed or IEEE 754 floating-point sample storage, grayscale, RGB, RGBA and
//! separated (CMYK) colour layouts, contiguous or planar sample storage, one
//! strip or many, and the none, PackBits, LZW and Deflate compressions with or
//! without horizontal differencing or floating-point prediction.
//!
//! 100% pure Rust, zero `unsafe`, zero external crates or binaries (R1).

mod compress;

pub use compress::{adler32, lzw_encode, packbits_encode, zlib_encode};

/// The storage a TIFF sample uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFormat {
    /// Unsigned integer samples.
    Unsigned,
    /// Signed integer samples.
    Signed,
    /// IEEE 754 floating-point samples (16, 32, or 64-bit).
    Float,
}

/// Validate a `(bits_per_sample, sample_format)` combination against the TIFF
/// specification.
///
/// - Unsigned integers support 1 (packed bi-level), 8, 16, 32, and 64 bits.
/// - Two's complement signed integers support 8, 16, 32, and 64 bits.
/// - IEEE 754 floating-point samples support 16 (binary16), 32 (binary32),
///   and 64 (binary64) bits.
pub fn validate_sample_layout(bits: u16, sample_format: SampleFormat) -> Result<(), String> {
    let valid = match sample_format {
        SampleFormat::Unsigned => matches!(bits, 1 | 8 | 16 | 32 | 64),
        SampleFormat::Signed => matches!(bits, 8 | 16 | 32 | 64),
        SampleFormat::Float => matches!(bits, 16 | 32 | 64),
    };
    if valid {
        return Ok(());
    }
    let detail = match sample_format {
        SampleFormat::Unsigned => "unsigned TIFF samples support 1, 8, 16, 32, or 64 bits",
        SampleFormat::Signed => "signed TIFF samples support 8, 16, 32, or 64 bits",
        SampleFormat::Float => "floating-point TIFF samples support 16, 32, or 64 bits",
    };
    Err(format!(
        "Unsupported TIFF sample layout ({bits}-bit {:?}); {detail}",
        sample_format
    ))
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

/// The compression a strip table uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    /// No compression (tag 1).
    None,
    /// The TIFF LZW variant (tag 5).
    Lzw,
    /// Deflate over a zlib stream (tag 8).
    Deflate,
    /// Deflate over a zlib stream, Adobe's registration (tag 32946).
    DeflateAdobe,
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
            Self::DeflateAdobe => 32_946,
            Self::PackBits => 32_773,
        }
    }

    /// The name a request or setting uses.
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Lzw => "lzw",
            Self::Deflate => "deflate",
            Self::DeflateAdobe => "deflate_adobe",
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
            "deflate_adobe" | "adobe_deflate" => Self::DeflateAdobe,
            "packbits" | "pack_bits" => Self::PackBits,
            other => {
                return Err(format!(
                    "Unknown TIFF compression {other:?}; the operation answers none, lzw, \
deflate, deflate_adobe and packbits"
                ))
            }
        };
        Ok(found)
    }

    /// Every compression name, for the published schema.
    pub fn labels() -> Vec<&'static str> {
        vec!["none", "lzw", "deflate", "deflate_adobe", "packbits"]
    }

    /// Whether the readers this file has to interoperate with decode the
    /// horizontal differencing predictor over this scheme.
    ///
    /// Prediction lives in the codec, so a reader decodes it only where the
    /// codec carries the prediction hooks. An uncompressed stream and a
    /// PackBits stream are decoded sample for sample, so a predictor tag there
    /// is ignored and the picture would read back differenced.
    pub fn predicts(self) -> bool {
        matches!(self, Self::Lzw | Self::Deflate | Self::DeflateAdobe)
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
    ///
    /// A compression whose readers do not decode prediction is written
    /// undifferenced, so the picture reads back the same everywhere.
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
}

impl EncodeOptions {
    /// The TIFF Predictor tag (317) that will actually be encoded for the
    /// given sample width and format:
    /// - `1` when prediction is disabled, unsupported by the compression
    ///   scheme (`none` / `packbits`), or not defined for sub-byte (`1`-bit)
    ///   packed samples.
    /// - `3` (floating-point horizontal differencing, TIFF Tech Note 3) for
    ///   floating-point samples.
    /// - `2` (integer horizontal differencing) for byte-aligned integer
    ///   samples.
    pub fn effective_predictor_tag(&self, bits: u16, sample_format: SampleFormat) -> u16 {
        if !self.predictor || !self.compression.predicts() || bits < 8 {
            return 1;
        }
        match sample_format {
            SampleFormat::Float => 3,
            SampleFormat::Unsigned | SampleFormat::Signed => 2,
        }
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
        }
    }
}

/// One stored sample of a picture, held wide enough for every sample format.
///
/// Unsigned and signed formats carry the stored integer; the floating-point
/// format carries the IEEE 754 bit pattern.
type Sample = u64;

/// The mask of the stored value range of a sample width.
fn sample_mask(bits: u16) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// Quantise one 16-bit channel sample to the stored sample width.
fn quantise(channel: u16, bits: u16, sample_format: SampleFormat) -> Sample {
    match sample_format {
        SampleFormat::Float => match bits {
            16 => u64::from(f32_to_f16(f32::from(channel) / 65_535.0)),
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
            // [-2^(bits-1), 2^(bits-1) - 1] by flipping the sign bit (exact
            // modular subtraction of 2^(bits-1)): black maps to MIN, white to MAX.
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

/// Build the quantised sample raster of one picture, before compression.
///
/// The result is what the encoder starts from and what a read-back comparison
/// measures against, so the two can never drift apart. The horizontal
/// differencing predictor is not applied here: it belongs to the stored row
/// order, which only the encoder knows once it has chosen a strip layout.
pub fn raster(
    width: u32,
    height: u32,
    rgba16: &[u16],
    alpha: bool,
    format: PixelFormat,
    bits: u16,
    sample_format: SampleFormat,
) -> Result<Vec<Sample>, String> {
    validate_sample_layout(bits, sample_format)?;
    if width == 0 || height == 0 {
        return Err("The TIFF picture geometry must be non-zero".into());
    }
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or("The TIFF picture size overflows")?;
    let channels = format.samples();
    let total_samples = pixels
        .checked_mul(channels)
        .ok_or("The TIFF picture sample count overflows")?;
    let mut samples = Vec::with_capacity(total_samples);
    for pixel in rgba16.chunks_exact(4).take(pixels) {
        let red = pixel[0];
        let green = pixel[1];
        let blue = pixel[2];
        let coverage = if alpha { pixel[3] } else { 65_535 };
        match format {
            PixelFormat::Gray => {
                let luma = (u32::from(red) * 299 + u32::from(green) * 587 + u32::from(blue) * 114)
                    / 1000;
                samples.push(quantise(luma as u16, bits, sample_format));
            }
            PixelFormat::Rgb => {
                samples.push(quantise(red, bits, sample_format));
                samples.push(quantise(green, bits, sample_format));
                samples.push(quantise(blue, bits, sample_format));
            }
            PixelFormat::Rgba => {
                samples.push(quantise(red, bits, sample_format));
                samples.push(quantise(green, bits, sample_format));
                samples.push(quantise(blue, bits, sample_format));
                samples.push(quantise(coverage, bits, sample_format));
            }
            PixelFormat::Cmyk => {
                let r = f64::from(red) / 65_535.0;
                let g = f64::from(green) / 65_535.0;
                let b = f64::from(blue) / 65_535.0;
                let key = 1.0 - r.max(g).max(b);
                let scale = if key >= 1.0 {
                    (0.0, 0.0, 0.0)
                } else {
                    (
                        (1.0 - r - key) / (1.0 - key),
                        (1.0 - g - key) / (1.0 - key),
                        (1.0 - b - key) / (1.0 - key),
                    )
                };
                samples.push(quantise((scale.0 * 65_535.0) as u16, bits, sample_format));
                samples.push(quantise((scale.1 * 65_535.0) as u16, bits, sample_format));
                samples.push(quantise((scale.2 * 65_535.0) as u16, bits, sample_format));
                samples.push(quantise((key * 65_535.0) as u16, bits, sample_format));
            }
        }
    }
    Ok(samples)
}

/// Store each sample as the difference from the sample `stride` places back
/// inside its own stored row.
///
/// A row starts fresh: the first `stride` samples of every row are stored as
/// they are, so differencing across a row boundary would carry one row's last
/// sample into the next row's first and no reader could undo it.
///
/// Every difference is taken against the sample the row started with, not
/// against a sample this pass already rewrote. A reader recovers a sample by
/// adding the restored sample `stride` places back, so differencing against an
/// already-differenced neighbour would accumulate that neighbour's own offset.
///
/// The arithmetic is integer arithmetic on the stored bits for every sample
/// format, floating-point included: a reader differences the bits it reads, so
/// subtracting two floating-point values and re-encoding the result would not
/// survive its running sum.
fn apply_predictor(samples: &mut [Sample], row_samples: usize, stride: usize, bits: u16) {
    let mask = sample_mask(bits);
    if row_samples == 0 {
        return;
    }
    let step = stride.min(row_samples);
    let mut original: Vec<Sample> = Vec::with_capacity(row_samples);
    for start in (0..samples.len()).step_by(row_samples) {
        let end = (start + row_samples).min(samples.len());
        original.clear();
        original.extend_from_slice(&samples[start..end]);
        for index in step..end - start {
            let current = samples[start + index];
            let previous = original[index - step];
            samples[start + index] = (current.wrapping_sub(previous)) & mask;
        }
    }
}

/// Serialize one stored sample into the file's byte order.
fn write_sample(out: &mut Vec<u8>, sample: Sample, bits: u16, big_endian: bool) {
    let width = (bits / 8).clamp(1, 8) as usize;
    let bytes = if big_endian {
        sample.to_be_bytes()
    } else {
        sample.to_le_bytes()
    };
    // The least significant byte leads a little-endian sample and trails a
    // big-endian one, so the two orders slice from opposite ends.
    let start = if big_endian { 8 - width } else { 0 };
    out.extend_from_slice(&bytes[start..start + width]);
}

/// The compressed payload of one strip.
fn compress_strip(data: &[u8], options: &EncodeOptions) -> Vec<u8> {
    match options.compression {
        Compression::None => data.to_vec(),
        Compression::PackBits => compress::packbits_encode(data),
        Compression::Lzw => compress::lzw_encode(data),
        Compression::Deflate | Compression::DeflateAdobe => {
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

/// The number of bytes one packed scanline occupies for `row_samples` samples
/// at `bits` bits per sample.
///
/// Per TIFF 6.0, sub-byte (1-bit) rows are bit-packed MSB-first and padded to
/// a whole byte at the end of every row.
pub fn packed_row_bytes(row_samples: usize, bits: u16) -> Result<usize, String> {
    if bits == 1 {
        Ok(row_samples.div_ceil(8))
    } else {
        let bytes_per_sample = usize::from(bits / 8);
        row_samples
            .checked_mul(bytes_per_sample)
            .ok_or_else(|| "The TIFF row byte size overflows".to_owned())
    }
}

/// Pack a row-major sample slice into canonical little-endian (for >=8-bit) or
/// MSB-first bit-packed (for 1-bit) contiguous raster bytes.
pub fn pack_raster(
    samples: &[Sample],
    width: u32,
    height: u32,
    channels: usize,
    bits: u16,
) -> Result<Vec<u8>, String> {
    let row_samples = (width as usize)
        .checked_mul(channels)
        .ok_or("The TIFF row sample count overflows")?;
    pack_rows(samples, height as usize, row_samples, bits, false)
}

/// Serialize `rows` rows of `row_samples` stored samples into bytes.
fn pack_rows(
    samples: &[Sample],
    rows: usize,
    row_samples: usize,
    bits: u16,
    big_endian: bool,
) -> Result<Vec<u8>, String> {
    let row_bytes = packed_row_bytes(row_samples, bits)?;
    let total_bytes = rows
        .checked_mul(row_bytes)
        .ok_or("The TIFF strip byte size overflows")?;
    if bits == 1 {
        let mut out = vec![0u8; total_bytes];
        for row in 0..rows {
            let src_base = row * row_samples;
            let dst_base = row * row_bytes;
            for i in 0..row_samples {
                if (samples[src_base + i] & 1) != 0 {
                    out[dst_base + (i / 8)] |= 1u8 << (7 - (i % 8));
                }
            }
        }
        return Ok(out);
    }
    let mut out = Vec::with_capacity(total_bytes);
    for &sample in samples {
        write_sample(&mut out, sample, bits, big_endian);
    }
    Ok(out)
}

/// Apply TIFF Technical Note 3 floating-point horizontal differencing
/// (Predictor = 3): separate each row's samples into big-endian byte planes
/// (MSB plane first, LSB plane last), then horizontally difference across the
/// row bytes with `stride`.
fn apply_fp_predictor(
    samples: &[Sample],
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
    let mut out = vec![0u8; total];
    let step = stride.min(row_bytes);
    for row in 0..rows {
        let src_row = &samples[row * row_samples..(row + 1) * row_samples];
        let dst_row = &mut out[row * row_bytes..(row + 1) * row_bytes];
        for (s, &sample) in src_row.iter().enumerate() {
            let be = sample.to_be_bytes();
            let offset = 8 - byte_width;
            for b in 0..byte_width {
                dst_row[b * row_samples + s] = be[offset + b];
            }
        }
        for i in (step..row_bytes).rev() {
            dst_row[i] = dst_row[i].wrapping_sub(dst_row[i - step]);
        }
    }
    Ok(out)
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
    validate_sample_layout(bits, sample_format)?;
    let channels = format.samples();
    let samples = raster(width, height, rgba16, alpha, format, bits, sample_format)?;
    let row_samples = (width as usize)
        .checked_mul(channels)
        .ok_or("The TIFF row sample count overflows")?;
    let rows = height as usize;
    let strip_rows = if options.rows_per_strip == 0 {
        rows
    } else {
        usize::try_from(options.rows_per_strip).unwrap_or(usize::MAX).max(1).min(rows)
    };
    let strip_count = rows.div_ceil(strip_rows);
    // A stored row holds one channel per pixel when the planes are separate,
    // so the predictor steps by one sample there and by the channel count
    // everywhere else.
    let stored_row_samples = if options.planar {
        width as usize
    } else {
        row_samples
    };
    let stride = if options.planar { 1 } else { channels };
    let predictor_tag = options.effective_predictor_tag(bits, sample_format);

    // Serialize the raster into strip payloads. A separate-plane file carries
    // one strip per plane per strip, so every plane compresses and is
    // differenced on its own and the strip table grows by the plane count.
    // The table runs plane by plane: every strip of the first plane, then
    // every strip of the second, which is the order a reader indexes by.
    let planes = if options.planar { channels } else { 1 };
    let total_strips = strip_count
        .checked_mul(planes)
        .ok_or("The TIFF strip count overflows")?;
    let mut strips: Vec<Vec<u8>> = Vec::with_capacity(total_strips);
    for plane in 0..planes {
        for strip in 0..strip_count {
            let first_row = strip * strip_rows;
            let last_row = (first_row + strip_rows).min(rows);
            let strip_row_count = last_row - first_row;
            let mut stored = Vec::with_capacity(strip_row_count * stored_row_samples);
            if options.planar {
                for row in first_row..last_row {
                    for column in 0..width as usize {
                        stored.push(samples[row * row_samples + column * channels + plane]);
                    }
                }
            } else {
                for row in first_row..last_row {
                    stored.extend_from_slice(&samples[row * row_samples..(row + 1) * row_samples]);
                }
            }
            let payload = match predictor_tag {
                3 => apply_fp_predictor(&stored, strip_row_count, stored_row_samples, stride, bits)?,
                2 => {
                    apply_predictor(&mut stored, stored_row_samples, stride, bits);
                    pack_rows(&stored, strip_row_count, stored_row_samples, bits, options.big_endian)?
                }
                _ => pack_rows(&stored, strip_row_count, stored_row_samples, bits, options.big_endian)?,
            };
            strips.push(compress_strip(&payload, options));
        }
    }

    assemble(
        width,
        height,
        channels,
        bits,
        sample_format,
        format,
        strip_rows,
        strips,
        predictor_tag,
        options,
    )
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
fn assemble(
    width: u32,
    height: u32,
    channels: usize,
    bits: u16,
    sample_format: SampleFormat,
    format: PixelFormat,
    strip_rows: usize,
    strips: Vec<Vec<u8>>,
    predictor_tag: u16,
    options: &EncodeOptions,
) -> Result<Vec<u8>, String> {
    let big = options.big_tiff;
    // The inline value field, and the width of one strip offset.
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
        Entry { tag: 0, kind, payload }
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

    let mut bits_entry = shorts(&vec![bits; channels]);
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
        // The picture carries straight alpha, so the extra sample is declared
        // unassociated; readers that honour the association would otherwise
        // divide every colour channel by an alpha that was never multiplied in.
        let mut extra_entry = short(2);
        extra_entry.tag = 338;
        entries.push(extra_entry);
    }
    let format_codes: Vec<u16> = vec![
        match sample_format {
            SampleFormat::Unsigned => 1,
            SampleFormat::Signed => 2,
            SampleFormat::Float => 3,
        };
        channels
    ];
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

    // Layout: header, IFD, strip data, then out-of-line tag values.
    let header_size = if big { 16usize } else { 8usize };
    // A BigTIFF directory carries an 8-byte entry count and 20-byte records;
    // a classic directory carries a 2-byte count and 12-byte records.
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
            let narrow = u32::try_from(value).map_err(|_| {
                "Classic TIFF strip offset exceeds 32-bit limit; enable big_tiff"
            })?;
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
    // Tag values too wide for the inline value field live past the strip data.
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

    // The low `width` bytes of one value in the file's byte order. A narrow
    // field of a little-endian value leads its eight-byte buffer and a narrow
    // field of a big-endian value trails it, so the two slice from opposite
    // ends; taking one end for both writes the high bytes instead.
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
    let mut out = Vec::with_capacity(cursor + 64);
    out.extend_from_slice(if options.big_endian { b"MM" } else { b"II" });
    out.extend_from_slice(&word(if big { 43 } else { 42 }, 2));
    if big {
        // The offset size, then two reserved bytes, then the directory offset.
        out.extend_from_slice(&word(8, 2));
        out.extend_from_slice(&word(0, 2));
        out.extend_from_slice(&word(u64::try_from(header_size).unwrap_or(0), 8));
    } else {
        out.extend_from_slice(&word(header_size as u64, 4));
    }

    // The directory: the entry count, one record per tag, then the next
    // directory offset. A single-directory file points that offset at zero.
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
        // The count field carries elements, not bytes; a reader multiplies it
        // by the type width to size the value.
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

    // Strip data, then the out-of-line tag values, each at its own offset.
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
pub struct TiffPicture {
    /// The picture width in pixels.
    pub width: u32,
    /// The picture height in pixels.
    pub height: u32,
    /// The samples each pixel holds.
    pub samples_per_pixel: usize,
    /// The stored sample width.
    pub bits_per_sample: u16,
    /// The sample storage.
    pub sample_format: SampleFormat,
    /// The PhotometricInterpretation value.
    pub photometric: u16,
    /// The strip compression.
    pub compression: Compression,
    /// Whether a predictor (tag 317 = 2 or 3) was applied.
    pub predictor: bool,
    /// The raw TIFF Predictor tag value (1 = none, 2 = horizontal differencing,
    /// 3 = floating-point horizontal differencing).
    pub predictor_tag: u16,
    /// Whether the planes are stored separately.
    pub planar: bool,
    /// Whether the file is a BigTIFF.
    pub big_tiff: bool,
    /// Whether an ExtraSamples tag declares an unspecified alpha channel.
    pub extra_samples_alpha: bool,
    /// Horizontal resolution from tag 282 (`XResolution`), when present.
    pub resolution_x: Option<f64>,
    /// Vertical resolution from tag 283 (`YResolution`), when present.
    pub resolution_y: Option<f64>,
    /// Resolution unit from tag 296 (`ResolutionUnit`: 1 = none, 2 = inches,
    /// 3 = centimetres), when present.
    pub resolution_unit: Option<u16>,
    /// The decoded sample bytes in contiguous order (MSB-first packed rows for
    /// 1-bit samples, little-endian sample values for 8/16/32/64-bit samples).
    pub samples: Vec<u8>,
}

impl TiffPicture {
    /// The picture as 16-bit RGBA samples, rescaling the stored samples.
    pub fn to_rgba16(&self) -> Result<Vec<u16>, String> {
        validate_sample_layout(self.bits_per_sample, self.sample_format)?;
        let pixels = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or("The TIFF picture size overflows")?;
        let channels = self.samples_per_pixel.max(1);
        let row_samples = (self.width as usize)
            .checked_mul(channels)
            .ok_or("The TIFF row sample count overflows")?;
        let row_bytes = packed_row_bytes(row_samples, self.bits_per_sample)?;
        let byte_width = if self.bits_per_sample == 1 {
            1usize
        } else {
            usize::from(self.bits_per_sample / 8)
        };
        let mask = sample_mask(self.bits_per_sample);
        let sign_bit = 1u64 << (self.bits_per_sample.saturating_sub(1));

        // The decoder normalises byte-aligned samples to little-endian and
        // 1-bit samples to MSB-first byte-padded rows.
        let sample_at = |row: usize, sample_in_row: usize| -> u64 {
            if self.bits_per_sample == 1 {
                let byte = self
                    .samples
                    .get(row * row_bytes + (sample_in_row / 8))
                    .copied()
                    .unwrap_or(0);
                u64::from((byte >> (7 - (sample_in_row % 8))) & 1)
            } else {
                let start = row * row_bytes + sample_in_row * byte_width;
                let end = (start + byte_width).min(self.samples.len());
                let mut buffer = [0u8; 8];
                let raw = self.samples.get(start..end).unwrap_or(&[]);
                buffer[..raw.len().min(8)].copy_from_slice(raw);
                u64::from_le_bytes(buffer) & mask
            }
        };
        let normalise = |row: usize, sample_in_row: usize| -> f64 {
            let stored = sample_at(row, sample_in_row);
            match self.sample_format {
                SampleFormat::Float => match self.bits_per_sample {
                    16 => f64::from(f16_to_f32(stored as u16)),
                    32 => f64::from(f32::from_bits(stored as u32)),
                    64 => f64::from_bits(stored),
                    _ => 0.0,
                },
                SampleFormat::Signed => {
                    // Flip the sign bit in integer arithmetic to map
                    // [-2^(N-1), 2^(N-1)-1] exactly onto [0, 2^N-1] without
                    // losing 64-bit precision.
                    let unsigned = (stored ^ sign_bit) & mask;
                    if self.bits_per_sample == 64 {
                        (unsigned as f64) / (u64::MAX as f64)
                    } else {
                        (unsigned as f64) / (mask as f64)
                    }
                }
                SampleFormat::Unsigned => {
                    if self.bits_per_sample == 64 {
                        (stored as f64) / (u64::MAX as f64)
                    } else {
                        (stored as f64) / (mask as f64)
                    }
                }
            }
        };
        let mut rgba = vec![0u16; pixels * 4];
        let width_usize = self.width as usize;
        for row in 0..self.height as usize {
            for col in 0..width_usize {
                let pixel = row * width_usize + col;
                let base = col * channels;
                let (red, green, blue, alpha) = match self.photometric {
                    0 => {
                        let value = 1.0 - normalise(row, base);
                        (value, value, value, 1.0)
                    }
                    1 => {
                        let value = normalise(row, base);
                        let a = if channels >= 2 {
                            normalise(row, base + 1)
                        } else {
                            1.0
                        };
                        (value, value, value, a)
                    }
                    5 => {
                        let cyan = normalise(row, base);
                        let magenta = normalise(row, base + 1);
                        let yellow = normalise(row, base + 2);
                        let key = normalise(row, base + 3);
                        (
                            (1.0 - cyan) * (1.0 - key),
                            (1.0 - magenta) * (1.0 - key),
                            (1.0 - yellow) * (1.0 - key),
                            1.0,
                        )
                    }
                    _ => (
                        normalise(row, base),
                        normalise(row, base + 1),
                        normalise(row, base + 2),
                        if channels >= 4 || self.extra_samples_alpha {
                            normalise(row, base + 3)
                        } else {
                            1.0
                        },
                    ),
                };
                let scale = |value: f64| -> u16 {
                    if !value.is_finite() {
                        return 0;
                    }
                    let scaled = (value * 65_535.0).round();
                    scaled.clamp(0.0, 65_535.0) as u16
                };
                rgba[pixel * 4] = scale(red);
                rgba[pixel * 4 + 1] = scale(green);
                rgba[pixel * 4 + 2] = scale(blue);
                rgba[pixel * 4 + 3] = scale(alpha);
            }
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

/// Read a TIFF file, classic or BigTIFF, little or big endian.
pub fn decode(data: &[u8]) -> Result<TiffPicture, String> {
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
    let ifd_offset = if big_tiff { read_u64(8)? } else { u64::from(read_u32(4)?) };
    let ifd_offset = usize::try_from(ifd_offset).map_err(|_| "The TIFF IFD offset overflows")?;
    let count_width = if big_tiff { 8usize } else { 2usize };
    let body = ifd_offset
        .checked_add(count_width)
        .ok_or("The TIFF IFD offset overflows")?;
    if body > data.len() {
        return Err("The TIFF directory lies past the end of the file".into());
    }
    // A BigTIFF directory counts its records in eight bytes, a classic one in two.
    let count = if big_tiff {
        usize::try_from(read_u64(ifd_offset)?).map_err(|_| "The BigTIFF entry count overflows")?
    } else {
        usize::from(read_u16(ifd_offset)?)
    };
    let entry_size = if big_tiff { 20usize } else { 12usize };

    let mut width = 0u32;
    let mut height = 0u32;
    let mut samples_per_pixel = 1usize;
    let mut bits_per_sample = 8u16;
    let mut compression = Compression::None;
    let mut photometric = 1u16;
    let mut rows_per_strip = 0usize;
    let mut planar = false;
    let mut predictor_tag = 1u16;
    let mut sample_format = SampleFormat::Unsigned;
    let mut strip_offsets: Vec<u64> = Vec::new();
    let mut strip_counts: Vec<u64> = Vec::new();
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
                1 => Ok(u64::from(*data.get(position).ok_or("Truncated TIFF value")?)),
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
                let first = u16::try_from(read_value(element_pos(0)?)?)
                    .map_err(|_| "TIFF BitsPerSample overflows 16-bit range")?;
                for item in 1..number {
                    let next = u16::try_from(read_value(element_pos(item)?)?)
                        .map_err(|_| "TIFF BitsPerSample overflows 16-bit range")?;
                    if next != first {
                        return Err(format!(
                            "Mixed per-channel TIFF BitsPerSample ({first} vs {next}) is unsupported"
                        ));
                    }
                }
                bits_per_sample = first;
            }
            259 => {
                compression = match read_value(value_at)? {
                    1 => Compression::None,
                    5 => Compression::Lzw,
                    8 => Compression::Deflate,
                    32_946 => Compression::DeflateAdobe,
                    32_773 => Compression::PackBits,
                    other => return Err(format!("Unsupported TIFF compression {other}")),
                };
            }
            262 => {
                photometric = u16::try_from(read_value(value_at)?)
                    .map_err(|_| "TIFF PhotometricInterpretation overflows 16-bit range")?;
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
            338 => extra_alpha = matches!(read_value(value_at)?, 1 | 2),
            339 => {
                if number == 0 {
                    return Err("TIFF SampleFormat tag is empty".into());
                }
                let parse_code = |code: u64| -> Result<SampleFormat, String> {
                    match code {
                        1 => Ok(SampleFormat::Unsigned),
                        2 => Ok(SampleFormat::Signed),
                        3 => Ok(SampleFormat::Float),
                        other => Err(format!("Unsupported TIFF SampleFormat {other}")),
                    }
                };
                let first = parse_code(read_value(element_pos(0)?)?)?;
                for item in 1..number {
                    let next = parse_code(read_value(element_pos(item)?)?)?;
                    if next != first {
                        return Err(format!(
                            "Mixed per-channel TIFF SampleFormat ({first:?} vs {next:?}) is unsupported"
                        ));
                    }
                }
                sample_format = first;
            }
            _ => {}
        }
    }
    if width == 0 || height == 0 || strip_offsets.is_empty() {
        return Err("The TIFF picture has no geometry or no strip table".into());
    }
    validate_sample_layout(bits_per_sample, sample_format)?;
    if predictor_tag != 1 && bits_per_sample < 8 {
        return Err(format!(
            "Unsupported TIFF predictor {predictor_tag} for {bits_per_sample}-bit samples"
        ));
    }
    let channels = samples_per_pixel.max(1);
    let row_samples = (width as usize)
        .checked_mul(channels)
        .ok_or("The TIFF row sample count overflows")?;
    let row_bytes = packed_row_bytes(row_samples, bits_per_sample)?;
    let rows = height as usize;
    let strip_rows = if rows_per_strip == 0 { rows } else { rows_per_strip.min(rows) };
    let strip_count = rows.div_ceil(strip_rows);
    let total_output_bytes = row_bytes
        .checked_mul(rows)
        .ok_or("The TIFF raster byte size overflows")?;

    // A separate-plane file stores one strip per plane per strip, so the strip
    // table carries strip_count * channels entries and every plane is decoded,
    // de-endianed and unpredicted on its own before the planes interleave. The
    // table runs plane by plane, so a plane's strip count steps the entry.
    let planes = if planar { channels } else { 1 };
    let plane_row_samples = if planar { width as usize } else { row_samples };
    let plane_row_bytes = packed_row_bytes(plane_row_samples, bits_per_sample)?;
    let mut samples = Vec::with_capacity(total_output_bytes);
    for strip in 0..strip_count {
        let first_row = strip * strip_rows;
        let last_row = (first_row + strip_rows).min(rows);
        let plane_rows = last_row - first_row;
        let mut decoded: Vec<Vec<u8>> = Vec::with_capacity(planes);
        for plane in 0..planes {
            let entry = plane
                .checked_mul(strip_count)
                .and_then(|v| v.checked_add(strip))
                .ok_or("The TIFF strip table index overflows")?;
            let offset_u64 = strip_offsets
                .get(entry)
                .copied()
                .ok_or("The TIFF strip table is shorter than the plane count")?;
            let offset =
                usize::try_from(offset_u64).map_err(|_| "The TIFF strip offset overflows")?;
            let length_u64 = match strip_counts.get(entry).copied() {
                Some(count) => count,
                None => u64::try_from(
                    data.len()
                        .checked_sub(offset)
                        .ok_or("The TIFF strip offset lies past the end of the file")?,
                )
                .map_err(|_| "The TIFF strip length overflows")?,
            };
            let length =
                usize::try_from(length_u64).map_err(|_| "The TIFF strip length overflows")?;
            let end = offset
                .checked_add(length)
                .ok_or("The TIFF strip offset plus length overflows")?;
            let slice = data.get(offset..end).ok_or("Truncated TIFF strip")?;
            let expected = plane_rows
                .checked_mul(plane_row_bytes)
                .ok_or("The TIFF strip byte size overflows")?;
            let mut raw = match compression {
                Compression::None => slice.to_vec(),
                Compression::PackBits => crate::preview_stills::packbits_decode(slice, expected),
                Compression::Lzw => crate::preview_stills::tiff_lzw_decode(slice, expected)?,
                Compression::Deflate | Compression::DeflateAdobe => {
                    let mut out = Vec::with_capacity(expected);
                    crate::preview_media_io::inflate_zlib_into_public(slice, &mut out, expected)?;
                    out
                }
            };
            raw.resize(expected, 0);
            if predictor_tag == 3 {
                raw = undo_fp_predictor(
                    &raw,
                    plane_rows,
                    plane_row_samples,
                    if planar { 1 } else { channels },
                    bits_per_sample,
                )?;
            } else {
                // Normalise every multi-byte stored sample to little-endian so
                // neither the predictor nor the conversion below depends on the
                // file's byte order.
                if big_endian && bits_per_sample >= 16 {
                    let byte_width = usize::from(bits_per_sample / 8);
                    for chunk in raw.chunks_mut(byte_width) {
                        chunk.reverse();
                    }
                }
                if predictor_tag == 2 {
                    undo_predictor(
                        &mut raw,
                        plane_rows,
                        plane_row_samples,
                        if planar { 1 } else { channels },
                        bits_per_sample,
                    );
                }
            }
            decoded.push(raw);
        }
        if planar {
            if bits_per_sample == 1 {
                for row in 0..plane_rows {
                    let mut out_row = vec![0u8; row_bytes];
                    for column in 0..width as usize {
                        for plane in 0..planes {
                            let bit = (decoded[plane][row * plane_row_bytes + (column / 8)]
                                >> (7 - (column % 8)))
                                & 1;
                            if bit != 0 {
                                let dst = column * channels + plane;
                                out_row[dst / 8] |= 1u8 << (7 - (dst % 8));
                            }
                        }
                    }
                    samples.extend_from_slice(&out_row);
                }
            } else {
                let bytes_per_sample = usize::from(bits_per_sample / 8);
                for row in 0..plane_rows {
                    for column in 0..width as usize {
                        for plane in 0..planes {
                            let from = (row * width as usize + column) * bytes_per_sample;
                            let end_from = (from + bytes_per_sample).min(decoded[plane].len());
                            samples.extend_from_slice(&decoded[plane][from..end_from]);
                        }
                    }
                }
            }
        } else {
            samples.extend_from_slice(&decoded[0]);
        }
    }
    Ok(TiffPicture {
        width,
        height,
        samples_per_pixel: channels,
        bits_per_sample,
        sample_format,
        photometric,
        compression,
        predictor: predictor_tag != 1,
        predictor_tag,
        planar,
        big_tiff,
        extra_samples_alpha: extra_alpha,
        resolution_x,
        resolution_y,
        resolution_unit,
        samples,
    })
}

/// Restore the horizontal differencing predictor (Predictor = 2).
///
/// `stride` is the distance in samples between a stored sample and the one it
/// was differenced against: the channel count for an interleaved row and one
/// for a plane row.
fn undo_predictor(raw: &mut [u8], rows: usize, row_samples: usize, stride: usize, bits: u16) {
    let byte_width = (bits / 8).clamp(1, 8) as usize;
    let mask = sample_mask(bits);
    for row in 0..rows {
        for index in stride..row_samples {
            let at = (row * row_samples + index) * byte_width;
            let previous = at - stride * byte_width;
            if at + byte_width > raw.len() || previous + byte_width > raw.len() {
                continue;
            }
            let current = u64_from_le_bytes_slice(&raw[at..at + byte_width], byte_width);
            let before =
                u64_from_le_bytes_slice(&raw[previous..previous + byte_width], byte_width);
            let bytes = (current.wrapping_add(before) & mask).to_le_bytes();
            raw[at..at + byte_width].copy_from_slice(&bytes[..byte_width]);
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
    let mut out = vec![0u8; total];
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
                // Byte plane 0 is MSB, plane byte_width-1 is LSB; store
                // normalized little-endian so LSB lands at index 0.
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

    /// Encode, decode and compare the picture raster of every option pair.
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
        let file = encode(width, height, &rgba, alpha, format, bits, sample_format, &options)
            .expect("the picture encodes");
        let read = decode(&file).expect("the picture decodes");
        assert_eq!(read.width, width);
        assert_eq!(read.height, height);
        assert_eq!(read.samples_per_pixel, format.samples());
        assert_eq!(read.bits_per_sample, bits);
        assert_eq!(read.sample_format, sample_format);
        // The reader undoes the predictor, so the comparison measures the
        // picture values the encoder started from.
        let expected =
            raster(width, height, &rgba, alpha, format, bits, sample_format)
                .expect("the raster builds");
        let expected_bytes =
            pack_raster(&expected, width, height, format.samples(), bits)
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
            Compression::DeflateAdobe,
        ] {
            round_trip(17, 13, PixelFormat::Rgba, 16, SampleFormat::Unsigned, |options| {
                options.compression = compression;
            });
        }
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
                (8, SampleFormat::Unsigned),
                (16, SampleFormat::Unsigned),
                (32, SampleFormat::Unsigned),
                (64, SampleFormat::Unsigned),
                (8, SampleFormat::Signed),
                (16, SampleFormat::Signed),
                (32, SampleFormat::Signed),
                (64, SampleFormat::Signed),
                (16, SampleFormat::Float),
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
    fn predictor_strips_and_planar_round_trip() {
        round_trip(23, 19, PixelFormat::Rgba, 16, SampleFormat::Unsigned, |options| {
            options.predictor = true;
            options.compression = Compression::Lzw;
        });
        round_trip(23, 19, PixelFormat::Rgb, 8, SampleFormat::Unsigned, |options| {
            options.rows_per_strip = 4;
            options.compression = Compression::PackBits;
        });
        round_trip(23, 19, PixelFormat::Rgba, 16, SampleFormat::Unsigned, |options| {
            options.planar = true;
            options.compression = Compression::Deflate;
        });
        // Every plane of a separate-plane file is differenced and restored on
        // its own, so this also covers the plane boundary.
        round_trip(23, 19, PixelFormat::Rgba, 16, SampleFormat::Unsigned, |options| {
            options.planar = true;
            options.predictor = true;
            options.rows_per_strip = 5;
            options.compression = Compression::Deflate;
        });
    }

    #[test]
    fn big_tiff_and_big_endian_round_trip() {
        round_trip(19, 11, PixelFormat::Rgba, 16, SampleFormat::Unsigned, |options| {
            options.big_tiff = true;
            options.compression = Compression::Deflate;
        });
        round_trip(19, 11, PixelFormat::Rgba, 16, SampleFormat::Unsigned, |options| {
            options.big_endian = true;
            options.compression = Compression::Lzw;
        });
        round_trip(19, 11, PixelFormat::Gray, 32, SampleFormat::Float, |options| {
            options.big_tiff = true;
            options.big_endian = true;
            options.predictor = true;
        });
    }

    #[test]
    fn the_product_still_decoder_reads_the_written_files() {
        let rgba = fixture(32, 24);
        for compression in [
            Compression::None,
            Compression::PackBits,
            Compression::Lzw,
            Compression::Deflate,
        ] {
            let mut options = EncodeOptions::default();
            options.compression = compression;
            let file =
                encode(32, 24, &rgba, true, PixelFormat::Rgba, 16, SampleFormat::Unsigned, &options)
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
        let file = encode(9, 5, &rgba, true, PixelFormat::Rgba, 16, SampleFormat::Unsigned, &options)
            .expect("the picture encodes");
        let read = decode(&file).expect("the picture decodes");
        assert!(read.big_tiff == false);
        assert!(read.predictor);
        assert_eq!(read.compression, Compression::Deflate);
        let converted = read.to_rgba16().expect("the picture converts");
        assert_eq!(converted, rgba);
    }

    #[test]
    fn signed_samples_preserve_tonal_range_and_sample_format_tag() {
        // 3 pixels: pure black (0), mid-gray (32768), pure white (65535).
        let rgba: Vec<u16> = vec![
            0, 0, 0, 65_535,
            32_768, 32_768, 32_768, 65_535,
            65_535, 65_535, 65_535, 65_535,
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
                    assert_eq!(read.samples[0] as i8, i8::MIN); // -128 (0x80)
                    assert_eq!(read.samples[1] as i8, 0i8);
                    assert_eq!(read.samples[2] as i8, i8::MAX); // +127 (0x7F)
                }
                16 => {
                    assert_eq!(i16::from_le_bytes([read.samples[0], read.samples[1]]), i16::MIN);
                    assert_eq!(i16::from_le_bytes([read.samples[2], read.samples[3]]), 0i16);
                    assert_eq!(i16::from_le_bytes([read.samples[4], read.samples[5]]), i16::MAX);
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
            assert!((i32::from(back[4]) - 32_768).abs() <= 257, "{bits}-bit signed mid");
            assert_eq!(back[8], 65_535, "{bits}-bit signed white");

            let still = crate::preview_stills::decode_tiff_bytes(&file, 1 << 30)
                .expect("still decoder reads signed TIFF");
            assert_eq!(still.rgba16[0], 0, "{bits}-bit still decoder black");
            assert_eq!(still.rgba16[8], 65_535, "{bits}-bit still decoder white");
        }
    }

    #[test]
    fn bit_depths_pack_1bit_and_preserve_64bit_int_and_16_32_64_float() {
        // 1-bit packed Gray (width=11, height=3 => 2 bytes/row => 6 bytes total).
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
        // Row 0: bits 1,0,1,0,1,0,1,0 | 1,0,1,0,0,0,0,0 -> 0b1010_1010, 0b1010_0000
        assert_eq!(read1.samples[0], 0b1010_1010);
        assert_eq!(read1.samples[1], 0b1010_0000);
        assert_eq!(read1.to_rgba16().unwrap(), bw);
        // 1-bit planar RGBA also round-trips cleanly.
        round_trip(11, 5, PixelFormat::Rgba, 1, SampleFormat::Unsigned, |opts| {
            opts.planar = true;
            opts.compression = Compression::Deflate;
        });

        // 64-bit unsigned uses full u64 range, not u32::MAX.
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
        assert_eq!(u64::from_le_bytes(read64u.samples[0..8].try_into().unwrap()), 0);
        assert_eq!(
            u64::from_le_bytes(read64u.samples[8..16].try_into().unwrap()),
            u64::MAX
        );
        assert_eq!(read64u.to_rgba16().unwrap(), bw2);

        // 16-bit, 32-bit, and 64-bit IEEE 754 float (with and without Predictor=3).
        for bits in [16u16, 32, 64] {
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
                        assert_eq!(u16::from_le_bytes([read.samples[0], read.samples[1]]), 0x0000);
                        assert_eq!(u16::from_le_bytes([read.samples[2], read.samples[3]]), 0x3C00);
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
        assert!(encode(2, 1, &bw2, false, PixelFormat::Gray, 1, SampleFormat::Signed, &EncodeOptions::default()).is_err());
        assert!(encode(2, 1, &bw2, false, PixelFormat::Gray, 1, SampleFormat::Float, &EncodeOptions::default()).is_err());
        assert!(encode(2, 1, &bw2, false, PixelFormat::Gray, 8, SampleFormat::Float, &EncodeOptions::default()).is_err());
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
            let file =
                encode(4, 4, &rgba, false, PixelFormat::Rgb, 8, SampleFormat::Unsigned, &opts)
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
            assert!(
                encode(4, 4, &rgba, false, PixelFormat::Rgb, 8, SampleFormat::Unsigned, &opts)
                    .is_err()
            );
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
            let file = encode(8, 4, &rgba, false, PixelFormat::Rgb, bits, sample_format, &opts)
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
        // BigTIFF with IFD offset u64::MAX must return Err, not wrap or panic.
        let mut big = Vec::new();
        big.extend_from_slice(b"II");
        big.extend_from_slice(&43u16.to_le_bytes());
        big.extend_from_slice(&8u16.to_le_bytes());
        big.extend_from_slice(&0u16.to_le_bytes());
        big.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(decode(&big).is_err());

        // Classic TIFF with strip offset + length past EOF must return Err.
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
        // Truncate the strip payload at the end.
        valid.truncate(valid.len() - 4);
        assert!(decode(&valid).is_err());
    }
}