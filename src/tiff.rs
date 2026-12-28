//! Pure-Rust TIFF picture codec: an encoder for classic and BigTIFF files and
//! a reader that reads back what was written.
//!
//! The encoder writes baseline TIFF (Tag Image File Format revision 6.0) and
//! BigTIFF (revision 5.0) files with 8, 16 and 32-bit samples, unsigned,
//! signed or floating-point sample storage, grayscale, RGB, RGBA and separated
//! (CMYK) colour layouts, contiguous or planar sample storage, one strip or
//! many, and the none, PackBits, LZW and Deflate compressions with or without
//! the horizontal differencing predictor.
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
    /// IEEE 754 single-precision samples.
    Float,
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
    /// The unit the resolutions are expressed in, 1 inches, 2 centimetres.
    pub resolution_unit: u16,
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
            resolution_unit: 1,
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
        SampleFormat::Float => f32::to_bits(f32::from(channel) / 65_535.0) as Sample,
        SampleFormat::Unsigned => match bits {
            8 => u64::from((u32::from(channel) * 255 + 32_767) / 65_535),
            16 => u64::from(channel),
            _ => {
                let scaled = (u64::from(channel) * 4_294_967_295 + 32_767) / 65_535;
                scaled & sample_mask(bits)
            }
        },
        SampleFormat::Signed => {
            let span = if bits >= 32 {
                4_294_967_295u64
            } else if bits == 16 {
                65_535
            } else {
                255
            };
            let scaled = if bits == 8 {
                u64::from((u32::from(channel) * 255 + 32_767) / 65_535)
            } else if bits == 16 {
                u64::from(channel)
            } else {
                (u64::from(channel) * 4_294_967_295 + 32_767) / 65_535
            };
            (scaled.saturating_sub(span / 2)) & sample_mask(bits)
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
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or("The TIFF picture size overflows")?;
    let channels = format.samples();
    let mut samples = Vec::with_capacity(pixels * channels);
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
    let channels = format.samples();
    let samples = raster(width, height, rgba16, alpha, format, bits, sample_format)?;
    let bytes_per_sample = (bits / 8).max(1) as usize;
    let row_samples = (width as usize) * channels;
    let rows = height.max(1) as usize;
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
    // A scheme whose readers do not decode prediction is written undifferenced,
    // so the file reads back the same picture everywhere.
    let predict = options.predictor && options.compression.predicts();

    // Serialize the raster into strip payloads. A separate-plane file carries
    // one strip per plane per strip, so every plane compresses and is
    // differenced on its own and the strip table grows by the plane count.
    // The table runs plane by plane: every strip of the first plane, then
    // every strip of the second, which is the order a reader indexes by.
    let planes = if options.planar { channels } else { 1 };
    let mut strips: Vec<Vec<u8>> = Vec::with_capacity(strip_count * planes);
    for plane in 0..planes {
        for strip in 0..strip_count {
            let first_row = strip * strip_rows;
            let last_row = (first_row + strip_rows).min(rows);
            let mut stored = Vec::with_capacity((last_row - first_row) * stored_row_samples);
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
            if predict {
                apply_predictor(&mut stored, stored_row_samples, stride, bits);
            }
            let mut payload = Vec::with_capacity(stored.len() * bytes_per_sample);
            for &sample in stored.iter() {
                write_sample(&mut payload, sample, bits, options.big_endian);
            }
            strips.push(compress_strip(&payload, options));
        }
    }

    assemble(width, height, channels, bits, sample_format, format, strip_rows, strips, options)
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

    let mut strip_rows_entry = if u64::from(strip_rows as u32) <= 65_535 {
        short(strip_rows as u16)
    } else {
        wide(u64::from(strip_rows as u32))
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
            payload.extend_from_slice(&(count as u32).to_le_bytes());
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
    if options.predictor && options.compression.predicts() {
        let mut predictor_entry = short(2);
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

    if options.resolution_unit != 0 && (options.resolution_x > 0.0 || options.resolution_y > 0.0) {
        let mut unit_entry = short(options.resolution_unit);
        unit_entry.tag = 296;
        entries.push(unit_entry);
        for (tag, value) in [(282u16, options.resolution_x), (283, options.resolution_y)] {
            let numerator = (value * 65_536.0).round() as u64;
            let denominator = 65_536u64;
            let mut payload = Vec::with_capacity(8);
            payload.extend_from_slice(&(numerator as u32).to_le_bytes());
            payload.extend_from_slice(&(denominator as u32).to_le_bytes());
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
        16 + 20 * entries.len()
    } else {
        6 + 12 * entries.len()
    };
    let mut cursor = header_size + ifd_size;
    let align = |cursor: &mut usize, boundary: usize| {
        let remainder = *cursor % boundary;
        if remainder != 0 {
            *cursor += boundary - remainder;
        }
    };
    let offset_entry_index = entries
        .iter()
        .position(|entry| entry.tag == 273)
        .ok_or("The TIFF strip offset table is missing")?;
    for (index, strip) in strips.iter().enumerate() {
        align(&mut cursor, 2);
        let value = u64::try_from(cursor).map_err(|_| "The TIFF file is too large")?;
        offsets[index] = value;
        let start = index * offset_width;
        let end = start + offset_width;
        if end > entries[offset_entry_index].payload.len() {
            return Err("The TIFF strip offset table is too short".into());
        }
        let mut bytes = if big {
            value.to_le_bytes().to_vec()
        } else {
            (value as u32).to_le_bytes().to_vec()
        };
        if options.big_endian {
            bytes.reverse();
        }
        entries[offset_entry_index].payload[start..end].copy_from_slice(&bytes);
        cursor += strip.len();
    }
    // Tag values too wide for the inline value field live past the strip data.
    let mut placed: Vec<Option<usize>> = vec![None; entries.len()];
    for (index, entry) in entries.iter().enumerate() {
        if entry.payload.len() <= field {
            continue;
        }
        align(&mut cursor, 2);
        placed[index] = Some(cursor);
        cursor += entry.payload.len();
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
    /// Whether the horizontal differencing predictor was applied.
    pub predictor: bool,
    /// Whether the planes are stored separately.
    pub planar: bool,
    /// Whether the file is a BigTIFF.
    pub big_tiff: bool,
    /// Whether an ExtraSamples tag declares an unspecified alpha channel.
    pub extra_samples_alpha: bool,
    /// The decoded sample bytes in contiguous order.
    pub samples: Vec<u8>,
}

impl TiffPicture {
    /// The picture as 16-bit RGBA samples, rescaling the stored samples.
    pub fn to_rgba16(&self) -> Result<Vec<u16>, String> {
        let pixels = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or("The TIFF picture size overflows")?;
        let channels = self.samples_per_pixel.max(1);
        let byte_width = (self.bits_per_sample / 8).max(1) as usize;
        // The decoder normalises stored samples to little-endian.
        let bits_at = |index: usize| -> u64 {
            let start = index * byte_width;
            let end = (start + byte_width).min(self.samples.len());
            let mut buffer = [0u8; 8];
            let raw = self.samples.get(start..end).unwrap_or(&[]);
            buffer[..raw.len().min(8)].copy_from_slice(raw);
            u64::from_le_bytes(buffer)
        };
        let read = |index: usize| -> f64 {
            let stored = bits_at(index) & sample_mask(self.bits_per_sample);
            match (self.sample_format, byte_width) {
                (SampleFormat::Float, 4) => f64::from(f32::from_bits(stored as u32)),
                (SampleFormat::Float, 8) => f64::from_bits(stored),
                (SampleFormat::Signed, _) => {
                    let shift = 64 - (byte_width as u32) * 8;
                    f64::from((((stored << shift) as i64) >> shift) as i32)
                }
                _ => stored as f64,
            }
        };
        let span = match self.bits_per_sample {
            8 => 255.0,
            16 => 65_535.0,
            _ => 4_294_967_295.0,
        };
        // Undo the offset a signed picture carries, the mirror of quantise.
        let half = (span as u64 / 2) as f64;
        let normalise = |index: usize| -> f64 {
            let stored = read(index);
            match self.sample_format {
                SampleFormat::Float => stored,
                SampleFormat::Signed => (stored + half) / span,
                SampleFormat::Unsigned => stored / span,
            }
        };
        let mut rgba = vec![0u16; pixels * 4];
        for pixel in 0..pixels {
            let base = pixel * channels;
            let (red, green, blue, alpha) = match self.photometric {
                1 => {
                    let value = normalise(base);
                    (value, value, value, 1.0)
                }
                5 => {
                    let cyan = normalise(base);
                    let magenta = normalise(base + 1);
                    let yellow = normalise(base + 2);
                    let key = normalise(base + 3);
                    (
                        (1.0 - cyan) * (1.0 - key),
                        (1.0 - magenta) * (1.0 - key),
                        (1.0 - yellow) * (1.0 - key),
                        1.0,
                    )
                }
                _ => (
                    normalise(base),
                    normalise(base + 1),
                    normalise(base + 2),
                    if channels >= 4 || self.extra_samples_alpha {
                        normalise(base + 3)
                    } else {
                        1.0
                    },
                ),
            };
            let scale = |value: f64| -> u16 {
                let scaled = (value * 65_535.0).round();
                scaled.clamp(0.0, 65_535.0) as u16
            };
            rgba[pixel * 4] = scale(red);
            rgba[pixel * 4 + 1] = scale(green);
            rgba[pixel * 4 + 2] = scale(blue);
            rgba[pixel * 4 + 3] = scale(alpha);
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
        let end = at + 2;
        let slice = data.get(at..end).ok_or("Truncated TIFF field")?;
        Ok(if big_endian {
            u16::from_be_bytes([slice[0], slice[1]])
        } else {
            u16::from_le_bytes([slice[0], slice[1]])
        })
    };
    let read_u32 = |at: usize| -> Result<u32, String> {
        let end = at + 4;
        let slice = data.get(at..end).ok_or("Truncated TIFF field")?;
        Ok(if big_endian {
            u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]])
        } else {
            u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])
        })
    };
    let read_u64 = |at: usize| -> Result<u64, String> {
        let end = at + 8;
        let slice = data.get(at..end).ok_or("Truncated TIFF field")?;
        let mut buffer = [0u8; 8];
        buffer.copy_from_slice(slice);
        Ok(if big_endian {
            u64::from_be_bytes(buffer)
        } else {
            u64::from_le_bytes(buffer)
        })
    };

    let magic = read_u16(2)?;
    let big_tiff = match magic {
        42 => false,
        43 => true,
        other => return Err(format!("Unknown TIFF magic {other}")),
    };
    let ifd_offset = if big_tiff { read_u64(8)? } else { u64::from(read_u32(4)?) };
    let ifd_offset = usize::try_from(ifd_offset).map_err(|_| "The TIFF IFD offset overflows")?;
    if ifd_offset + 2 > data.len() {
        return Err("The TIFF directory lies past the end of the file".into());
    }
    // A BigTIFF directory counts its records in eight bytes, a classic one in two.
    let count = if big_tiff {
        usize::try_from(read_u64(ifd_offset)?).unwrap_or(0)
    } else {
        usize::from(read_u16(ifd_offset)?)
    };
    let entry_size = if big_tiff { 20 } else { 12 };
    let body = ifd_offset + if big_tiff { 8 } else { 2 };

    let mut width = 0u32;
    let mut height = 0u32;
    let mut samples_per_pixel = 1usize;
    let mut bits_per_sample = 8u16;
    let mut compression = Compression::None;
    let mut photometric = 1u16;
    let mut rows_per_strip = 0usize;
    let mut planar = false;
    let mut predictor = false;
    let mut sample_format = SampleFormat::Unsigned;
    let mut strip_offsets: Vec<u64> = Vec::new();
    let mut strip_counts: Vec<u64> = Vec::new();
    let mut extra_alpha = false;

    for index in 0..count {
        let at = body + index * entry_size;
        if at + entry_size > data.len() {
            break;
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
        // A classic record carries its value or offset eight bytes in and a
        // BigTIFF record twelve; reading the wrong end lands inside the next
        // record's tag and kind bytes.
        let inline_at = at + if big_tiff { 12 } else { 8 };
        let value_at = if usize::try_from(total).unwrap_or(usize::MAX) <= if big_tiff { 8 } else { 4 }
        {
            inline_at
        } else {
            usize::try_from(if big_tiff { read_u64(inline_at)? } else { u64::from(read_u32(inline_at)?) })
                .map_err(|_| "The TIFF tag offset overflows")?
        };
        let read_value = |position: usize| -> Result<u64, String> {
            match size {
                1 => Ok(u64::from(*data.get(position).ok_or("Truncated TIFF value")?)),
                2 => Ok(u64::from(read_u16(position)?)),
                4 => Ok(u64::from(read_u32(position)?)),
                8 => read_u64(position),
                other => {
                    let end = position + other;
                    let slice = data.get(position..end).ok_or("Truncated TIFF value")?;
                    let mut buffer = [0u8; 8];
                    buffer[..slice.len().min(8)].copy_from_slice(&slice[..slice.len().min(8)]);
                    Ok(if big_endian {
                        u64::from_be_bytes(buffer)
                    } else {
                        u64::from_le_bytes(buffer)
                    })
                }
            }
        };
        match tag {
            256 => width = read_value(value_at)? as u32,
            257 => height = read_value(value_at)? as u32,
            258 => {
                bits_per_sample = read_value(value_at)? as u16;
            }
            259 => {
                compression = match read_value(value_at)? as u16 {
                    1 => Compression::None,
                    5 => Compression::Lzw,
                    8 => Compression::Deflate,
                    32_946 => Compression::DeflateAdobe,
                    32_773 => Compression::PackBits,
                    other => return Err(format!("Unsupported TIFF compression {other}")),
                };
            }
            262 => photometric = read_value(value_at)? as u16,
            273 => {
                strip_offsets.clear();
                for item in 0..number {
                    strip_offsets.push(read_value(value_at + item as usize * size)?);
                }
            }
            277 => samples_per_pixel = usize::try_from(read_value(value_at)?).unwrap_or(1).max(1),
            278 => rows_per_strip = usize::try_from(read_value(value_at)?).unwrap_or(0).max(1),
            279 => {
                strip_counts.clear();
                for item in 0..number {
                    strip_counts.push(read_value(value_at + item as usize * size)?);
                }
            }
            284 => planar = read_value(value_at)? == 2,
            317 => predictor = read_value(value_at)? == 2,
            338 => extra_alpha = matches!(read_value(value_at)?, 1 | 2),
            339 => {
                sample_format = match read_value(value_at)? {
                    1 => SampleFormat::Unsigned,
                    2 => SampleFormat::Signed,
                    _ => SampleFormat::Float,
                };
            }
            _ => {}
        }
    }
    if width == 0 || height == 0 || strip_offsets.is_empty() {
        return Err("The TIFF picture has no geometry or no strip table".into());
    }
    let channels = samples_per_pixel.max(1);
    let bytes_per_sample = (bits_per_sample / 8).max(1) as usize;
    let row_samples = (width as usize) * channels;
    let row_bytes = row_samples * bytes_per_sample;
    let rows = height as usize;
    let strip_rows = if rows_per_strip == 0 { rows } else { rows_per_strip.min(rows) };
    let strip_count = rows.div_ceil(strip_rows);

    // A separate-plane file stores one strip per plane per strip, so the strip
    // table carries strip_count * channels entries and every plane is decoded,
    // de-endianed and unpredicted on its own before the planes interleave. The
    // table runs plane by plane, so a plane's strip count steps the entry.
    let planes = if planar { channels } else { 1 };
    let mut samples = Vec::with_capacity(row_bytes * rows);
    for strip in 0..strip_count {
        let first_row = strip * strip_rows;
        let last_row = (first_row + strip_rows).min(rows);
        let plane_rows = last_row - first_row;
        let mut decoded: Vec<Vec<u8>> = Vec::with_capacity(planes);
        for plane in 0..planes {
        let entry = plane * strip_count + strip;
        let offset = usize::try_from(
            strip_offsets
                .get(entry)
                .copied()
                .ok_or("The TIFF strip table is shorter than the plane count")?,
        )
        .unwrap_or(usize::MAX);
        let length = usize::try_from(
            strip_counts
                .get(entry)
                .copied()
                .unwrap_or_else(|| u64::try_from(data.len().saturating_sub(offset)).unwrap_or(0)),
        )
        .unwrap_or(usize::MAX);
        let end = offset.saturating_add(length).min(data.len());
        let slice = data.get(offset..end).ok_or("Truncated TIFF strip")?;
        let expected = plane_rows * row_samples * bytes_per_sample / planes;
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
        // Normalise every stored sample to little-endian so neither the
        // predictor nor the conversion below depends on the file's byte order.
        if big_endian {
            for chunk in raw.chunks_mut(bytes_per_sample) {
                chunk.reverse();
            }
        }
        if predictor {
            undo_predictor(
                &mut raw,
                plane_rows,
                if planar { width as usize } else { row_samples },
                if planar { 1 } else { channels },
                bits_per_sample,
            );
        }
        decoded.push(raw);
        }
        if planar {
            for row in 0..plane_rows {
                for column in 0..width as usize {
                    for plane in 0..planes {
                        let from = (row * width as usize + column) * bytes_per_sample;
                        let end_from = (from + bytes_per_sample).min(decoded[plane].len());
                        samples.extend_from_slice(&decoded[plane][from..end_from]);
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
        predictor,
        planar,
        big_tiff,
        extra_samples_alpha: extra_alpha,
        samples,
    })
}

/// Restore the horizontal differencing predictor.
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
            let bytes = ((current + before) & mask).to_le_bytes();
            raw[at..at + byte_width].copy_from_slice(&bytes[..byte_width]);
        }
    }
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
        let byte_width = (bits / 8).max(1) as usize;
        assert_eq!(read.samples.len(), expected.len() * byte_width);
        for (index, sample) in expected.iter().enumerate() {
            let start = index * byte_width;
            let mut buffer = [0u8; 8];
            buffer[..byte_width].copy_from_slice(&read.samples[start..start + byte_width]);
            // The reader normalises every stored sample to little-endian, so a
            // big-endian file still compares as little-endian here.
            let stored = u64::from_le_bytes(buffer);
            assert_eq!(stored & sample_mask(bits), *sample, "sample {index}");
        }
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
                (8u16, SampleFormat::Unsigned),
                (16, SampleFormat::Unsigned),
                (32, SampleFormat::Unsigned),
                (8, SampleFormat::Signed),
                (16, SampleFormat::Signed),
                (32, SampleFormat::Float),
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
}