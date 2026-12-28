//! The OpenEXR 2.0 single-part scanline container.
//!
//! Everything here is written from the format itself: a magic number and a
//! version field, an alphabetically sorted chain of typed attributes, an
//! offset table, and one chunk per block of scan lines. No third-party codec
//! crate is involved; the zlib family runs on the DEFLATE implementation in
//! [`super::deflate`].

use super::deflate::{zlib_compress, zlib_decompress};

/// The first four bytes of every OpenEXR file: 20000630 decimal.
pub const MAGIC: u32 = 0x0131_2F76;
/// Single-part, scanline, version 2.0 with no deep or multipart flags.
pub const VERSION: u32 = 2;

pub const COMPRESSION_NONE: u8 = 0;
pub const COMPRESSION_RLE: u8 = 1;
pub const COMPRESSION_ZIPS: u8 = 2;
pub const COMPRESSION_ZIP: u8 = 3;
/// Wavelet compression. Readable by this module's header parser, but the
/// pixel data needs a wavelet transform this writer does not produce.
pub const COMPRESSION_PIZ: u8 = 4;
pub const COMPRESSION_PXR24: u8 = 5;
/// Discrete wavelet transform with arithmetic coding.
pub const COMPRESSION_DWAA: u8 = 8;
pub const COMPRESSION_DWAB: u8 = 9;

/// The compressions this writer produces and this reader understands, in the
/// order the panel offers them.
pub const COMPRESSIONS: [(&str, u8); 5] = [
    ("none", COMPRESSION_NONE),
    ("rle", COMPRESSION_RLE),
    ("zips", COMPRESSION_ZIPS),
    ("zip", COMPRESSION_ZIP),
    ("pxr24", COMPRESSION_PXR24),
];

pub const PIXEL_HALF: u8 = 1;
pub const PIXEL_FLOAT: u8 = 2;

/// The pixel types this writer produces and this reader understands.
pub const PIXEL_TYPES: [(&str, u8); 2] = [("half", PIXEL_HALF), ("float", PIXEL_FLOAT)];

/// Scan lines are stored from the smallest y coordinate upwards.
pub const LINE_ORDER_INCREASING_Y: u8 = 0;

/// Scan lines per chunk for each compression. The wavelet family packs
/// thirty-two lines into a chunk, the zlib family sixteen, everything else one.
pub fn lines_per_chunk(compression: u8) -> usize {
    match compression {
        COMPRESSION_ZIP | COMPRESSION_PXR24 => 16,
        COMPRESSION_PIZ | COMPRESSION_DWAA | COMPRESSION_DWAB => 32,
        _ => 1,
    }
}

fn bytes_per_sample(pixel_type: u8) -> Result<usize, String> {
    match pixel_type {
        PIXEL_HALF => Ok(2),
        PIXEL_FLOAT => Ok(4),
        other => Err(format!("unsupported pixel type {other}")),
    }
}

/// One entry of the channel list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Channel {
    pub name: String,
    pub pixel_type: u8,
}

/// A whole image: its channel list, its extent, and its samples.
///
/// The samples are interleaved per pixel in row-major order, channels in the
/// alphabetical order of [`Image::channels`]. [`pack_samples`] lays them out
/// planar per channel within each scan line for the OpenEXR container, and
/// [`decode`] unpacks planar scan lines back into the same per-pixel layout.
#[derive(Clone, Debug)]
pub struct Image {
    pub channels: Vec<Channel>,
    pub width: usize,
    pub height: usize,
    pub samples: Vec<f32>,
}

impl Image {
    /// The byte width of one scan line once every channel is packed.
    pub fn line_bytes(&self) -> Result<usize, String> {
        let mut total = 0usize;
        for channel in &self.channels {
            total += self.width * bytes_per_sample(channel.pixel_type)?;
        }
        Ok(total)
    }
}

/// Encode one float as an IEEE 754 half.
pub fn float_to_half(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = i32::from(u8::try_from((bits >> 23) & 0xFF).unwrap_or(0)) - 127 + 15;
    let mantissa = bits & 0x007F_FFFF;

    if exponent <= 0 {
        if exponent < -10 {
            // Too small to reach a half subnormal.
            return sign;
        }
        // Fold the implicit leading one in and shift it down into place.
        let mut shifted = mantissa | 0x0080_0000;
        let shift = 14 - exponent;
        shifted += 1 << (shift - 1);
        return sign | ((shifted >> shift) as u16);
    }
    if exponent > 30 {
        return sign | 0x7C00;
    }
    // Round to nearest on the thirteen dropped mantissa bits.
    let rounded = ((mantissa >> 12) & 1) as u16;
    sign | ((exponent as u16) << 10) | ((mantissa >> 13) as u16) + rounded
}

/// Decode an IEEE 754 half as a float.
pub fn half_to_float(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1F);
    let mantissa = u32::from(bits & 0x3FF);
    match exponent {
        0 => {
            if mantissa == 0 {
                return f32::from_bits(sign);
            }
            // Normalise the ten-bit subnormal mantissa into a float exponent.
            let mut value = mantissa << 13;
            let mut biased = 127 - 15 + 1;
            while value & 0x0080_0000 == 0 {
                value <<= 1;
                biased -= 1;
            }
            f32::from_bits(sign | (biased << 23) | (value & 0x007F_FFFF))
        }
        0x1F => f32::from_bits(sign | (0xFF << 23) | (mantissa << 13)),
        _ => f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13)),
    }
}

fn write_i32(out: &mut Vec<u8>, value: i32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_text(out: &mut Vec<u8>, text: &str) {
    out.extend_from_slice(text.as_bytes());
    out.push(0);
}

fn write_f32(out: &mut Vec<u8>, value: f32) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Write one attribute: name, type, size, value.
fn write_attribute(out: &mut Vec<u8>, name: &str, kind: &str, value: &[u8]) {
    write_text(out, name);
    write_text(out, kind);
    write_i32(out, i32::try_from(value.len()).unwrap_or(i32::MAX));
    out.extend_from_slice(value);
}

/// The channel list attribute value: one entry per channel, then an empty name.
fn channel_list_value(channels: &[Channel]) -> Vec<u8> {
    let mut value = Vec::new();
    for channel in channels {
        write_text(&mut value, &channel.name);
        write_i32(&mut value, i32::from(channel.pixel_type));
        // Perceptual treatment, then three reserved bytes.
        value.push(0);
        value.extend_from_slice(&[0, 0, 0]);
        write_i32(&mut value, 1);
        write_i32(&mut value, 1);
    }
    value.push(0);
    value
}

/// The eight attributes every OpenEXR file must carry, in the alphabetical
/// order the format requires.
fn write_standard_attributes(out: &mut Vec<u8>, image: &Image, compression: u8) {
    let width = i32::try_from(image.width).unwrap_or(i32::MAX);
    let height = i32::try_from(image.height).unwrap_or(i32::MAX);
    let window = [0, 0, width.saturating_sub(1), height.saturating_sub(1)];
    let mut packed_window = Vec::new();
    for value in window {
        write_i32(&mut packed_window, value);
    }

    write_attribute(out, "channels", "chlist", &channel_list_value(&image.channels));
    write_attribute(out, "compression", "compression", &[compression]);
    write_attribute(out, "dataWindow", "box2i", &packed_window);
    write_attribute(out, "displayWindow", "box2i", &packed_window);
    write_attribute(out, "lineOrder", "lineOrder", &[LINE_ORDER_INCREASING_Y]);
    write_attribute(out, "pixelAspectRatio", "float", &1.0f32.to_le_bytes());
    let mut center = Vec::new();
    write_f32(&mut center, 0.0);
    write_f32(&mut center, 0.0);
    write_attribute(out, "screenWindowCenter", "v2f", &center);
    write_attribute(out, "screenWindowWidth", "float", &1.0f32.to_le_bytes());
}

/// Pack every sample of `image` into the file's scanline order.
fn pack_samples(image: &Image) -> Result<Vec<u8>, String> {
    let expected = image.width * image.height * image.channels.len();
    if image.samples.len() != expected {
        return Err(format!(
            "the image carries {} samples but its extent needs {expected}",
            image.samples.len()
        ));
    }
    let channel_count = image.channels.len();
    let mut packed = Vec::with_capacity(image.line_bytes()? * image.height);
    for line in 0..image.height {
        for (index, channel) in image.channels.iter().enumerate() {
            for x in 0..image.width {
                let value = image
                    .samples
                    .get((line * image.width + x) * channel_count + index)
                    .copied()
                    .unwrap_or(0.0);
                match channel.pixel_type {
                    PIXEL_HALF => packed.extend_from_slice(&float_to_half(value).to_le_bytes()),
                    PIXEL_FLOAT => packed.extend_from_slice(&value.to_le_bytes()),
                    other => return Err(format!("unsupported pixel type {other}")),
                }
            }
        }
    }
    Ok(packed)
}

// ---------------------------------------------------------------------------
// Run length encoding
// ---------------------------------------------------------------------------

const RLE_MAX_RUN: usize = 127;

/// Split the packed bytes into even and odd runs, then difference the result.
/// This is what makes a scanline of mostly constant colour compress well.
fn rle_preprocess(packed: &[u8]) -> Vec<u8> {
    let length = packed.len();
    let first = (length + 1) / 2;
    let mut reordered = vec![0u8; length];
    for (index, &byte) in packed.iter().enumerate() {
        let slot = if index % 2 == 0 { index / 2 } else { first + index / 2 };
        reordered[slot] = byte;
    }
    // Walking backwards keeps each predecessor at its original value, which is
    // exactly the reference implementation's behaviour.
    for index in (1..length).rev() {
        reordered[index] = reordered[index].wrapping_sub(reordered[index - 1]);
    }
    reordered
}

/// Undo [`rle_preprocess`].
fn rle_postprocess(reordered: &[u8]) -> Vec<u8> {
    let length = reordered.len();
    let first = (length + 1) / 2;
    let mut restored = vec![0u8; length];
    let mut previous = 0u8;
    for (index, &byte) in reordered.iter().enumerate() {
        let value = byte.wrapping_add(previous);
        previous = value;
        restored[index] = value;
    }
    let mut packed = vec![0u8; length];
    for index in 0..length {
        let slot = if index % 2 == 0 { index / 2 } else { first + index / 2 };
        packed[index] = restored[slot];
    }
    packed
}

fn rle_compress(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + data.len() / 2 + 16);
    let mut index = 0usize;
    while index < data.len() {
        // Count how far the current byte repeats.
        let mut run = 1usize;
        while index + run < data.len() && data[index + run] == data[index] && run <= RLE_MAX_RUN {
            run += 1;
        }
        if run >= 3 {
            // The control byte carries the run length less one.
            out.push((run - 1) as u8);
            out.push(data[index]);
            index += run;
            continue;
        }
        // Incompressible: collect literals until three equal bytes appear.
        let mut cursor = index + 1;
        let mut count = 1usize;
        while cursor < data.len()
            && ((cursor + 1 >= data.len() || data[cursor] != data[cursor + 1])
                || (cursor + 2 >= data.len() || data[cursor + 1] != data[cursor + 2]))
            && count < RLE_MAX_RUN
        {
            count += 1;
            cursor += 1;
        }
        out.push(count.wrapping_neg() as u8);
        out.extend_from_slice(&data[index..index + count]);
        index += count;
    }
    out
}

fn rle_decompress(data: &[u8], length: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(length);
    let mut index = 0usize;
    while out.len() < length {
        if index >= data.len() {
            return Err("the run length stream ends early".to_owned());
        }
        let control = data[index] as i8;
        index += 1;
        if control < 0 {
            let count = usize::from(control.unsigned_abs());
            if index + count > data.len() || out.len() + count > length {
                return Err("a literal run does not fit the scan line".to_owned());
            }
            out.extend_from_slice(&data[index..index + count]);
            index += count;
        } else {
            let count = usize::from(u8::try_from(control).unwrap_or(0)) + 1;
            if index >= data.len() || out.len() + count > length {
                return Err("a run length does not fit the scan line".to_owned());
            }
            let byte = data[index];
            index += 1;
            out.resize(out.len() + count, byte);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// PXR24
// ---------------------------------------------------------------------------

/// Round a float to the 24 bits PXR24 keeps: sign, exponent and fifteen
/// mantissa bits.
fn float_to_float24(value: f32) -> u32 {
    let bits = value.to_bits();
    let sign = bits & 0x8000_0000;
    let exponent = bits & 0x7F80_0000;
    let mantissa = bits & 0x007F_FFFF;
    if exponent == 0x7F80_0000 {
        if mantissa != 0 {
            let shifted = mantissa >> 8;
            return (sign >> 8) | (exponent >> 8) | shifted;
        }
        return (sign >> 8) | (exponent >> 8);
    }
    let rounded = (exponent | mantissa).wrapping_add(mantissa & 0x0000_0080) >> 8;
    if rounded >= 0x007F_FFFF {
        return (sign >> 8) | ((exponent | mantissa) >> 8);
    }
    (sign >> 8) | rounded
}

fn float24_to_float(value: u32) -> f32 {
    f32::from_bits(value << 8)
}

fn read_packed_sample(packed: &[u8], at: usize, pixel_type: u8) -> f32 {
    match pixel_type {
        PIXEL_HALF => half_to_float(u16::from_le_bytes([packed[at], packed[at + 1]])),
        _ => f32::from_le_bytes([
            packed[at],
            packed[at + 1],
            packed[at + 2],
            packed[at + 3],
        ]),
    }
}

/// Pack one chunk of PXR24: every channel of every line, delta coded from the
/// previous sample and trimmed to three bytes.
fn pxr24_pack(packed: &[u8], width: usize, channels: &[Channel], lines: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(packed.len() * 3 / 4 + 16);
    let mut cursor = 0usize;
    for _ in 0..lines {
        for channel in channels {
            let sample = bytes_per_sample(channel.pixel_type).unwrap_or(4);
            // Each channel restarts its own delta chain.
            let mut previous = 0u32;
            for _ in 0..width {
                let bits = float_to_float24(read_packed_sample(packed, cursor, channel.pixel_type));
                let delta = bits.wrapping_sub(previous);
                previous = bits;
                out.push((delta >> 16) as u8);
                out.push((delta >> 8) as u8);
                out.push(delta as u8);
                cursor += sample;
            }
        }
    }
    out
}

/// Undo [`pxr24_pack`], yielding the packed scanline bytes again.
fn pxr24_unpack(
    data: &[u8],
    width: usize,
    channels: &[Channel],
    lines: usize,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    for _ in 0..lines {
        for channel in channels {
            let mut previous = 0u32;
            for _ in 0..width {
                if cursor + 3 > data.len() {
                    return Err("the PXR24 stream ends inside a sample".to_owned());
                }
                let delta = (u32::from(data[cursor]) << 16)
                    | (u32::from(data[cursor + 1]) << 8)
                    | u32::from(data[cursor + 2]);
                cursor += 3;
                previous = previous.wrapping_add(delta);
                let value = float24_to_float(previous);
                match channel.pixel_type {
                    PIXEL_HALF => out.extend_from_slice(&float_to_half(value).to_le_bytes()),
                    _ => out.extend_from_slice(&value.to_le_bytes()),
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Chunk compression
// ---------------------------------------------------------------------------

fn compress_chunk(compression: u8, packed: &[u8], image: &Image, lines: usize) -> Vec<u8> {
    match compression {
        COMPRESSION_RLE => {
            let compressed = rle_compress(&rle_preprocess(packed));
            // The format stores whichever of the two is smaller.
            if compressed.len() >= packed.len() {
                packed.to_vec()
            } else {
                compressed
            }
        }
        COMPRESSION_ZIPS | COMPRESSION_ZIP => zlib_compress(packed),
        COMPRESSION_PXR24 => {
            let packed_bytes = pxr24_pack(packed, image.width, &image.channels, lines);
            let compressed = zlib_compress(&packed_bytes);
            if compressed.len() >= packed.len() {
                packed.to_vec()
            } else {
                compressed
            }
        }
        _ => packed.to_vec(),
    }
}

fn decompress_chunk(
    compression: u8,
    data: &[u8],
    image: &Image,
    lines: usize,
) -> Result<Vec<u8>, String> {
    let chunk_length = image.line_bytes()? * lines;
    match compression {
        COMPRESSION_NONE => Ok(data.to_vec()),
        COMPRESSION_RLE => {
            // The writer keeps the packed scan lines whenever run length
            // encoding does not shrink them, and the two sizes never coincide.
            if data.len() == chunk_length {
                return Ok(data.to_vec());
            }
            let reordered = rle_decompress(data, chunk_length)?;
            Ok(rle_postprocess(&reordered))
        }
        COMPRESSION_ZIPS | COMPRESSION_ZIP => zlib_decompress(data),
        COMPRESSION_PXR24 => {
            if data.len() == chunk_length {
                return Ok(data.to_vec());
            }
            // Otherwise the chunk is zlib over three bytes per sample.
            let packed_length = lines * image.width * image.channels.len() * 3;
            let unpacked = zlib_decompress(data)?;
            if unpacked.len() != packed_length {
                return Err("a PXR24 chunk does not hold three bytes per sample".to_owned());
            }
            pxr24_unpack(&unpacked, image.width, &image.channels, lines)
        }
        other => Err(format!("compression {other} cannot be unpacked by this reader")),
    }
}

// ---------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------

/// Encode `image` as a single-part scanline OpenEXR file.
pub fn encode(image: &Image, compression: u8) -> Result<Vec<u8>, String> {
    if image.width == 0 || image.height == 0 {
        return Err("the image has no pixels".to_owned());
    }
    if image.channels.is_empty() {
        return Err("the image has no channels".to_owned());
    }
    if !COMPRESSIONS.iter().any(|(_, value)| *value == compression) {
        return Err(format!("unsupported compression {compression}"));
    }
    let packed = pack_samples(image)?;
    let line_bytes = image.line_bytes()?;
    let height = image.height;

    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC.to_le_bytes());
    out.extend_from_slice(&VERSION.to_le_bytes());
    write_standard_attributes(&mut out, image, compression);
    // An empty attribute name ends the chain.
    out.push(0);

    let per_chunk = lines_per_chunk(compression);
    let chunk_count = height.div_ceil(per_chunk);
    let header_len = out.len();
    out.resize(out.len() + chunk_count * 8, 0);

    let mut offsets = Vec::with_capacity(chunk_count);
    for index in 0..chunk_count {
        let start = index * per_chunk;
        let lines = per_chunk.min(height - start);
        let begin = start * line_bytes;
        let payload =
            compress_chunk(compression, &packed[begin..begin + lines * line_bytes], image, lines);
        offsets.push(out.len() as u64);
        write_i32(&mut out, i32::try_from(start).unwrap_or(i32::MAX));
        write_i32(&mut out, i32::try_from(payload.len()).unwrap_or(i32::MAX));
        out.extend_from_slice(&payload);
    }

    for (index, offset) in offsets.iter().enumerate() {
        let at = header_len + index * 8;
        out[at..at + 8].copy_from_slice(&offset.to_le_bytes());
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

/// The header facts a probe reports.
#[derive(Clone, Debug, PartialEq)]
pub struct Header {
    pub version: u32,
    pub channels: Vec<Channel>,
    pub compression: u8,
    pub line_order: u8,
    pub data_window: [i32; 4],
    pub display_window: [i32; 4],
    pub pixel_aspect_ratio: f32,
    pub screen_window_center: [f32; 2],
    pub screen_window_width: f32,
    pub chunk_count: usize,
}

impl Header {
    pub fn width(&self) -> u32 {
        (self.data_window[2] - self.data_window[0] + 1).max(0) as u32
    }

    pub fn height(&self) -> u32 {
        (self.data_window[3] - self.data_window[1] + 1).max(0) as u32
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], String> {
        if self.at + count > self.data.len() {
            return Err("the file ends inside the header".to_owned());
        }
        let slice = &self.data[self.at..self.at + count];
        self.at += count;
        Ok(slice)
    }

    fn i32(&mut self) -> Result<i32, String> {
        let bytes = self.take(4)?;
        Ok(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn text(&mut self) -> Result<String, String> {
        let end = self.data[self.at..]
            .iter()
            .position(|&byte| byte == 0)
            .ok_or_else(|| "an attribute name is never terminated".to_owned())?;
        let text = String::from_utf8_lossy(&self.data[self.at..self.at + end]).into_owned();
        self.at += end + 1;
        Ok(text)
    }

    /// Read the type, size and value of the attribute whose name was just read.
    /// The caller must have stopped on a non-empty name first, because the
    /// bytes after the terminating empty name belong to the offset table.
    fn attribute_value(&mut self) -> Result<(String, Vec<u8>), String> {
        let kind = self.text()?;
        let size =
            usize::try_from(self.i32()?).map_err(|_| "a negative attribute size".to_owned())?;
        let value = self.take(size)?.to_vec();
        Ok((kind, value))
    }
}

fn f32_at(data: &[u8], at: usize) -> Result<f32, String> {
    if at + 4 > data.len() {
        return Err("a float attribute is truncated".to_owned());
    }
    Ok(f32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]))
}

fn read_channel_list(data: &[u8]) -> Result<Vec<Channel>, String> {
    let mut cursor = Cursor::new(data);
    let mut channels = Vec::new();
    loop {
        let name = cursor.text()?;
        if name.is_empty() {
            break;
        }
        let pixel_type = cursor.i32()?;
        cursor.take(4)?;
        cursor.i32()?;
        cursor.i32()?;
        channels.push(Channel {
            name,
            pixel_type: pixel_type as u8,
        });
    }
    Ok(channels)
}

/// Read the header of an OpenEXR file without touching its pixel data.
pub fn read_header(data: &[u8]) -> Result<Header, String> {
    if data.len() < 8 {
        return Err("the file is too short to be an OpenEXR image".to_owned());
    }
    let magic = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    if magic != MAGIC {
        return Err(format!("not an OpenEXR file: the magic number is {magic:#010x}"));
    }
    let version = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);

    let mut header = Header {
        version,
        channels: Vec::new(),
        compression: COMPRESSION_NONE,
        line_order: LINE_ORDER_INCREASING_Y,
        data_window: [0, 0, 0, 0],
        display_window: [0, 0, 0, 0],
        pixel_aspect_ratio: 1.0,
        screen_window_center: [0.0, 0.0],
        screen_window_width: 1.0,
        chunk_count: 0,
    };

    let mut cursor = Cursor::new(data);
    cursor.take(8)?;
    loop {
        let name = cursor.text()?;
        if name.is_empty() {
            break;
        }
        let (kind, value) = cursor.attribute_value()?;
        match (name.as_str(), kind.as_str()) {
            ("channels", "chlist") => header.channels = read_channel_list(&value)?,
            ("compression", "compression") => {
                header.compression = value.first().copied().unwrap_or(COMPRESSION_NONE)
            }
            ("dataWindow", "box2i") => header.data_window = [
                i32::from_le_bytes(value[..4].try_into().unwrap_or([0; 4])),
                i32::from_le_bytes(value[4..8].try_into().unwrap_or([0; 4])),
                i32::from_le_bytes(value[8..12].try_into().unwrap_or([0; 4])),
                i32::from_le_bytes(value[12..16].try_into().unwrap_or([0; 4])),
            ],
            ("displayWindow", "box2i") => header.display_window = [
                i32::from_le_bytes(value[..4].try_into().unwrap_or([0; 4])),
                i32::from_le_bytes(value[4..8].try_into().unwrap_or([0; 4])),
                i32::from_le_bytes(value[8..12].try_into().unwrap_or([0; 4])),
                i32::from_le_bytes(value[12..16].try_into().unwrap_or([0; 4])),
            ],
            ("lineOrder", "lineOrder") => {
                header.line_order = value.first().copied().unwrap_or(LINE_ORDER_INCREASING_Y)
            }
            ("pixelAspectRatio", "float") => header.pixel_aspect_ratio = f32_at(&value, 0)?,
            ("screenWindowCenter", "v2f") => {
                header.screen_window_center = [f32_at(&value, 0)?, f32_at(&value, 4)?]
            }
            ("screenWindowWidth", "float") => header.screen_window_width = f32_at(&value, 0)?,
            _ => {}
        }
    }

    let width = header.width();
    let height = header.height();
    if width == 0 || height == 0 || header.channels.is_empty() {
        return Err("the header describes an empty image".to_owned());
    }
    let per_chunk = lines_per_chunk(header.compression);
    header.chunk_count = usize::try_from(height)
        .unwrap_or(0)
        .div_ceil(per_chunk);
    Ok(header)
}

/// Decode every sample of an OpenEXR file into pixel-interleaved floats.
pub fn decode(data: &[u8]) -> Result<Image, String> {
    let header = read_header(data)?;
    let width = usize::try_from(header.width()).unwrap_or(0);
    let height = usize::try_from(header.height()).unwrap_or(0);
    let channels = header.channels.clone();
    let line_bytes: usize = channels
        .iter()
        .map(|channel| width * bytes_per_sample(channel.pixel_type).unwrap_or(4))
        .sum();
    let per_chunk = lines_per_chunk(header.compression);
    let channel_count = channels.len();

    let mut cursor = Cursor::new(data);
    cursor.take(8)?;
    loop {
        let name = cursor.text()?;
        if name.is_empty() {
            break;
        }
        cursor.attribute_value()?;
    }

    let mut offsets = Vec::with_capacity(header.chunk_count);
    for _ in 0..header.chunk_count {
        let bytes = cursor.take(8)?;
        offsets.push(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]));
    }

    let sample_count = width * height * channels.len();
    let mut image = Image {
        channels,
        width,
        height,
        samples: vec![0.0; sample_count],
    };

    for (index, offset) in offsets.iter().enumerate() {
        let start = index * per_chunk;
        if start >= height {
            break;
        }
        let lines = per_chunk.min(height - start);
        let at = usize::try_from(*offset).unwrap_or(0);
        if at + 8 > data.len() {
            return Err("a chunk offset points past the end of the file".to_owned());
        }
        let chunk_y = i32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
        let size = usize::try_from(i32::from_le_bytes([
            data[at + 4],
            data[at + 5],
            data[at + 6],
            data[at + 7],
        ]))
        .map_err(|_| "a chunk size is negative".to_owned())?;
        if at + 8 + size > data.len() {
            return Err("a chunk reaches past the end of the file".to_owned());
        }
        let payload = &data[at + 8..at + 8 + size];
        let packed = decompress_chunk(header.compression, payload, &image, lines)?;
        if packed.len() < line_bytes * lines {
            return Err("a chunk decodes to fewer bytes than its scan lines need".to_owned());
        }
        for line in 0..lines {
            let target_y = usize::try_from(chunk_y + line as i32)
                .map_err(|_| "a chunk names a negative scan line".to_owned())?;
            if target_y >= height {
                break;
            }
            let mut read = 0usize;
            for (channel_index, channel) in image.channels.iter().enumerate() {
                let sample = bytes_per_sample(channel.pixel_type).unwrap_or(4);
                for x in 0..width {
                    let at = read + line * line_bytes + x * sample;
                    image.samples[(target_y * width + x) * channel_count + channel_index] =
                        read_packed_sample(&packed, at, channel.pixel_type);
                }
                read += width * sample;
            }
        }
    }
    Ok(image)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_writes_spec_compliant_planar_scanlines_on_disk() {
        // Two pixels in one scan line, channels A, B, G, R in alphabetical order.
        let image = Image {
            channels: vec![
                Channel { name: "A".to_owned(), pixel_type: PIXEL_FLOAT },
                Channel { name: "B".to_owned(), pixel_type: PIXEL_FLOAT },
                Channel { name: "G".to_owned(), pixel_type: PIXEL_FLOAT },
                Channel { name: "R".to_owned(), pixel_type: PIXEL_FLOAT },
            ],
            width: 2,
            height: 1,
            // Pixel-interleaved: pixel 0 = (A=0.0, B=0.25, G=0.5, R=0.75),
            //                    pixel 1 = (A=0.5, B=0.1,  G=0.2, R=1.0).
            samples: vec![0.0, 0.25, 0.5, 0.75, 0.5, 0.1, 0.2, 1.0],
        };

        let bytes = encode(&image, COMPRESSION_NONE).expect("uncompressed encode succeeds");
        let header = read_header(&bytes).expect("header parses");
        assert_eq!(header.version, VERSION);
        assert_eq!(header.width(), 2);
        assert_eq!(header.height(), 1);
        assert_eq!(header.chunk_count, 1);

        // Locate the single chunk's payload via the offset table and verify
        // planar-per-channel ordering directly in the raw OpenEXR bytes:
        // [A0, A1, B0, B1, G0, G1, R0, R1].
        let mut cursor = Cursor::new(&bytes);
        cursor.take(8).unwrap();
        loop {
            let name = cursor.text().unwrap();
            if name.is_empty() {
                break;
            }
            cursor.attribute_value().unwrap();
        }
        let offset_bytes = cursor.take(8).unwrap();
        let chunk_offset = u64::from_le_bytes(offset_bytes.try_into().unwrap()) as usize;
        let chunk_y = i32::from_le_bytes(bytes[chunk_offset..chunk_offset + 4].try_into().unwrap());
        let chunk_len =
            i32::from_le_bytes(bytes[chunk_offset + 4..chunk_offset + 8].try_into().unwrap())
                as usize;
        assert_eq!(chunk_y, 0);
        assert_eq!(chunk_len, 2 * 4 * 4);
        let payload = &bytes[chunk_offset + 8..chunk_offset + 8 + chunk_len];
        let planar: Vec<f32> = payload
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(planar, vec![0.0, 0.5, 0.25, 0.1, 0.5, 0.2, 0.75, 1.0]);

        let decoded = decode(&bytes).expect("decode succeeds");
        assert_eq!(decoded.samples, image.samples);
    }

    #[test]
    fn float_preserves_16_bit_midpoint_while_half_quantizes_it() {
        let exact = 32768.0f32 / 65535.0f32;
        let float_img = Image {
            channels: vec![
                Channel { name: "B".to_owned(), pixel_type: PIXEL_FLOAT },
                Channel { name: "G".to_owned(), pixel_type: PIXEL_FLOAT },
                Channel { name: "R".to_owned(), pixel_type: PIXEL_FLOAT },
            ],
            width: 1,
            height: 1,
            samples: vec![exact, exact, exact],
        };
        let encoded_float = encode(&float_img, COMPRESSION_ZIP).expect("float encode succeeds");
        let decoded_float = decode(&encoded_float).expect("float decode succeeds");
        assert_eq!(decoded_float.samples[0], exact);

        let half_img = Image {
            channels: vec![
                Channel { name: "B".to_owned(), pixel_type: PIXEL_HALF },
                Channel { name: "G".to_owned(), pixel_type: PIXEL_HALF },
                Channel { name: "R".to_owned(), pixel_type: PIXEL_HALF },
            ],
            width: 1,
            height: 1,
            samples: vec![exact, exact, exact],
        };
        let encoded_half = encode(&half_img, COMPRESSION_ZIP).expect("half encode succeeds");
        let decoded_half = decode(&encoded_half).expect("half decode succeeds");
        assert_eq!(decoded_half.samples[0], 0.5);
    }

    #[test]
    fn all_supported_compressions_round_trip_rgba_float_and_half() {
        let width = 17usize;
        let height = 19usize;
        let mut samples = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                let a = (x as f32) / ((width - 1) as f32);
                let b = (y as f32) / ((height - 1) as f32);
                let g = ((x + y) as f32) / ((width + height) as f32);
                let r = 32768.0f32 / 65535.0f32;
                samples.extend_from_slice(&[a, b, g, r]);
            }
        }
        for (_, compression) in COMPRESSIONS {
            for pixel_type in [PIXEL_FLOAT, PIXEL_HALF] {
                let image = Image {
                    channels: vec![
                        Channel { name: "A".to_owned(), pixel_type },
                        Channel { name: "B".to_owned(), pixel_type },
                        Channel { name: "G".to_owned(), pixel_type },
                        Channel { name: "R".to_owned(), pixel_type },
                    ],
                    width,
                    height,
                    samples: samples.clone(),
                };
                let bytes = encode(&image, compression).expect("encode succeeds");
                let decoded = decode(&bytes).expect("decode succeeds");
                assert_eq!(decoded.samples.len(), samples.len());
                let tol = if pixel_type == PIXEL_HALF {
                    1e-3
                } else if compression == COMPRESSION_PXR24 {
                    3e-5
                } else {
                    0.0
                };
                for (got, want) in decoded.samples.iter().zip(samples.iter()) {
                    assert!(
                        (got - want).abs() <= tol,
                        "compression={compression} pixel_type={pixel_type}: got {got}, want {want}"
                    );
                }
            }
        }
    }
}