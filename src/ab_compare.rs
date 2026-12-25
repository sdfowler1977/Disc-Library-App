//! The A/B comparison view: side-by-side, split, difference, and heatmap
//! comparison of two real media inputs with picture quality metrics, built
//! entirely on the product's own decoders and writers.
//!
//! Inputs are still images (PNG or BMP, decoded by the in-tree readers below)
//! or video streams (MP4, MKV, MOV, AVI, MPEG and friends, decoded by
//! [`crate::footage::read`]). Every comparison runs over the frames the two
//! inputs hold in common; a still image contributes one frame. The five
//! comparison modes place the two pictures side by side, wipe between them
//! at a configurable split position, amplify their pixel difference, or
//! paint a false-colour error heatmap. Quality metrics are computed on the
//! decoded pixels: MSE, RMSE, PSNR, windowed SSIM, MAE, the maximum pixel
//! delta, and per-channel statistics.
//!
//! Outputs are PNG or BMP still frames written by the in-tree encoders, or
//! comparison videos muxed by [`crate::container_recording`] into MP4, MKV,
//! MOV, TS, FLV, fMP4 or Hybrid MP4. An unsupported output extension is
//! refused before any file is written, so a comparison never lands MP4 bytes
//! under a Matroska name.

use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Value};

use crate::container_recording::{
    ContainerEncodeOptions, ContainerMediaSink, RecordingContainer,
};

type R<T> = Result<T, String>;

/// The comparison views the operation offers.
const MODES: [&str; 5] = [
    "side_by_side",
    "split_horizontal",
    "split_vertical",
    "difference",
    "heatmap",
];

/// The comparison output rate used when both inputs are still images and a
/// video container is asked for.
const STILL_VIDEO_FPS: (u32, u32) = (25, 1);

/// The mux rate the comparison videos carry, matching the product's render
/// default.
const VIDEO_BITRATE_KBPS: u32 = 6000;

/// The smallest picture the container muxers accept.
const MIN_VIDEO_EDGE: usize = 16;

// ---------------------------------------------------------------------------
// Frames
// ---------------------------------------------------------------------------

/// One decoded picture: top-down 24-bit RGB, even dimensions.
#[derive(Clone)]
struct Frame {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
}

impl Frame {
    fn new(width: usize, height: usize, rgb: Vec<u8>) -> Self {
        Self { width, height, rgb }
    }

    /// Pad an odd width or height to the 4:2:0 grid with black, so every
    /// frame the operation handles is encodable downstream.
    fn to_even(self) -> Self {
        let width = self.width + self.width % 2;
        let height = self.height + self.height % 2;
        if width == self.width && height == self.height {
            return self;
        }
        let mut rgb = vec![0u8; width * height * 3];
        for y in 0..self.height {
            let src = &self.rgb[y * self.width * 3..(y + 1) * self.width * 3];
            let dst = &mut rgb[y * width * 3..y * width * 3 + self.width * 3];
            dst.copy_from_slice(src);
        }
        Self { width, height, rgb }
    }
}

/// A loaded comparison input: its provenance, and the frames to compare.
struct LoadedInput {
    path: PathBuf,
    width: usize,
    height: usize,
    fps: Option<(u32, u32)>,
    frames: Vec<Frame>,
}

// ---------------------------------------------------------------------------
// Inflate (RFC 1951) behind the PNG reader
// ---------------------------------------------------------------------------

struct Inflate<'a> {
    data: &'a [u8],
    pos: usize,
    cache: u64,
    count: u32,
    out: Vec<u8>,
}

impl<'a> Inflate<'a> {
    fn fill(&mut self) {
        while self.count <= 32 {
            let byte = if self.pos < self.data.len() {
                self.data[self.pos]
            } else {
                0
            };
            self.pos += 1;
            self.cache |= (byte as u64) << self.count;
            self.count += 8;
        }
    }

    fn read_bits(&mut self, n: u32) -> R<u32> {
        self.fill();
        let value = (self.cache & ((1u64 << n) - 1)) as u32;
        self.cache >>= n;
        self.count -= n;
        Ok(value)
    }

    /// Drop the partial byte the decoder is sitting in and return to the byte
    /// the stream really sits at. The bit bucket has pulled bytes ahead of the
    /// bit position, so a stored block must read its bytes from the stream.
    fn align(&mut self) {
        let drop = self.count % 8;
        self.count -= drop;
        self.pos -= (self.count / 8) as usize;
        self.count = 0;
        self.cache = 0;
    }
}

struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

fn build_huffman(lengths: &[u8]) -> R<Huffman> {
    let mut counts = [0u16; 16];
    for &length in lengths {
        counts[length as usize] += 1;
    }
    counts[0] = 0;
    let mut offsets = [0u16; 16];
    for i in 1..16 {
        offsets[i] = offsets[i - 1] + counts[i - 1];
    }
    let total: usize = lengths.iter().filter(|&&l| l > 0).count();
    let mut symbols = vec![0u16; total];
    for (symbol, &length) in lengths.iter().enumerate() {
        if length > 0 {
            symbols[offsets[length as usize] as usize] = symbol as u16;
            offsets[length as usize] += 1;
        }
    }
    Ok(Huffman { counts, symbols })
}

impl Huffman {
    fn decode(&self, input: &mut Inflate) -> R<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=15 {
            code |= input.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index - first + code) as usize]);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("Malformed deflate Huffman code".into())
    }
}

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13,
];
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn fixed_literal_tree() -> R<Huffman> {
    let mut lengths = vec![0u8; 288];
    for (symbol, length) in lengths.iter_mut().enumerate() {
        *length = match symbol {
            0..=143 => 8,
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    build_huffman(&lengths)
}

fn fixed_distance_tree() -> R<Huffman> {
    build_huffman(&vec![5u8; 30])
}

fn inflate_raw(data: &[u8]) -> R<Vec<u8>> {
    let literals = fixed_literal_tree()?;
    let distances = fixed_distance_tree()?;
    let mut input = Inflate {
        data,
        pos: 0,
        cache: 0,
        count: 0,
        out: Vec::new(),
    };
    loop {
        let final_block = input.read_bits(1)?;
        let kind = input.read_bits(2)?;
        match kind {
            0 => {
                input.align();
                if input.pos + 4 > input.data.len() {
                    return Err("Truncated stored deflate block".into());
                }
                let length =
                    u16::from_le_bytes([input.data[input.pos], input.data[input.pos + 1]]) as usize;
                let complement = u16::from_le_bytes([
                    input.data[input.pos + 2],
                    input.data[input.pos + 3],
                ]);
                if length as u16 ^ 0xFFFF != complement {
                    return Err("Corrupt stored deflate block".into());
                }
                input.pos += 4;
                if input.pos + length > input.data.len() {
                    return Err("Truncated stored deflate block".into());
                }
                input.out.extend_from_slice(&input.data[input.pos..input.pos + length]);
                input.pos += length;
            }
            1 | 2 => {
                if kind == 1 {
                    decode_deflate_block(&mut input, &literals, &distances)?;
                } else {
                    let (literal_tree, distance_tree) = read_dynamic_trees(&mut input)?;
                    decode_deflate_block(&mut input, &literal_tree, &distance_tree)?;
                }
            }
            _ => return Err("Reserved deflate block type".into()),
        }
        if final_block == 1 {
            return Ok(input.out);
        }
    }
}

fn read_dynamic_trees(input: &mut Inflate) -> R<(Huffman, Huffman)> {
    let literal_count = input.read_bits(5)? as usize + 257;
    let distance_count = input.read_bits(5)? as usize + 1;
    let code_length_count = input.read_bits(4)? as usize + 4;
    let mut code_length_lengths = vec![0u8; 19];
    for slot in 0..code_length_count {
        code_length_lengths[CODE_LENGTH_ORDER[slot]] = input.read_bits(3)? as u8;
    }
    let code_length_tree = build_huffman(&code_length_lengths)?;
    let total = literal_count + distance_count;
    let mut lengths = vec![0u8; total];
    let mut index = 0;
    while index < total {
        let symbol = code_length_tree.decode(input)?;
        match symbol {
            0..=15 => {
                lengths[index] = symbol as u8;
                index += 1;
            }
            16 => {
                if index == 0 {
                    return Err("Deflate repeat without a previous length".into());
                }
                let repeat = 3 + input.read_bits(2)? as usize;
                let previous = lengths[index - 1];
                for _ in 0..repeat {
                    if index >= total {
                        return Err("Truncated deflate code lengths".into());
                    }
                    lengths[index] = previous;
                    index += 1;
                }
            }
            17 | 18 => {
                let (base, bits) = if symbol == 17 { (3, 3) } else { (11, 7) };
                let repeat = base + input.read_bits(bits)? as usize;
                for _ in 0..repeat {
                    if index >= total {
                        return Err("Truncated deflate code lengths".into());
                    }
                    lengths[index] = 0;
                    index += 1;
                }
            }
            other => return Err(format!("Reserved deflate code length {other}")),
        }
    }
    if literal_count > 286 || distance_count > 30 {
        return Err("Deflate tree exceeds the format limits".into());
    }
    let literal_tree = build_huffman(&lengths[..literal_count])?;
    let distance_tree = build_huffman(&lengths[literal_count..])?;
    Ok((literal_tree, distance_tree))
}

fn decode_deflate_block(
    input: &mut Inflate,
    literals: &Huffman,
    distances: &Huffman,
) -> R<()> {
    loop {
        let symbol = literals.decode(input)?;
        match symbol {
            256 => return Ok(()),
            0..=255 => input.out.push(symbol as u8),
            257..=285 => {
                let index = (symbol - 257) as usize;
                let length =
                    LENGTH_BASE[index] as usize + input.read_bits(LENGTH_EXTRA[index])? as usize;
                let distance_symbol = distances.decode(input)? as usize;
                if distance_symbol >= DISTANCE_BASE.len() {
                    return Err("Reserved deflate distance code".into());
                }
                let distance =
                    DISTANCE_BASE[distance_symbol] as usize + input.read_bits(DISTANCE_EXTRA[distance_symbol])? as usize;
                if distance > input.out.len() {
                    return Err("Deflate distance behind the output start".into());
                }
                let start = input.out.len() - distance;
                for offset in 0..length {
                    let byte = input.out[start + offset];
                    input.out.push(byte);
                }
            }
            other => return Err(format!("Reserved deflate literal {other}")),
        }
    }
}

/// Unwrap the zlib container PNG data sits in, then inflate it.
fn inflate_zlib(data: &[u8]) -> R<Vec<u8>> {
    if data.len() < 2 {
        return Err("Truncated zlib header".into());
    }
    let cmf = data[0];
    let flg = data[1];
    if cmf & 0x0f != 8 {
        return Err("PNG data uses an unsupported deflate method".into());
    }
    if (cmf >> 4) > 7 {
        return Err("PNG data uses an unsupported deflate window".into());
    }
    if ((cmf as u16) * 256 + flg as u16) % 31 != 0 {
        return Err("Corrupt zlib header".into());
    }
    let mut start = 2;
    if flg & 0x20 != 0 {
        start += 4;
    }
    inflate_raw(&data[start..])
}

// ---------------------------------------------------------------------------
// PNG reading
// ---------------------------------------------------------------------------

fn crc32(bytes: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, entry) in table.iter_mut().enumerate() {
        let mut value = i as u32;
        for _ in 0..8 {
            value = if value & 1 != 0 { 0xEDB8_8320 ^ (value >> 1) } else { value >> 1 };
        }
        *entry = value;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in bytes {
        crc = table[((crc ^ byte as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

fn paeth_predictor(a: i32, b: i32, c: i32) -> i32 {
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn defilter(raw: &[u8], width: usize, height: usize, channels: usize) -> R<Vec<u8>> {
    let stride = width * channels;
    let row_bytes = stride + 1;
    if raw.len() != height * row_bytes {
        return Err(format!(
            "PNG scanline data holds {} bytes, expected {}",
            raw.len(),
            height * row_bytes
        ));
    }
    // Rows are reconstructed in place, left to right, reading the already
    // reconstructed row above through the same buffer.
    let mut out = vec![0u8; stride * height];
    for y in 0..height {
        let row = &raw[y * row_bytes..(y + 1) * row_bytes];
        let filter = row[0];
        if filter > 4 {
            return Err(format!("Unknown PNG scanline filter {filter}"));
        }
        let base = y * stride;
        let up = if y == 0 { 0 } else { (y - 1) * stride };
        for x in 0..stride {
            let raw_byte = row[1 + x] as i32;
            let left = if x >= channels {
                out[base + x - channels] as i32
            } else {
                0
            };
            let above = if y == 0 {
                0
            } else {
                out[up + x] as i32
            };
            let up_left = if x >= channels && y > 0 {
                out[up + x - channels] as i32
            } else {
                0
            };
            out[base + x] = match filter {
                0 => raw_byte as u8,
                1 => (raw_byte as u8).wrapping_add(left as u8),
                2 => (raw_byte as u8).wrapping_add(above as u8),
                3 => {
                    let prediction = (left + above) / 2;
                    (raw_byte + prediction) as u8
                }
                _ => (raw_byte + paeth_predictor(left, above, up_left)) as u8,
            };
        }
    }
    Ok(out)
}

/// Decode a PNG into top-down 24-bit RGB. Eight-bit greyscale, truecolour
/// and truecolour-with-alpha, non-interlaced, are the supported shapes;
/// anything else is refused with a clear message.
fn decode_png(bytes: &[u8]) -> R<Frame> {
    const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    if bytes.len() < 8 || bytes[..8] != SIGNATURE {
        return Err("Not a PNG file".into());
    }
    let mut pos = 8;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut color_type = 0u8;
    let mut idat: Vec<u8> = Vec::new();
    let mut have_ihdr = false;
    while pos + 8 <= bytes.len() {
        let length = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let kind = &bytes[pos + 4..pos + 8];
        if pos + 8 + length + 4 > bytes.len() {
            return Err("Truncated PNG chunk".into());
        }
        let data = &bytes[pos + 8..pos + 8 + length];
        let stored_crc =
            u32::from_be_bytes(bytes[pos + 8 + length..pos + 12 + length].try_into().unwrap());
        // The chunk CRC covers the chunk type and its data together.
        let mut covered = Vec::with_capacity(kind.len() + data.len());
        covered.extend_from_slice(kind);
        covered.extend_from_slice(data);
        if crc32(&covered) != stored_crc {
            return Err(format!(
                "PNG chunk {:?} carries a bad CRC",
                std::str::from_utf8(kind).unwrap_or("?")
            ));
        }
        match kind {
            b"IHDR" => {
                if length != 13 {
                    return Err("Malformed PNG IHDR".into());
                }
                width = u32::from_be_bytes(data[0..4].try_into().unwrap()) as usize;
                height = u32::from_be_bytes(data[4..8].try_into().unwrap()) as usize;
                let bit_depth = data[8];
                color_type = data[9];
                let interlace = data[12];
                if width == 0 || height == 0 {
                    return Err("PNG declares a zero dimension".into());
                }
                if bit_depth != 8 {
                    return Err(format!("PNG bit depth {bit_depth} is not supported; 8 is required"));
                }
                if !matches!(color_type, 0 | 2 | 6) {
                    return Err(format!("PNG colour type {color_type} is not supported"));
                }
                if data[10] != 0 || data[11] != 0 {
                    return Err("PNG uses an unsupported compression or filter method".into());
                }
                if interlace != 0 {
                    return Err("Interlaced PNG is not supported".into());
                }
                have_ihdr = true;
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        pos += 12 + length;
    }
    if !have_ihdr {
        return Err("PNG carries no IHDR".into());
    }
    let channels = match color_type {
        0 => 1,
        2 => 3,
        _ => 4,
    };
    let inflated = inflate_zlib(&idat)?;
    let pixels = defilter(&inflated, width, height, channels)?;
    let mut rgb = Vec::with_capacity(width * height * 3);
    match color_type {
        0 => {
            for chunk in pixels.chunks_exact(channels) {
                let grey = chunk[0];
                rgb.extend_from_slice(&[grey, grey, grey]);
            }
        }
        2 => rgb.extend_from_slice(&pixels),
        _ => {
            for pixel in pixels.chunks_exact(4) {
                rgb.extend_from_slice(&pixel[..3]);
            }
        }
    }
    Ok(Frame::new(width, height, rgb))
}

// ---------------------------------------------------------------------------
// BMP reading and writing
// ---------------------------------------------------------------------------

/// Decode an uncompressed 24-bit or 32-bit BMP into top-down 24-bit RGB.
fn decode_bmp(bytes: &[u8]) -> R<Frame> {
    if bytes.len() < 54 || &bytes[..2] != b"BM" {
        return Err("Not a BMP file".into());
    }
    let data_offset = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
    let header_size = u32::from_le_bytes(bytes[14..18].try_into().unwrap()) as usize;
    if !matches!(header_size, 40 | 108 | 124) {
        return Err(format!("BMP header size {header_size} is not supported"));
    }
    let width = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
    let height = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
    let planes = u16::from_le_bytes(bytes[26..28].try_into().unwrap());
    let bits = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
    let compression = u32::from_le_bytes(bytes[30..34].try_into().unwrap());
    if width <= 0 || height == 0 {
        return Err("BMP declares a zero dimension".into());
    }
    if planes != 1 {
        return Err(format!("BMP carries {planes} planes; one is required"));
    }
    if !matches!(bits, 24 | 32) {
        return Err(format!("BMP depth {bits} is not supported; 24 or 32 is required"));
    }
    if compression != 0 {
        return Err(format!("BMP compression {compression} is not supported; uncompressed BI_RGB is required"));
    }
    let top_down = height < 0;
    let width = width as usize;
    let height = height.unsigned_abs() as usize;
    let stride = (width * bits as usize + 31) / 32 * 4;
    if data_offset.checked_add(height * stride).map_or(true, |end| end > bytes.len()) {
        return Err("Truncated BMP pixel data".into());
    }
    let mut rgb = vec![0u8; width * height * 3];
    let pixel_bytes = (bits / 8) as usize;
    for y in 0..height {
        let source_row = if top_down { y } else { height - 1 - y };
        let row = &bytes[data_offset + source_row * stride..];
        for x in 0..width {
            let blue = row[x * pixel_bytes];
            let green = row[x * pixel_bytes + 1];
            let red = row[x * pixel_bytes + 2];
            let dst = (y * width + x) * 3;
            rgb[dst] = red;
            rgb[dst + 1] = green;
            rgb[dst + 2] = blue;
        }
    }
    Ok(Frame::new(width, height, rgb))
}

/// Write top-down 24-bit RGB as an uncompressed bottom-up BMP.
fn encode_bmp(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
    let stride = (width * 24 + 31) / 32 * 4;
    let image_size = stride * height;
    let mut out = Vec::with_capacity(54 + image_size);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&((54 + image_size) as u32).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(width as i32).to_le_bytes());
    out.extend_from_slice(&(height as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(image_size as u32).to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for y in (0..height).rev() {
        let row = &rgb[y * width * 3..(y + 1) * width * 3];
        let mut packed = vec![0u8; stride];
        for x in 0..width {
            packed[x * 3] = row[x * 3 + 2];
            packed[x * 3 + 1] = row[x * 3 + 1];
            packed[x * 3 + 2] = row[x * 3];
        }
        out.extend_from_slice(&packed);
    }
    out
}

// ---------------------------------------------------------------------------
// Input loading
// ---------------------------------------------------------------------------

/// Peek at the leading bytes of a regular input file so we can verify its
/// declared extension against its magic bytes before decoding.
fn peek_head(path: &Path) -> R<Vec<u8>> {
    use std::io::Read;
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{}: expected a regular media file", path.display()));
    }
    let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut head = [0u8; 576];
    let mut filled = 0usize;
    while filled < head.len() {
        let count = file
            .read(&mut head[filled..])
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if count == 0 {
            break;
        }
        filled += count;
    }
    Ok(head[..filled].to_vec())
}

/// Read one comparison input: a PNG or BMP still image, or a video stream
/// through the product's own footage decoder. Inputs whose file extension
/// contradicts their magic bytes are refused.
fn load_input(path: &Path) -> R<LoadedInput> {
    let head = peek_head(path)?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());
    let has_png_magic = head.starts_with(&[0x89, b'P', b'N', b'G']);
    let has_bmp_magic = head.starts_with(b"BM");

    if has_png_magic {
        if ext.as_deref() != Some("png") {
            return Err(format!(
                "{}: input carries PNG image data, which contradicts its file extension",
                path.display()
            ));
        }
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let frame = decode_png(&bytes)?.to_even();
        return Ok(LoadedInput {
            path: path.to_path_buf(),
            width: frame.width,
            height: frame.height,
            fps: None,
            frames: vec![frame],
        });
    }
    if has_bmp_magic {
        if ext.as_deref() != Some("bmp") {
            return Err(format!(
                "{}: input carries BMP image data, which contradicts its file extension",
                path.display()
            ));
        }
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let frame = decode_bmp(&bytes)?.to_even();
        return Ok(LoadedInput {
            path: path.to_path_buf(),
            width: frame.width,
            height: frame.height,
            fps: None,
            frames: vec![frame],
        });
    }
    if ext.as_deref() == Some("png") {
        return Err(format!(
            "{}: file carries a .png extension without PNG image magic bytes",
            path.display()
        ));
    }
    if ext.as_deref() == Some("bmp") {
        return Err(format!(
            "{}: file carries a .bmp extension without BMP image magic bytes",
            path.display()
        ));
    }
    if let Some(ext_str) = ext.as_deref() {
        if matches!(
            ext_str,
            "txt"
                | "json"
                | "md"
                | "csv"
                | "xml"
                | "html"
                | "htm"
                | "yaml"
                | "yml"
                | "toml"
                | "log"
                | "ini"
                | "cfg"
                | "pdf"
                | "rs"
                | "py"
                | "js"
                | "sh"
        ) {
            return Err(format!(
                "{}: unsupported non-media input extension {ext_str:?}",
                path.display()
            ));
        }
    }

    let is_ts = crate::media_pipeline::transport::packet_layout(&head).is_some();
    let is_ebml = head.len() >= 4 && head[..4] == [0x1A, 0x45, 0xDF, 0xA3];
    let is_isobmff = !is_ts
        && head.len() >= 8
        && (&head[4..8] == b"ftyp"
            || (matches!(
                &head[4..8],
                b"moov" | b"mdat" | b"free" | b"skip" | b"wide" | b"pnot"
            ) && {
                let first_size = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
                first_size == 1 || first_size >= 8 || (&head[4..8] == b"mdat" && first_size == 0)
            }));
    let is_avi = head.len() >= 12 && &head[..4] == b"RIFF" && &head[8..12] == b"AVI ";
    let is_flv = head.len() >= 4 && &head[..4] == b"FLV\x01";
    let has_flv_sig = head.len() >= 3 && &head[..3] == b"FLV";

    if is_ts && !matches!(ext.as_deref(), Some("ts" | "m2ts" | "mts" | "m2t")) {
        return Err(format!(
            "{}: input carries MPEG-TS data, which contradicts its file extension",
            path.display()
        ));
    }
    if is_isobmff
        && !matches!(
            ext.as_deref(),
            Some("mp4" | "m4v" | "mov" | "fmp4" | "hybrid_mp4")
        )
    {
        return Err(format!(
            "{}: input carries ISO BMFF data, which contradicts its file extension",
            path.display()
        ));
    }
    if is_ebml && !matches!(ext.as_deref(), Some("mkv" | "webm")) {
        return Err(format!(
            "{}: input carries Matroska/EBML data, which contradicts its file extension",
            path.display()
        ));
    }
    if is_avi && !matches!(ext.as_deref(), Some("avi")) {
        return Err(format!(
            "{}: input carries AVI data, which contradicts its file extension",
            path.display()
        ));
    }
    if has_flv_sig && !matches!(ext.as_deref(), Some("flv")) {
        return Err(format!(
            "{}: input carries FLV data, which contradicts its file extension",
            path.display()
        ));
    }

    match ext.as_deref() {
        Some("ts" | "m2ts" | "mts" | "m2t") if !is_ts => {
            return Err(format!(
                "{}: file carries an MPEG-TS extension without transport stream sync headers",
                path.display()
            ));
        }
        Some("mp4" | "m4v" | "mov" | "fmp4" | "hybrid_mp4") if !is_isobmff => {
            return Err(format!(
                "{}: file carries an ISO BMFF extension without ISO BMFF container headers",
                path.display()
            ));
        }
        Some("mkv" | "webm") if !is_ebml => {
            return Err(format!(
                "{}: file carries a Matroska/WebM extension without EBML container headers",
                path.display()
            ));
        }
        Some("avi") if !is_avi => {
            return Err(format!(
                "{}: file carries an .avi extension without RIFF AVI container headers",
                path.display()
            ));
        }
        Some("flv") if !is_flv => {
            return Err(format!(
                "{}: file carries an .flv extension without FLV container headers",
                path.display()
            ));
        }
        _ => {}
    }

    let clip = crate::footage::read(path)?;
    loaded_from_raw_frames(path, clip.width, clip.height, Some(clip.fps), &clip.frames)
}

fn loaded_from_raw_frames(
    path: &Path,
    width: usize,
    height: usize,
    fps: Option<(u32, u32)>,
    raw_frames: &[Vec<u8>],
) -> R<LoadedInput> {
    if raw_frames.is_empty() {
        return Err(format!("{}: the video holds no decodable frames", path.display()));
    }
    let expected = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| format!("{}: decoded video dimensions overflow", path.display()))?;
    let mut frames = Vec::with_capacity(raw_frames.len());
    for frame in raw_frames {
        if frame.len() != expected {
            return Err(format!(
                "{}: decoded video frame holds {} bytes, expected {}",
                path.display(),
                frame.len(),
                expected
            ));
        }
        frames.push(Frame::new(width, height, frame.clone()).to_even());
    }
    let padded_width = frames[0].width;
    let padded_height = frames[0].height;
    Ok(LoadedInput {
        path: path.to_path_buf(),
        width: padded_width,
        height: padded_height,
        fps,
        frames,
    })
}

fn memory_policy_for(
    mode: crate::memory_budget::ResourceMode,
) -> crate::media_pipeline::types::MemoryPolicy {
    match mode {
        crate::memory_budget::ResourceMode::Standard => {
            crate::media_pipeline::types::MemoryPolicy::Standard
        }
        crate::memory_budget::ResourceMode::Performance => {
            crate::media_pipeline::types::MemoryPolicy::Performance
        }
        crate::memory_budget::ResourceMode::Yolo => {
            crate::media_pipeline::types::MemoryPolicy::Yolo
        }
    }
}

fn active_topology() -> crate::media_pipeline::compute::ComputeTopology {
    let policy = memory_policy_for(crate::memory_budget::shared_policy().mode);
    crate::media_pipeline::compute::ComputeTopology::discover(policy, false)
}

/// Bring the second input onto the first input's geometry with the product's
/// own bicubic resampler, so pictures of different sizes still compare.
fn scale_frame(
    source: &Frame,
    width: usize,
    height: usize,
    topology: &crate::media_pipeline::compute::ComputeTopology,
) -> R<Frame> {
    let (y, u, v) = crate::media_pipeline::color::rgb24_to_yuv420p(
        &source.rgb,
        source.width,
        source.height,
    )?;
    let (y, u, v) = crate::media_pipeline::scale::rescale_yuv420p(
        topology,
        crate::media_pipeline::scale::Resampler::Bicubic,
        &y,
        &u,
        &v,
        source.width,
        source.height,
        width,
        height,
    );
    let rgb = crate::media_pipeline::color::yuv420p_to_rgb24(&y, &u, &v, width, height)?;
    Ok(Frame::new(width, height, rgb))
}

// ---------------------------------------------------------------------------
// Quality metrics
// ---------------------------------------------------------------------------

/// Per-channel picture difference statistics.
#[derive(Clone, Copy)]
struct ChannelMetrics {
    mean_delta: f64,
    rmse: f64,
}

/// The quality metrics one frame pair carries.
#[derive(Clone, Copy)]
struct FrameMetrics {
    mse: f64,
    rmse: f64,
    psnr_db: Option<f64>,
    identical: bool,
    ssim: f64,
    mae: f64,
    max_delta: u32,
    channels: [ChannelMetrics; 3],
}

fn metrics_json(metrics: &FrameMetrics, index: usize) -> Value {
    let psnr = match metrics.psnr_db {
        Some(value) => json!(value),
        None => Value::Null,
    };
    json!({
        "index": index,
        "mse": metrics.mse,
        "rmse": metrics.rmse,
        "psnr_db": psnr,
        "identical": metrics.identical,
        "ssim": metrics.ssim,
        "mae": metrics.mae,
        "max_delta": metrics.max_delta,
        "channels": {
            "red": {"mean_delta": metrics.channels[0].mean_delta, "rmse": metrics.channels[0].rmse},
            "green": {"mean_delta": metrics.channels[1].mean_delta, "rmse": metrics.channels[1].rmse},
            "blue": {"mean_delta": metrics.channels[2].mean_delta, "rmse": metrics.channels[2].rmse},
        }
    })
}

fn luma_plane(frame: &Frame) -> Vec<f64> {
    frame
        .rgb
        .chunks_exact(3)
        .map(|pixel| {
            0.299 * pixel[0] as f64 + 0.587 * pixel[1] as f64 + 0.114 * pixel[2] as f64
        })
        .collect()
}

fn gaussian_kernel() -> [f64; 11] {
    let sigma = 1.5f64;
    let mut kernel = [0f64; 11];
    let mut sum = 0.0;
    for (i, entry) in kernel.iter_mut().enumerate() {
        let x = i as f64 - 5.0;
        *entry = (-(x * x) / (2.0 * sigma * sigma)).exp();
        sum += *entry;
    }
    for entry in kernel.iter_mut() {
        *entry /= sum;
    }
    kernel
}

fn convolve_separable(plane: &[f64], kernel: &[f64], width: usize, height: usize) -> Vec<f64> {
    let radius = (kernel.len() / 2) as i64;
    let mut horizontal = vec![0.0f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut acc = 0.0;
            for (i, &weight) in kernel.iter().enumerate() {
                let sx = x as i64 + i as i64 - radius;
                if sx >= 0 && (sx as usize) < width {
                    acc += weight * plane[y * width + sx as usize];
                }
            }
            horizontal[y * width + x] = acc;
        }
    }
    let mut vertical = vec![0.0f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut acc = 0.0;
            for (i, &weight) in kernel.iter().enumerate() {
                let sy = y as i64 + i as i64 - radius;
                if sy >= 0 && (sy as usize) < height {
                    acc += weight * horizontal[sy as usize * width + x];
                }
            }
            vertical[y * width + x] = acc;
        }
    }
    vertical
}

const SSIM_C1: f64 = 6.5025;
const SSIM_C2: f64 = 58.5225;

fn ssim_value(mu_x: f64, mu_y: f64, var_x: f64, var_y: f64, cov: f64) -> f64 {
    let numerator = (2.0 * mu_x * mu_y + SSIM_C1) * (2.0 * cov + SSIM_C2);
    let denominator = (mu_x * mu_x + mu_y * mu_y + SSIM_C1) * (var_x + var_y + SSIM_C2);
    numerator / denominator
}

/// Windowed SSIM on the luminance channel: an 11x11 Gaussian window, the
/// structural constants of Wang et al., averaged over every window that sits
/// fully inside the picture. A picture smaller than the window is measured
/// as one whole-picture window.
fn ssim(first: &Frame, second: &Frame) -> f64 {
    let width = first.width;
    let height = first.height;
    let ya = luma_plane(first);
    let yb = luma_plane(second);
    if width < 11 || height < 11 {
        let n = (width * height) as f64;
        let mu_x = ya.iter().sum::<f64>() / n;
        let mu_y = yb.iter().sum::<f64>() / n;
        let var_x = ya.iter().map(|v| (v - mu_x) * (v - mu_x)).sum::<f64>() / n;
        let var_y = yb.iter().map(|v| (v - mu_y) * (v - mu_y)).sum::<f64>() / n;
        let cov = ya
            .iter()
            .zip(yb.iter())
            .map(|(x, y)| (x - mu_x) * (y - mu_y))
            .sum::<f64>()
            / n;
        return ssim_value(mu_x, mu_y, var_x.max(0.0), var_y.max(0.0), cov);
    }
    let kernel = gaussian_kernel();
    let mu_x = convolve_separable(&ya, &kernel, width, height);
    let mu_y = convolve_separable(&yb, &kernel, width, height);
    let square_x: Vec<f64> = ya.iter().map(|v| v * v).collect();
    let square_y: Vec<f64> = yb.iter().map(|v| v * v).collect();
    let product: Vec<f64> = ya.iter().zip(yb.iter()).map(|(x, y)| x * y).collect();
    let mean_square_x = convolve_separable(&square_x, &kernel, width, height);
    let mean_square_y = convolve_separable(&square_y, &kernel, width, height);
    let mean_product = convolve_separable(&product, &kernel, width, height);
    let mut total = 0.0;
    let mut count = 0u64;
    for y in 5..height - 5 {
        for x in 5..width - 5 {
            let index = y * width + x;
            let var_x = (mean_square_x[index] - mu_x[index] * mu_x[index]).max(0.0);
            let var_y = (mean_square_y[index] - mu_y[index] * mu_y[index]).max(0.0);
            let cov = mean_product[index] - mu_x[index] * mu_y[index];
            total += ssim_value(mu_x[index], mu_y[index], var_x, var_y, cov);
            count += 1;
        }
    }
    if count == 0 {
        return 1.0;
    }
    total / count as f64
}

/// Measure one frame pair on the decoded pixels.
fn compare_frames(first: &Frame, second: &Frame) -> FrameMetrics {
    let pixels = first.width * first.height;
    let total = pixels * 3;
    let mut squared = 0f64;
    let mut absolute = 0f64;
    let mut max_delta = 0u32;
    let mut channel_squared = [0f64; 3];
    let mut channel_absolute = [0f64; 3];
    for index in 0..pixels {
        for channel in 0..3 {
            let delta = first.rgb[index * 3 + channel] as f64 - second.rgb[index * 3 + channel] as f64;
            squared += delta * delta;
            absolute += delta.abs();
            channel_squared[channel] += delta * delta;
            channel_absolute[channel] += delta.abs();
            let magnitude = delta.abs() as u32;
            if magnitude > max_delta {
                max_delta = magnitude;
            }
        }
    }
    let mse = squared / total as f64;
    let mae = absolute / total as f64;
    let identical = mse == 0.0;
    let psnr_db = if identical {
        None
    } else {
        Some(10.0 * (255.0 * 255.0 / mse).log10())
    };
    let channels = [
        ChannelMetrics {
            mean_delta: channel_absolute[0] / pixels as f64,
            rmse: (channel_squared[0] / pixels as f64).sqrt(),
        },
        ChannelMetrics {
            mean_delta: channel_absolute[1] / pixels as f64,
            rmse: (channel_squared[1] / pixels as f64).sqrt(),
        },
        ChannelMetrics {
            mean_delta: channel_absolute[2] / pixels as f64,
            rmse: (channel_squared[2] / pixels as f64).sqrt(),
        },
    ];
    FrameMetrics {
        mse,
        rmse: mse.sqrt(),
        psnr_db,
        identical,
        ssim: ssim(first, second),
        mae,
        max_delta,
        channels,
    }
}

fn aggregate_json(all: &[FrameMetrics]) -> Value {
    let frames = all.len();
    let differing: Vec<&FrameMetrics> = all.iter().filter(|m| !m.identical).collect();
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    let psnr_db = if differing.is_empty() {
        Value::Null
    } else {
        json!(mean(
            &differing
                .iter()
                .filter_map(|m| m.psnr_db)
                .collect::<Vec<f64>>()
        ))
    };
    let max_delta = all.iter().map(|m| m.max_delta).max().unwrap_or(0);
    json!({
        "frames_compared": frames,
        "identical_frames": frames - differing.len(),
        "mean_mse": mean(&all.iter().map(|m| m.mse).collect::<Vec<f64>>()),
        "mean_rmse": mean(&all.iter().map(|m| m.rmse).collect::<Vec<f64>>()),
        "mean_psnr_db": psnr_db,
        "mean_ssim": mean(&all.iter().map(|m| m.ssim).collect::<Vec<f64>>()),
        "mean_mae": mean(&all.iter().map(|m| m.mae).collect::<Vec<f64>>()),
        "max_delta": max_delta,
    })
}

// ---------------------------------------------------------------------------
// Comparison views
// ---------------------------------------------------------------------------

fn heat_colour(t: f64) -> [u8; 3] {
    const STOPS: [(f64, [u8; 3]); 5] = [
        (0.0, [0, 0, 255]),
        (0.25, [0, 255, 255]),
        (0.5, [0, 255, 0]),
        (0.75, [255, 255, 0]),
        (1.0, [255, 0, 0]),
    ];
    let t = t.clamp(0.0, 1.0);
    for window in STOPS.windows(2) {
        if t <= window[1].0 {
            let span = window[1].0 - window[0].0;
            let blend = if span == 0.0 { 0.0 } else { (t - window[0].0) / span };
            let from = window[0].1;
            let to = window[1].1;
            return [
                (from[0] as f64 + (to[0] as f64 - from[0] as f64) * blend) as u8,
                (from[1] as f64 + (to[1] as f64 - from[1] as f64) * blend) as u8,
                (from[2] as f64 + (to[2] as f64 - from[2] as f64) * blend) as u8,
            ];
        }
    }
    STOPS[4].1
}

/// Render one comparison frame for the requested mode.
fn render_comparison(
    mode: &str,
    first: &Frame,
    second: &Frame,
    split_ratio: f64,
    gain: f64,
) -> Frame {
    match mode {
        "side_by_side" => {
            let width = first.width + second.width;
            let height = first.height.max(second.height);
            let mut rgb = vec![0u8; width * height * 3];
            for (y, frame, offset) in [
                (first.height, first, 0usize),
                (second.height, second, first.width),
            ] {
                for row in 0..y {
                    let src = &frame.rgb[row * frame.width * 3..(row + 1) * frame.width * 3];
                    let dst = &mut rgb[(row * width + offset) * 3..(row * width + offset + frame.width) * 3];
                    dst.copy_from_slice(src);
                }
            }
            Frame::new(width, height, rgb)
        }
        "split_vertical" => {
            let cut = (split_ratio * first.width as f64).round() as usize;
            let cut = cut.min(first.width);
            let mut rgb = first.rgb.clone();
            if cut < first.width {
                let rows = first.height.min(second.height);
                for row in 0..rows {
                    if cut < second.width {
                        let copy_pixels = (first.width - cut).min(second.width - cut);
                        let src_start = (row * second.width + cut) * 3;
                        let dst_start = (row * first.width + cut) * 3;
                        let byte_len = copy_pixels * 3;
                        rgb[dst_start..dst_start + byte_len]
                            .copy_from_slice(&second.rgb[src_start..src_start + byte_len]);
                    }
                }
            }
            Frame::new(first.width, first.height, rgb)
        }
        "split_horizontal" => {
            let cut = (split_ratio * first.height as f64).round() as usize;
            let cut = cut.min(first.height);
            let mut rgb = first.rgb.clone();
            for row in cut..first.height {
                let src = &second.rgb[(row.min(second.height - 1)) * second.width * 3..];
                let dst = &mut rgb[row * first.width * 3..(row + 1) * first.width * 3];
                let span = dst.len().min(second.width * 3);
                dst[..span].copy_from_slice(&src[..span]);
            }
            Frame::new(first.width, first.height, rgb)
        }
        "difference" => {
            let mut rgb = Vec::with_capacity(first.rgb.len());
            for index in 0..first.rgb.len() {
                let delta = (first.rgb[index] as f64 - second.rgb[index] as f64).abs() * gain;
                rgb.push(delta.min(255.0) as u8);
            }
            Frame::new(first.width, first.height, rgb)
        }
        _ => {
            let mut rgb = Vec::with_capacity(first.rgb.len());
            for pixel in 0..first.width * first.height {
                let mut delta = 0u32;
                for channel in 0..3 {
                    let magnitude =
                        (first.rgb[pixel * 3 + channel] as f64 - second.rgb[pixel * 3 + channel] as f64)
                            .abs() as u32;
                    if magnitude > delta {
                        delta = magnitude;
                    }
                }
                rgb.extend_from_slice(&heat_colour((delta as f64 * gain / 255.0).clamp(0.0, 1.0)));
            }
            Frame::new(first.width, first.height, rgb)
        }
    }
}

// ---------------------------------------------------------------------------
// Output writing
// ---------------------------------------------------------------------------

/// The output shape the comparison lands in, resolved from the file name
/// before anything is written.
enum OutputFormat {
    Png,
    Bmp,
    Video(RecordingContainer),
}

fn parse_output_format(path: &Path) -> R<OutputFormat> {
    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .ok_or_else(|| format!("The comparison output {} carries no extension", path.display()))?;
    match extension.as_str() {
        "png" => Ok(OutputFormat::Png),
        "bmp" => Ok(OutputFormat::Bmp),
        other => RecordingContainer::parse(other)
            .map(OutputFormat::Video)
            .ok_or_else(|| {
                format!(
                    "Unsupported comparison output extension {other:?}; expected png, bmp, mp4, mkv, mov, ts, flv, fmp4 or hybrid_mp4"
                )
            }),
    }
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Removes a staged sibling temporary file automatically unless committed.
struct TempFileGuard {
    path: PathBuf,
    active: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, active: true }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn parent_dir(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

fn reject_parent_dir(path: &Path, key: &str) -> R<()> {
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "The ab_compare {key} path must not contain parent directory traversal ('..')"
        ));
    }
    Ok(())
}

fn ensure_output_absent(path: &Path, label: &str) -> R<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                Err(format!(
                    "Refusing to write {label} through symlink {}",
                    path.display()
                ))
            } else {
                Err(format!(
                    "Refusing to overwrite existing {label} {}",
                    path.display()
                ))
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!("{}: {err}", path.display())),
    }
}

fn resolve_target_path(path: &Path) -> Option<PathBuf> {
    if let Ok(canonical) = std::fs::canonicalize(path) {
        return Some(canonical);
    }
    let parent = parent_dir(path);
    let canonical_parent = std::fs::canonicalize(parent).ok()?;
    let name = path.file_name()?;
    Some(canonical_parent.join(name))
}

fn same_file_target(candidate: &Path, input: &Path) -> bool {
    if candidate == input {
        return true;
    }
    if let (Ok(a), Ok(b)) = (std::path::absolute(candidate), std::path::absolute(input)) {
        if a == b {
            return true;
        }
    }
    if let (Some(a), Some(b)) = (resolve_target_path(candidate), resolve_target_path(input)) {
        if a == b {
            return true;
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(ma), Ok(mb)) = (std::fs::metadata(candidate), std::fs::metadata(input)) {
            if ma.dev() == mb.dev() && ma.ino() == mb.ino() {
                return true;
            }
        }
        if let (Ok(ma), Ok(mb)) = (
            std::fs::symlink_metadata(candidate),
            std::fs::symlink_metadata(input),
        ) {
            if ma.dev() == mb.dev() && ma.ino() == mb.ino() {
                return true;
            }
        }
    }
    false
}

fn reserve_temp_sibling(target: &Path) -> R<(TempFileGuard, std::fs::File)> {
    let parent = parent_dir(target);
    let file_name = target
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("Invalid output file name {}", target.display()))?;
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".ab_compare.{pid}.{seq}.{file_name}"));
        match std::fs::File::create_new(&candidate) {
            Ok(file) => return Ok((TempFileGuard::new(candidate), file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(format!("{}: {err}", target.display())),
        }
    }
    Err(format!(
        "Unable to allocate temporary staging file beside {}",
        target.display()
    ))
}

fn write_bytes_staged(target: &Path, bytes: &[u8]) -> R<TempFileGuard> {
    let (guard, mut file) = reserve_temp_sibling(target)?;
    file.write_all(bytes)
        .and_then(|_| file.sync_data())
        .map_err(|e| format!("{}: {e}", target.display()))?;
    Ok(guard)
}

fn commit_no_clobber(mut guard: TempFileGuard, target: &Path, label: &str) -> R<()> {
    ensure_output_absent(target, label)?;
    match std::fs::hard_link(guard.path(), target) {
        Ok(()) => {
            let _ = std::fs::remove_file(guard.path());
            guard.disarm();
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => Err(format!(
            "Refusing to overwrite existing {label} {}",
            target.display()
        )),
        Err(err)
            if matches!(
                err.kind(),
                std::io::ErrorKind::Unsupported | std::io::ErrorKind::PermissionDenied
            ) =>
        {
            ensure_output_absent(target, label)?;
            std::fs::rename(guard.path(), target)
                .map_err(|e| format!("{}: {e}", target.display()))?;
            guard.disarm();
            Ok(())
        }
        Err(err) => Err(format!("{}: {err}", target.display())),
    }
}

fn commit_pair(
    staged_output: TempFileGuard,
    output: &Path,
    staged_sidecar: Option<(PathBuf, TempFileGuard)>,
) -> R<Option<String>> {
    commit_no_clobber(staged_output, output, "comparison output")?;
    if let Some((sidecar, guard)) = staged_sidecar {
        if let Err(err) = commit_no_clobber(guard, &sidecar, "metrics sidecar") {
            let _ = std::fs::remove_file(output);
            return Err(err);
        }
        let abs_sidecar = std::path::absolute(&sidecar).unwrap_or(sidecar);
        Ok(Some(abs_sidecar.display().to_string()))
    } else {
        Ok(None)
    }
}

fn stage_still(path: &Path, format: &OutputFormat, frame: &Frame) -> R<TempFileGuard> {
    let pixels: Vec<u32> = frame
        .rgb
        .chunks_exact(3)
        .map(|p| ((p[0] as u32) << 16) | ((p[1] as u32) << 8) | p[2] as u32)
        .collect();
    let bytes = match format {
        OutputFormat::Png => crate::snapshot_png::encode(frame.width, frame.height, &pixels, &[]),
        OutputFormat::Bmp => encode_bmp(frame.width, frame.height, &frame.rgb),
        OutputFormat::Video(_) => unreachable!("the still path never carries a video"),
    };
    write_bytes_staged(path, &bytes)
}

fn stage_video(
    path: &Path,
    container: RecordingContainer,
    frames: &[Frame],
    fps: (u32, u32),
) -> R<TempFileGuard> {
    let width = frames[0].width;
    let height = frames[0].height;
    if width % 2 != 0 || height % 2 != 0 || width < MIN_VIDEO_EDGE || height < MIN_VIDEO_EDGE {
        return Err(format!(
            "The comparison canvas {width}x{height} cannot be muxed; the container needs even dimensions of at least {MIN_VIDEO_EDGE}x{MIN_VIDEO_EDGE}"
        ));
    }
    let (guard, file) = reserve_temp_sibling(path)?;
    // Release the reservation handle before the muxer opens the staged file (required on Windows).
    drop(file);
    let options =
        ContainerEncodeOptions::basic_default(container, width, height, fps, VIDEO_BITRATE_KBPS, None);
    let mut sink = ContainerMediaSink::create(guard.path(), options)?;
    for frame in frames {
        let mut bgra = vec![0u8; frame.width * frame.height * 4];
        for pixel in 0..frame.width * frame.height {
            bgra[pixel * 4] = frame.rgb[pixel * 3 + 2];
            bgra[pixel * 4 + 1] = frame.rgb[pixel * 3 + 1];
            bgra[pixel * 4 + 2] = frame.rgb[pixel * 3];
            bgra[pixel * 4 + 3] = 255;
        }
        sink.push_bgra(&bgra)?;
    }
    sink.finish()?;
    Ok(guard)
}

fn metrics_sidecar_path(output: &Path) -> PathBuf {
    let stem = output
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("comparison");
    let mut path = output.to_path_buf();
    path.set_file_name(format!("{stem}.metrics.json"));
    path
}

fn input_json(input: &LoadedInput) -> Value {
    json!({
        "path": input.path.display().to_string(),
        "width": input.width,
        "height": input.height,
        "frames": input.frames.len(),
        "fps": match input.fps {
            Some((num, den)) => json!([num, den]),
            None => Value::Null,
        },
    })
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

fn mode_of(x: &Value) -> R<String> {
    match x.get("mode") {
        None | Some(Value::Null) => Ok("side_by_side".to_owned()),
        Some(Value::String(mode)) => {
            let mode = mode.trim();
            if MODES.contains(&mode) {
                Ok(mode.to_owned())
            } else {
                Err(format!(
                    "Unknown ab_compare mode {mode:?}; expected one of {}",
                    MODES.join(", ")
                ))
            }
        }
        Some(other) => Err(format!("The ab_compare mode must be text, got {other:?}")),
    }
}

fn number_of(x: &Value, key: &str, default: f64) -> R<f64> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_f64()
            .filter(|n| n.is_finite())
            .ok_or_else(|| format!("The ab_compare {key} must be a finite number")),
    }
}

fn bool_of(x: &Value, key: &str, default: bool) -> R<bool> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_bool()
            .ok_or_else(|| format!("The ab_compare {key} must be a switch")),
    }
}

fn path_of(x: &Value, key: &str) -> R<PathBuf> {
    x.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| format!("The A/B comparison needs {key}"))
}

/// Run one A/B comparison: validate strictly, load both inputs, compare the
/// frames they hold in common, and write the comparison and, when asked for,
/// the metrics summary.
pub fn operation(input: &Value) -> R<Value> {
    const ALLOWED: [&str; 7] = [
        "source",
        "second",
        "output",
        "mode",
        "split_ratio",
        "difference_gain",
        "metrics",
    ];
    if let Some(object) = input.as_object() {
        for key in object.keys() {
            if !ALLOWED.contains(&key.as_str()) {
                return Err(format!("Unknown ab_compare field {key:?}"));
            }
        }
    }
    let source = path_of(input, "source")?;
    let second = path_of(input, "second")?;
    let output = path_of(input, "output")?;
    reject_parent_dir(&source, "source")?;
    reject_parent_dir(&second, "second")?;
    reject_parent_dir(&output, "output")?;
    let mode = mode_of(input)?;
    let split_ratio = number_of(input, "split_ratio", 0.5)?;
    if !(0.0..=1.0).contains(&split_ratio) {
        return Err(format!(
            "The ab_compare split_ratio {split_ratio} must sit between 0 and 1"
        ));
    }
    let gain = number_of(input, "difference_gain", 1.0)?;
    if gain <= 0.0 {
        return Err("The ab_compare difference_gain must be larger than zero".into());
    }
    let want_metrics = bool_of(input, "metrics", false)?;
    let format = parse_output_format(&output)?;
    let sidecar_path = want_metrics.then(|| metrics_sidecar_path(&output));

    if same_file_target(&output, &source) || same_file_target(&output, &second) {
        return Err(format!(
            "Refusing to overwrite input file with comparison output {}",
            output.display()
        ));
    }
    ensure_output_absent(&output, "comparison output")?;
    if let Some(ref sidecar) = sidecar_path {
        if same_file_target(sidecar, &source)
            || same_file_target(sidecar, &second)
            || same_file_target(sidecar, &output)
        {
            return Err(format!(
                "Refusing to overwrite input or output file with metrics sidecar {}",
                sidecar.display()
            ));
        }
        ensure_output_absent(sidecar, "metrics sidecar")?;
    }

    let first = load_input(&source)?;
    let second = load_input(&second)?;
    let frames = first.frames.len().min(second.frames.len());
    if frames == 0 {
        return Err("The two inputs hold no frames in common".into());
    }

    let topology = active_topology();

    // Bring the second input onto the first input's geometry so the pictures
    // compare pixel for pixel. Resampling schedules across CPU cores via
    // `topology` and the shared worker pool.
    let mut second_frames: Vec<Frame> = Vec::with_capacity(frames);
    for index in 0..frames {
        let frame = &second.frames[index];
        if frame.width == first.width && frame.height == first.height {
            second_frames.push(frame.clone());
        } else {
            second_frames.push(scale_frame(frame, first.width, first.height, &topology)?);
        }
    }

    let indices: Vec<usize> = (0..frames).collect();
    let (evaluated, _receipt) = crate::media_pipeline::compute::parallel_map(
        &topology,
        "ab_compare_frames",
        &indices,
        |&index| {
            let a = &first.frames[index];
            let b = &second_frames[index];
            (
                compare_frames(a, b),
                render_comparison(&mode, a, b, split_ratio, gain),
            )
        },
    );
    let mut all_metrics: Vec<FrameMetrics> = Vec::with_capacity(frames);
    let mut comparisons: Vec<Frame> = Vec::with_capacity(frames);
    for (metrics, comparison) in evaluated {
        all_metrics.push(metrics);
        comparisons.push(comparison);
    }

    let aggregate = aggregate_json(&all_metrics);
    let frame = &comparisons[0];
    let staged_output = match &format {
        OutputFormat::Video(container) => {
            let fps = match first.fps {
                Some((num, den)) if num > 0 && den > 0 => (num, den),
                _ => STILL_VIDEO_FPS,
            };
            stage_video(&output, *container, &comparisons, fps)?
        }
        still => stage_still(&output, still, frame)?,
    };

    // Stage the metrics sidecar before committing the main output so any
    // serialization or write error leaves zero partial files behind.
    let staged_sidecar = if let Some(ref sidecar) = sidecar_path {
        let report = json!({
            "operation": "ab_compare",
            "mode": mode,
            "split_ratio": split_ratio,
            "difference_gain": gain,
            "first": input_json(&first),
            "second": input_json(&second),
            "frames_compared": frames,
            "frames": all_metrics.iter().enumerate().map(|(i, m)| metrics_json(m, i)).collect::<Vec<Value>>(),
            "aggregate": aggregate,
        });
        let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        Some((sidecar.clone(), write_bytes_staged(sidecar, text.as_bytes())?))
    } else {
        None
    };

    let committed_sidecar = commit_pair(staged_output, &output, staged_sidecar)?;

    let absolute = std::path::absolute(&output).unwrap_or(output);
    Ok(json!({
        "output": absolute.display().to_string(),
        "format": match &format {
            OutputFormat::Png => "png",
            OutputFormat::Bmp => "bmp",
            OutputFormat::Video(container) => container.key(),
        },
        "width": frame.width,
        "height": frame.height,
        "frames": comparisons.len(),
        "mode": mode,
        "split_ratio": split_ratio,
        "difference_gain": gain,
        "first": input_json(&first),
        "second": input_json(&second),
        "metrics": aggregate,
        "metrics_path": committed_sidecar,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commit_pair_rolls_back_main_output_when_sidecar_commit_fails() {
        let dir = crate::overrides::TestDataDir::new("ab-compare-rollback");
        let output = dir.path.join("cmp.png");
        let sidecar = dir.path.join("cmp.metrics.json");

        let staged_out = write_bytes_staged(&output, b"main-output-bytes").unwrap();
        let staged_sc = write_bytes_staged(&sidecar, b"{\"ok\":true}").unwrap();
        // Simulate a concurrent writer creating the sidecar between staging and commit.
        std::fs::write(&sidecar, b"SENTINEL_SIDECAR").unwrap();

        let err = commit_pair(staged_out, &output, Some((sidecar.clone(), staged_sc)))
            .expect_err("sidecar collision must fail commit_pair");
        assert!(err.contains("Refusing to overwrite"), "{err}");
        assert!(
            !output.exists(),
            "main output must be rolled back when metrics sidecar commit fails"
        );
        assert_eq!(
            std::fs::read(&sidecar).unwrap(),
            b"SENTINEL_SIDECAR",
            "existing sidecar must remain untouched"
        );
        for entry in std::fs::read_dir(&dir.path).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(
                !name.starts_with(".ab_compare."),
                "staged temp file left behind after rollback: {name}"
            );
        }
    }

    #[test]
    fn decode_png_handles_multi_block_stored_deflate_and_snapshot_output() {
        for (width, height) in [(256usize, 256usize), (320usize, 120usize)] {
            let mut pixels = Vec::with_capacity(width * height);
            let mut expected_rgb = Vec::with_capacity(width * height * 3);
            for y in 0..height {
                for x in 0..width {
                    let r = ((x * 5 + y * 3) & 0xFF) as u8;
                    let g = ((y * 7 + x) & 0xFF) as u8;
                    let b = ((x ^ (y * 2)) & 0xFF) as u8;
                    pixels.push(((r as u32) << 16) | ((g as u32) << 8) | b as u32);
                    expected_rgb.extend_from_slice(&[r, g, b]);
                }
            }
            let encoded = crate::snapshot_png::encode(width, height, &pixels, &[]);
            assert!(
                encoded.len() > 65_535,
                "{width}x{height} stored PNG must span multiple deflate blocks"
            );
            let decoded = decode_png(&encoded).expect("multi-block stored PNG must decode");
            assert_eq!(decoded.width, width);
            assert_eq!(decoded.height, height);
            assert_eq!(decoded.rgb, expected_rgb);
        }
    }

    #[test]
    fn inflate_raw_handles_multiple_consecutive_stored_blocks() {
        let block_a = vec![0xA5u8; 70];
        let block_b = vec![0x3Cu8; 50];
        let block_c = vec![0x7Eu8; 19];
        let mut stream = Vec::new();
        for (index, block) in [&block_a, &block_b, &block_c].iter().enumerate() {
            let is_final = index == 2;
            stream.push(if is_final { 0x01 } else { 0x00 });
            let len = block.len() as u16;
            stream.extend_from_slice(&len.to_le_bytes());
            stream.extend_from_slice(&(!len).to_le_bytes());
            stream.extend_from_slice(block);
        }
        let inflated = inflate_raw(&stream).expect("multi-block stored deflate stream must inflate");
        let mut expected = Vec::new();
        expected.extend_from_slice(&block_a);
        expected.extend_from_slice(&block_b);
        expected.extend_from_slice(&block_c);
        assert_eq!(inflated, expected);
    }

    #[test]
    fn loaded_from_raw_frames_matches_even_padded_odd_dimensions() {
        let raw = vec![128u8; 17 * 13 * 3];
        let loaded = loaded_from_raw_frames(
            Path::new("odd_sample.m2v"),
            17,
            13,
            Some((25, 1)),
            &[raw],
        )
        .expect("odd-dimension clip pads cleanly");
        assert_eq!(loaded.width, 18);
        assert_eq!(loaded.height, 14);
        assert_eq!(loaded.frames[0].width, loaded.width);
        assert_eq!(loaded.frames[0].height, loaded.height);
    }

    #[test]
    fn memory_policy_mapping_respects_all_r16_modes() {
        use crate::media_pipeline::types::MemoryPolicy;
        use crate::memory_budget::ResourceMode;
        assert_eq!(
            memory_policy_for(ResourceMode::Standard),
            MemoryPolicy::Standard
        );
        assert_eq!(
            memory_policy_for(ResourceMode::Performance),
            MemoryPolicy::Performance
        );
        assert_eq!(memory_policy_for(ResourceMode::Yolo), MemoryPolicy::Yolo);
    }

    #[test]
    fn parallel_frame_evaluation_is_deterministic_across_frames() {
        let mut frames_a = Vec::new();
        let mut frames_b = Vec::new();
        for f in 0..8usize {
            let mut rgb_a = vec![0u8; 32 * 32 * 3];
            let mut rgb_b = vec![0u8; 32 * 32 * 3];
            for p in 0..32 * 32 {
                let base = ((p + f * 17) & 0x7F) as u8;
                rgb_a[p * 3] = base;
                rgb_a[p * 3 + 1] = base.wrapping_add(10);
                rgb_a[p * 3 + 2] = base.wrapping_add(20);
                rgb_b[p * 3] = base + (f as u8 + 1) * 4;
                rgb_b[p * 3 + 1] = base.wrapping_add(10);
                rgb_b[p * 3 + 2] = base.wrapping_add(20);
            }
            frames_a.push(Frame::new(32, 32, rgb_a));
            frames_b.push(Frame::new(32, 32, rgb_b));
        }

        let topology = active_topology();
        let indices: Vec<usize> = (0..frames_a.len()).collect();
        let (parallel, _) = crate::media_pipeline::compute::parallel_map(
            &topology,
            "ab_compare_frames",
            &indices,
            |&i| {
                (
                    compare_frames(&frames_a[i], &frames_b[i]),
                    render_comparison("heatmap", &frames_a[i], &frames_b[i], 0.5, 3.0),
                )
            },
        );
        for (i, (par_m, par_f)) in parallel.iter().enumerate() {
            let seq_m = compare_frames(&frames_a[i], &frames_b[i]);
            let seq_f = render_comparison("heatmap", &frames_a[i], &frames_b[i], 0.5, 3.0);
            assert_eq!(par_m.max_delta, seq_m.max_delta);
            assert_eq!(par_m.mse.to_bits(), seq_m.mse.to_bits());
            assert_eq!(par_m.ssim.to_bits(), seq_m.ssim.to_bits());
            assert_eq!(par_f.rgb, seq_f.rgb);
        }
    }
}
