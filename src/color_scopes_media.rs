//! Pure-Rust still-picture codecs and broadcast scope rendering for `color_scopes`.
//!
//! Decodes and encodes PNG, JPEG, BMP, and binary P6 PPM images in safe Rust
//! with zero external crates or subprocesses, and renders RGB parade, luma
//! waveform, chroma vectorscope, and RGB/luma histogram scope images.

use super::{
    difference_signals_with_weights, frame_bytes_for, reserve_budget, try_zeroed_vec, unit,
    BudgetLease, ChannelParade, Frame, Histogram, Parade, Vectorscope, Waveform, CHROMA_EDGE,
    EIGHT_BIT_LEVELS, EIGHT_BIT_SCALE, PEAK, R, VIDEO_HIGH, VIDEO_LOW,
};
use std::path::Path;

// ---------------------------------------------------------------------------
// Format detection and unified still-picture decoding
// ---------------------------------------------------------------------------

/// Decodes `bytes` when they match a supported still-picture signature (PNG,
/// JPEG, BMP, or Netpbm PPM), returning `Ok(None)` when the bytes belong to
/// another container (such as MP4, MOV, or MKV).
pub(super) fn decode_still_bytes(path: &Path, bytes: &[u8]) -> R<Option<(Frame, &'static str)>> {
    decode_still_bytes_with_alpha(path, bytes, false)
}

pub(super) fn decode_still_bytes_with_alpha(
    path: &Path,
    bytes: &[u8],
    preserve: bool,
) -> R<Option<(Frame, &'static str)>> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return decode_png_with_alpha(path, bytes, preserve).map(|frame| Some((frame, "png")));
    }
    if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        return decode_jpeg(path, bytes).map(|frame| Some((frame, "jpeg")));
    }
    if looks_like_bmp(bytes) {
        return decode_bmp(path, bytes).map(|frame| Some((frame, "bmp")));
    }
    if looks_like_netpbm(bytes) {
        return decode_ppm(path, bytes).map(|frame| Some((frame, "ppm")));
    }
    Ok(None)
}

fn looks_like_bmp(bytes: &[u8]) -> bool {
    if bytes.len() < 26 || &bytes[0..2] != b"BM" {
        return false;
    }
    let dib_size = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
    matches!(dib_size, 12 | 40 | 52 | 56 | 108 | 124)
}

fn looks_like_netpbm(bytes: &[u8]) -> bool {
    bytes.len() >= 3
        && bytes[0] == b'P'
        && bytes[1].is_ascii_digit()
        && bytes[2].is_ascii_whitespace()
}

// ---------------------------------------------------------------------------
// P6 PPM decoder & encoder (8-bit peak=255 and 16-bit peak=65535)
// ---------------------------------------------------------------------------

pub(super) fn decode_ppm(path: &Path, bytes: &[u8]) -> R<Frame> {
    let mut at = 0usize;
    let token = |at: &mut usize| -> R<String> {
        while *at < bytes.len() {
            let byte = bytes[*at];
            if byte == b'#' {
                while *at < bytes.len() && bytes[*at] != b'\n' {
                    *at += 1;
                }
            } else if byte.is_ascii_whitespace() {
                *at += 1;
            } else {
                break;
            }
        }
        let start = *at;
        while *at < bytes.len() && !bytes[*at].is_ascii_whitespace() {
            *at += 1;
        }
        if start == *at {
            return Err("The picture header ends before it names the picture".into());
        }
        String::from_utf8(bytes[start..*at].to_vec())
            .map_err(|error| format!("The picture header carries text that is not text: {error}"))
    };
    let magic = token(&mut at)?;
    if magic != "P6" {
        return Err(format!(
            "The picture at {} carries the magic number {magic}, and Netpbm input requires the \
             binary sample format P6",
            path.display()
        ));
    }
    let count = |what: &str, token: &str| -> R<usize> {
        token
            .parse::<usize>()
            .map_err(|_| format!("The picture header carries {token} where {what} belongs"))
    };
    let width = count("the width", &token(&mut at)?)?;
    let height = count("the height", &token(&mut at)?)?;
    let peak = count("the peak", &token(&mut at)?)?;
    if width == 0 || height == 0 {
        return Err(format!(
            "The picture at {} carries a picture with no samples",
            path.display()
        ));
    }
    if peak != EIGHT_BIT_LEVELS - 1 && peak != PEAK as usize {
        return Err(format!(
            "The picture at {} carries a peak of {peak}, and binary P6 input requires a peak of \
             255 or 65535",
            path.display()
        ));
    }
    if bytes.get(at).is_none_or(|byte| !byte.is_ascii_whitespace()) {
        return Err(format!(
            "The picture at {} carries no separator between its header and its samples",
            path.display()
        ));
    }
    at += 1;
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| format!("The picture at {} overflows host geometry", path.display()))?;
    let bytes_per_sample = if peak == PEAK as usize {
        2usize
    } else {
        1usize
    };
    let need_bytes = pixels
        .checked_mul(3)
        .and_then(|n| n.checked_mul(bytes_per_sample))
        .ok_or_else(|| {
            format!(
                "The picture at {} overflows host byte length",
                path.display()
            )
        })?;
    if bytes.len() - at != need_bytes {
        return Err(format!(
            "The picture at {} carries {} sample bytes and holds room for {}",
            path.display(),
            bytes.len() - at,
            need_bytes
        ));
    }
    if bytes_per_sample == 2 {
        let _lease = reserve_budget(frame_bytes_for(pixels)?)?;
        let mut red = try_zeroed_vec(pixels, 0u16, "the red plane")?;
        let mut green = try_zeroed_vec(pixels, 0u16, "the green plane")?;
        let mut blue = try_zeroed_vec(pixels, 0u16, "the blue plane")?;
        for idx in 0..pixels {
            let off = at + idx * 6;
            red[idx] = u16::from_be_bytes([bytes[off], bytes[off + 1]]);
            green[idx] = u16::from_be_bytes([bytes[off + 2], bytes[off + 3]]);
            blue[idx] = u16::from_be_bytes([bytes[off + 4], bytes[off + 5]]);
        }
        Ok(Frame {
            width,
            height,
            red,
            green,
            blue,
            depth: 16,
            alpha: None,
            primaries: None,
            transfer: None,
            matrix: None,
        })
    } else {
        let mut red = try_zeroed_vec(pixels, 0u8, "the eight-bit red plane")?;
        let mut green = try_zeroed_vec(pixels, 0u8, "the eight-bit green plane")?;
        let mut blue = try_zeroed_vec(pixels, 0u8, "the eight-bit blue plane")?;
        for idx in 0..pixels {
            red[idx] = bytes[at + idx * 3];
            green[idx] = bytes[at + idx * 3 + 1];
            blue[idx] = bytes[at + idx * 3 + 2];
        }
        Frame::from_eight_bit(width, height, &red, &green, &blue)
    }
}

pub(crate) fn encode_ppm(frame: &Frame) -> R<Vec<u8>> {
    let deep = frame.depth > 8;
    let total = frame
        .width
        .checked_mul(frame.height)
        .and_then(|n| n.checked_mul(if deep { 6 } else { 3 }))
        .and_then(|n| n.checked_add(64))
        .ok_or("PPM output size overflows")?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(total)
        .map_err(|e| format!("Could not allocate PPM output buffer: {e}"))?;
    bytes.extend_from_slice(
        format!(
            "P6\n{} {}\n{}\n",
            frame.width,
            frame.height,
            if deep { 65535 } else { 255 }
        )
        .as_bytes(),
    );
    if deep {
        for idx in 0..frame.width * frame.height {
            for plane in [&frame.red, &frame.green, &frame.blue] {
                bytes.extend_from_slice(&plane[idx].to_be_bytes());
            }
        }
    } else {
        let (red, green, blue) = frame.to_eight_bit();
        for idx in 0..frame.width * frame.height {
            bytes.extend_from_slice(&[red[idx], green[idx], blue[idx]]);
        }
    }
    Ok(bytes)
}

// ---------------------------------------------------------------------------
// PNG decoder & encoder (RFC 1950 + RFC 1951 + ISO/IEC 15948, zero metadata)
// ---------------------------------------------------------------------------

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                0xEDB8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let crc_start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    let crc = crc32(&out[crc_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

struct DeflateBitWriter {
    bytes: Vec<u8>,
    acc: u32,
    bits: u8,
}

impl DeflateBitWriter {
    fn new(cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap),
            acc: 0,
            bits: 0,
        }
    }

    /// Writes `len` bits LSB-first (DEFLATE non-Huffman fields).
    fn write_lsb(&mut self, val: u16, len: u8) {
        self.acc |= (u32::from(val) & ((1u32 << len) - 1)) << self.bits;
        self.bits += len;
        while self.bits >= 8 {
            self.bytes.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }

    /// Writes a canonical Huffman code MSB-first into the LSB-first stream.
    fn write_huff(&mut self, code: u16, len: u8) {
        for shift in (0..len).rev() {
            let bit = (code >> shift) & 1;
            self.write_lsb(bit, 1);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push((self.acc & 0xFF) as u8);
        }
        self.bytes
    }
}

fn fixed_lit_code(sym: usize) -> (u16, u8) {
    if sym <= 143 {
        ((0x30 + sym) as u16, 8)
    } else if sym <= 255 {
        ((0x190 + (sym - 144)) as u16, 9)
    } else if sym <= 279 {
        ((sym - 256) as u16, 7)
    } else {
        ((0xC0 + (sym - 280)) as u16, 8)
    }
}

const LENGTH_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

fn encode_length_symbol(length: usize) -> (usize, u8, u16) {
    let mut slot = 0usize;
    for (idx, &base) in LENGTH_BASE.iter().enumerate() {
        if base <= length {
            slot = idx;
        } else {
            break;
        }
    }
    (
        257 + slot,
        LENGTH_EXTRA[slot],
        (length - LENGTH_BASE[slot]) as u16,
    )
}

fn encode_dist_symbol(distance: usize) -> (u16, u8, u16) {
    let mut slot = 0usize;
    for (idx, &base) in DIST_BASE.iter().enumerate() {
        if base <= distance {
            slot = idx;
        } else {
            break;
        }
    }
    (
        slot as u16,
        DIST_EXTRA[slot],
        (distance - DIST_BASE[slot]) as u16,
    )
}

/// Compresses `raw` as a valid RFC 1950 zlib stream containing a single
/// RFC 1951 fixed-Huffman LZ77 DEFLATE block (`BTYPE = 01`).
fn zlib_compress_fixed(raw: &[u8]) -> Vec<u8> {
    let mut writer = DeflateBitWriter::new(raw.len() / 2 + 64);
    // BFINAL = 1, BTYPE = 01 (fixed Huffman)
    writer.write_lsb(1, 1);
    writer.write_lsb(1, 2);

    const HASH_BITS: usize = 13;
    let mut head = vec![usize::MAX; 1 << HASH_BITS];
    let hash3 = |b0: u8, b1: u8, b2: u8| -> usize {
        (((usize::from(b0) << 5) ^ (usize::from(b1) << 2) ^ usize::from(b2))
            .wrapping_mul(2654435761))
            & ((1 << HASH_BITS) - 1)
    };

    let mut pos = 0usize;
    while pos < raw.len() {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if pos + 3 <= raw.len() {
            let h = hash3(raw[pos], raw[pos + 1], raw[pos + 2]);
            let prev = head[h];
            head[h] = pos;
            if prev != usize::MAX && pos - prev <= 32_768 {
                let dist = pos - prev;
                let max_l = (raw.len() - pos).min(258);
                let mut l = 0usize;
                while l < max_l && raw[prev + l] == raw[pos + l] {
                    l += 1;
                }
                if l >= 3 {
                    best_len = l;
                    best_dist = dist;
                }
            }
            // Also check immediate stride-1 and stride-3 RLE (common in RGB scope canvases).
            for rle_dist in [1usize, 3usize] {
                if pos >= rle_dist {
                    let prev_rle = pos - rle_dist;
                    let max_l = (raw.len() - pos).min(258);
                    let mut l = 0usize;
                    while l < max_l && raw[prev_rle + l] == raw[pos + l] {
                        l += 1;
                    }
                    if l > best_len && l >= 3 {
                        best_len = l;
                        best_dist = rle_dist;
                    }
                }
            }
        }
        if best_len >= 3 {
            let (sym, l_extra, l_val) = encode_length_symbol(best_len);
            let (l_code, l_bits) = fixed_lit_code(sym);
            writer.write_huff(l_code, l_bits);
            if l_extra > 0 {
                writer.write_lsb(l_val, l_extra);
            }
            let (d_sym, d_extra, d_val) = encode_dist_symbol(best_dist);
            writer.write_huff(d_sym, 5);
            if d_extra > 0 {
                writer.write_lsb(d_val, d_extra);
            }
            for step in 1..best_len {
                if pos + step + 3 <= raw.len() {
                    let h = hash3(raw[pos + step], raw[pos + step + 1], raw[pos + step + 2]);
                    head[h] = pos + step;
                }
            }
            pos += best_len;
        } else {
            let (code, bits) = fixed_lit_code(raw[pos] as usize);
            writer.write_huff(code, bits);
            pos += 1;
        }
    }
    let (eob_code, eob_bits) = fixed_lit_code(256);
    writer.write_huff(eob_code, eob_bits);
    let deflate = writer.finish();

    let mut zlib = Vec::with_capacity(deflate.len() + 6);
    zlib.extend_from_slice(&[0x78, 0x9C]);
    zlib.extend_from_slice(&deflate);
    zlib.extend_from_slice(&adler32(raw).to_be_bytes());
    zlib
}

/// Encodes RGB or straight-alpha RGBA with the frame's source precision.
pub(crate) fn encode_png(frame: &Frame) -> R<Vec<u8>> {
    let w = u32::try_from(frame.width).map_err(|_| "PNG width exceeds 32-bit range")?;
    let h = u32::try_from(frame.height).map_err(|_| "PNG height exceeds 32-bit range")?;
    let deep = frame.depth > 8;
    let alpha = frame.alpha.as_deref();
    if alpha.is_some_and(|plane| plane.len() != frame.width * frame.height) {
        return Err("PNG alpha plane does not match picture geometry".into());
    }
    let channels = if alpha.is_some() { 4usize } else { 3usize };
    let bytes_per_sample = if deep { 2usize } else { 1usize };
    let bpp = channels * bytes_per_sample;
    let row_bytes = frame
        .width
        .checked_mul(bpp)
        .and_then(|n| n.checked_add(1))
        .ok_or("PNG row size overflows")?;
    let raw_len = row_bytes
        .checked_mul(frame.height)
        .ok_or("PNG image size overflows")?;
    let _lease = reserve_budget(raw_len as u64)?;
    let mut raw = Vec::new();
    raw.try_reserve_exact(raw_len)
        .map_err(|e| format!("Could not allocate PNG scanlines: {e}"))?;
    for y in 0..frame.height {
        // Filter 1 (Sub) gives crisp horizontal compression on scope graticules and traces.
        raw.push(1);
        let row_start = y * frame.width;
        let mut prev = [0u8; 8];
        for x in 0..frame.width {
            let idx = row_start + x;
            let values = [
                frame.red[idx],
                frame.green[idx],
                frame.blue[idx],
                alpha.map_or(PEAK, |a| a[idx]),
            ];
            let mut cur = [0u8; 8];
            for (channel, sample) in values[..channels].iter().enumerate() {
                if deep {
                    cur[channel * 2..channel * 2 + 2].copy_from_slice(&sample.to_be_bytes());
                } else {
                    cur[channel] = ((u32::from(*sample) + 128) / 257) as u8;
                }
            }
            for byte in 0..bpp {
                raw.push(cur[byte].wrapping_sub(prev[byte]));
            }
            prev = cur;
        }
    }
    let compressed = zlib_compress_fixed(&raw);
    let mut out = Vec::with_capacity(compressed.len() + 64);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = if deep { 16 } else { 8 };
    ihdr[9] = if alpha.is_some() { 6 } else { 2 };
    png_chunk(&mut out, b"IHDR", &ihdr);
    // The input matrix converts YUV to RGB. The PNG now holds RGB,
    // which always uses identity matrix and full range in cICP.
    if frame.primaries.is_some() || frame.transfer.is_some() {
        let primaries = u8::try_from(frame.primaries.unwrap_or(2))
            .map_err(|_| "PNG cICP primaries exceed byte range")?;
        let transfer = u8::try_from(frame.transfer.unwrap_or(2))
            .map_err(|_| "PNG cICP transfer exceeds byte range")?;
        png_chunk(&mut out, b"cICP", &[primaries, transfer, 0, 1]);
    }
    png_chunk(&mut out, b"IDAT", &compressed);
    png_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// Encodes straight-alpha 8-bit RGBA pixels directly into a standards-compliant
/// 8-bit RGBA PNG (`color_type = 6`) with zero metadata, reserving working
/// buffers under the active system memory policy before allocation.
pub(super) fn encode_rgba8_png_direct(w: u32, h: u32, rgba: &[u8]) -> R<Vec<u8>> {
    let width = w as usize;
    let height = h as usize;
    let count = width
        .checked_mul(height)
        .ok_or("PNG picture dimensions overflow")?;
    let expected = count
        .checked_mul(4)
        .ok_or("PNG RGBA byte length overflows")?;
    if count == 0 || rgba.len() != expected {
        return Err("PNG RGBA buffer does not match picture geometry".into());
    }
    let row_bytes = width
        .checked_mul(4)
        .and_then(|n| n.checked_add(1))
        .ok_or("PNG row size overflows")?;
    let raw_len = row_bytes
        .checked_mul(height)
        .ok_or("PNG image size overflows")?;
    let policy = crate::memory_budget::shared_system_policy();
    // Account for filtered scanlines, compressor output, and the fixed-code
    // dictionary before allocating any encoder memory.
    let needed = u64::try_from(raw_len)
        .ok()
        .and_then(|n| n.checked_mul(2))
        .and_then(|n| n.checked_add(super::PNG_WORKSPACE))
        .ok_or("PNG encoder memory accounting overflow")?;
    let _lease = crate::memory_budget::reserve_dispatch(&policy, needed, None).map_err(|err| {
        format!(
            "PNG encoder requires {needed} bytes under the {} memory policy: {err}",
            policy.mode.label()
        )
    })?;
    let mut raw = Vec::new();
    raw.try_reserve_exact(raw_len)
        .map_err(|e| format!("Could not allocate PNG scanlines: {e}"))?;
    for y in 0..height {
        raw.push(1);
        let row_start = y * width * 4;
        let mut prev = [0u8; 4];
        for x in 0..width {
            let at = row_start + x * 4;
            let cur = [rgba[at], rgba[at + 1], rgba[at + 2], rgba[at + 3]];
            for byte in 0..4 {
                raw.push(cur[byte].wrapping_sub(prev[byte]));
            }
            prev = cur;
        }
    }
    let compressed = zlib_compress_fixed(&raw);
    drop(raw);
    let out_len = compressed
        .len()
        .checked_add(64)
        .ok_or("PNG output size overflows")?;
    let mut out = Vec::new();
    out.try_reserve_exact(out_len)
        .map_err(|e| format!("Could not allocate PNG output buffer: {e}"))?;
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 6;
    png_chunk(&mut out, b"IHDR", &ihdr);
    png_chunk(&mut out, b"IDAT", &compressed);
    png_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// Encodes 16-bit RGB or straight-alpha RGBA samples directly into a
/// standards-compliant 16-bit PNG (`bit_depth = 16`, `color_type = 2` or `6`),
/// preserving optional `cICP` primaries/transfer metadata and reserving working
/// buffers under the active system memory policy before allocation.
pub(super) fn encode_samples16_png_direct(
    w: u32,
    h: u32,
    sample_at: impl Fn(usize) -> [u16; 4],
    include_alpha: bool,
    primaries: Option<u16>,
    transfer: Option<u16>,
) -> R<Vec<u8>> {
    let width = w as usize;
    let height = h as usize;
    let count = width
        .checked_mul(height)
        .ok_or("PNG picture dimensions overflow")?;
    if count == 0 {
        return Err("PNG 16-bit picture geometry is empty".into());
    }
    let bpp = if include_alpha { 8usize } else { 6usize };
    let row_bytes = width
        .checked_mul(bpp)
        .and_then(|n| n.checked_add(1))
        .ok_or("PNG row size overflows")?;
    let raw_len = row_bytes
        .checked_mul(height)
        .ok_or("PNG image size overflows")?;
    let policy = crate::memory_budget::shared_system_policy();
    // Account for filtered scanlines, compressor output, and the fixed-code
    // dictionary before allocating any encoder memory.
    let needed = u64::try_from(raw_len)
        .ok()
        .and_then(|n| n.checked_mul(2))
        .and_then(|n| n.checked_add(super::PNG_WORKSPACE))
        .ok_or("PNG encoder memory accounting overflow")?;
    let _lease = crate::memory_budget::reserve_dispatch(&policy, needed, None).map_err(|err| {
        format!(
            "PNG encoder requires {needed} bytes under the {} memory policy: {err}",
            policy.mode.label()
        )
    })?;
    let mut raw = Vec::new();
    raw.try_reserve_exact(raw_len)
        .map_err(|e| format!("Could not allocate PNG scanlines: {e}"))?;
    for y in 0..height {
        raw.push(1);
        let row_start = y * width;
        let mut prev = [0u8; 8];
        for x in 0..width {
            let [r, g, b, a] = sample_at(row_start + x);
            let mut cur = [0u8; 8];
            cur[0..2].copy_from_slice(&r.to_be_bytes());
            cur[2..4].copy_from_slice(&g.to_be_bytes());
            cur[4..6].copy_from_slice(&b.to_be_bytes());
            if include_alpha {
                cur[6..8].copy_from_slice(&a.to_be_bytes());
            }
            for byte in 0..bpp {
                raw.push(cur[byte].wrapping_sub(prev[byte]));
            }
            prev = cur;
        }
    }
    let compressed = zlib_compress_fixed(&raw);
    drop(raw);
    let extra = if primaries.is_some() || transfer.is_some() {
        80
    } else {
        64
    };
    let out_len = compressed
        .len()
        .checked_add(extra)
        .ok_or("PNG output size overflows")?;
    let mut out = Vec::new();
    out.try_reserve_exact(out_len)
        .map_err(|e| format!("Could not allocate PNG output buffer: {e}"))?;
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 16;
    ihdr[9] = if include_alpha { 6 } else { 2 };
    png_chunk(&mut out, b"IHDR", &ihdr);
    if primaries.is_some() || transfer.is_some() {
        let p = u8::try_from(primaries.unwrap_or(2))
            .map_err(|_| "PNG cICP primaries exceed byte range")?;
        let t = u8::try_from(transfer.unwrap_or(2))
            .map_err(|_| "PNG cICP transfer exceed byte range")?;
        png_chunk(&mut out, b"cICP", &[p, t, 0, 1]);
    }
    png_chunk(&mut out, b"IDAT", &compressed);
    png_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

struct DeflateBitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8,
}

impl<'a> DeflateBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    fn read_bit(&mut self) -> R<u32> {
        let byte = *self
            .data
            .get(self.byte_pos)
            .ok_or("Truncated DEFLATE bitstream")?;
        let bit = u32::from((byte >> self.bit_pos) & 1);
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        Ok(bit)
    }

    fn read_bits(&mut self, count: u8) -> R<u32> {
        let mut out = 0u32;
        for shift in 0..count {
            out |= self.read_bit()? << shift;
        }
        Ok(out)
    }

    fn align_to_byte(&mut self) {
        if self.bit_pos != 0 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
    }

    fn read_bytes(&mut self, len: usize) -> R<&'a [u8]> {
        self.align_to_byte();
        let end = self
            .byte_pos
            .checked_add(len)
            .ok_or("DEFLATE slice overflow")?;
        let slice = self
            .data
            .get(self.byte_pos..end)
            .ok_or("Truncated DEFLATE byte block")?;
        self.byte_pos = end;
        Ok(slice)
    }
}

struct CanonicalHuffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
    max_bits: u8,
    empty: bool,
}

impl CanonicalHuffman {
    fn build(lengths: &[u8]) -> R<Self> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0u8;
        let mut total = 0usize;
        for &len in lengths {
            if len > 15 {
                return Err("Invalid DEFLATE Huffman code length".into());
            }
            if len > 0 {
                counts[len as usize] += 1;
                max_bits = max_bits.max(len);
                total += 1;
            }
        }
        if total == 0 {
            return Ok(Self {
                counts,
                symbols: Vec::new(),
                max_bits: 0,
                empty: true,
            });
        }
        let mut left = 1i32;
        for bits in 1..=15 {
            left <<= 1;
            left -= i32::from(counts[bits]);
            if left < 0 {
                return Err("Oversubscribed DEFLATE Huffman tree".into());
            }
        }
        let mut offsets = [0usize; 16];
        let mut acc = 0usize;
        for bits in 1..15 {
            acc += counts[bits] as usize;
            offsets[bits + 1] = acc;
        }
        let mut symbols = vec![0u16; total];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let slot = offsets[len as usize];
                symbols[slot] = sym as u16;
                offsets[len as usize] += 1;
            }
        }
        Ok(Self {
            counts,
            symbols,
            max_bits,
            empty: false,
        })
    }

    fn decode(&self, reader: &mut DeflateBitReader<'_>) -> R<u16> {
        if self.empty {
            return Err("Attempted to decode from an empty DEFLATE Huffman table".into());
        }
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for bits in 1..=self.max_bits {
            code = (code << 1) | (reader.read_bit()? as i32);
            let count = i32::from(self.counts[bits as usize]);
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
        }
        Err("Invalid Huffman code in DEFLATE stream".into())
    }
}

fn fixed_huffman_tables() -> R<(CanonicalHuffman, CanonicalHuffman)> {
    let mut lit = [0u8; 288];
    for len in &mut lit[0..=143] {
        *len = 8;
    }
    for len in &mut lit[144..=255] {
        *len = 9;
    }
    for len in &mut lit[256..=279] {
        *len = 7;
    }
    for len in &mut lit[280..=287] {
        *len = 8;
    }
    let dist = [5u8; 32];
    Ok((
        CanonicalHuffman::build(&lit)?,
        CanonicalHuffman::build(&dist)?,
    ))
}

fn dynamic_huffman_tables(
    reader: &mut DeflateBitReader<'_>,
) -> R<(CanonicalHuffman, CanonicalHuffman)> {
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let hlit = reader.read_bits(5)? as usize + 257;
    let hdist = reader.read_bits(5)? as usize + 1;
    let hclen = reader.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 32 {
        return Err("DEFLATE dynamic table count exceeds RFC 1951 bounds".into());
    }
    let mut cl_lengths = [0u8; 19];
    for idx in 0..hclen {
        cl_lengths[ORDER[idx]] = reader.read_bits(3)? as u8;
    }
    let cl_tree = CanonicalHuffman::build(&cl_lengths)?;
    let total = hlit + hdist;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let sym = cl_tree.decode(reader)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let prev = *lengths
                    .last()
                    .ok_or("DEFLATE repeat code 16 has no preceding length")?;
                let repeat = reader.read_bits(2)? as usize + 3;
                if lengths.len() + repeat > total {
                    return Err("DEFLATE repeat code 16 overflows table".into());
                }
                lengths.extend(std::iter::repeat_n(prev, repeat));
            }
            17 => {
                let repeat = reader.read_bits(3)? as usize + 3;
                if lengths.len() + repeat > total {
                    return Err("DEFLATE repeat code 17 overflows table".into());
                }
                lengths.extend(std::iter::repeat_n(0, repeat));
            }
            18 => {
                let repeat = reader.read_bits(7)? as usize + 11;
                if lengths.len() + repeat > total {
                    return Err("DEFLATE repeat code 18 overflows table".into());
                }
                lengths.extend(std::iter::repeat_n(0, repeat));
            }
            _ => return Err("Invalid code-length symbol in DEFLATE dynamic header".into()),
        }
    }
    Ok((
        CanonicalHuffman::build(&lengths[..hlit])?,
        CanonicalHuffman::build(&lengths[hlit..])?,
    ))
}

fn zlib_decompress(data: &[u8], expected_len: usize) -> R<Vec<u8>> {
    if data.len() < 6 {
        return Err("Truncated PNG zlib stream".into());
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 || (cmf >> 4) > 7 {
        return Err("Unsupported PNG zlib compression header".into());
    }
    if ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return Err("PNG zlib header check bits failed".into());
    }
    if (flg & 0x20) != 0 {
        return Err("PNG zlib stream requires an unexpected preset dictionary".into());
    }

    let mut out = Vec::new();
    out.try_reserve_exact(expected_len)
        .map_err(|e| format!("Could not allocate PNG inflate buffer: {e}"))?;
    let mut reader = DeflateBitReader::new(&data[2..]);
    loop {
        let bfinal = reader.read_bit()?;
        let btype = reader.read_bits(2)?;
        match btype {
            0 => {
                let hdr = reader.read_bytes(4)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
                if (len ^ nlen) != 0xFFFF {
                    return Err("Corrupt stored DEFLATE block length complement".into());
                }
                if out.len().saturating_add(len) > expected_len {
                    return Err("PNG DEFLATE stream exceeds declared scanline size".into());
                }
                let literal = reader.read_bytes(len)?;
                out.extend_from_slice(literal);
            }
            1 | 2 => {
                let (lit_tree, dist_tree) = if btype == 1 {
                    fixed_huffman_tables()?
                } else {
                    dynamic_huffman_tables(&mut reader)?
                };
                loop {
                    let sym = lit_tree.decode(&mut reader)? as usize;
                    if sym < 256 {
                        if out.len() >= expected_len {
                            return Err("PNG DEFLATE literal exceeds declared scanline size".into());
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let l_idx = sym - 257;
                        let length =
                            LENGTH_BASE[l_idx] + reader.read_bits(LENGTH_EXTRA[l_idx])? as usize;
                        let d_sym = dist_tree.decode(&mut reader)? as usize;
                        if d_sym >= 30 {
                            return Err("Invalid DEFLATE distance symbol".into());
                        }
                        let dist = DIST_BASE[d_sym] + reader.read_bits(DIST_EXTRA[d_sym])? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err("DEFLATE back-reference exceeds decoded window".into());
                        }
                        if out.len().saturating_add(length) > expected_len {
                            return Err("PNG DEFLATE match exceeds declared scanline size".into());
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    } else {
                        return Err("Reserved DEFLATE literal/length code".into());
                    }
                }
            }
            _ => return Err("Reserved DEFLATE block type 3".into()),
        }
        if bfinal == 1 {
            break;
        }
    }

    if out.len() != expected_len {
        return Err(format!(
            "PNG decompressed {} bytes, expected {}",
            out.len(),
            expected_len
        ));
    }
    let tail = reader.read_bytes(4)?;
    let expected_adler = u32::from_be_bytes([tail[0], tail[1], tail[2], tail[3]]);
    if adler32(&out) != expected_adler {
        return Err("PNG zlib Adler-32 checksum mismatch".into());
    }
    Ok(out)
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let p = i32::from(a) + i32::from(b) - i32::from(c);
    let pa = (p - i32::from(a)).abs();
    let pb = (p - i32::from(b)).abs();
    let pc = (p - i32::from(c)).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn unfilter_png_pass(raw: &[u8], row_bytes: usize, rows: usize, bpp: usize) -> R<Vec<u8>> {
    let mut out = try_zeroed_vec(row_bytes * rows, 0u8, "PNG unfiltered scanlines")?;
    for y in 0..rows {
        let src_off = y * (1 + row_bytes);
        let filter = raw[src_off];
        let src = &raw[src_off + 1..src_off + 1 + row_bytes];
        let dst_off = y * row_bytes;
        for i in 0..row_bytes {
            let left = if i >= bpp { out[dst_off + i - bpp] } else { 0 };
            let up = if y > 0 {
                out[(y - 1) * row_bytes + i]
            } else {
                0
            };
            let up_left = if y > 0 && i >= bpp {
                out[(y - 1) * row_bytes + i - bpp]
            } else {
                0
            };
            let recon = match filter {
                0 => src[i],
                1 => src[i].wrapping_add(left),
                2 => src[i].wrapping_add(up),
                3 => src[i].wrapping_add(((u16::from(left) + u16::from(up)) >> 1) as u8),
                4 => src[i].wrapping_add(paeth_predictor(left, up, up_left)),
                other => return Err(format!("Unsupported PNG scanline filter {other}")),
            };
            out[dst_off + i] = recon;
        }
    }
    Ok(out)
}

#[inline]
fn premultiply_u16(sample: u16, alpha: u16) -> u16 {
    ((u64::from(sample) * u64::from(alpha) + 32_767) / 65_535) as u16
}

pub(super) fn decode_png(path: &Path, bytes: &[u8]) -> R<Frame> {
    decode_png_with_alpha(path, bytes, false)
}

fn decode_png_with_alpha(path: &Path, bytes: &[u8], preserve: bool) -> R<Frame> {
    if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Err(format!(
            "The PNG at {} lacks a valid PNG signature",
            path.display()
        ));
    }
    let mut at = 8usize;
    let mut header: Option<(usize, usize, u8, u8, u8)> = None;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Option<Vec<u8>> = None;
    let mut cicp: Option<[u8; 4]> = None;
    let mut idat = Vec::new();
    let mut seen_iend = false;

    while at < bytes.len() {
        if at + 12 > bytes.len() {
            return Err(format!("Truncated PNG chunk in {}", path.display()));
        }
        let len =
            u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as usize;
        let kind: [u8; 4] = [bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]];
        let data_start = at + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| format!("PNG chunk length overflow in {}", path.display()))?;
        let crc_end = data_end
            .checked_add(4)
            .ok_or_else(|| format!("PNG chunk CRC overflow in {}", path.display()))?;
        if crc_end > bytes.len() {
            return Err(format!("Truncated PNG chunk payload in {}", path.display()));
        }
        let expected_crc = u32::from_be_bytes([
            bytes[data_end],
            bytes[data_end + 1],
            bytes[data_end + 2],
            bytes[data_end + 3],
        ]);
        if crc32(&bytes[at + 4..data_end]) != expected_crc {
            return Err(format!(
                "PNG chunk {} failed CRC-32 verification in {}",
                String::from_utf8_lossy(&kind),
                path.display()
            ));
        }
        let chunk_data = &bytes[data_start..data_end];
        if header.is_none() && &kind != b"IHDR" {
            return Err(format!(
                "PNG at {} does not start with IHDR",
                path.display()
            ));
        }
        match &kind {
            b"IHDR" => {
                if header.is_some() || len != 13 {
                    return Err(format!("Invalid PNG IHDR chunk in {}", path.display()));
                }
                let width = u32::from_be_bytes([
                    chunk_data[0],
                    chunk_data[1],
                    chunk_data[2],
                    chunk_data[3],
                ]) as usize;
                let height = u32::from_be_bytes([
                    chunk_data[4],
                    chunk_data[5],
                    chunk_data[6],
                    chunk_data[7],
                ]) as usize;
                let bit_depth = chunk_data[8];
                let color_type = chunk_data[9];
                let compression = chunk_data[10];
                let filter = chunk_data[11];
                let interlace = chunk_data[12];
                if width == 0 || height == 0 {
                    return Err(format!(
                        "PNG at {} declares zero width or height",
                        path.display()
                    ));
                }
                if compression != 0 || filter != 0 || interlace > 1 {
                    return Err(format!(
                        "PNG at {} uses unsupported compression/filter/interlace mode",
                        path.display()
                    ));
                }
                let valid_depth = match color_type {
                    0 => matches!(bit_depth, 1 | 2 | 4 | 8 | 16),
                    2 | 4 | 6 => matches!(bit_depth, 8 | 16),
                    3 => matches!(bit_depth, 1 | 2 | 4 | 8),
                    _ => false,
                };
                if !valid_depth {
                    return Err(format!(
                        "PNG at {} has invalid color_type={color_type} bit_depth={bit_depth}",
                        path.display()
                    ));
                }
                header = Some((width, height, bit_depth, color_type, interlace));
            }
            b"PLTE" => {
                if len == 0 || len % 3 != 0 || len > 768 {
                    return Err(format!("Invalid PNG PLTE chunk in {}", path.display()));
                }
                palette = chunk_data
                    .chunks_exact(3)
                    .map(|c| [c[0], c[1], c[2]])
                    .collect();
            }
            b"tRNS" => {
                trns = Some(chunk_data.to_vec());
            }
            b"cICP" => {
                if len != 4 || cicp.is_some() {
                    return Err(format!("Invalid PNG cICP chunk in {}", path.display()));
                }
                cicp = Some(chunk_data.try_into().unwrap());
            }
            b"IDAT" => idat.extend_from_slice(chunk_data),
            b"IEND" => {
                seen_iend = true;
                break;
            }
            _ => {
                if (kind[0] & 0x20) == 0 {
                    return Err(format!(
                        "Unsupported critical PNG chunk {} in {}",
                        String::from_utf8_lossy(&kind),
                        path.display()
                    ));
                }
            }
        }
        at = crc_end;
    }

    let (width, height, bit_depth, color_type, interlace) =
        header.ok_or_else(|| format!("PNG at {} is missing IHDR", path.display()))?;
    if !seen_iend || idat.is_empty() {
        return Err(format!(
            "PNG at {} is incomplete (missing IDAT or IEND)",
            path.display()
        ));
    }
    if color_type == 3 && palette.is_empty() {
        return Err(format!(
            "Indexed PNG at {} is missing PLTE palette",
            path.display()
        ));
    }

    let spp: usize = match color_type {
        0 | 3 => 1,
        4 => 2,
        2 => 3,
        6 => 4,
        _ => unreachable!(),
    };
    let bits_per_pixel = spp * (bit_depth as usize);
    let bpp = (bits_per_pixel + 7) / 8;

    let passes: [(usize, usize, usize, usize); 7] = if interlace == 0 {
        [
            (0, 0, 1, 1),
            (0, 0, 0, 0),
            (0, 0, 0, 0),
            (0, 0, 0, 0),
            (0, 0, 0, 0),
            (0, 0, 0, 0),
            (0, 0, 0, 0),
        ]
    } else {
        [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ]
    };

    let mut expected_raw = 0usize;
    let mut pass_dims = [(0usize, 0usize, 0usize); 7];
    for (idx, &(x0, y0, dx, dy)) in passes.iter().enumerate() {
        if dx == 0 || x0 >= width || y0 >= height {
            continue;
        }
        let pw = (width - x0 + dx - 1) / dx;
        let ph = (height - y0 + dy - 1) / dy;
        let rb = pw
            .checked_mul(bits_per_pixel)
            .and_then(|b| b.checked_add(7))
            .map(|b| b / 8)
            .ok_or("PNG row size overflow")?;
        let pass_bytes = rb
            .checked_add(1)
            .and_then(|s| s.checked_mul(ph))
            .ok_or("PNG pass size overflow")?;
        expected_raw = expected_raw
            .checked_add(pass_bytes)
            .ok_or("PNG raw size overflow")?;
        pass_dims[idx] = (pw, ph, rb);
    }

    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| format!("PNG at {} overflows host geometry", path.display()))?;
    let working = frame_bytes_for(pixels)?.saturating_add((expected_raw as u64).saturating_mul(2));
    let _lease = reserve_budget(working)?;

    let inflated = zlib_decompress(&idat, expected_raw)?;
    let mut frame = Frame::new(width, height)?;
    frame.depth = bit_depth;
    if let Some([primaries, transfer, matrix, range]) = cicp {
        if matrix == 0 && range == 1 {
            frame.primaries = Some(u16::from(primaries));
            frame.transfer = Some(u16::from(transfer));
            frame.matrix = Some(0);
        }
    }
    if preserve && (matches!(color_type, 4 | 6) || trns.is_some()) {
        frame.alpha = Some(try_zeroed_vec(pixels, PEAK, "the alpha plane")?);
    }
    let mut cursor = 0usize;

    for (p_idx, &(x0, y0, dx, dy)) in passes.iter().enumerate() {
        let (pw, ph, rb) = pass_dims[p_idx];
        if pw == 0 || ph == 0 {
            continue;
        }
        let pass_raw_len = ph * (1 + rb);
        let unfiltered = unfilter_png_pass(&inflated[cursor..cursor + pass_raw_len], rb, ph, bpp)?;
        cursor += pass_raw_len;

        for py in 0..ph {
            let row = &unfiltered[py * rb..(py + 1) * rb];
            let dst_y = y0 + py * dy;
            for px in 0..pw {
                let dst_x = x0 + px * dx;
                let rgb16 = match (color_type, bit_depth) {
                    (2, 8) => {
                        let o = px * 3;
                        let key_match = trns.as_deref().is_some_and(|t| {
                            t.len() >= 6
                                && u16::from_be_bytes([t[0], t[1]]) == u16::from(row[o])
                                && u16::from_be_bytes([t[2], t[3]]) == u16::from(row[o + 1])
                                && u16::from_be_bytes([t[4], t[5]]) == u16::from(row[o + 2])
                        });
                        if key_match && !preserve {
                            [0, 0, 0]
                        } else {
                            [
                                u16::from(row[o]) * EIGHT_BIT_SCALE,
                                u16::from(row[o + 1]) * EIGHT_BIT_SCALE,
                                u16::from(row[o + 2]) * EIGHT_BIT_SCALE,
                            ]
                        }
                    }
                    (6, 8) => {
                        let o = px * 4;
                        let a = u16::from(row[o + 3]) * EIGHT_BIT_SCALE;
                        [
                            if preserve {
                                u16::from(row[o]) * EIGHT_BIT_SCALE
                            } else {
                                premultiply_u16(u16::from(row[o]) * EIGHT_BIT_SCALE, a)
                            },
                            if preserve {
                                u16::from(row[o + 1]) * EIGHT_BIT_SCALE
                            } else {
                                premultiply_u16(u16::from(row[o + 1]) * EIGHT_BIT_SCALE, a)
                            },
                            if preserve {
                                u16::from(row[o + 2]) * EIGHT_BIT_SCALE
                            } else {
                                premultiply_u16(u16::from(row[o + 2]) * EIGHT_BIT_SCALE, a)
                            },
                        ]
                    }
                    (2, 16) => {
                        let o = px * 6;
                        let r = u16::from_be_bytes([row[o], row[o + 1]]);
                        let g = u16::from_be_bytes([row[o + 2], row[o + 3]]);
                        let b = u16::from_be_bytes([row[o + 4], row[o + 5]]);
                        let key_match = trns.as_deref().is_some_and(|t| {
                            t.len() >= 6
                                && u16::from_be_bytes([t[0], t[1]]) == r
                                && u16::from_be_bytes([t[2], t[3]]) == g
                                && u16::from_be_bytes([t[4], t[5]]) == b
                        });
                        if key_match && !preserve {
                            [0, 0, 0]
                        } else {
                            [r, g, b]
                        }
                    }
                    (6, 16) => {
                        let o = px * 8;
                        let a = u16::from_be_bytes([row[o + 6], row[o + 7]]);
                        [
                            if preserve {
                                u16::from_be_bytes([row[o], row[o + 1]])
                            } else {
                                premultiply_u16(u16::from_be_bytes([row[o], row[o + 1]]), a)
                            },
                            if preserve {
                                u16::from_be_bytes([row[o + 2], row[o + 3]])
                            } else {
                                premultiply_u16(u16::from_be_bytes([row[o + 2], row[o + 3]]), a)
                            },
                            if preserve {
                                u16::from_be_bytes([row[o + 4], row[o + 5]])
                            } else {
                                premultiply_u16(u16::from_be_bytes([row[o + 4], row[o + 5]]), a)
                            },
                        ]
                    }
                    (0, 8) => {
                        let raw = row[px];
                        let key_match = trns.as_deref().is_some_and(|t| {
                            t.len() >= 2 && u16::from_be_bytes([t[0], t[1]]) == u16::from(raw)
                        });
                        if key_match && !preserve {
                            [0, 0, 0]
                        } else {
                            let g = u16::from(raw) * EIGHT_BIT_SCALE;
                            [g, g, g]
                        }
                    }
                    (4, 8) => {
                        let o = px * 2;
                        let a = u16::from(row[o + 1]) * EIGHT_BIT_SCALE;
                        let g = if preserve {
                            u16::from(row[o]) * EIGHT_BIT_SCALE
                        } else {
                            premultiply_u16(u16::from(row[o]) * EIGHT_BIT_SCALE, a)
                        };
                        [g, g, g]
                    }
                    (0, 16) => {
                        let o = px * 2;
                        let raw = u16::from_be_bytes([row[o], row[o + 1]]);
                        let key_match = trns.as_deref().is_some_and(|t| {
                            t.len() >= 2 && u16::from_be_bytes([t[0], t[1]]) == raw
                        });
                        if key_match && !preserve {
                            [0, 0, 0]
                        } else {
                            [raw, raw, raw]
                        }
                    }
                    (4, 16) => {
                        let o = px * 4;
                        let a = u16::from_be_bytes([row[o + 2], row[o + 3]]);
                        let g = if preserve {
                            u16::from_be_bytes([row[o], row[o + 1]])
                        } else {
                            premultiply_u16(u16::from_be_bytes([row[o], row[o + 1]]), a)
                        };
                        [g, g, g]
                    }
                    (0, depth) => {
                        let per_byte = (8 / depth) as usize;
                        let shift = 8 - depth * ((px % per_byte) as u8 + 1);
                        let mask = (1u8 << depth) - 1;
                        let val = (row[px / per_byte] >> shift) & mask;
                        let key_match = trns.as_deref().is_some_and(|t| {
                            t.len() >= 2 && u16::from_be_bytes([t[0], t[1]]) == u16::from(val)
                        });
                        if key_match && !preserve {
                            [0, 0, 0]
                        } else {
                            let g = (u32::from(val) * 65_535 / u32::from(mask)) as u16;
                            [g, g, g]
                        }
                    }
                    (3, depth) => {
                        let idx = if depth == 8 {
                            row[px] as usize
                        } else {
                            let per_byte = (8 / depth) as usize;
                            let shift = 8 - depth * ((px % per_byte) as u8 + 1);
                            let mask = (1u8 << depth) - 1;
                            ((row[px / per_byte] >> shift) & mask) as usize
                        };
                        let entry = *palette.get(idx).ok_or_else(|| {
                            format!(
                                "PNG palette index {idx} out of bounds in {}",
                                path.display()
                            )
                        })?;
                        let a = u16::from(
                            trns.as_deref()
                                .and_then(|t| t.get(idx).copied())
                                .unwrap_or(255),
                        ) * EIGHT_BIT_SCALE;
                        [
                            if preserve {
                                u16::from(entry[0]) * EIGHT_BIT_SCALE
                            } else {
                                premultiply_u16(u16::from(entry[0]) * EIGHT_BIT_SCALE, a)
                            },
                            if preserve {
                                u16::from(entry[1]) * EIGHT_BIT_SCALE
                            } else {
                                premultiply_u16(u16::from(entry[1]) * EIGHT_BIT_SCALE, a)
                            },
                            if preserve {
                                u16::from(entry[2]) * EIGHT_BIT_SCALE
                            } else {
                                premultiply_u16(u16::from(entry[2]) * EIGHT_BIT_SCALE, a)
                            },
                        ]
                    }
                    _ => unreachable!(),
                };
                frame.set(dst_x, dst_y, rgb16);
                if let Some(alpha) = frame.alpha.as_mut() {
                    let a = match (color_type, bit_depth) {
                        (6, 8) => u16::from(row[px * 4 + 3]) * EIGHT_BIT_SCALE,
                        (6, 16) => u16::from_be_bytes([row[px * 8 + 6], row[px * 8 + 7]]),
                        (4, 8) => u16::from(row[px * 2 + 1]) * EIGHT_BIT_SCALE,
                        (4, 16) => u16::from_be_bytes([row[px * 4 + 2], row[px * 4 + 3]]),
                        (2, 8) => {
                            if trns.as_deref().is_some_and(|t| {
                                t.len() == 6
                                    && (0..3).all(|c| {
                                        u16::from_be_bytes([t[c * 2], t[c * 2 + 1]])
                                            == u16::from(row[px * 3 + c])
                                    })
                            }) {
                                0
                            } else {
                                PEAK
                            }
                        }
                        (2, 16) => {
                            if trns.as_deref().is_some_and(|t| {
                                t.len() == 6
                                    && (0..3).all(|c| {
                                        t[c * 2..c * 2 + 2]
                                            == row[px * 6 + c * 2..px * 6 + c * 2 + 2]
                                    })
                            }) {
                                0
                            } else {
                                PEAK
                            }
                        }
                        (0, depth) => {
                            let sample = if depth == 16 {
                                u16::from_be_bytes([row[px * 2], row[px * 2 + 1]])
                            } else if depth == 8 {
                                u16::from(row[px])
                            } else {
                                let per_byte = (8 / depth) as usize;
                                let shift = 8 - depth * ((px % per_byte) as u8 + 1);
                                u16::from((row[px / per_byte] >> shift) & ((1 << depth) - 1))
                            };
                            if trns.as_deref().is_some_and(|t| {
                                t.len() == 2 && u16::from_be_bytes([t[0], t[1]]) == sample
                            }) {
                                0
                            } else {
                                PEAK
                            }
                        }
                        (3, depth) => {
                            let idx = if depth == 8 {
                                row[px] as usize
                            } else {
                                let per_byte = (8 / depth) as usize;
                                let shift = 8 - depth * ((px % per_byte) as u8 + 1);
                                ((row[px / per_byte] >> shift) & ((1 << depth) - 1)) as usize
                            };
                            u16::from(
                                trns.as_deref()
                                    .and_then(|t| t.get(idx).copied())
                                    .unwrap_or(255),
                            ) * EIGHT_BIT_SCALE
                        }
                        _ => PEAK,
                    };
                    alpha[dst_y * width + dst_x] = a;
                }
            }
        }
    }

    Ok(frame)
}

// ---------------------------------------------------------------------------
// BMP decoder & encoder (1/4/8/24/32-bit Windows DIB & OS/2 BMP)
// ---------------------------------------------------------------------------

fn extract_masked_channel(pixel: u32, mask: u32) -> u8 {
    if mask == 0 {
        return 0;
    }
    let shift = mask.trailing_zeros();
    let shifted_mask = mask >> shift;
    let raw = (pixel >> shift) & shifted_mask;
    ((u64::from(raw) * 255 + u64::from(shifted_mask / 2)) / u64::from(shifted_mask)) as u8
}

pub(super) fn decode_bmp(path: &Path, bytes: &[u8]) -> R<Frame> {
    if bytes.len() < 26 || &bytes[0..2] != b"BM" {
        return Err(format!(
            "The BMP at {} lacks a valid BM header",
            path.display()
        ));
    }
    let pixel_offset = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let dib_size = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]) as usize;
    if 14 + dib_size > bytes.len() || pixel_offset > bytes.len() {
        return Err(format!("Truncated BMP header in {}", path.display()));
    }

    let (width, height, top_down, planes, bpp, compression, clr_used) = if dib_size == 12 {
        let w = u16::from_le_bytes([bytes[18], bytes[19]]) as usize;
        let h = u16::from_le_bytes([bytes[20], bytes[21]]) as usize;
        let pl = u16::from_le_bytes([bytes[22], bytes[23]]);
        let bits = u16::from_le_bytes([bytes[24], bytes[25]]);
        (w, h, false, pl, bits, 0u32, 0usize)
    } else if dib_size >= 40 {
        let raw_w = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
        let raw_h = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
        if raw_w <= 0 || raw_h == 0 || raw_h == i32::MIN {
            return Err(format!("Invalid BMP dimensions in {}", path.display()));
        }
        let pl = u16::from_le_bytes([bytes[26], bytes[27]]);
        let bits = u16::from_le_bytes([bytes[28], bytes[29]]);
        let comp = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
        let used = u32::from_le_bytes([bytes[46], bytes[47], bytes[48], bytes[49]]) as usize;
        (
            raw_w as usize,
            raw_h.unsigned_abs() as usize,
            raw_h < 0,
            pl,
            bits,
            comp,
            used,
        )
    } else {
        return Err(format!("Unsupported BMP DIB header size {dib_size}"));
    };

    if planes != 1 || width == 0 || height == 0 {
        return Err(format!(
            "Invalid BMP plane or geometry in {}",
            path.display()
        ));
    }
    if !matches!(compression, 0 | 3) {
        return Err(format!(
            "Unsupported BMP compression mode {compression} in {}",
            path.display()
        ));
    }
    if !matches!(bpp, 1 | 4 | 8 | 24 | 32) {
        return Err(format!(
            "Unsupported BMP bit depth {bpp} in {}",
            path.display()
        ));
    }

    let (r_mask, g_mask, b_mask) = if compression == 3 {
        let mask_off = if dib_size >= 52 { 54 } else { 14 + dib_size };
        if mask_off + 12 > bytes.len() {
            return Err(format!("Truncated BMP bitfields in {}", path.display()));
        }
        (
            u32::from_le_bytes([
                bytes[mask_off],
                bytes[mask_off + 1],
                bytes[mask_off + 2],
                bytes[mask_off + 3],
            ]),
            u32::from_le_bytes([
                bytes[mask_off + 4],
                bytes[mask_off + 5],
                bytes[mask_off + 6],
                bytes[mask_off + 7],
            ]),
            u32::from_le_bytes([
                bytes[mask_off + 8],
                bytes[mask_off + 9],
                bytes[mask_off + 10],
                bytes[mask_off + 11],
            ]),
        )
    } else {
        (0x00FF_0000, 0x0000_FF00, 0x0000_00FF)
    };

    let mut palette = Vec::new();
    if bpp <= 8 {
        let entry_bytes = if dib_size == 12 { 3usize } else { 4usize };
        let count = if clr_used > 0 {
            clr_used
        } else {
            1usize << bpp
        };
        let pal_start = 14 + dib_size;
        let pal_end = pal_start
            .checked_add(count * entry_bytes)
            .ok_or("BMP palette overflow")?;
        if pal_end > pixel_offset || pal_end > bytes.len() {
            return Err(format!("Truncated BMP palette in {}", path.display()));
        }
        for c in bytes[pal_start..pal_end].chunks_exact(entry_bytes) {
            palette.push([c[2], c[1], c[0]]);
        }
    }

    let stride = width
        .checked_mul(bpp as usize)
        .and_then(|bits| bits.checked_add(31))
        .map(|bits| (bits / 32) * 4)
        .ok_or("BMP row stride overflow")?;
    let needed = stride
        .checked_mul(height)
        .ok_or("BMP pixel array size overflow")?;
    if bytes.len() < pixel_offset.saturating_add(needed) {
        return Err(format!("Truncated BMP pixel data in {}", path.display()));
    }

    let pixels = width.checked_mul(height).ok_or("BMP geometry overflow")?;
    let mut red = try_zeroed_vec(pixels, 0u8, "BMP red plane")?;
    let mut green = try_zeroed_vec(pixels, 0u8, "BMP green plane")?;
    let mut blue = try_zeroed_vec(pixels, 0u8, "BMP blue plane")?;

    let raster = &bytes[pixel_offset..pixel_offset + needed];
    for y in 0..height {
        let src_y = if top_down { y } else { height - 1 - y };
        let row = &raster[src_y * stride..(src_y + 1) * stride];
        for x in 0..width {
            let [r, g, b] = match bpp {
                24 => {
                    let o = x * 3;
                    [row[o + 2], row[o + 1], row[o]]
                }
                32 => {
                    let o = x * 4;
                    let word = u32::from_le_bytes([row[o], row[o + 1], row[o + 2], row[o + 3]]);
                    [
                        extract_masked_channel(word, r_mask),
                        extract_masked_channel(word, g_mask),
                        extract_masked_channel(word, b_mask),
                    ]
                }
                8 => *palette
                    .get(row[x] as usize)
                    .ok_or("BMP palette index out of range")?,
                4 => {
                    let byte = row[x / 2];
                    let idx = if x % 2 == 0 { byte >> 4 } else { byte & 0x0F } as usize;
                    *palette.get(idx).ok_or("BMP palette index out of range")?
                }
                1 => {
                    let idx = ((row[x / 8] >> (7 - (x % 8))) & 1) as usize;
                    *palette.get(idx).ok_or("BMP palette index out of range")?
                }
                _ => unreachable!(),
            };
            let dst = y * width + x;
            red[dst] = r;
            green[dst] = g;
            blue[dst] = b;
        }
    }

    Frame::from_eight_bit(width, height, &red, &green, &blue)
}

pub(super) fn encode_bmp(frame: &Frame) -> R<Vec<u8>> {
    let w = i32::try_from(frame.width).map_err(|_| "BMP width exceeds 31-bit signed range")?;
    let h = i32::try_from(frame.height).map_err(|_| "BMP height exceeds 31-bit signed range")?;
    let row_bytes = frame.width.checked_mul(3).ok_or("BMP row size overflow")?;
    let stride = (row_bytes + 3) & !3;
    let pad = stride - row_bytes;
    let pixel_bytes = stride
        .checked_mul(frame.height)
        .ok_or("BMP pixel size overflow")?;
    let file_size = u32::try_from(
        54usize
            .checked_add(pixel_bytes)
            .ok_or("BMP size overflow")?,
    )
    .map_err(|_| "BMP exceeds 4 GiB limit")?;

    let (red, green, blue) = frame.to_eight_bit();
    let mut out = Vec::new();
    out.try_reserve_exact(file_size as usize)
        .map_err(|e| format!("Could not allocate BMP output buffer: {e}"))?;
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&file_size.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&w.to_le_bytes());
    out.extend_from_slice(&h.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(pixel_bytes as u32).to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    for y in (0..frame.height).rev() {
        let row = y * frame.width;
        for x in 0..frame.width {
            let idx = row + x;
            out.extend_from_slice(&[blue[idx], green[idx], red[idx]]);
        }
        out.extend(std::iter::repeat_n(0u8, pad));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// JPEG decoder & encoder (ISO/IEC 10918-1 Baseline, Extended, Progressive)
// ---------------------------------------------------------------------------

const JPEG_ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const JPEG_STD_LUM_QUANT: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

const JPEG_STD_CHR_QUANT: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

const JPEG_DC_LUM_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const JPEG_DC_LUM_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const JPEG_DC_CHR_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const JPEG_DC_CHR_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const JPEG_AC_LUM_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125];
const JPEG_AC_LUM_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

const JPEG_AC_CHR_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119];
const JPEG_AC_CHR_VALS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

#[derive(Clone)]
struct JpegHuffTable {
    min_code: [i32; 17],
    max_code: [i32; 17],
    val_ptr: [usize; 17],
    vals: Vec<u8>,
}

impl JpegHuffTable {
    fn from_spec(bits: &[u8; 16], vals: &[u8]) -> R<Self> {
        let mut min_code = [0i32; 17];
        let mut max_code = [-1i32; 17];
        let mut val_ptr = [0usize; 17];
        let mut code = 0i32;
        let mut k = 0usize;
        for len in 1..=16 {
            let count = bits[len - 1] as usize;
            if count > 0 {
                val_ptr[len] = k;
                min_code[len] = code;
                code += count as i32;
                max_code[len] = code - 1;
                if code > (1 << len) {
                    return Err("Oversubscribed JPEG Huffman table".into());
                }
                k += count;
            }
            code <<= 1;
        }
        if k != vals.len() {
            return Err("JPEG Huffman symbol count mismatch".into());
        }
        Ok(Self {
            min_code,
            max_code,
            val_ptr,
            vals: vals.to_vec(),
        })
    }
}

struct JpegScanReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_len: u8,
    hit_marker: Option<u8>,
}

impl<'a> JpegScanReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            bit_buf: 0,
            bit_len: 0,
            hit_marker: None,
        }
    }

    fn fill_byte(&mut self) -> R<bool> {
        if self.hit_marker.is_some() {
            return Ok(false);
        }
        if self.pos >= self.data.len() {
            return Ok(false);
        }
        let b = self.data[self.pos];
        self.pos += 1;
        if b != 0xFF {
            self.bit_buf = (self.bit_buf << 8) | u32::from(b);
            self.bit_len += 8;
            return Ok(true);
        }
        while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            return Err("Truncated JPEG 0xFF marker in entropy stream".into());
        }
        let next = self.data[self.pos];
        self.pos += 1;
        if next == 0x00 {
            self.bit_buf = (self.bit_buf << 8) | 0xFF;
            self.bit_len += 8;
            Ok(true)
        } else {
            self.hit_marker = Some(next);
            Ok(false)
        }
    }

    fn read_bit(&mut self) -> R<u32> {
        if self.bit_len == 0 && !self.fill_byte()? {
            return Err("Unexpected end of JPEG entropy scan".into());
        }
        self.bit_len -= 1;
        Ok((self.bit_buf >> self.bit_len) & 1)
    }

    fn read_bits(&mut self, count: u8) -> R<u32> {
        let mut val = 0u32;
        for _ in 0..count {
            val = (val << 1) | self.read_bit()?;
        }
        Ok(val)
    }

    fn decode_huff(&mut self, table: &JpegHuffTable) -> R<u8> {
        let mut code = 0i32;
        for len in 1..=16 {
            code = (code << 1) | (self.read_bit()? as i32);
            if code <= table.max_code[len] {
                let idx = table.val_ptr[len] + (code - table.min_code[len]) as usize;
                return Ok(table.vals[idx]);
            }
        }
        Err("Invalid Huffman code in JPEG scan".into())
    }

    fn receive_extend(&mut self, ssss: u8) -> R<i32> {
        if ssss == 0 {
            return Ok(0);
        }
        let raw = self.read_bits(ssss)? as i32;
        let vt = 1i32 << (ssss - 1);
        if raw < vt {
            Ok(raw - ((1i32 << ssss) - 1))
        } else {
            Ok(raw)
        }
    }

    fn consume_restart(&mut self) -> R<()> {
        self.bit_buf = 0;
        self.bit_len = 0;
        if let Some(m) = self.hit_marker.take() {
            if (0xD0..=0xD7).contains(&m) {
                return Ok(());
            }
            self.hit_marker = Some(m);
            return Err(format!("Expected JPEG RST marker, found 0xFF{m:02X}"));
        }
        while self.pos < self.data.len() && self.data[self.pos] != 0xFF {
            self.pos += 1;
        }
        while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
            self.pos += 1;
        }
        let m = *self
            .data
            .get(self.pos)
            .ok_or("Truncated JPEG restart marker")?;
        self.pos += 1;
        if (0xD0..=0xD7).contains(&m) {
            Ok(())
        } else {
            Err(format!("Expected JPEG RST marker, found 0xFF{m:02X}"))
        }
    }

    fn finish_scan_pos(&self) -> usize {
        if self.hit_marker.is_some() {
            return self.pos.saturating_sub(2);
        }
        let mut p = self.pos;
        while p < self.data.len() {
            if self.data[p] != 0xFF {
                p += 1;
                continue;
            }
            while p + 1 < self.data.len() && self.data[p + 1] == 0xFF {
                p += 1;
            }
            if p + 1 < self.data.len() && self.data[p + 1] == 0x00 {
                p += 2;
                continue;
            }
            return p;
        }
        p
    }
}

struct JpegComponent {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    q_id: usize,
    blocks_w: usize,
    blocks_h: usize,
    coeffs: Vec<[i32; 64]>,
    plane: Vec<f64>,
}

fn refine_nonzero_coeff(reader: &mut JpegScanReader<'_>, coeff: &mut i32, bit: i32) -> R<()> {
    if reader.read_bit()? != 0 {
        if *coeff >= 0 {
            *coeff += bit;
        } else {
            *coeff -= bit;
        }
    }
    Ok(())
}

fn decode_progressive_ac_refine_block(
    reader: &mut JpegScanReader<'_>,
    ac_table: &JpegHuffTable,
    block: &mut [i32; 64],
    ss: usize,
    se: usize,
    al: u8,
    eob_run: &mut usize,
) -> R<()> {
    let p1 = 1i32 << al;
    let m1 = -(1i32 << al);
    let mut k = ss;

    if *eob_run == 0 {
        while k <= se {
            let rs = reader.decode_huff(ac_table)?;
            let r = (rs >> 4) as usize;
            let s = rs & 0x0F;
            let mut new_val = 0i32;
            if s == 0 {
                if r < 15 {
                    *eob_run = 1usize << r;
                    if r > 0 {
                        *eob_run += reader.read_bits(r as u8)? as usize;
                    }
                    break;
                }
            } else if s == 1 {
                new_val = if reader.read_bit()? != 0 { p1 } else { m1 };
            } else {
                return Err("Invalid non-unit AC amplitude in JPEG progressive refinement".into());
            }

            let mut zeros_left = r;
            while k <= se {
                let c = &mut block[JPEG_ZIGZAG[k]];
                if *c != 0 {
                    refine_nonzero_coeff(reader, c, p1)?;
                } else if zeros_left > 0 {
                    zeros_left -= 1;
                } else {
                    *c = new_val;
                    k += 1;
                    break;
                }
                k += 1;
            }
        }
    }

    if *eob_run > 0 {
        while k <= se {
            let c = &mut block[JPEG_ZIGZAG[k]];
            if *c != 0 {
                refine_nonzero_coeff(reader, c, p1)?;
            }
            k += 1;
        }
        *eob_run -= 1;
    }
    Ok(())
}

fn idct_8x8(coeffs: &[i32; 64], quant: &[f64; 64], cos: &[[f64; 8]; 8], out: &mut [f64; 64]) {
    let mut deq = [0.0f64; 64];
    for i in 0..64 {
        deq[i] = (coeffs[i] as f64) * quant[i];
    }
    // tmp = C^T * deq, out = tmp * C + 128
    let mut tmp = [0.0f64; 64];
    for y in 0..8 {
        for v in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                sum += cos[u][y] * deq[u * 8 + v];
            }
            tmp[y * 8 + v] = sum;
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                sum += tmp[y * 8 + v] * cos[v][x];
            }
            out[y * 8 + x] = (sum + 128.0).clamp(0.0, 255.0);
        }
    }
}

fn jpeg_cosine_basis() -> [[f64; 8]; 8] {
    let mut cos = [[0.0f64; 8]; 8];
    for u in 0..8 {
        let alpha = if u == 0 { (1.0f64 / 8.0).sqrt() } else { 0.5 };
        for x in 0..8 {
            cos[u][x] =
                alpha * (((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI) / 16.0).cos();
        }
    }
    cos
}

pub(super) fn decode_jpeg(path: &Path, bytes: &[u8]) -> R<Frame> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return Err(format!(
            "The JPEG at {} lacks a valid SOI marker",
            path.display()
        ));
    }

    let mut quant: [Option<[f64; 64]>; 4] = [None, None, None, None];
    let mut dc_huff: [Option<JpegHuffTable>; 4] = [
        Some(JpegHuffTable::from_spec(
            &JPEG_DC_LUM_BITS,
            &JPEG_DC_LUM_VALS,
        )?),
        Some(JpegHuffTable::from_spec(
            &JPEG_DC_CHR_BITS,
            &JPEG_DC_CHR_VALS,
        )?),
        None,
        None,
    ];
    let mut ac_huff: [Option<JpegHuffTable>; 4] = [
        Some(JpegHuffTable::from_spec(
            &JPEG_AC_LUM_BITS,
            &JPEG_AC_LUM_VALS,
        )?),
        Some(JpegHuffTable::from_spec(
            &JPEG_AC_CHR_BITS,
            &JPEG_AC_CHR_VALS,
        )?),
        None,
        None,
    ];
    let mut restart_interval = 0usize;
    let mut adobe_transform: Option<u8> = None;
    let mut seen_jfif = false;
    let mut progressive = false;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut max_h = 1usize;
    let mut max_v = 1usize;
    let mut mcu_w = 0usize;
    let mut mcu_h = 0usize;
    let mut components: Vec<JpegComponent> = Vec::new();
    let mut seen_sof = false;
    let mut seen_sos = false;
    let mut seen_eoi = false;
    let mut _budget_lease = None;

    let mut pos = 2usize;
    while pos < bytes.len() {
        if bytes[pos] != 0xFF {
            return Err(format!(
                "Invalid JPEG marker sync at byte {pos} in {}",
                path.display()
            ));
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0xD9 {
            seen_eoi = true;
            break;
        }
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        if pos + 2 > bytes.len() {
            return Err(format!(
                "Truncated JPEG segment length in {}",
                path.display()
            ));
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            return Err(format!("Invalid JPEG segment length in {}", path.display()));
        }
        let seg = &bytes[pos + 2..pos + seg_len];
        let seg_end = pos + seg_len;

        match marker {
            0xE0 => {
                if seg.len() >= 5 && &seg[0..5] == b"JFIF\0" {
                    seen_jfif = true;
                }
            }
            0xEE => {
                if seg.len() >= 12 && &seg[0..5] == b"Adobe" {
                    adobe_transform = Some(seg[11]);
                }
            }
            0xDB => {
                let mut at = 0usize;
                while at < seg.len() {
                    let info = seg[at];
                    at += 1;
                    let pq = info >> 4;
                    let tq = (info & 0x0F) as usize;
                    if tq >= 4 || pq > 1 {
                        return Err("Invalid JPEG DQT table header".into());
                    }
                    let mut table = [1.0f64; 64];
                    if pq == 0 {
                        if at + 64 > seg.len() {
                            return Err("Truncated 8-bit JPEG DQT".into());
                        }
                        for zz in 0..64 {
                            table[JPEG_ZIGZAG[zz]] = f64::from(seg[at + zz]);
                        }
                        at += 64;
                    } else {
                        if at + 128 > seg.len() {
                            return Err("Truncated 16-bit JPEG DQT".into());
                        }
                        for zz in 0..64 {
                            let val = u16::from_be_bytes([seg[at + zz * 2], seg[at + zz * 2 + 1]]);
                            table[JPEG_ZIGZAG[zz]] = f64::from(val);
                        }
                        at += 128;
                    }
                    quant[tq] = Some(table);
                }
            }
            0xC4 => {
                let mut at = 0usize;
                while at < seg.len() {
                    if at + 17 > seg.len() {
                        return Err("Truncated JPEG DHT header".into());
                    }
                    let info = seg[at];
                    let tc = info >> 4;
                    let th = (info & 0x0F) as usize;
                    if tc > 1 || th >= 4 {
                        return Err("Invalid JPEG DHT table class or id".into());
                    }
                    let bits: [u8; 16] = seg[at + 1..at + 17]
                        .try_into()
                        .map_err(|_| "Truncated JPEG DHT bit counts")?;
                    at += 17;
                    let count: usize = bits.iter().map(|&b| b as usize).sum();
                    if count > 256 || at + count > seg.len() {
                        return Err("Truncated JPEG DHT symbol table".into());
                    }
                    let tbl = JpegHuffTable::from_spec(&bits, &seg[at..at + count])?;
                    at += count;
                    if tc == 0 {
                        dc_huff[th] = Some(tbl);
                    } else {
                        ac_huff[th] = Some(tbl);
                    }
                }
            }
            0xDD => {
                if seg.len() != 2 {
                    return Err("Invalid JPEG DRI segment".into());
                }
                restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
            }
            0xC0 | 0xC1 | 0xC2 => {
                if seen_sof || seg.len() < 6 {
                    return Err("Invalid or duplicate JPEG SOF marker".into());
                }
                progressive = marker == 0xC2;
                let precision = seg[0];
                if precision != 8 {
                    return Err(format!("Unsupported JPEG sample precision {precision}"));
                }
                height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                let nf = seg[5] as usize;
                if width == 0 || height == 0 || !matches!(nf, 1 | 3) || seg.len() != 6 + nf * 3 {
                    return Err(format!(
                        "Unsupported JPEG geometry or component count ({nf}) in {}",
                        path.display()
                    ));
                }
                max_h = 1;
                max_v = 1;
                let mut specs = Vec::with_capacity(nf);
                for idx in 0..nf {
                    let cid = seg[6 + idx * 3];
                    let hv = seg[7 + idx * 3];
                    let q_id = seg[8 + idx * 3] as usize;
                    let h = (hv >> 4) as usize;
                    let v = (hv & 0x0F) as usize;
                    if h == 0 || h > 4 || v == 0 || v > 4 || q_id >= 4 {
                        return Err("Invalid JPEG component sampling factor".into());
                    }
                    max_h = max_h.max(h);
                    max_v = max_v.max(v);
                    specs.push((cid, h, v, q_id));
                }
                mcu_w = (width + max_h * 8 - 1) / (max_h * 8);
                mcu_h = (height + max_v * 8 - 1) / (max_v * 8);

                let mut coeff_bytes = 0u64;
                for &(_, h, v, _) in &specs {
                    let bw = mcu_w * h;
                    let bh = mcu_h * v;
                    let blocks = bw.checked_mul(bh).ok_or("JPEG block grid overflow")?;
                    coeff_bytes =
                        coeff_bytes.saturating_add((blocks as u64).saturating_mul(64 * 4 + 64 * 8));
                }
                let pixels = width.checked_mul(height).ok_or("JPEG geometry overflow")?;
                _budget_lease = Some(reserve_budget(
                    frame_bytes_for(pixels)?.saturating_add(coeff_bytes),
                )?);

                for (cid, h, v, q_id) in specs {
                    let bw = mcu_w * h;
                    let bh = mcu_h * v;
                    components.push(JpegComponent {
                        id: cid,
                        h_samp: h,
                        v_samp: v,
                        q_id,
                        blocks_w: bw,
                        blocks_h: bh,
                        coeffs: try_zeroed_vec(bw * bh, [0i32; 64], "JPEG DCT blocks")?,
                        plane: Vec::new(),
                    });
                }
                seen_sof = true;
            }
            0xC3 | 0xC5..=0xCF => {
                return Err(format!(
                    "Unsupported JPEG SOF mode 0xFF{marker:02X} in {}",
                    path.display()
                ));
            }
            0xDA => {
                if !seen_sof || seg.is_empty() {
                    return Err("JPEG SOS encountered before SOF".into());
                }
                let ns = seg[0] as usize;
                if ns == 0 || ns > components.len() || seg.len() != 1 + 2 * ns + 3 {
                    return Err("Invalid JPEG SOS header".into());
                }
                let mut scan_comps = Vec::with_capacity(ns);
                for idx in 0..ns {
                    let cs = seg[1 + idx * 2];
                    let td_ta = seg[2 + idx * 2];
                    let td = (td_ta >> 4) as usize;
                    let ta = (td_ta & 0x0F) as usize;
                    if td >= 4 || ta >= 4 {
                        return Err("Invalid JPEG SOS Huffman table selector".into());
                    }
                    let c_idx = components
                        .iter()
                        .position(|c| c.id == cs)
                        .ok_or("JPEG SOS references unknown component")?;
                    scan_comps.push((c_idx, td, ta));
                }
                let ss = seg[1 + 2 * ns] as usize;
                let se = seg[2 + 2 * ns] as usize;
                let ah_al = seg[3 + 2 * ns];
                let ah = ah_al >> 4;
                let al = ah_al & 0x0F;
                if se >= 64
                    || ss > se
                    || (!progressive && (ss != 0 || se != 63 || ah != 0 || al != 0))
                {
                    return Err("Invalid JPEG spectral selection parameters".into());
                }

                let mut reader = JpegScanReader::new(bytes, seg_end);
                let mut prev_dc = [0i32; 4];
                let mut eob_run = 0usize;
                let mut mcu_counter = 0usize;

                if ns == 1 {
                    // Non-interleaved single-component scan: raster block order across actual data units.
                    let (c_idx, td, ta) = scan_comps[0];
                    let comp = &mut components[c_idx];
                    let comp_px_w = (width * comp.h_samp + max_h - 1) / max_h;
                    let comp_px_h = (height * comp.v_samp + max_v - 1) / max_v;
                    let active_bw = (comp_px_w + 7) / 8;
                    let active_bh = (comp_px_h + 7) / 8;
                    let total_units = active_bw * active_bh;
                    let mut unit_idx = 0usize;
                    for by in 0..active_bh {
                        for bx in 0..active_bw {
                            if restart_interval > 0
                                && unit_idx > 0
                                && unit_idx % restart_interval == 0
                            {
                                reader.consume_restart()?;
                                prev_dc = [0; 4];
                                eob_run = 0;
                            }
                            let block = &mut comp.coeffs[by * comp.blocks_w + bx];
                            if !progressive {
                                let dc_t = dc_huff[td]
                                    .as_ref()
                                    .ok_or("Missing JPEG DC Huffman table")?;
                                let ac_t = ac_huff[ta]
                                    .as_ref()
                                    .ok_or("Missing JPEG AC Huffman table")?;
                                decode_sequential_block(
                                    &mut reader,
                                    dc_t,
                                    ac_t,
                                    &mut prev_dc[c_idx],
                                    block,
                                )?;
                            } else if ss == 0 {
                                if ah == 0 {
                                    let dc_t = dc_huff[td]
                                        .as_ref()
                                        .ok_or("Missing JPEG DC Huffman table")?;
                                    let s = reader.decode_huff(dc_t)?;
                                    if s > 11 {
                                        return Err("Invalid JPEG DC category".into());
                                    }
                                    let diff = reader.receive_extend(s)?;
                                    prev_dc[c_idx] += diff;
                                    block[0] = prev_dc[c_idx] << al;
                                } else if reader.read_bit()? != 0 {
                                    block[0] |= 1i32 << al;
                                }
                            } else if ah == 0 {
                                let ac_t = ac_huff[ta]
                                    .as_ref()
                                    .ok_or("Missing JPEG AC Huffman table")?;
                                if eob_run > 0 {
                                    eob_run -= 1;
                                } else {
                                    let mut k = ss;
                                    while k <= se {
                                        let rs = reader.decode_huff(ac_t)?;
                                        let r = (rs >> 4) as usize;
                                        let s = rs & 0x0F;
                                        if s == 0 {
                                            if r == 15 {
                                                k += 16;
                                                continue;
                                            }
                                            eob_run = 1usize << r;
                                            if r > 0 {
                                                eob_run += reader.read_bits(r as u8)? as usize;
                                            }
                                            eob_run -= 1;
                                            break;
                                        }
                                        k += r;
                                        if k > se {
                                            return Err(
                                                "JPEG progressive AC run exceeds band".into()
                                            );
                                        }
                                        if s > 10 {
                                            return Err("Invalid JPEG AC category".into());
                                        }
                                        block[JPEG_ZIGZAG[k]] = reader.receive_extend(s)? << al;
                                        k += 1;
                                    }
                                }
                            } else {
                                let ac_t = ac_huff[ta]
                                    .as_ref()
                                    .ok_or("Missing JPEG AC Huffman table")?;
                                decode_progressive_ac_refine_block(
                                    &mut reader,
                                    ac_t,
                                    block,
                                    ss,
                                    se,
                                    al,
                                    &mut eob_run,
                                )?;
                            }
                            unit_idx += 1;
                            let _ = total_units;
                        }
                    }
                } else {
                    // MCU-interleaved scan (sequential or progressive DC).
                    for my in 0..mcu_h {
                        for mx in 0..mcu_w {
                            if restart_interval > 0
                                && mcu_counter > 0
                                && mcu_counter % restart_interval == 0
                            {
                                reader.consume_restart()?;
                                prev_dc = [0; 4];
                            }
                            for &(c_idx, td, ta) in &scan_comps {
                                let comp = &mut components[c_idx];
                                for vy in 0..comp.v_samp {
                                    for hx in 0..comp.h_samp {
                                        let bx = mx * comp.h_samp + hx;
                                        let by = my * comp.v_samp + vy;
                                        let block = &mut comp.coeffs[by * comp.blocks_w + bx];
                                        if !progressive {
                                            let dc_t = dc_huff[td]
                                                .as_ref()
                                                .ok_or("Missing JPEG DC Huffman table")?;
                                            let ac_t = ac_huff[ta]
                                                .as_ref()
                                                .ok_or("Missing JPEG AC Huffman table")?;
                                            decode_sequential_block(
                                                &mut reader,
                                                dc_t,
                                                ac_t,
                                                &mut prev_dc[c_idx],
                                                block,
                                            )?;
                                        } else if ss == 0 && ah == 0 {
                                            let dc_t = dc_huff[td]
                                                .as_ref()
                                                .ok_or("Missing JPEG DC Huffman table")?;
                                            let s = reader.decode_huff(dc_t)?;
                                            if s > 11 {
                                                return Err("Invalid JPEG DC category".into());
                                            }
                                            let diff = reader.receive_extend(s)?;
                                            prev_dc[c_idx] += diff;
                                            block[0] = prev_dc[c_idx] << al;
                                        } else if ss == 0 {
                                            if reader.read_bit()? != 0 {
                                                block[0] |= 1i32 << al;
                                            }
                                        } else {
                                            return Err(
                                                "Invalid interleaved AC scan in progressive JPEG"
                                                    .into(),
                                            );
                                        }
                                    }
                                }
                            }
                            mcu_counter += 1;
                        }
                    }
                }
                seen_sos = true;
                pos = reader.finish_scan_pos();
                continue;
            }
            _ => {}
        }
        pos = seg_end;
    }

    if !seen_sof || !seen_sos || !seen_eoi {
        return Err(format!(
            "Incomplete JPEG stream (missing SOF, SOS, or EOI) in {}",
            path.display()
        ));
    }

    let cos = jpeg_cosine_basis();
    for comp in &mut components {
        let q = quant[comp.q_id]
            .as_ref()
            .ok_or("JPEG component references missing DQT table")?;
        let pw = comp.blocks_w * 8;
        let ph = comp.blocks_h * 8;
        comp.plane = try_zeroed_vec(pw * ph, 0.0f64, "JPEG spatial plane")?;
        let mut spatial = [0.0f64; 64];
        for by in 0..comp.blocks_h {
            for bx in 0..comp.blocks_w {
                idct_8x8(&comp.coeffs[by * comp.blocks_w + bx], q, &cos, &mut spatial);
                for dy in 0..8 {
                    let dst_row = (by * 8 + dy) * pw + bx * 8;
                    comp.plane[dst_row..dst_row + 8].copy_from_slice(&spatial[dy * 8..dy * 8 + 8]);
                }
            }
        }
    }

    let pixels = width * height;
    let mut red = try_zeroed_vec(pixels, 0u8, "JPEG red plane")?;
    let mut green = try_zeroed_vec(pixels, 0u8, "JPEG green plane")?;
    let mut blue = try_zeroed_vec(pixels, 0u8, "JPEG blue plane")?;

    if components.len() == 1 {
        let pw = components[0].blocks_w * 8;
        for y in 0..height {
            for x in 0..width {
                let lum = components[0].plane[y * pw + x].round().clamp(0.0, 255.0) as u8;
                let idx = y * width + x;
                red[idx] = lum;
                green[idx] = lum;
                blue[idx] = lum;
            }
        }
    } else {
        let is_rgb = !seen_jfif
            && (adobe_transform == Some(0)
                || (components[0].id == b'R'
                    && components[1].id == b'G'
                    && components[2].id == b'B'));
        let sample_comp = |comp: &JpegComponent, x: usize, y: usize| -> f64 {
            let pw = comp.blocks_w * 8;
            if comp.h_samp == max_h && comp.v_samp == max_v {
                return comp.plane[y * pw + x];
            }
            let comp_w = ((width * comp.h_samp + max_h - 1) / max_h).max(1);
            let comp_h = ((height * comp.v_samp + max_v - 1) / max_v).max(1);
            let fx = ((x as f64 + 0.5) * (comp.h_samp as f64) / (max_h as f64) - 0.5)
                .clamp(0.0, (comp_w - 1) as f64);
            let fy = ((y as f64 + 0.5) * (comp.v_samp as f64) / (max_v as f64) - 0.5)
                .clamp(0.0, (comp_h - 1) as f64);
            let x0 = fx.floor() as usize;
            let y0 = fy.floor() as usize;
            let x1 = (x0 + 1).min(comp_w - 1);
            let y1 = (y0 + 1).min(comp_h - 1);
            let tx = fx - x0 as f64;
            let ty = fy - y0 as f64;
            let p00 = comp.plane[y0 * pw + x0];
            let p10 = comp.plane[y0 * pw + x1];
            let p01 = comp.plane[y1 * pw + x0];
            let p11 = comp.plane[y1 * pw + x1];
            (p00 * (1.0 - tx) + p10 * tx) * (1.0 - ty) + (p01 * (1.0 - tx) + p11 * tx) * ty
        };

        for y in 0..height {
            for x in 0..width {
                let c0 = sample_comp(&components[0], x, y);
                let c1 = sample_comp(&components[1], x, y);
                let c2 = sample_comp(&components[2], x, y);
                let (r, g, b) = if is_rgb {
                    (c0, c1, c2)
                } else {
                    let cb = c1 - 128.0;
                    let cr = c2 - 128.0;
                    (
                        c0 + 1.402 * cr,
                        c0 - 0.344_136 * cb - 0.714_136 * cr,
                        c0 + 1.772 * cb,
                    )
                };
                let idx = y * width + x;
                red[idx] = r.round().clamp(0.0, 255.0) as u8;
                green[idx] = g.round().clamp(0.0, 255.0) as u8;
                blue[idx] = b.round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    Frame::from_eight_bit(width, height, &red, &green, &blue)
}

fn decode_sequential_block(
    reader: &mut JpegScanReader<'_>,
    dc_table: &JpegHuffTable,
    ac_table: &JpegHuffTable,
    prev_dc: &mut i32,
    block: &mut [i32; 64],
) -> R<()> {
    let s = reader.decode_huff(dc_table)?;
    if s > 11 {
        return Err("Invalid JPEG DC category".into());
    }
    let diff = reader.receive_extend(s)?;
    *prev_dc += diff;
    block[0] = *prev_dc;

    let mut k = 1usize;
    while k < 64 {
        let rs = reader.decode_huff(ac_table)?;
        let r = (rs >> 4) as usize;
        let s = rs & 0x0F;
        if s == 0 {
            if r == 15 {
                k += 16;
                continue;
            }
            break;
        }
        k += r;
        if k >= 64 {
            return Err("JPEG AC zero run overflows 8x8 block".into());
        }
        if s > 10 {
            return Err("Invalid JPEG AC category".into());
        }
        block[JPEG_ZIGZAG[k]] = reader.receive_extend(s)?;
        k += 1;
    }
    Ok(())
}

fn build_jpeg_encode_codes(bits: &[u8; 16], vals: &[u8]) -> [(u16, u8); 256] {
    let mut table = [(0u16, 0u8); 256];
    let mut code = 0u16;
    let mut idx = 0usize;
    for (i, &count) in bits.iter().enumerate() {
        let len = (i + 1) as u8;
        for _ in 0..count {
            table[vals[idx] as usize] = (code, len);
            code += 1;
            idx += 1;
        }
        code <<= 1;
    }
    table
}

fn scaled_quant_zigzag(base: &[u8; 64], quality: u32) -> [u8; 64] {
    let scale = if quality < 50 {
        5000 / quality.max(1)
    } else {
        200 - quality.min(100) * 2
    };
    let mut out = [1u8; 64];
    for (zz, &nat) in JPEG_ZIGZAG.iter().enumerate() {
        out[zz] = ((u32::from(base[nat]) * scale + 50) / 100).clamp(1, 255) as u8;
    }
    out
}

struct JpegBitWriter {
    bytes: Vec<u8>,
    bit_buf: u32,
    bit_len: u8,
}

impl JpegBitWriter {
    fn new(cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap),
            bit_buf: 0,
            bit_len: 0,
        }
    }

    fn write_bits(&mut self, code: u16, len: u8) {
        if len == 0 {
            return;
        }
        self.bit_buf = (self.bit_buf << len) | (u32::from(code) & ((1u32 << len) - 1));
        self.bit_len += len;
        while self.bit_len >= 8 {
            self.bit_len -= 8;
            let byte = ((self.bit_buf >> self.bit_len) & 0xFF) as u8;
            self.bytes.push(byte);
            if byte == 0xFF {
                self.bytes.push(0x00);
            }
        }
    }

    fn flush_ones(&mut self) {
        if self.bit_len > 0 {
            let pad = 8 - self.bit_len;
            self.write_bits((1u16 << pad) - 1, pad);
        }
    }
}

fn jpeg_category_bits(value: i32) -> (u8, u16) {
    if value == 0 {
        return (0, 0);
    }
    let abs = value.unsigned_abs();
    let cat = (32 - abs.leading_zeros()) as u8;
    let bits = if value > 0 {
        value as u16
    } else {
        ((1i32 << cat) - 1 + value) as u16
    };
    (cat, bits)
}

fn encode_jpeg_block(
    block: &[f64; 64],
    cos: &[[f64; 8]; 8],
    quant_zz: &[u8; 64],
    dc_table: &[(u16, u8); 256],
    ac_table: &[(u16, u8); 256],
    prev_dc: &mut i32,
    writer: &mut JpegBitWriter,
) {
    let mut tmp = [0.0f64; 64];
    for r in 0..8 {
        for c in 0..8 {
            let mut sum = 0.0;
            for k in 0..8 {
                sum += cos[r][k] * block[k * 8 + c];
            }
            tmp[r * 8 + c] = sum;
        }
    }
    let mut zz_q = [0i32; 64];
    for (zz, &nat) in JPEG_ZIGZAG.iter().enumerate() {
        let r = nat / 8;
        let c = nat % 8;
        let mut sum = 0.0;
        for k in 0..8 {
            sum += tmp[r * 8 + k] * cos[c][k];
        }
        zz_q[zz] = (sum / f64::from(quant_zz[zz])).round() as i32;
    }

    let dc_diff = zz_q[0] - *prev_dc;
    *prev_dc = zz_q[0];
    let (dc_cat, dc_bits) = jpeg_category_bits(dc_diff);
    let (dc_code, dc_len) = dc_table[dc_cat as usize];
    writer.write_bits(dc_code, dc_len);
    writer.write_bits(dc_bits, dc_cat);

    let mut run = 0u8;
    for &ac in &zz_q[1..] {
        if ac == 0 {
            run += 1;
        } else {
            while run >= 16 {
                let (zrl_code, zrl_len) = ac_table[0xF0];
                writer.write_bits(zrl_code, zrl_len);
                run -= 16;
            }
            let (cat, bits) = jpeg_category_bits(ac);
            let sym = ((run << 4) | cat) as usize;
            let (code, len) = ac_table[sym];
            writer.write_bits(code, len);
            writer.write_bits(bits, cat);
            run = 0;
        }
    }
    if run > 0 {
        let (eob_code, eob_len) = ac_table[0x00];
        writer.write_bits(eob_code, eob_len);
    }
}

pub(super) fn encode_jpeg(frame: &Frame) -> R<Vec<u8>> {
    let w = u16::try_from(frame.width)
        .map_err(|_| "JPEG width exceeds 16-bit baseline SOF0 limit")? as usize;
    let h = u16::try_from(frame.height)
        .map_err(|_| "JPEG height exceeds 16-bit baseline SOF0 limit")? as usize;
    let (red, green, blue) = frame.to_eight_bit();
    let q_lum = scaled_quant_zigzag(&JPEG_STD_LUM_QUANT, 92);
    let q_chr = scaled_quant_zigzag(&JPEG_STD_CHR_QUANT, 92);
    let dc_lum = build_jpeg_encode_codes(&JPEG_DC_LUM_BITS, &JPEG_DC_LUM_VALS);
    let dc_chr = build_jpeg_encode_codes(&JPEG_DC_CHR_BITS, &JPEG_DC_CHR_VALS);
    let ac_lum = build_jpeg_encode_codes(&JPEG_AC_LUM_BITS, &JPEG_AC_LUM_VALS);
    let ac_chr = build_jpeg_encode_codes(&JPEG_AC_CHR_BITS, &JPEG_AC_CHR_VALS);
    let cos = jpeg_cosine_basis();

    let mut out = Vec::with_capacity((w * h).max(1024));
    out.extend_from_slice(&[0xFF, 0xD8]);
    out.extend_from_slice(&[
        0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00,
        0x01, 0x00, 0x00,
    ]);
    for (id, table) in [(0u8, &q_lum), (1u8, &q_chr)] {
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, id]);
        out.extend_from_slice(table);
    }
    out.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x11, 0x08]);
    out.extend_from_slice(&(h as u16).to_be_bytes());
    out.extend_from_slice(&(w as u16).to_be_bytes());
    out.extend_from_slice(&[3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1]);
    for (info, bits, vals) in [
        (0x00u8, &JPEG_DC_LUM_BITS, JPEG_DC_LUM_VALS.as_slice()),
        (0x10u8, &JPEG_AC_LUM_BITS, JPEG_AC_LUM_VALS.as_slice()),
        (0x01u8, &JPEG_DC_CHR_BITS, JPEG_DC_CHR_VALS.as_slice()),
        (0x11u8, &JPEG_AC_CHR_BITS, JPEG_AC_CHR_VALS.as_slice()),
    ] {
        let len = (2 + 1 + 16 + vals.len()) as u16;
        out.extend_from_slice(&[0xFF, 0xC4]);
        out.extend_from_slice(&len.to_be_bytes());
        out.push(info);
        out.extend_from_slice(bits);
        out.extend_from_slice(vals);
    }
    out.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x0C, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00,
    ]);

    let mut writer = JpegBitWriter::new(w * h);
    let mut prev_y = 0i32;
    let mut prev_cb = 0i32;
    let mut prev_cr = 0i32;
    let mut by = [0.0f64; 64];
    let mut bcb = [0.0f64; 64];
    let mut bcr = [0.0f64; 64];

    for mcu_y in (0..h).step_by(8) {
        for mcu_x in (0..w).step_by(8) {
            for dy in 0..8 {
                let sy = (mcu_y + dy).min(h - 1);
                for dx in 0..8 {
                    let sx = (mcu_x + dx).min(w - 1);
                    let idx_px = sy * w + sx;
                    let r = f64::from(red[idx_px]);
                    let g = f64::from(green[idx_px]);
                    let b = f64::from(blue[idx_px]);
                    let slot = dy * 8 + dx;
                    by[slot] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0;
                    bcb[slot] = -0.168_736 * r - 0.331_264 * g + 0.5 * b;
                    bcr[slot] = 0.5 * r - 0.418_688 * g - 0.081_312 * b;
                }
            }
            encode_jpeg_block(
                &by,
                &cos,
                &q_lum,
                &dc_lum,
                &ac_lum,
                &mut prev_y,
                &mut writer,
            );
            encode_jpeg_block(
                &bcb,
                &cos,
                &q_chr,
                &dc_chr,
                &ac_chr,
                &mut prev_cb,
                &mut writer,
            );
            encode_jpeg_block(
                &bcr,
                &cos,
                &q_chr,
                &dc_chr,
                &ac_chr,
                &mut prev_cr,
                &mut writer,
            );
        }
    }
    writer.flush_ones();
    out.extend_from_slice(&writer.bytes);
    out.extend_from_slice(&[0xFF, 0xD9]);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Broadcast workstation scope image renderer
// ---------------------------------------------------------------------------

const BG_COLOR: [u8; 3] = [11, 15, 22];
const PANEL_BG: [u8; 3] = [15, 20, 29];
const BORDER_COLOR: [u8; 3] = [38, 49, 66];
const GRID_COLOR: [u8; 3] = [28, 36, 50];
const LEGAL_GRID_COLOR: [u8; 3] = [52, 68, 92];
const LABEL_COLOR: [u8; 3] = [138, 154, 178];

#[derive(Clone, Copy)]
struct ScopeRect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

struct ScopeCanvas {
    width: usize,
    height: usize,
    red: Vec<u8>,
    green: Vec<u8>,
    blue: Vec<u8>,
    _lease: BudgetLease,
}

impl ScopeCanvas {
    fn new(width: usize, height: usize) -> R<Self> {
        let pixels = width
            .checked_mul(height)
            .ok_or("Scope canvas dimensions overflow")?;
        let lease = reserve_budget((pixels as u64).saturating_mul(3))?;
        Ok(Self {
            width,
            height,
            red: try_zeroed_vec(pixels, BG_COLOR[0], "scope red canvas")?,
            green: try_zeroed_vec(pixels, BG_COLOR[1], "scope green canvas")?,
            blue: try_zeroed_vec(pixels, BG_COLOR[2], "scope blue canvas")?,
            _lease: lease,
        })
    }

    fn set(&mut self, x: usize, y: usize, rgb: [u8; 3]) {
        if x < self.width && y < self.height {
            let idx = y * self.width + x;
            self.red[idx] = rgb[0];
            self.green[idx] = rgb[1];
            self.blue[idx] = rgb[2];
        }
    }

    fn blend_add(&mut self, x: usize, y: usize, rgb: [u8; 3], weight: f64) {
        if x < self.width && y < self.height && weight > 0.0 {
            let idx = y * self.width + x;
            self.red[idx] = (f64::from(self.red[idx]) + f64::from(rgb[0]) * weight)
                .round()
                .clamp(0.0, 255.0) as u8;
            self.green[idx] = (f64::from(self.green[idx]) + f64::from(rgb[1]) * weight)
                .round()
                .clamp(0.0, 255.0) as u8;
            self.blue[idx] = (f64::from(self.blue[idx]) + f64::from(rgb[2]) * weight)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }

    fn fill_rect(&mut self, rect: ScopeRect, rgb: [u8; 3]) {
        let x_end = (rect.x + rect.w).min(self.width);
        let y_end = (rect.y + rect.h).min(self.height);
        for y in rect.y..y_end {
            for x in rect.x..x_end {
                self.set(x, y, rgb);
            }
        }
    }

    fn stroke_rect(&mut self, rect: ScopeRect, rgb: [u8; 3]) {
        if rect.w == 0 || rect.h == 0 {
            return;
        }
        let x1 = rect.x + rect.w - 1;
        let y1 = rect.y + rect.h - 1;
        for x in rect.x..=x1 {
            self.set(x, rect.y, rgb);
            self.set(x, y1, rgb);
        }
        for y in rect.y..=y1 {
            self.set(rect.x, y, rgb);
            self.set(x1, y, rgb);
        }
    }

    fn hline(&mut self, x0: usize, x1: usize, y: usize, rgb: [u8; 3]) {
        for x in x0..=x1.min(self.width.saturating_sub(1)) {
            self.set(x, y, rgb);
        }
    }

    fn vline(&mut self, x: usize, y0: usize, y1: usize, rgb: [u8; 3]) {
        for y in y0..=y1.min(self.height.saturating_sub(1)) {
            self.set(x, y, rgb);
        }
    }

    fn draw_text(&mut self, mut x: usize, y: usize, text: &str, rgb: [u8; 3]) {
        for ch in text.chars() {
            if let Some(glyph) = glyph_5x7(ch) {
                for (row, &bits) in glyph.iter().enumerate() {
                    for col in 0..5 {
                        if ((bits >> (4 - col)) & 1) != 0 {
                            self.set(x + col, y + row, rgb);
                        }
                    }
                }
            }
            x += 6;
        }
    }

    fn into_frame(self) -> R<Frame> {
        Frame::from_eight_bit(self.width, self.height, &self.red, &self.green, &self.blue)
    }
}

fn glyph_5x7(ch: char) -> Option<[u8; 7]> {
    Some(match ch.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x0E, 0x10, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x0E],
        _ => return None,
    })
}

fn draw_vertical_scale_graticule(canvas: &mut ScopeCanvas, plot: ScopeRect) {
    for (norm, color) in [
        (0.0, GRID_COLOR),
        (0.25, GRID_COLOR),
        (0.50, GRID_COLOR),
        (0.75, GRID_COLOR),
        (1.0, GRID_COLOR),
        (VIDEO_LOW, LEGAL_GRID_COLOR),
        (VIDEO_HIGH, LEGAL_GRID_COLOR),
    ] {
        let y = plot.y + ((1.0 - norm) * ((plot.h - 1) as f64)).round() as usize;
        canvas.hline(plot.x, plot.x + plot.w - 1, y, color);
    }
}

fn render_plane_density_into(
    canvas: &mut ScopeCanvas,
    plot: ScopeRect,
    plane: &[u16],
    src_w: usize,
    src_h: usize,
    traces: &[super::ColumnTrace],
    base_color: [u8; 3],
    highlight_excursions: bool,
) -> R<()> {
    let cells = plot.w * plot.h;
    let _density_lease = reserve_budget((cells as u64).saturating_mul(4))?;
    let mut density = try_zeroed_vec(cells, 0u32, "scope trace density")?;

    for sy in 0..src_h {
        let row_off = sy * src_w;
        for sx in 0..src_w {
            let sample = plane[row_off + sx];
            let py = (plot.h - 1) - ((sample as usize) * (plot.h - 1) / (PEAK as usize));
            let (x0, x1) = if src_w < plot.w {
                let start = sx * plot.w / src_w;
                let end = ((sx + 1) * plot.w / src_w).max(start + 1).min(plot.w);
                (start, end)
            } else {
                let px = (sx * plot.w / src_w).min(plot.w - 1);
                (px, px + 1)
            };
            for px in x0..x1 {
                density[py * plot.w + px] = density[py * plot.w + px].saturating_add(3);
                if py > 0 {
                    density[(py - 1) * plot.w + px] =
                        density[(py - 1) * plot.w + px].saturating_add(1);
                }
                if py + 1 < plot.h {
                    density[(py + 1) * plot.w + px] =
                        density[(py + 1) * plot.w + px].saturating_add(1);
                }
            }
        }
    }

    for trace in traces {
        let (x0, x1) = if src_w < plot.w {
            let start = trace.column * plot.w / src_w;
            let end = ((trace.column + 1) * plot.w / src_w)
                .max(start + 1)
                .min(plot.w);
            (start, end)
        } else {
            let px = (trace.column * plot.w / src_w).min(plot.w - 1);
            (px, px + 1)
        };
        let y_high = (plot.h - 1) - ((trace.high as usize) * (plot.h - 1) / (PEAK as usize));
        let y_low = (plot.h - 1) - ((trace.low as usize) * (plot.h - 1) / (PEAK as usize));
        let y_mean = (plot.h - 1)
            - ((trace.mean.round().clamp(0.0, PEAK as f64) as usize) * (plot.h - 1)
                / (PEAK as usize));
        for px in x0..x1 {
            for py in y_high..=y_low {
                if density[py * plot.w + px] == 0 {
                    density[py * plot.w + px] = 1;
                }
            }
            density[y_mean * plot.w + px] = density[y_mean * plot.w + px].saturating_add(2);
        }
    }

    let max_d = density.iter().copied().max().unwrap_or(1).max(1) as f64;
    let denom = (1.0 + max_d).ln().max(1e-9);
    for py in 0..plot.h {
        let norm_level = 1.0 - (py as f64 / (plot.h - 1).max(1) as f64);
        let excursion = highlight_excursions && (norm_level < VIDEO_LOW || norm_level > VIDEO_HIGH);
        let tint = if excursion {
            [255, 188, 72]
        } else {
            base_color
        };
        for px in 0..plot.w {
            let d = density[py * plot.w + px];
            if d == 0 {
                continue;
            }
            let intensity = ((1.0 + d as f64).ln() / denom).clamp(0.18, 1.0);
            let hot = ((intensity - 0.82) / 0.18).clamp(0.0, 1.0) * 0.45;
            let color = [
                (f64::from(tint[0]) * (1.0 - hot) + 255.0 * hot).round() as u8,
                (f64::from(tint[1]) * (1.0 - hot) + 255.0 * hot).round() as u8,
                (f64::from(tint[2]) * (1.0 - hot) + 255.0 * hot).round() as u8,
            ];
            canvas.blend_add(plot.x + px, plot.y + py, color, intensity * 0.92);
        }
    }
    Ok(())
}

fn draw_parade_panel(
    canvas: &mut ScopeCanvas,
    tile: ScopeRect,
    frame: &Frame,
    parade: &Parade,
) -> R<()> {
    canvas.fill_rect(tile, PANEL_BG);
    canvas.stroke_rect(tile, BORDER_COLOR);
    canvas.draw_text(tile.x + 12, tile.y + 8, "RGB PARADE", LABEL_COLOR);
    canvas.draw_text(tile.x + 8, tile.y + 22, "100", LABEL_COLOR);
    canvas.draw_text(tile.x + 14, tile.y + tile.h / 2, "50", LABEL_COLOR);
    canvas.draw_text(tile.x + 20, tile.y + tile.h - 18, "0", LABEL_COLOR);

    let left = tile.x + 34;
    let top = tile.y + 22;
    let avail_w = tile.w.saturating_sub(46);
    let plot_h = tile.h.saturating_sub(34).max(16);
    let gap = 8usize;
    let chan_w = avail_w.saturating_sub(gap * 2).max(12) / 3;

    let channels: [(&[u16], &ChannelParade, [u8; 3], &str); 3] = [
        (&frame.red, &parade.red, [255, 68, 68], "R"),
        (&frame.green, &parade.green, [64, 242, 102], "G"),
        (&frame.blue, &parade.blue, [76, 152, 255], "B"),
    ];
    for (idx, (plane, chan, color, tag)) in channels.iter().enumerate() {
        let sub = ScopeRect {
            x: left + idx * (chan_w + gap),
            y: top,
            w: chan_w,
            h: plot_h,
        };
        canvas.stroke_rect(sub, GRID_COLOR);
        draw_vertical_scale_graticule(canvas, sub);
        canvas.draw_text(sub.x + sub.w.saturating_sub(10), sub.y + 4, tag, *color);
        render_plane_density_into(
            canvas,
            sub,
            plane,
            frame.width,
            frame.height,
            &chan.traces,
            *color,
            false,
        )?;
    }
    Ok(())
}

fn draw_waveform_panel(
    canvas: &mut ScopeCanvas,
    tile: ScopeRect,
    frame: &Frame,
    waveform: &Waveform,
) -> R<()> {
    canvas.fill_rect(tile, PANEL_BG);
    canvas.stroke_rect(tile, BORDER_COLOR);
    canvas.draw_text(tile.x + 12, tile.y + 8, "LUMA WAVEFORM", LABEL_COLOR);
    let plot = ScopeRect {
        x: tile.x + 34,
        y: tile.y + 22,
        w: tile.w.saturating_sub(46).max(16),
        h: tile.h.saturating_sub(34).max(16),
    };
    if let Some(transfer @ (16 | 18)) = frame.transfer {
        let format_nits = |nits: f64| -> String {
            let rounded = nits.round() as u64;
            if rounded >= 1000 && rounded % 1000 == 0 {
                format!("{}K", rounded / 1000)
            } else {
                format!("{rounded}")
            }
        };
        let high = format_nits(super::display_nits(1.0, transfer));
        let mid = format_nits(super::display_nits(0.5, transfer));
        let draw_right = |canvas: &mut ScopeCanvas, y: usize, label: &str| {
            let width = label.len().saturating_mul(6).saturating_sub(1);
            let x = plot.x.saturating_sub(4 + width).max(tile.x + 4);
            canvas.draw_text(x, y, label, LABEL_COLOR);
        };
        draw_right(canvas, tile.y + 22, &high);
        draw_right(canvas, tile.y + tile.h / 2, &mid);
        draw_right(canvas, tile.y + tile.h - 18, "0");
        canvas.draw_text(
            tile.x + tile.w.saturating_sub(34),
            tile.y + 8,
            "NITS",
            LABEL_COLOR,
        );
    } else {
        canvas.draw_text(tile.x + 8, tile.y + 22, "100", LABEL_COLOR);
        canvas.draw_text(tile.x + 14, tile.y + tile.h / 2, "50", LABEL_COLOR);
        canvas.draw_text(tile.x + 20, tile.y + tile.h - 18, "0", LABEL_COLOR);
    }
    canvas.stroke_rect(plot, GRID_COLOR);
    draw_vertical_scale_graticule(canvas, plot);
    let luma = frame.luma();
    render_plane_density_into(
        canvas,
        plot,
        &luma,
        frame.width,
        frame.height,
        &waveform.traces,
        [82, 226, 255],
        true,
    )
}

fn draw_vectorscope_panel(
    canvas: &mut ScopeCanvas,
    tile: ScopeRect,
    frame: &Frame,
    vectorscope: &Vectorscope,
) -> R<()> {
    canvas.fill_rect(tile, PANEL_BG);
    canvas.stroke_rect(tile, BORDER_COLOR);
    canvas.draw_text(tile.x + 12, tile.y + 8, "VECTORSCOPE", LABEL_COLOR);

    let side = tile
        .w
        .saturating_sub(32)
        .min(tile.h.saturating_sub(34))
        .max(32);
    let plot = ScopeRect {
        x: tile.x + (tile.w - side) / 2,
        y: tile.y + 22 + (tile.h.saturating_sub(34) - side) / 2,
        w: side,
        h: side,
    };
    canvas.stroke_rect(plot, GRID_COLOR);

    let cx = plot.x + side / 2;
    let cy = plot.y + side / 2;
    let radius = (side / 2).saturating_sub(2) as f64;
    canvas.hline(plot.x, plot.x + side - 1, cy, GRID_COLOR);
    canvas.vline(cx, plot.y, plot.y + side - 1, GRID_COLOR);

    for ring_scale in [0.75, 1.0] {
        let r = radius * ring_scale;
        let steps = (side * 4).max(256);
        for step in 0..steps {
            let angle = (step as f64) * std::f64::consts::TAU / (steps as f64);
            let px = (cx as f64 + r * angle.cos()).round() as usize;
            let py = (cy as f64 + r * angle.sin()).round() as usize;
            canvas.set(
                px,
                py,
                if ring_scale >= 1.0 {
                    LEGAL_GRID_COLOR
                } else {
                    GRID_COLOR
                },
            );
        }
    }

    // Targets follow the same matrix coefficients used by the measured cells.
    for (sample, label, tint) in [
        ([PEAK, 0, 0], "R", [220, 82, 82]),
        ([PEAK, PEAK, 0], "Y", [215, 205, 80]),
        ([0, PEAK, 0], "G", [80, 215, 108]),
        ([0, PEAK, PEAK], "C", [80, 205, 225]),
        ([0, 0, PEAK], "B", [92, 145, 240]),
        ([PEAK, 0, PEAK], "M", [215, 96, 215]),
    ] {
        let [cb, cr] = difference_signals_with_weights(sample, frame.weights());
        let nx = ((cb + CHROMA_EDGE) / (2.0 * CHROMA_EDGE)).clamp(0.0, 1.0);
        let ny = (1.0 - (cr + CHROMA_EDGE) / (2.0 * CHROMA_EDGE)).clamp(0.0, 1.0);
        let tx = plot.x + (nx * (side - 1) as f64).round() as usize;
        let ty = plot.y + (ny * (side - 1) as f64).round() as usize;
        let bx = tx.saturating_sub(3).max(plot.x);
        let by = ty.saturating_sub(3).max(plot.y);
        canvas.stroke_rect(
            ScopeRect {
                x: bx,
                y: by,
                w: 7.min(plot.x + side - bx),
                h: 7.min(plot.y + side - by),
            },
            tint,
        );
        canvas.draw_text(
            (tx + 5).min(plot.x + side.saturating_sub(8)),
            ty.saturating_sub(3).max(plot.y),
            label,
            tint,
        );
    }

    let _density_lease = reserve_budget(((side * side) as u64).saturating_mul(4))?;
    let mut density = try_zeroed_vec(side * side, 0u32, "vectorscope plot density")?;

    // Map measured vectorscope grid cells onto the canvas so vectorscope_cells is directly rendered.
    let cells = vectorscope.cells.max(1);
    for bc in 0..cells {
        for rc in 0..cells {
            let held = vectorscope.counts[bc * cells + rc];
            if held == 0 {
                continue;
            }
            let x0 = bc * side / cells;
            let x1 = ((bc + 1) * side / cells).max(x0 + 1).min(side);
            let inv_r = cells - 1 - rc;
            let y0 = inv_r * side / cells;
            let y1 = ((inv_r + 1) * side / cells).max(y0 + 1).min(side);
            let add = (held.min(u64::from(u32::MAX / 4)) as u32).max(1);
            for py in y0..y1 {
                for px in x0..x1 {
                    density[py * side + px] = density[py * side + px].saturating_add(add);
                }
            }
        }
    }

    // Also plot exact per-sample chroma coordinates for crisp phosphor localization.
    for sy in 0..frame.height {
        for sx in 0..frame.width {
            let [cb, cr] = difference_signals_with_weights(frame.sample(sx, sy), frame.weights());
            let nx = ((cb + CHROMA_EDGE) / (2.0 * CHROMA_EDGE)).clamp(0.0, 1.0);
            let ny = (1.0 - (cr + CHROMA_EDGE) / (2.0 * CHROMA_EDGE)).clamp(0.0, 1.0);
            let px = (nx * (side - 1) as f64).round() as usize;
            let py = (ny * (side - 1) as f64).round() as usize;
            for dy in py.saturating_sub(1)..=(py + 1).min(side - 1) {
                for dx in px.saturating_sub(1)..=(px + 1).min(side - 1) {
                    let w = if dx == px && dy == py { 4 } else { 2 };
                    density[dy * side + dx] = density[dy * side + dx].saturating_add(w);
                }
            }
        }
    }

    let max_d = density.iter().copied().max().unwrap_or(1).max(1) as f64;
    let denom = (1.0 + max_d).ln().max(1e-9);
    for py in 0..side {
        let cr = (1.0 - py as f64 / (side - 1).max(1) as f64) * (2.0 * CHROMA_EDGE) - CHROMA_EDGE;
        for px in 0..side {
            let d = density[py * side + px];
            if d == 0 {
                continue;
            }
            let cb = (px as f64 / (side - 1).max(1) as f64) * (2.0 * CHROMA_EDGE) - CHROMA_EDGE;
            let r_f = (0.55 + 1.45 * cr).clamp(0.25, 1.0);
            let b_f = (0.55 + 1.45 * cb).clamp(0.25, 1.0);
            let g_f = (0.65 - 0.85 * cr - 0.35 * cb).clamp(0.25, 1.0);
            let intensity = ((1.0 + d as f64).ln() / denom).clamp(0.28, 1.0);
            let color = [
                (r_f * 245.0).round() as u8,
                (g_f * 245.0).round() as u8,
                (b_f * 255.0).round() as u8,
            ];
            canvas.blend_add(plot.x + px, plot.y + py, color, intensity * 0.92);
        }
    }
    Ok(())
}

fn draw_histogram_panel(canvas: &mut ScopeCanvas, tile: ScopeRect, histogram: &Histogram) -> R<()> {
    canvas.fill_rect(tile, PANEL_BG);
    canvas.stroke_rect(tile, BORDER_COLOR);
    canvas.draw_text(tile.x + 12, tile.y + 8, "HISTOGRAM", LABEL_COLOR);

    let plot = ScopeRect {
        x: tile.x + 16,
        y: tile.y + 22,
        w: tile.w.saturating_sub(32).max(16),
        h: tile.h.saturating_sub(36).max(16),
    };
    canvas.stroke_rect(plot, GRID_COLOR);

    for (norm, color) in [
        (0.25, GRID_COLOR),
        (0.50, GRID_COLOR),
        (0.75, GRID_COLOR),
        (VIDEO_LOW, LEGAL_GRID_COLOR),
        (VIDEO_HIGH, LEGAL_GRID_COLOR),
    ] {
        let vx = plot.x + (norm * (plot.w - 1) as f64).round() as usize;
        canvas.vline(vx, plot.y, plot.y + plot.h - 1, color);
    }
    for h_norm in [0.25, 0.50, 0.75] {
        let hy = plot.y + ((1.0 - h_norm) * (plot.h - 1) as f64).round() as usize;
        canvas.hline(plot.x, plot.x + plot.w - 1, hy, GRID_COLOR);
    }

    let bins = histogram.bins.max(1);
    let peak = histogram
        .red
        .iter()
        .chain(&histogram.green)
        .chain(&histogram.blue)
        .chain(&histogram.luma)
        .copied()
        .max()
        .unwrap_or(1)
        .max(1) as f64;

    let series: [(&[u64], [u8; 3], [u8; 3]); 4] = [
        (&histogram.luma, [56, 62, 74], [228, 236, 248]),
        (&histogram.red, [132, 24, 24], [255, 76, 76]),
        (&histogram.green, [22, 128, 42], [72, 248, 108]),
        (&histogram.blue, [26, 68, 146], [84, 162, 255]),
    ];

    for (counts, fill_rgb, line_rgb) in series {
        let mut prev_top: Option<usize> = None;
        for px in 0..plot.w {
            let b0 = px * bins / plot.w;
            let b1 = ((px + 1) * bins / plot.w).max(b0 + 1).min(bins);
            let bin_max = counts[b0..b1].iter().copied().max().unwrap_or(0);
            let bar_h = if bin_max == 0 {
                0usize
            } else {
                (((bin_max as f64 / peak).sqrt() * (plot.h - 2) as f64).round() as usize)
                    .clamp(2, plot.h - 1)
            };
            let top_y = plot.y + plot.h - 1 - bar_h;
            if bar_h > 0 {
                for py in top_y..plot.y + plot.h - 1 {
                    canvas.blend_add(plot.x + px, py, fill_rgb, 0.35);
                }
                canvas.set(plot.x + px, top_y, line_rgb);
                if top_y + 1 < plot.y + plot.h {
                    canvas.set(plot.x + px, top_y + 1, line_rgb);
                }
            }
            if let Some(prev) = prev_top {
                if bar_h > 0 || prev < plot.y + plot.h - 1 {
                    let y_lo = prev.min(top_y);
                    let y_hi = prev.max(top_y);
                    for py in y_lo..=y_hi {
                        canvas.blend_add(plot.x + px, py, line_rgb, 0.75);
                    }
                }
            }
            prev_top = Some(top_y);
        }
    }
    Ok(())
}

/// Renders the requested scopes (`[parade, waveform, vectorscope, histogram]`)
/// into a genuine 16-bit `Frame` ready for PNG or PPM export.
pub(super) fn render_scopes(
    frame: &Frame,
    wanted: [bool; 4],
    parade: Option<&Parade>,
    waveform: Option<&Waveform>,
    vectorscope: Option<&Vectorscope>,
    histogram: Option<&Histogram>,
) -> R<Frame> {
    let active_count = wanted.iter().filter(|&&flag| flag).count();
    if active_count > 1 {
        let (cw, ch) = (1024usize, 640usize);
        let mut canvas = ScopeCanvas::new(cw, ch)?;
        let tiles = [
            ScopeRect {
                x: 8,
                y: 8,
                w: 500,
                h: 308,
            },
            ScopeRect {
                x: 516,
                y: 8,
                w: 500,
                h: 308,
            },
            ScopeRect {
                x: 8,
                y: 324,
                w: 500,
                h: 308,
            },
            ScopeRect {
                x: 516,
                y: 324,
                w: 500,
                h: 308,
            },
        ];
        if let Some(p) = parade {
            draw_parade_panel(&mut canvas, tiles[0], frame, p)?;
        }
        if let Some(w) = waveform {
            draw_waveform_panel(&mut canvas, tiles[1], frame, w)?;
        }
        if let Some(v) = vectorscope {
            draw_vectorscope_panel(&mut canvas, tiles[2], frame, v)?;
        }
        if let Some(h) = histogram {
            draw_histogram_panel(&mut canvas, tiles[3], h)?;
        }
        let _ = unit(0);
        return canvas.into_frame();
    }

    if wanted[0] {
        let mut canvas = ScopeCanvas::new(768, 320)?;
        let tile = ScopeRect {
            x: 8,
            y: 8,
            w: 752,
            h: 304,
        };
        if let Some(p) = parade {
            draw_parade_panel(&mut canvas, tile, frame, p)?;
        }
        return canvas.into_frame();
    }
    if wanted[1] {
        let mut canvas = ScopeCanvas::new(768, 320)?;
        let tile = ScopeRect {
            x: 8,
            y: 8,
            w: 752,
            h: 304,
        };
        if let Some(w) = waveform {
            draw_waveform_panel(&mut canvas, tile, frame, w)?;
        }
        return canvas.into_frame();
    }
    if wanted[2] {
        let mut canvas = ScopeCanvas::new(512, 512)?;
        let tile = ScopeRect {
            x: 8,
            y: 8,
            w: 496,
            h: 496,
        };
        if let Some(v) = vectorscope {
            draw_vectorscope_panel(&mut canvas, tile, frame, v)?;
        }
        return canvas.into_frame();
    }
    let mut canvas = ScopeCanvas::new(768, 320)?;
    let tile = ScopeRect {
        x: 8,
        y: 8,
        w: 752,
        h: 304,
    };
    if let Some(h) = histogram {
        draw_histogram_panel(&mut canvas, tile, h)?;
    }
    canvas.into_frame()
}
