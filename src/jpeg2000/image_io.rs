//! Precision-preserving pure-Rust image I/O for JPEG 2000 workflows.
//!
//! Supports:
//! - PGM (`P5`): 1-component grayscale, 1..=16 bit precision.
//! - PPM (`P6`): 3-component RGB, 1..=16 bit precision.
//! - PAM (`P7`): arbitrary component counts (1, 2, 3, 4, N), alpha, 1..=16 bit precision.
//! - PNG: Grayscale (1/2/4/8/16-bit), Grayscale+Alpha (8/16-bit), RGB (8/16-bit),
//!   RGBA (8/16-bit), and Indexed-color (color type 3, 1/2/4/8-bit) including
//!   `PLTE` + `tRNS` palette transparency (metadata-free write via stored-zlib;
//!   full RFC 1951 inflate + scanline unfiltering on read).

use std::fs;
use std::path::Path;

use super::codestream::{ChannelRole, ColorSpace, Component, J2kImage};
use super::{reserve_decode_memory, try_alloc_zeroed};

/// Reads an image from disk (detecting J2K, JP2, PAM, PPM, PGM, or PNG by magic bytes).
pub fn read_image_file(path: &Path, workers: usize) -> Result<J2kImage, String> {
    read_image_file_with_options(path, workers, false)
}

/// Reads an image from disk while enforcing the active runtime memory policy
/// (or lifting software budget caps when `yolo` is true).
pub fn read_image_file_with_options(
    path: &Path,
    workers: usize,
    yolo: bool,
) -> Result<J2kImage, String> {
    let file_len = fs::metadata(path)
        .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
        .len();
    let _file_lease = reserve_decode_memory("jpeg2000.read_file", file_len, yolo)?;
    let bytes = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    read_image_bytes_with_options(&bytes, workers, yolo)
}

/// Reads an image from bytes (J2K, JP2, PAM, PPM, PGM, or PNG).
pub fn read_image_bytes(data: &[u8], workers: usize) -> Result<J2kImage, String> {
    read_image_bytes_with_options(data, workers, false)
}

/// Reads an image from bytes while enforcing the active runtime memory policy
/// (or lifting software budget caps when `yolo` is true).
pub fn read_image_bytes_with_options(
    data: &[u8],
    workers: usize,
    yolo: bool,
) -> Result<J2kImage, String> {
    if super::jp2::is_j2k_codestream(data) || super::jp2::is_jp2(data) {
        return super::jp2::decode_jp2_or_j2k_with_options(data, workers, yolo).map(|(img, _)| img);
    }
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        return decode_png_with_options(data, yolo);
    }
    if data.starts_with(b"P7") {
        return decode_pam_with_options(data, yolo);
    }
    if data.starts_with(b"P6") || data.starts_with(b"P5") {
        return decode_pnm_with_options(data, yolo);
    }
    Err("unsupported image format (expected J2K, JP2, PNG, PAM, PPM, or PGM)".into())
}

/// Writes a `J2kImage` to disk, choosing format by file extension (`.pam`, `.ppm`, `.pgm`, `.png`),
/// preserving bit depth up to 16-bit and alpha channels with zero provenance metadata.
pub fn write_image_file(path: &Path, image: &J2kImage) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create output directory: {e}"))?;
        }
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let bytes = match ext.as_str() {
        "png" => encode_png(image)?,
        "ppm" => encode_ppm(image)?,
        "pgm" => encode_pgm(image)?,
        "pam" => encode_pam(image)?,
        _ => {
            if image.components.len() == 1 {
                encode_pgm(image)?
            } else if image.components.len() == 3 {
                encode_ppm(image)?
            } else {
                encode_pam(image)?
            }
        }
    };
    fs::write(path, bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// Upsampling helper for subsampled components when exporting to raster formats
// ---------------------------------------------------------------------------

#[inline]
fn sample_at(comp: &Component, x: usize, y: usize) -> i64 {
    let cx = (x / comp.xrsiz).min(comp.width.saturating_sub(1));
    let cy = (y / comp.yrsiz).min(comp.height.saturating_sub(1));
    comp.samples[cy * comp.width + cx]
}

#[inline]
fn to_unsigned_u16(val: i64, bit_depth: u8, signed: bool) -> u16 {
    let bd = bit_depth.clamp(1, 38);
    let shifted = if signed {
        val.saturating_add(1i64 << (bd - 1))
    } else {
        val
    };
    let max_v = (1i64 << bd) - 1;
    let clamped = shifted.clamp(0, max_v) as u64;
    if bd <= 16 {
        clamped as u16
    } else {
        // Rescale >16-bit samples smoothly into 16-bit raster output without overflow.
        let max_u = max_v as u128;
        ((clamped as u128 * 65535u128 + (max_u / 2)) / max_u) as u16
    }
}

// ---------------------------------------------------------------------------
// PPM (P6) and PGM (P5)
// ---------------------------------------------------------------------------

fn skip_pnm_ws_and_comments(data: &[u8], pos: &mut usize) {
    while *pos < data.len() {
        let b = data[*pos];
        if b == b'#' {
            while *pos < data.len() && data[*pos] != b'\n' {
                *pos += 1;
            }
        } else if b.is_ascii_whitespace() {
            *pos += 1;
        } else {
            break;
        }
    }
}

fn read_pnm_token(data: &[u8], pos: &mut usize) -> Result<String, String> {
    skip_pnm_ws_and_comments(data, pos);
    let start = *pos;
    while *pos < data.len() && !data[*pos].is_ascii_whitespace() && data[*pos] != b'#' {
        *pos += 1;
    }
    if *pos == start {
        return Err("unexpected end of PNM header".into());
    }
    Ok(String::from_utf8_lossy(&data[start..*pos]).into_owned())
}

fn decode_pnm_with_options(data: &[u8], yolo: bool) -> Result<J2kImage, String> {
    let mut pos = 0usize;
    let magic = read_pnm_token(data, &mut pos)?;
    let nc = match magic.as_str() {
        "P5" => 1usize,
        "P6" => 3usize,
        _ => return Err(format!("unsupported PNM magic '{magic}'")),
    };
    let w: usize = read_pnm_token(data, &mut pos)?
        .parse()
        .map_err(|_| "invalid PNM width")?;
    let h: usize = read_pnm_token(data, &mut pos)?
        .parse()
        .map_err(|_| "invalid PNM height")?;
    let maxval: u32 = read_pnm_token(data, &mut pos)?
        .parse()
        .map_err(|_| "invalid PNM maxval")?;
    if w == 0 || h == 0 || maxval == 0 || maxval > 65535 {
        return Err("invalid PNM header parameters".into());
    }
    // Exactly one whitespace byte separates header from binary payload.
    if pos < data.len() && data[pos].is_ascii_whitespace() {
        pos += 1;
    }
    let bit_depth = (32 - maxval.leading_zeros()) as u8;
    let bytes_per_sample = if maxval > 255 { 2usize } else { 1usize };
    let pixels = w.checked_mul(h).ok_or("PNM dimensions overflow")?;
    let expected = pixels
        .checked_mul(nc)
        .and_then(|v| v.checked_mul(bytes_per_sample))
        .ok_or("PNM payload size overflow")?;
    if data.len().saturating_sub(pos) < expected {
        return Err(format!(
            "truncated PNM payload: need {expected} bytes, have {}",
            data.len().saturating_sub(pos)
        ));
    }
    let total_plane_bytes = (pixels as u64)
        .checked_mul(nc as u64)
        .and_then(|v| v.checked_mul(std::mem::size_of::<i64>() as u64))
        .ok_or("PNM decoded plane memory overflow")?;
    let _planes_lease = reserve_decode_memory("jpeg2000.pnm_decode", total_plane_bytes, yolo)?;

    let payload = &data[pos..pos + expected];
    let mut planes = Vec::with_capacity(nc);
    for _ in 0..nc {
        let mut p = Vec::new();
        p.try_reserve_exact(pixels)
            .map_err(|e| format!("cannot allocate PNM component plane: {e}"))?;
        p.resize(pixels, 0i64);
        planes.push(p);
    }
    for i in 0..pixels {
        for c in 0..nc {
            let off = (i * nc + c) * bytes_per_sample;
            let v = if bytes_per_sample == 1 {
                payload[off] as i64
            } else {
                u16::from_be_bytes([payload[off], payload[off + 1]]) as i64
            };
            planes[c][i] = v;
        }
    }
    let components = planes
        .into_iter()
        .enumerate()
        .map(|(i, samples)| Component {
            width: w,
            height: h,
            bit_depth,
            signed: false,
            xrsiz: 1,
            yrsiz: 1,
            role: ChannelRole::Color((i + 1) as u16),
            samples,
        })
        .collect();
    Ok(J2kImage {
        width: w,
        height: h,
        components,
        color_space: if nc == 1 {
            ColorSpace::Grayscale
        } else {
            ColorSpace::Srgb
        },
    })
}

pub fn encode_ppm(image: &J2kImage) -> Result<Vec<u8>, String> {
    if image.components.len() < 3 {
        return Err(
            "PPM requires at least 3 components (use PGM or PAM for grayscale/alpha)".into(),
        );
    }
    let bd = image.components[..3]
        .iter()
        .map(|c| c.bit_depth.min(16))
        .max()
        .unwrap_or(8);
    let maxval = (1u32 << bd) - 1;
    let two_bytes = maxval > 255;
    let mut out = format!("P6\n{} {}\n{}\n", image.width, image.height, maxval).into_bytes();
    out.reserve(image.width * image.height * 3 * if two_bytes { 2 } else { 1 });
    for y in 0..image.height {
        for x in 0..image.width {
            for c in 0..3 {
                let comp = &image.components[c];
                let v = to_unsigned_u16(sample_at(comp, x, y), comp.bit_depth, comp.signed);
                if two_bytes {
                    out.extend_from_slice(&v.to_be_bytes());
                } else {
                    out.push(v as u8);
                }
            }
        }
    }
    Ok(out)
}

pub fn encode_pgm(image: &J2kImage) -> Result<Vec<u8>, String> {
    if image.components.is_empty() {
        return Err("image has no components".into());
    }
    let comp = &image.components[0];
    let maxval = (1u32 << comp.bit_depth.min(16)) - 1;
    let two_bytes = maxval > 255;
    let mut out = format!("P5\n{} {}\n{}\n", image.width, image.height, maxval).into_bytes();
    out.reserve(image.width * image.height * if two_bytes { 2 } else { 1 });
    for y in 0..image.height {
        for x in 0..image.width {
            let v = to_unsigned_u16(sample_at(comp, x, y), comp.bit_depth, comp.signed);
            if two_bytes {
                out.extend_from_slice(&v.to_be_bytes());
            } else {
                out.push(v as u8);
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// PAM (P7): full multi-channel & high-bit-depth (up to 16-bit) with alpha
// ---------------------------------------------------------------------------

fn decode_pam_with_options(data: &[u8], yolo: bool) -> Result<J2kImage, String> {
    let mut pos = 0usize;
    let mut w = 0usize;
    let mut h = 0usize;
    let mut depth = 0usize;
    let mut maxval = 0u32;
    let mut tupltype = String::new();

    // Read line by line until ENDHDR
    let mut found_end = false;
    while pos < data.len() {
        let line_start = pos;
        while pos < data.len() && data[pos] != b'\n' {
            pos += 1;
        }
        let line = String::from_utf8_lossy(&data[line_start..pos])
            .trim()
            .to_owned();
        if pos < data.len() && data[pos] == b'\n' {
            pos += 1;
        }
        if line == "ENDHDR" {
            found_end = true;
            break;
        }
        if line.is_empty() || line.starts_with('#') || line == "P7" {
            continue;
        }
        let mut parts = line.splitn(2, char::is_whitespace);
        let key = parts.next().unwrap_or("");
        let rest = parts.next().unwrap_or("").trim();
        let val = rest.split_whitespace().next().unwrap_or("");
        match key {
            "WIDTH" => w = val.parse().map_err(|_| "invalid PAM WIDTH")?,
            "HEIGHT" => h = val.parse().map_err(|_| "invalid PAM HEIGHT")?,
            "DEPTH" => depth = val.parse().map_err(|_| "invalid PAM DEPTH")?,
            "MAXVAL" => maxval = val.parse().map_err(|_| "invalid PAM MAXVAL")?,
            "TUPLTYPE" => {
                if !rest.is_empty() {
                    if !tupltype.is_empty() {
                        tupltype.push(' ');
                    }
                    tupltype.push_str(rest);
                }
            }
            _ => {}
        }
    }
    if !found_end || w == 0 || h == 0 || depth == 0 || maxval == 0 || maxval > 65535 {
        return Err("invalid PAM header".into());
    }
    let bit_depth = (32 - maxval.leading_zeros()) as u8;
    let bps = if maxval > 255 { 2usize } else { 1usize };
    let pixels = w.checked_mul(h).ok_or("PAM dimensions overflow")?;
    let expected = pixels
        .checked_mul(depth)
        .and_then(|v| v.checked_mul(bps))
        .ok_or("PAM payload size overflow")?;
    if data.len().saturating_sub(pos) < expected {
        return Err("truncated PAM payload".into());
    }
    let total_plane_bytes = (pixels as u64)
        .checked_mul(depth as u64)
        .and_then(|v| v.checked_mul(std::mem::size_of::<i64>() as u64))
        .ok_or("PAM decoded plane memory overflow")?;
    let _planes_lease = reserve_decode_memory("jpeg2000.pam_decode", total_plane_bytes, yolo)?;

    let payload = &data[pos..pos + expected];
    let mut planes = Vec::with_capacity(depth);
    for _ in 0..depth {
        let mut p = Vec::new();
        p.try_reserve_exact(pixels)
            .map_err(|e| format!("cannot allocate PAM component plane: {e}"))?;
        p.resize(pixels, 0i64);
        planes.push(p);
    }
    for i in 0..pixels {
        for c in 0..depth {
            let off = (i * depth + c) * bps;
            planes[c][i] = if bps == 1 {
                payload[off] as i64
            } else {
                u16::from_be_bytes([payload[off], payload[off + 1]]) as i64
            };
        }
    }

    // Interpret PAM TUPLTYPE strictly per Netpbm PAM specification:
    // non-alpha tuple types (such as CMYK, MULTICHANNEL, YCBCR, RGB, GRAYSCALE,
    // BLACKANDWHITE, or omitted TUPLTYPE) must never fabricate an Alpha channel.
    let norm_tupl = tupltype.trim().to_ascii_uppercase();
    let (has_alpha, color_space) = match norm_tupl.as_str() {
        "BLACKANDWHITE" | "GRAYSCALE" => (false, ColorSpace::Grayscale),
        "BLACKANDWHITE_ALPHA" | "GRAYSCALE_ALPHA" => (depth >= 2, ColorSpace::Grayscale),
        "RGB" => (false, ColorSpace::Srgb),
        "RGB_ALPHA" => (depth >= 4, ColorSpace::Srgb),
        "YCBCR" | "SYCC" => (false, ColorSpace::Sycc),
        "YCBCR_ALPHA" | "SYCC_ALPHA" => (depth >= 2, ColorSpace::Sycc),
        "" => {
            let cs = match depth {
                1 => ColorSpace::Grayscale,
                3 => ColorSpace::Srgb,
                _ => ColorSpace::Unspecified,
            };
            (false, cs)
        }
        other => {
            let is_alpha = (other == "ALPHA" && depth == 1)
                || (depth >= 2
                    && other
                        .split_whitespace()
                        .any(|tok| tok == "ALPHA" || tok.ends_with("_ALPHA")));
            (is_alpha, ColorSpace::Unspecified)
        }
    };

    let components = planes
        .into_iter()
        .enumerate()
        .map(|(i, samples)| {
            let role = if has_alpha && i + 1 == depth {
                ChannelRole::Alpha
            } else {
                ChannelRole::Color((i + 1) as u16)
            };
            Component {
                width: w,
                height: h,
                bit_depth,
                signed: false,
                xrsiz: 1,
                yrsiz: 1,
                role,
                samples,
            }
        })
        .collect();
    Ok(J2kImage {
        width: w,
        height: h,
        components,
        color_space,
    })
}

pub fn encode_pam(image: &J2kImage) -> Result<Vec<u8>, String> {
    let nc = image.components.len();
    if nc == 0 {
        return Err("image has no components".into());
    }
    let bd = image.max_bit_depth().min(16);
    let maxval = (1u32 << bd) - 1;
    let bps = if maxval > 255 { 2usize } else { 1usize };
    let tupltype = match (nc, image.has_alpha()) {
        (1, _) => "GRAYSCALE",
        (2, true) => "GRAYSCALE_ALPHA",
        (3, _) => "RGB",
        (4, true) => "RGB_ALPHA",
        _ => "MULTICHANNEL",
    };
    let mut out = format!(
        "P7\nWIDTH {}\nHEIGHT {}\nDEPTH {}\nMAXVAL {}\nTUPLTYPE {}\nENDHDR\n",
        image.width, image.height, nc, maxval, tupltype
    )
    .into_bytes();
    out.reserve(image.width * image.height * nc * bps);
    for y in 0..image.height {
        for x in 0..image.width {
            for comp in &image.components {
                let v = to_unsigned_u16(sample_at(comp, x, y), comp.bit_depth, comp.signed);
                if bps == 2 {
                    out.extend_from_slice(&v.to_be_bytes());
                } else {
                    out.push(v as u8);
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// PNG: clean metadata-free 8-bit & 16-bit encoder + RFC 1951 inflate decoder
// ---------------------------------------------------------------------------

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
    }
    !c
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn push_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let mut body = Vec::with_capacity(4 + data.len());
    body.extend_from_slice(kind);
    body.extend_from_slice(data);
    out.extend_from_slice(&body);
    out.extend_from_slice(&crc32(&body).to_be_bytes());
}

fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut z = vec![0x78, 0x01];
    let mut chunks = raw.chunks(65535).peekable();
    if raw.is_empty() {
        z.extend_from_slice(&[1, 0, 0, 0xFF, 0xFF]);
    }
    while let Some(c) = chunks.next() {
        z.push(if chunks.peek().is_none() { 1 } else { 0 });
        z.extend_from_slice(&(c.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(c.len() as u16)).to_le_bytes());
        z.extend_from_slice(c);
    }
    z.extend_from_slice(&adler32(raw).to_be_bytes());
    z
}

/// Encodes a `J2kImage` (1, 2, 3, or 4 components, 1..=16 bit) as a clean PNG
/// with ZERO `tEXt`/`iTXt`/`zTXt`/`tIME` metadata chunks.
/// Note: bit depths 9..=16 are stored in 16-bit PNG (left-aligned with sBIT chunk
/// if bit depth < 16 so precision is preserved cleanly!).
pub fn encode_png(image: &J2kImage) -> Result<Vec<u8>, String> {
    let nc = image.components.len();
    let color_type: u8 = match nc {
        1 => 0, // Grayscale
        2 => 4, // Grayscale + Alpha
        3 => 2, // RGB
        4 => 6, // RGBA
        _ => {
            return Err(format!(
                "PNG supports 1-4 channels (image has {nc}; use PAM for multi-spectral output)"
            ))
        }
    };
    let max_bd = image.max_bit_depth().min(16);
    let png_depth: u8 = if max_bd > 8 { 16 } else { 8 };
    let bps = (png_depth / 8) as usize;
    let mut raw = Vec::with_capacity(image.height * (1 + image.width * nc * bps));
    for y in 0..image.height {
        raw.push(0); // filter type 0 (None)
        for x in 0..image.width {
            for comp in &image.components {
                let v = to_unsigned_u16(sample_at(comp, x, y), comp.bit_depth, comp.signed);
                let eff_bd = comp.bit_depth.min(16);
                if png_depth == 8 {
                    let scaled = if eff_bd < 8 {
                        ((v as u32 * 255) / ((1u32 << eff_bd) - 1)) as u8
                    } else {
                        v as u8
                    };
                    raw.push(scaled);
                } else {
                    // Store exact value in 16-bit big-endian (left-shifted if < 16 with sBIT)
                    let shift = 16 - eff_bd;
                    let scaled = v << shift;
                    raw.extend_from_slice(&scaled.to_be_bytes());
                }
            }
        }
    }

    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(image.width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(image.height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[png_depth, color_type, 0, 0, 0]);
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    if image
        .components
        .iter()
        .any(|c| c.bit_depth.min(16) != png_depth)
    {
        let sbit: Vec<u8> = image
            .components
            .iter()
            .map(|c| c.bit_depth.min(16))
            .collect();
        push_png_chunk(&mut out, b"sBIT", &sbit);
    }
    push_png_chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    push_png_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// Decodes a PNG (Grayscale 1/2/4/8/16-bit, GrayAlpha 8/16-bit, RGB 8/16-bit,
/// RGBA 8/16-bit, and Indexed color type 3 1/2/4/8-bit including `PLTE` +
/// `tRNS` palette transparency), interlaced (Adam7) or not.
pub fn decode_png(data: &[u8]) -> Result<J2kImage, String> {
    decode_png_with_options(data, false)
}

/// Decodes a PNG, interlaced (Adam7) or not, while strictly bounding zlib
/// inflation to the declared IHDR scanline size and enforcing the active
/// runtime memory policy (or lifting software budget caps when `yolo` is true).
pub fn decode_png_with_options(data: &[u8], yolo: bool) -> Result<J2kImage, String> {
    if data.len() < 8 || &data[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err("invalid PNG signature".into());
    }
    let mut pos = 8usize;
    let mut w = 0usize;
    let mut h = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut sbit: Vec<u8> = Vec::new();
    let mut plte: Option<Vec<u8>> = None;
    let mut trns: Option<Vec<u8>> = None;
    let mut idat = Vec::new();
    let mut interlace = 0u8;

    while pos + 12 <= data.len() {
        let len =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let kind = &data[pos + 4..pos + 8];
        if len > data.len() - pos - 12 {
            return Err("truncated PNG chunk".into());
        }
        let body = &data[pos + 8..pos + 8 + len];
        match kind {
            b"IHDR" => {
                if body.len() < 13 {
                    return Err("truncated PNG IHDR".into());
                }
                w = u32::from_be_bytes([body[0], body[1], body[2], body[3]]) as usize;
                h = u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
                bit_depth = body[8];
                color_type = body[9];
                if body[12] > 1 {
                    return Err(format!("unsupported PNG interlace method {}", body[12]));
                }
                interlace = body[12];
            }
            b"PLTE" => plte = Some(body.to_vec()),
            b"tRNS" => trns = Some(body.to_vec()),
            b"sBIT" => sbit = body.to_vec(),
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        pos += 12 + len;
    }

    if w == 0 || h == 0 {
        return Err("invalid PNG dimensions (zero width or height)".into());
    }

    let valid_depth = match color_type {
        0 => matches!(bit_depth, 1 | 2 | 4 | 8 | 16),
        2 => matches!(bit_depth, 8 | 16),
        3 => matches!(bit_depth, 1 | 2 | 4 | 8),
        4 => matches!(bit_depth, 8 | 16),
        6 => matches!(bit_depth, 8 | 16),
        _ => return Err(format!("unsupported PNG color type {color_type}")),
    };
    if !valid_depth {
        return Err(format!(
            "unsupported PNG bit depth {bit_depth} for color type {color_type}"
        ));
    }

    let pixels = w.checked_mul(h).ok_or("PNG dimensions overflow")?;

    // Color type 3: Indexed-color (1, 2, 4, or 8-bit palette indices + optional tRNS alpha).
    if color_type == 3 {
        if interlace == 1 {
            return Err("interlaced indexed PNG input is not supported".into());
        }
        let palette = plte.ok_or("indexed PNG (color type 3) is missing required PLTE chunk")?;
        if palette.is_empty() || palette.len() % 3 != 0 || palette.len() > 256 * 3 {
            return Err(format!(
                "invalid PNG PLTE chunk length {} (must be a non-zero multiple of 3 up to 768)",
                palette.len()
            ));
        }
        let num_entries = palette.len() / 3;
        if let Some(ref alpha_table) = trns {
            if alpha_table.len() > num_entries {
                return Err(format!(
                    "PNG tRNS chunk length {} exceeds PLTE entry count {num_entries}",
                    alpha_table.len()
                ));
            }
        }
        let bpp = 1usize;
        let row_bytes = w
            .checked_mul(bit_depth as usize)
            .ok_or("indexed PNG row width overflow")?
            .div_ceil(8);
        let stride = row_bytes
            .checked_add(1)
            .ok_or("indexed PNG scanline stride overflow")?;
        let expected_raw_bytes = h
            .checked_mul(stride)
            .ok_or("indexed PNG scanline size overflow")?;
        let has_alpha = trns.is_some();
        let nc = if has_alpha { 4usize } else { 3usize };
        let planes_bytes = (pixels as u64)
            .checked_mul(nc as u64)
            .and_then(|v| v.checked_mul(std::mem::size_of::<i64>() as u64))
            .ok_or("indexed PNG decoded plane size overflow")?;
        let decode_bytes = (expected_raw_bytes as u64)
            .checked_add((row_bytes as u64).saturating_mul(2))
            .and_then(|v| v.checked_add(planes_bytes))
            .ok_or("indexed PNG working memory overflow")?;
        let _decode_lease = reserve_decode_memory("jpeg2000.png_decode", decode_bytes, yolo)?;

        let raw = inflate_zlib_bounded(&idat, expected_raw_bytes)?;
        if raw.len() != expected_raw_bytes {
            return Err(format!(
                "truncated decompressed indexed PNG scanlines: expected {expected_raw_bytes} bytes, got {}",
                raw.len()
            ));
        }
        let (mut prev, _prev_l) = try_alloc_zeroed::<u8>(
            row_bytes,
            "jpeg2000.png_row",
            "PNG previous scanline buffer",
            true,
        )?;
        let (mut cur, _cur_l) = try_alloc_zeroed::<u8>(
            row_bytes,
            "jpeg2000.png_row",
            "PNG current scanline buffer",
            true,
        )?;
        let mut planes = Vec::with_capacity(nc);
        for _ in 0..nc {
            let mut p = Vec::new();
            p.try_reserve_exact(pixels)
                .map_err(|e| format!("cannot allocate indexed PNG plane: {e}"))?;
            p.resize(pixels, 0i64);
            planes.push(p);
        }

        for y in 0..h {
            let ftype = raw[y * stride];
            let src = &raw[y * stride + 1..y * stride + 1 + row_bytes];
            unfilter_png_row(ftype, src, &prev, &mut cur, bpp)?;
            for x in 0..w {
                let idx = match bit_depth {
                    8 => cur[x] as usize,
                    4 => ((cur[x / 2] >> (4 * (1 - (x & 1)))) & 0x0F) as usize,
                    2 => ((cur[x / 4] >> (2 * (3 - (x & 3)))) & 0x03) as usize,
                    1 => ((cur[x / 8] >> (7 - (x & 7))) & 0x01) as usize,
                    _ => unreachable!(),
                };
                if idx >= num_entries {
                    return Err(format!(
                        "indexed PNG pixel ({x},{y}) references palette entry {idx}, but PLTE has {num_entries}"
                    ));
                }
                let p_off = idx * 3;
                planes[0][y * w + x] = palette[p_off] as i64;
                planes[1][y * w + x] = palette[p_off + 1] as i64;
                planes[2][y * w + x] = palette[p_off + 2] as i64;
                if let Some(ref alpha_table) = trns {
                    planes[3][y * w + x] = alpha_table.get(idx).copied().unwrap_or(255) as i64;
                }
            }
            std::mem::swap(&mut prev, &mut cur);
        }

        let components = planes
            .into_iter()
            .enumerate()
            .map(|(i, samples)| Component {
                width: w,
                height: h,
                bit_depth: 8,
                signed: false,
                xrsiz: 1,
                yrsiz: 1,
                role: if has_alpha && i == 3 {
                    ChannelRole::Alpha
                } else {
                    ChannelRole::Color((i + 1) as u16)
                },
                samples,
            })
            .collect();
        return Ok(J2kImage {
            width: w,
            height: h,
            components,
            color_space: ColorSpace::Srgb,
        });
    }

    let raw_nc = match color_type {
        0 => 1usize,
        2 => 3usize,
        4 => 2usize,
        6 => 4usize,
        _ => unreachable!(),
    };
    let bits_per_pixel = raw_nc * (bit_depth as usize);
    let bpp = bits_per_pixel.div_ceil(8).max(1);
    let row_bytes = w
        .checked_mul(bits_per_pixel)
        .ok_or("PNG row width overflow")?
        .div_ceil(8);
    let stride = row_bytes
        .checked_add(1)
        .ok_or("PNG scanline stride overflow")?;
    // An interlaced PNG inflates to seven passes, each of its own size; an
    // empty pass carries no bytes at all. The de-interlaced buffer the rest of
    // the decoder reads always has the full non-interlaced size.
    let pass_sizes = png_pass_sizes(w, h);
    let expected_raw_bytes = if interlace == 1 {
        let mut total = 0usize;
        for &(pw, ph) in pass_sizes.iter().filter(|&&(pw, ph)| pw > 0 && ph > 0) {
            let pass_row = pw
                .checked_mul(bits_per_pixel)
                .ok_or("Adam7 pass row overflow")?
                .div_ceil(8);
            let pass_bytes = ph
                .checked_mul(pass_row + 1)
                .ok_or("Adam7 pass size overflow")?;
            total = total
                .checked_add(pass_bytes)
                .ok_or("Adam7 scanline size overflow")?;
        }
        total
    } else {
        h.checked_mul(stride).ok_or("PNG scanline size overflow")?
    };

    // Optional single-color transparency (tRNS) on Grayscale (0) or RGB (2).
    let gray_trns_key: Option<i64> = if color_type == 0 {
        trns.as_ref()
            .filter(|t| t.len() >= 2)
            .map(|t| u16::from_be_bytes([t[0], t[1]]) as i64)
    } else {
        None
    };
    let rgb_trns_key: Option<[i64; 3]> = if color_type == 2 {
        trns.as_ref().filter(|t| t.len() >= 6).map(|t| {
            [
                u16::from_be_bytes([t[0], t[1]]) as i64,
                u16::from_be_bytes([t[2], t[3]]) as i64,
                u16::from_be_bytes([t[4], t[5]]) as i64,
            ]
        })
    } else {
        None
    };
    let synth_alpha = gray_trns_key.is_some() || rgb_trns_key.is_some();
    let out_nc = raw_nc + usize::from(synth_alpha);

    let planes_bytes = (pixels as u64)
        .checked_mul(out_nc as u64)
        .and_then(|v| v.checked_mul(std::mem::size_of::<i64>() as u64))
        .ok_or("PNG decoded plane size overflow")?;
    let deinterlaced_bytes = if interlace == 1 {
        h.checked_mul(stride).ok_or("PNG scanline size overflow")? as u64
    } else {
        0
    };
    let decode_bytes = (expected_raw_bytes as u64)
        .checked_add((row_bytes as u64).saturating_mul(2))
        .and_then(|v| v.checked_add(deinterlaced_bytes))
        .and_then(|v| v.checked_add(planes_bytes))
        .ok_or("PNG working memory overflow")?;
    let _decode_lease = reserve_decode_memory("jpeg2000.png_decode", decode_bytes, yolo)?;

    let inflated = inflate_zlib_bounded(&idat, expected_raw_bytes)?;
    if inflated.len() != expected_raw_bytes {
        return Err(format!(
            "truncated decompressed PNG scanlines: expected {expected_raw_bytes} bytes, got {}",
            inflated.len()
        ));
    }
    let raw = if interlace == 1 {
        deinterlace_png(&inflated, h, bits_per_pixel, bpp, stride, &pass_sizes)?
    } else {
        inflated
    };

    let (mut prev, _prev_l) = try_alloc_zeroed::<u8>(
        row_bytes,
        "jpeg2000.png_row",
        "PNG previous scanline buffer",
        true,
    )?;
    let (mut cur, _cur_l) = try_alloc_zeroed::<u8>(
        row_bytes,
        "jpeg2000.png_row",
        "PNG current scanline buffer",
        true,
    )?;
    let mut planes = Vec::with_capacity(out_nc);
    for _ in 0..out_nc {
        let mut p = Vec::new();
        p.try_reserve_exact(pixels)
            .map_err(|e| format!("cannot allocate PNG plane: {e}"))?;
        p.resize(pixels, 0i64);
        planes.push(p);
    }
    let max_sample = (1i64 << bit_depth) - 1;

    for y in 0..h {
        let ftype = raw[y * stride];
        let src = &raw[y * stride + 1..y * stride + 1 + row_bytes];
        unfilter_png_row(ftype, src, &prev, &mut cur, bpp)?;
        if bit_depth < 8 {
            // Sub-byte grayscale (color type 0, bit_depth 1/2/4).
            for x in 0..w {
                let raw_v = match bit_depth {
                    4 => ((cur[x / 2] >> (4 * (1 - (x & 1)))) & 0x0F) as i64,
                    2 => ((cur[x / 4] >> (2 * (3 - (x & 3)))) & 0x03) as i64,
                    1 => ((cur[x / 8] >> (7 - (x & 7))) & 0x01) as i64,
                    _ => unreachable!(),
                };
                planes[0][y * w + x] = raw_v;
                if let Some(key) = gray_trns_key {
                    planes[1][y * w + x] = if raw_v == key { 0 } else { max_sample };
                }
            }
        } else {
            let bps = (bit_depth / 8) as usize;
            for x in 0..w {
                let mut rgb_raw = [0i64; 3];
                for c in 0..raw_nc {
                    let off = x * bpp + c * bps;
                    let raw_v = if bps == 1 {
                        cur[off] as i64
                    } else {
                        u16::from_be_bytes([cur[off], cur[off + 1]]) as i64
                    };
                    if c < 3 {
                        rgb_raw[c] = raw_v;
                    }
                    let mut v = raw_v;
                    if let Some(&sb) = sbit.get(c) {
                        if sb > 0 && sb < bit_depth {
                            v >>= bit_depth - sb;
                        }
                    }
                    planes[c][y * w + x] = v;
                }
                if let Some(key) = gray_trns_key {
                    planes[1][y * w + x] = if rgb_raw[0] == key { 0 } else { max_sample };
                } else if let Some(key) = rgb_trns_key {
                    planes[3][y * w + x] = if rgb_raw == key { 0 } else { max_sample };
                }
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }

    let has_alpha = color_type == 4 || color_type == 6 || synth_alpha;
    let color_space = if out_nc <= 2 {
        ColorSpace::Grayscale
    } else {
        ColorSpace::Srgb
    };
    let components = planes
        .into_iter()
        .enumerate()
        .map(|(i, samples)| {
            let bd = if synth_alpha && i + 1 == out_nc {
                bit_depth
            } else {
                sbit.get(i)
                    .copied()
                    .filter(|&b| b > 0 && b <= bit_depth)
                    .unwrap_or(bit_depth)
            };
            let role = if has_alpha && i + 1 == out_nc {
                ChannelRole::Alpha
            } else {
                ChannelRole::Color((i + 1) as u16)
            };
            Component {
                width: w,
                height: h,
                bit_depth: bd,
                signed: false,
                xrsiz: 1,
                yrsiz: 1,
                role,
                samples,
            }
        })
        .collect();

    Ok(J2kImage {
        width: w,
        height: h,
        components,
        color_space,
    })
}

fn unfilter_png_row(
    ftype: u8,
    src: &[u8],
    prev: &[u8],
    cur: &mut [u8],
    bpp: usize,
) -> Result<(), String> {
    for i in 0..src.len() {
        let a = if i >= bpp { cur[i - bpp] } else { 0 };
        let b = prev[i];
        let c = if i >= bpp { prev[i - bpp] } else { 0 };
        cur[i] = match ftype {
            0 => src[i],
            1 => src[i].wrapping_add(a),
            2 => src[i].wrapping_add(b),
            3 => src[i].wrapping_add((((a as u16) + (b as u16)) / 2) as u8),
            4 => src[i].wrapping_add(paeth(a, b, c)),
            _ => return Err(format!("invalid PNG filter type {ftype}")),
        };
    }
    Ok(())
}

#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (a as i32, b as i32, c as i32);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

/// The seven Adam7 passes: `(x start, y start, x step, y step)`.
const PNG_ADAM7_PASSES: [(usize, usize, usize, usize); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

/// The pixel and scanline count of each Adam7 pass for one image size. A pass
/// whose width or height rounds to zero is empty and carries no bytes.
fn png_pass_sizes(width: usize, height: usize) -> [(usize, usize); 7] {
    let mut sizes = [(0, 0); 7];
    for (slot, &(x0, y0, xstep, ystep)) in PNG_ADAM7_PASSES.iter().enumerate() {
        sizes[slot] = (
            width.saturating_sub(x0).div_ceil(xstep),
            height.saturating_sub(y0).div_ceil(ystep),
        );
    }
    sizes
}

/// Reassembles Adam7 passes into the single non-interlaced scanline layout the
/// rest of the decoder reads, where every row carries a filter type byte of
/// zero and its reconstructed bytes. Each pass filters against its own
/// previous row, starting from zero.
fn deinterlace_png(
    inflated: &[u8],
    height: usize,
    bits_per_pixel: usize,
    bpp: usize,
    stride: usize,
    pass_sizes: &[(usize, usize)],
) -> Result<Vec<u8>, String> {
    let full_size = height
        .checked_mul(stride)
        .ok_or("PNG scanline size overflow")?;
    let (mut full, _full_l) = try_alloc_zeroed::<u8>(
        full_size,
        "jpeg2000.png_deinterlaced",
        "PNG de-interlaced scanline buffer",
        true,
    )?;
    let mut src = 0usize;
    for (&(x0, y0, xstep, ystep), &(pw, ph)) in PNG_ADAM7_PASSES.iter().zip(pass_sizes.iter()) {
        if pw == 0 || ph == 0 {
            continue;
        }
        let pass_row_bytes = pw
            .checked_mul(bits_per_pixel)
            .and_then(|bits| bits.checked_add(7))
            .map(|bits| bits / 8)
            .ok_or("Adam7 pass row overflow")?;
        let (mut prev, _prev_l) = try_alloc_zeroed::<u8>(
            pass_row_bytes,
            "jpeg2000.png_pass_row",
            "PNG Adam7 previous scanline buffer",
            true,
        )?;
        let (mut cur, _cur_l) = try_alloc_zeroed::<u8>(
            pass_row_bytes,
            "jpeg2000.png_pass_row",
            "PNG Adam7 current scanline buffer",
            true,
        )?;
        for y in 0..ph {
            let ftype = *inflated.get(src).ok_or("truncated Adam7 pass")?;
            src += 1;
            let end = src + pass_row_bytes;
            let line = inflated
                .get(src..end)
                .ok_or_else(|| format!("truncated Adam7 pass at byte {src}"))?;
            src = end;
            unfilter_png_row(ftype, line, &prev, &mut cur, bpp)?;
            let dy = y0 + y * ystep;
            let base = dy * stride + 1;
            if bits_per_pixel >= 8 {
                let bytes_per_pixel = bits_per_pixel / 8;
                for x in 0..pw {
                    let dx = x0 + x * xstep;
                    full[base + dx * bytes_per_pixel..base + (dx + 1) * bytes_per_pixel]
                        .copy_from_slice(&cur[x * bytes_per_pixel..(x + 1) * bytes_per_pixel]);
                }
            } else {
                // Sub-byte grayscale: one component, so bits per pixel is the
                // pixel depth and every destination bit is written exactly once.
                for x in 0..pw {
                    let dx = x0 + x * xstep;
                    for bit in 0..bits_per_pixel {
                        let from = x * bits_per_pixel + bit;
                        let to = dx * bits_per_pixel + bit;
                        if (cur[from / 8] >> (7 - (from % 8))) & 1 != 0 {
                            full[base + to / 8] |= 1 << (7 - (to % 8));
                        }
                    }
                }
            }
            std::mem::swap(&mut prev, &mut cur);
        }
    }
    Ok(full)
}

// ---------------------------------------------------------------------------
// Minimal RFC 1950 / RFC 1951 inflate for reading arbitrary PNG inputs
// ---------------------------------------------------------------------------

struct DeflateBits<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u32,
    bits: u32,
}

impl<'a> DeflateBits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        while self.bits < n {
            if self.pos >= self.data.len() {
                return Err("unexpected EOF in deflate stream".into());
            }
            self.buf |= (self.data[self.pos] as u32) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
        let v = self.buf & ((1u32 << n) - 1);
        self.buf >>= n;
        self.bits -= n;
        Ok(v)
    }
    fn align_byte(&mut self) {
        let drop = self.bits & 7;
        self.buf >>= drop;
        self.bits -= drop;
    }
    fn read_u16_le(&mut self) -> Result<u16, String> {
        self.align_byte();
        let lo = self.read_bits(8)?;
        let hi = self.read_bits(8)?;
        Ok((lo | (hi << 8)) as u16)
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if (l as usize) >= 16 {
                return Err("invalid Huffman code length".into());
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offs = [0u16; 16];
        for i in 1..15 {
            offs[i + 1] = offs[i] + counts[i];
        }
        let total: usize = counts.iter().map(|&c| c as usize).sum();
        let mut symbols = vec![0u16; total];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offs[l as usize] as usize;
                offs[l as usize] += 1;
                symbols[idx] = sym as u16;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, r: &mut DeflateBits<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=15 {
            code |= r.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid Huffman symbol in PNG deflate stream".into())
    }
}

fn inflate_zlib_bounded(data: &[u8], max_output: usize) -> Result<Vec<u8>, String> {
    if data.len() < 6 {
        return Err("truncated zlib stream".into());
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 || (((cmf as u16) << 8) | (flg as u16)) % 31 != 0 {
        return Err("invalid zlib header".into());
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    if start > data.len() {
        return Err("truncated zlib preset dictionary header".into());
    }
    let mut r = DeflateBits::new(&data[start..]);
    let mut out = Vec::new();
    let initial_cap = max_output.min(data.len().saturating_mul(4).max(4096));
    out.try_reserve(initial_cap)
        .map_err(|e| format!("cannot allocate PNG inflate buffer: {e}"))?;

    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    loop {
        let bfinal = r.read_bits(1)?;
        let btype = r.read_bits(2)?;
        match btype {
            0 => {
                let len = r.read_u16_le()? as usize;
                let nlen = r.read_u16_le()?;
                if (len as u16) != !nlen {
                    return Err("corrupt stored deflate block".into());
                }
                if len > max_output.saturating_sub(out.len()) {
                    return Err(format!(
                        "PNG deflate stream exceeds declared scanline size ({max_output} bytes)"
                    ));
                }
                out.try_reserve(len)
                    .map_err(|e| format!("cannot grow PNG inflate buffer: {e}"))?;
                for _ in 0..len {
                    out.push(r.read_bits(8)? as u8);
                }
            }
            1 | 2 => {
                let (lit_tab, dist_tab) = if btype == 1 {
                    let mut ll = [0u8; 288];
                    for i in 0..=143 {
                        ll[i] = 8;
                    }
                    for i in 144..=255 {
                        ll[i] = 9;
                    }
                    for i in 256..=279 {
                        ll[i] = 7;
                    }
                    for i in 280..=287 {
                        ll[i] = 8;
                    }
                    let dl = [5u8; 32];
                    (HuffTable::from_lengths(&ll)?, HuffTable::from_lengths(&dl)?)
                } else {
                    let hlit = r.read_bits(5)? as usize + 257;
                    let hdist = r.read_bits(5)? as usize + 1;
                    let hclen = r.read_bits(4)? as usize + 4;
                    let mut cl = [0u8; 19];
                    for i in 0..hclen {
                        cl[CL_ORDER[i]] = r.read_bits(3)? as u8;
                    }
                    let cl_tab = HuffTable::from_lengths(&cl)?;
                    let total_codes = hlit + hdist;
                    let mut lengths = Vec::with_capacity(total_codes);
                    while lengths.len() < total_codes {
                        let sym = cl_tab.decode(&mut r)?;
                        match sym {
                            0..=15 => lengths.push(sym as u8),
                            16 => {
                                let prev = *lengths.last().ok_or("invalid RLE code length")?;
                                let rep = r.read_bits(2)? as usize + 3;
                                if lengths.len() + rep > total_codes {
                                    return Err(
                                        "PNG dynamic Huffman code-length table overflows symbol count"
                                            .into(),
                                    );
                                }
                                lengths.resize(lengths.len() + rep, prev);
                            }
                            17 => {
                                let rep = r.read_bits(3)? as usize + 3;
                                if lengths.len() + rep > total_codes {
                                    return Err(
                                        "PNG dynamic Huffman code-length table overflows symbol count"
                                            .into(),
                                    );
                                }
                                lengths.resize(lengths.len() + rep, 0);
                            }
                            18 => {
                                let rep = r.read_bits(7)? as usize + 11;
                                if lengths.len() + rep > total_codes {
                                    return Err(
                                        "PNG dynamic Huffman code-length table overflows symbol count"
                                            .into(),
                                    );
                                }
                                lengths.resize(lengths.len() + rep, 0);
                            }
                            _ => return Err("invalid dynamic code-length symbol".into()),
                        }
                    }
                    (
                        HuffTable::from_lengths(&lengths[..hlit])?,
                        HuffTable::from_lengths(&lengths[hlit..total_codes])?,
                    )
                };

                loop {
                    let sym = lit_tab.decode(&mut r)? as usize;
                    if sym < 256 {
                        if out.len() >= max_output {
                            return Err(format!(
                                "PNG deflate stream exceeds declared scanline size ({max_output} bytes)"
                            ));
                        }
                        if out.len() == out.capacity() {
                            let grow = (max_output - out.len()).min(out.capacity().max(4096));
                            out.try_reserve(grow)
                                .map_err(|e| format!("cannot grow PNG inflate buffer: {e}"))?;
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let li = sym - 257;
                        let length =
                            LEN_BASE[li] as usize + r.read_bits(LEN_EXTRA[li] as u32)? as usize;
                        let di = dist_tab.decode(&mut r)? as usize;
                        if di >= 30 {
                            return Err("invalid deflate distance symbol".into());
                        }
                        let dist =
                            DIST_BASE[di] as usize + r.read_bits(DIST_EXTRA[di] as u32)? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err("invalid deflate back-reference distance".into());
                        }
                        if length > max_output.saturating_sub(out.len()) {
                            return Err(format!(
                                "PNG deflate stream exceeds declared scanline size ({max_output} bytes)"
                            ));
                        }
                        if out.len() + length > out.capacity() {
                            let grow =
                                (max_output - out.len()).min(out.capacity().max(length).max(4096));
                            out.try_reserve(grow)
                                .map_err(|e| format!("cannot grow PNG inflate buffer: {e}"))?;
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    } else {
                        return Err("invalid deflate literal/length symbol".into());
                    }
                }
            }
            _ => return Err("invalid deflate block type".into()),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}
