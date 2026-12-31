
//! PNG output for --snapshot captures, with screen and capture-time metadata.
use std::io::Write;

pub(crate) fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xffff_ffffu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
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

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend((data.len() as u32).to_be_bytes());
    let mut body = kind.to_vec();
    body.extend_from_slice(data);
    out.extend(&body);
    out.extend(crc32(&body).to_be_bytes());
}

/// zlib stream of uncompressed deflate blocks.
fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut z = vec![0x78, 0x01];
    let mut chunks = raw.chunks(65535).peekable();
    if raw.is_empty() {
        z.extend([1, 0, 0, 0xff, 0xff]);
    }
    while let Some(c) = chunks.next() {
        z.push(if chunks.peek().is_none() { 1 } else { 0 });
        z.extend((c.len() as u16).to_le_bytes());
        z.extend((!(c.len() as u16)).to_le_bytes());
        z.extend_from_slice(c);
    }
    z.extend(adler32(raw).to_be_bytes());
    z
}

fn text(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii() && !c.is_ascii_control() { c } else { '_' }).collect()
}

/// UTC capture time as YYYY-MM-DDTHH:MM:SSZ.
pub fn capture_timestamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86400);
    let tod = secs.rem_euclid(86400);
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        tod / 3600,
        tod % 3600 / 60,
        tod % 60
    )
}

/// Encode top-down 0x00RRGGBB pixels as an RGB PNG with tEXt entries,
/// returning a recoverable error instead of aborting if allocation fails.
pub fn try_encode(
    w: usize,
    h: usize,
    pixels: &[u32],
    texts: &[(&str, String)],
) -> Result<Vec<u8>, String> {
    // ISO/IEC 15948 Section 11.2.2 (IHDR): width and height are 4-byte unsigned
    // integers not exceeding 2^31 - 1 (2,147,483,647).
    const PNG_MAX_U31: usize = i32::MAX as usize;
    // RFC 1951 Section 3.2.4: maximum length of a DEFLATE stored block (u16::MAX).
    const DEFLATE_STORED_BLOCK_MAX: usize = u16::MAX as usize;
    // RFC 1951 Section 3.2.4: stored block framing (1 BFINAL/BTYPE + 2 LEN + 2 NLEN).
    const DEFLATE_STORED_HEADER_BYTES: usize = 5;
    // RFC 1950 Section 2.2: zlib wrapper (2-byte CMF/FLG + 4-byte Adler-32 trailer).
    const ZLIB_WRAPPER_BYTES: usize = 6;
    // ISO/IEC 15948 Sections 5.2, 5.3, 11.2.2, 11.2.5: 8-byte PNG signature +
    // 25-byte IHDR chunk + 12-byte IDAT framing + 12-byte IEND chunk = 57 bytes.
    const PNG_FIXED_FRAMING_BYTES: usize = 8 + 25 + 12 + 12;

    if w > PNG_MAX_U31 || h > PNG_MAX_U31 {
        return Err(format!(
            "PNG dimensions ({w}x{h}) exceed ISO/IEC 15948 maximum ({PNG_MAX_U31})"
        ));
    }
    let w_u32 = w as u32;
    let h_u32 = h as u32;
    let expected = w
        .checked_mul(h)
        .ok_or_else(|| "PNG dimensions overflow pixel count".to_owned())?;
    if pixels.len() < expected {
        return Err("PNG pixel buffer is shorter than width * height".to_owned());
    }
    let row_bytes = w
        .checked_mul(3)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| "PNG scanline size overflows".to_owned())?;
    let raw_len = h
        .checked_mul(row_bytes)
        .ok_or_else(|| "PNG raw image size overflows".to_owned())?;
    let mut raw = Vec::new();
    raw.try_reserve_exact(raw_len)
        .map_err(|e| format!("cannot allocate PNG scanline buffer ({w}x{h}): {e}"))?;
    for y in 0..h {
        raw.push(0);
        for x in 0..w {
            let p = pixels[y * w + x];
            raw.extend([(p >> 16) as u8, (p >> 8) as u8, p as u8]);
        }
    }
    let blocks = raw.len().div_ceil(DEFLATE_STORED_BLOCK_MAX).max(1);
    let z_len = raw
        .len()
        .checked_add(blocks.saturating_mul(DEFLATE_STORED_HEADER_BYTES))
        .and_then(|v| v.checked_add(ZLIB_WRAPPER_BYTES))
        .ok_or_else(|| "PNG zlib stream size overflows".to_owned())?;
    let mut z = Vec::new();
    z.try_reserve_exact(z_len)
        .map_err(|e| format!("cannot allocate PNG zlib buffer ({w}x{h}): {e}"))?;
    z.extend_from_slice(&[0x78, 0x01]);
    let mut chunks = raw.chunks(DEFLATE_STORED_BLOCK_MAX).peekable();
    if raw.is_empty() {
        z.extend_from_slice(&[1, 0, 0, 0xff, 0xff]);
    }
    while let Some(c) = chunks.next() {
        z.push(if chunks.peek().is_none() { 1 } else { 0 });
        z.extend_from_slice(&(c.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(c.len() as u16)).to_le_bytes());
        z.extend_from_slice(c);
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    drop(raw);

    // ISO/IEC 15948 Section 5.3: PNG chunk length MUST NOT exceed 2^31 - 1 bytes.
    let idat_len = i32::try_from(z.len())
        .map(|n| n as u32)
        .map_err(|_| {
            format!("PNG IDAT chunk exceeds ISO/IEC 15948 2^31 - 1 byte chunk limit ({PNG_MAX_U31})")
        })?;
    let mut texts_bytes = 0usize;
    for (k, v) in texts {
        let entry_len = 12usize
            .checked_add(text(k).len())
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_add(text(v).len()))
            .ok_or_else(|| "PNG tEXt chunk size overflows".to_owned())?;
        texts_bytes = texts_bytes
            .checked_add(entry_len)
            .ok_or_else(|| "PNG tEXt metadata size overflows".to_owned())?;
    }
    let out_cap = z
        .len()
        .checked_add(PNG_FIXED_FRAMING_BYTES)
        .and_then(|n| n.checked_add(texts_bytes))
        .ok_or_else(|| "PNG output size overflows".to_owned())?;
    let mut out = Vec::new();
    out.try_reserve_exact(out_cap)
        .map_err(|e| format!("cannot allocate PNG output buffer ({w}x{h}): {e}"))?;
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend(w_u32.to_be_bytes());
    ihdr.extend(h_u32.to_be_bytes());
    ihdr.extend([8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    for (k, v) in texts {
        let mut t = text(k).into_bytes();
        t.push(0);
        t.extend(text(v).into_bytes());
        chunk(&mut out, b"tEXt", &t);
    }
    // Stream the IDAT chunk directly into `out` without cloning `z`.
    out.extend_from_slice(&idat_len.to_be_bytes());
    let crc_start = out.len();
    out.extend_from_slice(b"IDAT");
    out.extend_from_slice(&z);
    let idat_crc = crc32(&out[crc_start..]);
    out.extend_from_slice(&idat_crc.to_be_bytes());
    drop(z);
    chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// Encode top-down 0x00RRGGBB pixels as an RGB PNG with tEXt entries.
pub fn encode(w: usize, h: usize, pixels: &[u32], texts: &[(&str, String)]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(h * (1 + w * 3));
    for y in 0..h {
        raw.push(0);
        for x in 0..w {
            let p = pixels[y * w + x];
            raw.extend([(p >> 16) as u8, (p >> 8) as u8, p as u8]);
        }
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend((w as u32).to_be_bytes());
    ihdr.extend((h as u32).to_be_bytes());
    ihdr.extend([8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    for (k, v) in texts {
        let mut t = text(k).into_bytes();
        t.push(0);
        t.extend(text(v).into_bytes());
        chunk(&mut out, b"tEXt", &t);
    }
    chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    chunk(&mut out, b"IEND", &[]);
    out
}

/// Encode top-down straight-alpha 16-bit RGBA pixels (`rgba16.len() == w * h * 4`)
/// as a true 16-bit PNG (bit depth 16, color type 6 RGBA) preserving full 10/12/16-bit precision.
pub fn encode_rgba16(w: usize, h: usize, rgba16: &[u16]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(h * (1 + w * 8));
    for y in 0..h {
        raw.push(0);
        let row_start = y * w * 4;
        for x in 0..w {
            let p = row_start + x * 4;
            for ch in 0..4 {
                raw.extend_from_slice(&rgba16[p + ch].to_be_bytes());
            }
        }
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend((w as u32).to_be_bytes());
    ihdr.extend((h as u32).to_be_bytes());
    ihdr.extend([16, 6, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    chunk(&mut out, b"IEND", &[]);
    out
}

fn capture_texts(screen: &str) -> [(&'static str, String); 2] {
    [
        ("Screen", screen.to_string()),
        ("Captured", capture_timestamp()),
    ]
}

pub fn write(path: &str, w: usize, h: usize, pixels: &[u32], screen: &str) -> std::io::Result<()> {
    let texts = capture_texts(screen);
    let mut f = std::fs::File::create(path)?;
    f.write_all(&encode(w, h, pixels, &texts))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_metadata_has_screen_and_time_only() {
        let metadata = capture_texts("review");
        assert_eq!(metadata[0].0, "Screen");
        assert_eq!(metadata[0].1, "review");
        assert_eq!(metadata[1].0, "Captured");
        assert!(!metadata[1].1.is_empty());
        assert!(metadata.iter().all(|(key, _)| *key != "Build"));
    }
}
