//! Pure-Rust PNG (1/2/4/8/16-bit, Adam7, tRNS) and BMP (24/32-bit BI_RGB)
//! decoders producing normalized linear-range `f32` RGBA pixels for the studio
//! compositor without external decoder dependencies or 8-bit truncation.

use std::path::Path;

use crate::studio_compositor::R;

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
const PNG_LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const PNG_LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
const PNG_DISTANCE_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13,
];
const PNG_DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

/// Resolve the active image-processing memory budget directly from the runtime
/// R16 resource mode (`Standard`, `Performance`, or `YOLO`) without fixed clamps.
pub fn active_image_budget_bytes() -> usize {
    let policy = crate::memory_budget::shared_system_policy();
    if policy.mode.is_yolo() {
        return usize::MAX;
    }
    usize::try_from(policy.system_ceiling()).unwrap_or(usize::MAX)
}

fn image_budget_bytes() -> usize {
    active_image_budget_bytes()
}

fn validate_rgba_f32_budget(width: u32, height: u32, budget: usize) -> R<()> {
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "Source image dimensions overflow".to_owned())?;
    let bytes = pixels
        .checked_mul(std::mem::size_of::<[f32; 4]>())
        .ok_or_else(|| "Source image buffer size overflows".to_owned())?;
    if bytes > budget {
        return Err(format!(
            "Source image {width}x{height} requires {bytes} bytes, exceeding budget {budget}"
        ));
    }
    Ok(())
}

fn be_u32(bytes: &[u8]) -> R<u32> {
    if bytes.len() < 4 {
        return Err("Source PNG is truncated".to_owned());
    }
    Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn chunk_name(bytes: &[u8; 4]) -> &'static str {
    match bytes {
        b"IHDR" => "IHDR",
        b"PLTE" => "PLTE",
        b"tRNS" => "tRNS",
        b"IDAT" => "IDAT",
        b"IEND" => "IEND",
        _ => "unknown",
    }
}

fn crc32_chunk(kind: &[u8; 4], data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (index, entry) in table.iter_mut().enumerate() {
        let mut value = index as u32;
        for _ in 0..8 {
            value = if value & 1 != 0 {
                0xEDB8_8320 ^ (value >> 1)
            } else {
                value >> 1
            };
        }
        *entry = value;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for byte in kind.iter().chain(data.iter()) {
        crc = table[((crc ^ u32::from(*byte)) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

struct BitReader<'a> {
    bytes: &'a [u8],
    bit: usize,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit: 0 }
    }

    fn bits(&mut self, count: usize) -> R<u32> {
        let mut value = 0u32;
        for position in 0..count {
            let byte = (self.bit + position) / 8;
            let byte_value = *self
                .bytes
                .get(byte)
                .ok_or_else(|| "Source PNG stream ended inside a code".to_owned())?;
            value |= u32::from((byte_value >> ((self.bit + position) % 8)) & 1) << position;
        }
        self.bit += count;
        Ok(value)
    }

    fn align(&mut self) {
        self.bit = (self.bit + 7) / 8 * 8;
    }
}

fn adler32(bytes: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &byte in bytes {
        s1 = (s1 + u32::from(byte)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

struct HuffmanCode {
    counts: [u16; 16],
    bases: [u32; 16],
    offsets: [u16; 16],
    symbols: Vec<u16>,
}

fn huffman_build(lengths: &[u8]) -> R<HuffmanCode> {
    let mut counts = [0u16; 16];
    for &length in lengths {
        let len = usize::from(length);
        if len >= counts.len() {
            return Err("Source PNG Huffman code length is out of range".to_owned());
        }
        if len != 0 {
            counts[len] += 1;
        }
    }
    let mut left = 1i32;
    for &count in &counts[1..16] {
        left <<= 1;
        left -= i32::from(count);
        if left < 0 {
            return Err("Source PNG Huffman table is oversubscribed".to_owned());
        }
    }
    let mut bases = [0u32; 16];
    let mut offsets = [0u16; 16];
    let mut next_code = 0u32;
    let mut total = 0u16;
    for length in 1..16 {
        bases[length] = next_code;
        next_code = (next_code + u32::from(counts[length])) << 1;
        offsets[length] = total;
        total = total
            .checked_add(counts[length])
            .ok_or_else(|| "Source PNG Huffman table overflows".to_owned())?;
    }
    let mut symbols = vec![0u16; usize::from(total)];
    let mut cursor = offsets;
    for (symbol, &length) in lengths.iter().enumerate() {
        if length != 0 {
            let len = usize::from(length);
            symbols[usize::from(cursor[len])] = symbol as u16;
            cursor[len] += 1;
        }
    }
    Ok(HuffmanCode {
        counts,
        bases,
        offsets,
        symbols,
    })
}

fn huffman_decode(reader: &mut BitReader, code: &HuffmanCode) -> R<u16> {
    let mut value = 0u32;
    for length in 1..=15usize {
        value = (value << 1) | reader.bits(1)?;
        let span = u32::from(code.counts[length]);
        if span > 0 && value >= code.bases[length] && value - code.bases[length] < span {
            let index =
                usize::from(code.offsets[length]) + (value - code.bases[length]) as usize;
            return Ok(*code
                .symbols
                .get(index)
                .ok_or_else(|| "Source PNG Huffman table is truncated".to_owned())?);
        }
    }
    Err("Source PNG contains an invalid Huffman code".to_owned())
}

fn read_dynamic_trees(reader: &mut BitReader) -> R<(HuffmanCode, HuffmanCode)> {
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let hlit = 257 + reader.bits(5)? as usize;
    let hdist = 1 + reader.bits(5)? as usize;
    let hclen = 4 + reader.bits(4)? as usize;
    let mut code_lengths = [0u8; 19];
    for index in 0..hclen {
        code_lengths[ORDER[index]] = reader.bits(3)? as u8;
    }
    let cl_code = huffman_build(&code_lengths)?;
    let mut lengths = vec![0u8; hlit + hdist];
    let mut pos = 0usize;
    while pos < lengths.len() {
        let symbol = huffman_decode(reader, &cl_code)?;
        match symbol {
            0..=15 => {
                lengths[pos] = symbol as u8;
                pos += 1;
            }
            16 => {
                if pos == 0 {
                    return Err("Source PNG repeats a code length before one exists".to_owned());
                }
                let previous = lengths[pos - 1];
                let repeat = 3 + reader.bits(2)? as usize;
                for _ in 0..repeat {
                    if pos >= lengths.len() {
                        return Err("Source PNG code length table is too long".to_owned());
                    }
                    lengths[pos] = previous;
                    pos += 1;
                }
            }
            17 => {
                let repeat = 3 + reader.bits(3)? as usize;
                for _ in 0..repeat {
                    if pos >= lengths.len() {
                        return Err("Source PNG code length table is too long".to_owned());
                    }
                    lengths[pos] = 0;
                    pos += 1;
                }
            }
            18 => {
                let repeat = 11 + reader.bits(7)? as usize;
                for _ in 0..repeat {
                    if pos >= lengths.len() {
                        return Err("Source PNG code length table is too long".to_owned());
                    }
                    lengths[pos] = 0;
                    pos += 1;
                }
            }
            _ => return Err("Source PNG contains an unknown code-length symbol".to_owned()),
        }
    }
    Ok((
        huffman_build(&lengths[..hlit])?,
        huffman_build(&lengths[hlit..])?,
    ))
}

fn fixed_literal_code() -> HuffmanCode {
    let mut lengths = [0u8; 288];
    for (symbol, length) in lengths.iter_mut().enumerate() {
        *length = match symbol {
            0..=143 => 8,
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    huffman_build(&lengths).expect("fixed literal Huffman table is valid")
}

fn fixed_distance_code() -> HuffmanCode {
    huffman_build(&[5u8; 30]).expect("fixed distance Huffman table is valid")
}

fn inflate(data: &[u8], budget_bytes: usize) -> R<Vec<u8>> {
    if data.len() < 6 {
        return Err("Source PNG zlib stream is truncated".to_owned());
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 {
        return Err("Source PNG zlib compression method is unsupported".to_owned());
    }
    if (cmf >> 4) > 7 {
        return Err("Source PNG zlib window size is unsupported".to_owned());
    }
    if ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return Err("Source PNG zlib header check failed".to_owned());
    }
    if (flg & 0x20) != 0 {
        return Err("Source PNG zlib preset dictionary is unsupported".to_owned());
    }
    let deflate = &data[2..];
    let mut reader = BitReader::new(deflate);
    let mut out = Vec::new();
    loop {
        let final_block = reader.bits(1)? == 1;
        let kind = reader.bits(2)?;
        match kind {
            0 => {
                reader.align();
                let byte_offset = reader.bit / 8;
                if byte_offset + 4 > deflate.len() {
                    return Err("Source PNG stored block is truncated".to_owned());
                }
                let length = u16::from_le_bytes([deflate[byte_offset], deflate[byte_offset + 1]]);
                let complement =
                    u16::from_le_bytes([deflate[byte_offset + 2], deflate[byte_offset + 3]]);
                if length != !complement {
                    return Err("Source PNG stored block is corrupt".to_owned());
                }
                let block_start = byte_offset + 4;
                let block_end = block_start + usize::from(length);
                if block_end > deflate.len() {
                    return Err("Source PNG stored block is truncated".to_owned());
                }
                if out.len().saturating_add(usize::from(length)) > budget_bytes {
                    return Err(format!("Source PNG exceeds the {budget_bytes}-byte budget"));
                }
                out.try_reserve(usize::from(length))
                    .map_err(|e| format!("Cannot allocate PNG inflate buffer: {e}"))?;
                out.extend_from_slice(&deflate[block_start..block_end]);
                reader.bit = block_end * 8;
            }
            1 | 2 => {
                let (literal, distance) = if kind == 1 {
                    (fixed_literal_code(), fixed_distance_code())
                } else {
                    read_dynamic_trees(&mut reader)?
                };
                loop {
                    let symbol = huffman_decode(&mut reader, &literal)?;
                    match symbol {
                        0..=255 => {
                            if out.len().saturating_add(1) > budget_bytes {
                                return Err(format!(
                                    "Source PNG exceeds the {budget_bytes}-byte budget"
                                ));
                            }
                            out.push(symbol as u8);
                        }
                        256 => break,
                        length_symbol => {
                            let index =
                                usize::from(length_symbol).checked_sub(257).ok_or_else(|| {
                                    "Source PNG carries an unknown length code".to_owned()
                                })?;
                            if index >= PNG_LENGTH_EXTRA.len() {
                                return Err("Source PNG carries an unknown length code".to_owned());
                            }
                            let length = u32::from(PNG_LENGTH_BASE[index])
                                + reader.bits(usize::from(PNG_LENGTH_EXTRA[index]))?;
                            let distance_symbol = huffman_decode(&mut reader, &distance)?;
                            let distance_index = usize::from(distance_symbol);
                            if distance_index >= PNG_DISTANCE_EXTRA.len() {
                                return Err(
                                    "Source PNG carries an unknown distance code".to_owned()
                                );
                            }
                            let distance = u32::from(PNG_DISTANCE_BASE[distance_index])
                                + reader.bits(usize::from(PNG_DISTANCE_EXTRA[distance_index]))?;
                            if distance == 0 || distance as usize > out.len() {
                                return Err(
                                    "Source PNG distance reaches before the picture".to_owned()
                                );
                            }
                            if out.len().saturating_add(length as usize) > budget_bytes {
                                return Err(format!(
                                    "Source PNG exceeds the {budget_bytes}-byte budget"
                                ));
                            }
                            out.try_reserve(length as usize)
                                .map_err(|e| format!("Cannot allocate PNG inflate buffer: {e}"))?;
                            let start = out.len() - distance as usize;
                            for offset in 0..length as usize {
                                let byte = out[start + offset];
                                out.push(byte);
                            }
                        }
                    }
                }
            }
            _ => return Err("Source PNG carries an unknown block type".to_owned()),
        }
        if final_block {
            break;
        }
    }
    reader.align();
    let trailer = reader.bit / 8;
    if trailer + 4 > deflate.len() {
        return Err("Source PNG zlib checksum is truncated".to_owned());
    }
    let expected_adler = u32::from_be_bytes([
        deflate[trailer],
        deflate[trailer + 1],
        deflate[trailer + 2],
        deflate[trailer + 3],
    ]);
    if adler32(&out) != expected_adler {
        return Err("Source PNG zlib checksum does not match".to_owned());
    }
    Ok(out)
}

fn paeth_predictor(left: u32, up: u32, up_left: u32) -> u32 {
    let (left, up, up_left) = (i64::from(left), i64::from(up), i64::from(up_left));
    let p = left + up - up_left;
    let pa = (p - left).abs();
    let pb = (p - up).abs();
    let pc = (p - up_left).abs();
    if pa <= pb && pa <= pc {
        left as u32
    } else if pb <= pc {
        up as u32
    } else {
        up_left as u32
    }
}

fn defilter(kind: u8, current: &mut [u8], previous: &[u8], bpp: usize) -> R<()> {
    let stride = current.len();
    match kind {
        0 => {}
        1 => {
            for x in bpp..stride {
                current[x] = current[x].wrapping_add(current[x - bpp]);
            }
        }
        2 => {
            for x in 0..stride {
                current[x] = current[x].wrapping_add(previous[x]);
            }
        }
        3 => {
            for x in 0..stride {
                let left = if x >= bpp { u32::from(current[x - bpp]) } else { 0 };
                let up = u32::from(previous[x]);
                current[x] = current[x].wrapping_add(((left + up) / 2) as u8);
            }
        }
        4 => {
            for x in 0..stride {
                let left = if x >= bpp { u32::from(current[x - bpp]) } else { 0 };
                let up = u32::from(previous[x]);
                let up_left = if x >= bpp { u32::from(previous[x - bpp]) } else { 0 };
                current[x] = current[x].wrapping_add(paeth_predictor(left, up, up_left) as u8);
            }
        }
        _ => return Err(format!("Source PNG row filter {kind} is unsupported")),
    }
    Ok(())
}

/// Decode PNG bytes into straight normalized `f32` RGBA pixels, preserving
/// full 16-bit PNG sample precision without downsampling to 8-bit.
pub fn decode_png_rgba_f32(data: &[u8]) -> R<(u32, u32, Vec<[f32; 4]>)> {
    if data.len() < 8 || data[..8] != PNG_SIGNATURE {
        return Err("Source image is not a PNG".to_owned());
    }
    let budget = image_budget_bytes();
    let mut offset = 8;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut depth = 0u8;
    let mut color = 0u8;
    let mut interlace = 0u8;
    let mut compression = 0u8;
    let mut filter = 0u8;
    let mut palette = Vec::new();
    let mut transparency = None;
    let mut compressed = Vec::new();
    let mut ended = false;
    while offset < data.len() {
        if offset + 12 > data.len() {
            return Err("Source PNG is truncated".to_owned());
        }
        let length = be_u32(&data[offset..])? as usize;
        let kind = [
            data[offset + 4],
            data[offset + 5],
            data[offset + 6],
            data[offset + 7],
        ];
        let name = chunk_name(&kind);
        let chunk_end = offset
            .checked_add(12)
            .and_then(|n| n.checked_add(length))
            .ok_or_else(|| "Source PNG chunk length overflows".to_owned())?;
        if chunk_end > data.len() {
            return Err("Source PNG chunk is truncated".to_owned());
        }
        let payload = &data[offset + 8..offset + 8 + length];
        let expected_crc = be_u32(&data[offset + 8 + length..])?;
        if crc32_chunk(&kind, payload) != expected_crc {
            return Err(format!("Source PNG {name} CRC does not match"));
        }
        match name {
            "IHDR" => {
                if length != 13 {
                    return Err("Source PNG IHDR has the wrong length".to_owned());
                }
                width = be_u32(payload)?;
                height = be_u32(&payload[4..])?;
                depth = payload[8];
                color = payload[9];
                compression = payload[10];
                filter = payload[11];
                interlace = payload[12];
                if width == 0 || height == 0 {
                    return Err("Source PNG carries a zero dimension".to_owned());
                }
            }
            "PLTE" => {
                if length % 3 != 0 || length > 768 {
                    return Err("Source PNG palette is malformed".to_owned());
                }
                palette = payload.to_vec();
            }
            "tRNS" => {
                transparency = Some(payload.to_vec());
            }
            "IDAT" => {
                if compressed.len().saturating_add(length) > budget {
                    return Err(format!("Source PNG exceeds the {budget}-byte budget"));
                }
                compressed
                    .try_reserve(length)
                    .map_err(|e| format!("Cannot allocate PNG IDAT buffer: {e}"))?;
                compressed.extend_from_slice(payload);
            }
            "IEND" => {
                ended = true;
                break;
            }
            _ => {}
        }
        offset = chunk_end;
    }
    if !ended || width == 0 || height == 0 {
        return Err("Source PNG is missing IHDR or IEND".to_owned());
    }
    if compression != 0 || filter != 0 || interlace > 1 {
        return Err("Source PNG uses an unsupported compression, filter, or interlace".to_owned());
    }
    let channels = match color {
        0 => 1u8,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => return Err("Source PNG colour type is unsupported".to_owned()),
    };
    if color == 3 && palette.is_empty() {
        return Err("Source PNG indexed image is missing PLTE".to_owned());
    }
    let allowed_depths: &[u8] = match color {
        0 => &[1, 2, 4, 8, 16],
        3 => &[1, 2, 4, 8],
        _ => &[8, 16],
    };
    if !allowed_depths.contains(&depth) {
        return Err(format!(
            "Source PNG depth {depth} is unsupported for colour type {color}"
        ));
    }
    validate_rgba_f32_budget(width, height, budget)?;
    let filter_overhead = if interlace == 0 {
        height as usize
    } else {
        (height as usize).saturating_mul(2)
    };
    let raw = inflate(&compressed, budget.saturating_add(filter_overhead))?;
    let bpp = (usize::from(channels) * usize::from(depth)).div_ceil(8).max(1);
    let total = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "Source PNG pixel count overflow".to_owned())?;
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(total)
        .map_err(|e| format!("Cannot allocate PNG pixel buffer ({width}x{height}): {e}"))?;
    pixels.resize(total, [0.0f32; 4]);
    let sample_f32 = |row: &[u8], x: u32| -> R<[f32; 4]> {
        let d = usize::from(depth);
        let c = usize::from(channels);
        let max_v = ((1u32 << depth) - 1) as f32;
        let read_bits = |bit: usize, bits: usize| -> R<u32> {
            let mut value = 0u32;
            for b in 0..bits {
                let pos = bit + b;
                let src = *row
                    .get(pos / 8)
                    .ok_or_else(|| "Source PNG sample is truncated".to_owned())?;
                value = (value << 1) | u32::from((src >> (7 - (pos % 8))) & 1);
            }
            Ok(value)
        };
        let base = x as usize * c * d;
        match color {
            0 => {
                let v = read_bits(base, d)?;
                let g = v as f32 / max_v;
                let a = transparency
                    .as_deref()
                    .map(|t| {
                        if t.len() == 2 && u32::from(u16::from_be_bytes([t[0], t[1]])) == v {
                            0.0
                        } else {
                            1.0
                        }
                    })
                    .unwrap_or(1.0);
                Ok([g, g, g, a])
            }
            2 => {
                let r = read_bits(base, d)?;
                let g = read_bits(base + d, d)?;
                let b = read_bits(base + 2 * d, d)?;
                let a = transparency
                    .as_deref()
                    .map(|t| {
                        if t.len() == 6
                            && u32::from(u16::from_be_bytes([t[0], t[1]])) == r
                            && u32::from(u16::from_be_bytes([t[2], t[3]])) == g
                            && u32::from(u16::from_be_bytes([t[4], t[5]])) == b
                        {
                            0.0
                        } else {
                            1.0
                        }
                    })
                    .unwrap_or(1.0);
                Ok([r as f32 / max_v, g as f32 / max_v, b as f32 / max_v, a])
            }
            3 => {
                let idx = read_bits(base, d)? as usize;
                let start = idx * 3;
                if start + 2 >= palette.len() {
                    return Err("Source PNG palette index out of range".to_owned());
                }
                let a = transparency
                    .as_deref()
                    .and_then(|t| t.get(idx).copied())
                    .unwrap_or(255);
                Ok([
                    palette[start] as f32 / 255.0,
                    palette[start + 1] as f32 / 255.0,
                    palette[start + 2] as f32 / 255.0,
                    a as f32 / 255.0,
                ])
            }
            4 => {
                let g = read_bits(base, d)? as f32 / max_v;
                let a = read_bits(base + d, d)? as f32 / max_v;
                Ok([g, g, g, a])
            }
            6 => {
                let r = read_bits(base, d)? as f32 / max_v;
                let g = read_bits(base + d, d)? as f32 / max_v;
                let b = read_bits(base + 2 * d, d)? as f32 / max_v;
                let a = read_bits(base + 3 * d, d)? as f32 / max_v;
                Ok([r, g, b, a])
            }
            _ => Err("Source PNG colour type is unsupported".to_owned()),
        }
    };
    let mut input = 0usize;
    if interlace == 0 {
        let stride = (width as usize * usize::from(channels) * usize::from(depth)).div_ceil(8);
        let expected_raw = (stride + 1)
            .checked_mul(height as usize)
            .ok_or_else(|| "Source PNG dimensions overflow".to_owned())?;
        if raw.len() < expected_raw {
            return Err("Source PNG pixel data is truncated".to_owned());
        }
        let mut previous = vec![0u8; stride];
        let mut current = vec![0u8; stride];
        for y in 0..height {
            let filter_kind = raw[input];
            input += 1;
            current.copy_from_slice(&raw[input..input + stride]);
            input += stride;
            defilter(filter_kind, &mut current, &previous, bpp)?;
            let row_off = y as usize * width as usize;
            for x in 0..width {
                pixels[row_off + x as usize] = sample_f32(&current, x)?;
            }
            previous.copy_from_slice(&current);
        }
    } else {
        const ADAM7: [(u32, u32, u32, u32); 7] = [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ];
        for (x0, y0, dx, dy) in ADAM7 {
            if x0 >= width || y0 >= height {
                continue;
            }
            let pass_w = (width - x0).div_ceil(dx);
            let pass_h = (height - y0).div_ceil(dy);
            let stride =
                (pass_w as usize * usize::from(channels) * usize::from(depth)).div_ceil(8);
            let pass_bytes = (stride + 1)
                .checked_mul(pass_h as usize)
                .ok_or_else(|| "Source PNG dimensions overflow".to_owned())?;
            if input.saturating_add(pass_bytes) > raw.len() {
                return Err("Source PNG pixel data is truncated".to_owned());
            }
            let mut previous = vec![0u8; stride];
            let mut current = vec![0u8; stride];
            for py in 0..pass_h {
                let filter_kind = raw[input];
                input += 1;
                current.copy_from_slice(&raw[input..input + stride]);
                input += stride;
                defilter(filter_kind, &mut current, &previous, bpp)?;
                let y = (y0 + py * dy) as usize;
                for px in 0..pass_w {
                    let x = (x0 + px * dx) as usize;
                    pixels[y * width as usize + x] = sample_f32(&current, px)?;
                }
                previous.copy_from_slice(&current);
            }
        }
    }
    Ok((width, height, pixels))
}

/// Decode uncompressed 24/32-bit BI_RGB BMP bytes into normalized `f32` RGBA pixels.
pub fn decode_bmp_rgba_f32(data: &[u8], path: &Path) -> R<(u32, u32, Vec<[f32; 4]>)> {
    if data.len() < 54 {
        return Err(format!("{}: BMP header is truncated", path.display()));
    }
    if &data[..2] != b"BM" {
        return Err(format!("{}: BMP signature is missing", path.display()));
    }
    let pixel_offset = u32::from_le_bytes([data[10], data[11], data[12], data[13]]) as usize;
    let header_size = u32::from_le_bytes([data[14], data[15], data[16], data[17]]) as usize;
    if header_size < 40 {
        return Err(format!(
            "{}: BMP header size {header_size} is unsupported",
            path.display()
        ));
    }
    let min_offset = 14usize
        .checked_add(header_size)
        .ok_or_else(|| format!("{}: BMP header size overflows", path.display()))?;
    if pixel_offset < min_offset || pixel_offset > data.len() {
        return Err(format!(
            "{}: BMP pixel offset {pixel_offset} is invalid",
            path.display()
        ));
    }
    let width = i32::from_le_bytes([data[18], data[19], data[20], data[21]]);
    let height = i32::from_le_bytes([data[22], data[23], data[24], data[25]]);
    let planes = u16::from_le_bytes([data[26], data[27]]);
    let bpp = u16::from_le_bytes([data[28], data[29]]);
    let compression = u32::from_le_bytes([data[30], data[31], data[32], data[33]]);
    if planes != 1 {
        return Err(format!(
            "{}: BMP plane count {planes} is unsupported",
            path.display()
        ));
    }
    if compression != 0 {
        return Err(format!(
            "{}: BMP compression {compression} is unsupported; expected BI_RGB",
            path.display()
        ));
    }
    if bpp != 24 && bpp != 32 {
        return Err(format!("{}: BMP depth {bpp} is unsupported", path.display()));
    }
    if width <= 0 || height == 0 {
        return Err(format!(
            "{}: BMP dimensions {width}x{height} are unsupported",
            path.display()
        ));
    }
    let top_down = height < 0;
    let width = width as u32;
    let height = height.unsigned_abs();
    let channels = usize::from(bpp) / 8;
    let stride = (width as usize * channels + 3) / 4 * 4;
    validate_rgba_f32_budget(width, height, image_budget_bytes())?;
    let required = stride
        .checked_mul(height as usize)
        .and_then(|bytes| pixel_offset.checked_add(bytes))
        .ok_or_else(|| format!("{}: BMP pixel data size overflows", path.display()))?;
    if data.len() < required {
        return Err(format!("{}: BMP pixel data is truncated", path.display()));
    }
    let total = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| format!("{}: BMP pixel count overflow", path.display()))?;
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(total)
        .map_err(|e| format!("{}: cannot allocate BMP pixel buffer ({width}x{height}): {e}", path.display()))?;
    pixels.resize(total, [0.0f32; 4]);
    for row in 0..height {
        let source_row = if top_down { row } else { height - 1 - row };
        let base = pixel_offset + source_row as usize * stride;
        let dst_row = row as usize * width as usize;
        for x in 0..width as usize {
            let pixel = base + x * channels;
            pixels[dst_row + x] = [
                data[pixel + 2] as f32 / 255.0,
                data[pixel + 1] as f32 / 255.0,
                data[pixel] as f32 / 255.0,
                if channels == 4 {
                    data[pixel + 3] as f32 / 255.0
                } else {
                    1.0
                },
            ];
        }
    }
    Ok((width, height, pixels))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_budget::{enter_local_config, BudgetConfig, Ceiling, ResourceMode};

    fn png_chunk(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + payload.len());
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        out.extend_from_slice(&crc32_chunk(kind, payload).to_be_bytes());
        out
    }

    fn stored_zlib(raw: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78, 0x01];
        let mut remaining = raw;
        while !remaining.is_empty() || out.len() == 2 {
            let take = remaining.len().min(65_535);
            let is_final = take == remaining.len();
            out.push(u8::from(is_final));
            let len = take as u16;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(&remaining[..take]);
            remaining = &remaining[take..];
            if is_final {
                break;
            }
        }
        out.extend_from_slice(&adler32(raw).to_be_bytes());
        out
    }

    fn build_rgb_png_with_extra_chunks(
        width: u32,
        height: u32,
        rgb: [u8; 3],
        extra_chunks: usize,
    ) -> Vec<u8> {
        let mut png = PNG_SIGNATURE.to_vec();
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
        for _ in 0..extra_chunks {
            png.extend_from_slice(&png_chunk(b"tEXt", b"k\0v"));
        }
        let mut raw = Vec::with_capacity(height as usize * (1 + width as usize * 3));
        for _ in 0..height {
            raw.push(0);
            for _ in 0..width {
                raw.extend_from_slice(&rgb);
            }
        }
        let zlib = stored_zlib(&raw);
        png.extend_from_slice(&png_chunk(b"IDAT", &zlib));
        png.extend_from_slice(&png_chunk(b"IEND", &[]));
        png
    }

    #[test]
    fn image_budget_follows_runtime_resource_mode_without_fixed_clamps() {
        // 1. Explicit ceiling below 64 MiB must NOT be clamped up to 64 MiB.
        {
            let mut cfg = BudgetConfig::new(ResourceMode::Standard);
            cfg.ceiling = Ceiling::Bytes(16 * 1024);
            let _guard = enter_local_config(cfg);
            assert_eq!(active_image_budget_bytes(), 16 * 1024);
            // 64x64 RGBA f32 needs 65,536 bytes > 16 KiB -> refused by active budget.
            let png = build_rgb_png_with_extra_chunks(64, 64, [20, 140, 220], 0);
            let err = decode_png_rgba_f32(&png).expect_err("tight runtime ceiling must apply");
            assert!(err.contains("exceeding budget 16384"), "{err}");
        }

        // 2. Standard/Performance ceiling above 1 GiB must NOT be clamped down to 1 GiB.
        {
            let mut cfg = BudgetConfig::new(ResourceMode::Performance);
            cfg.ceiling = Ceiling::Auto;
            let _guard = enter_local_config(cfg);
            let expected =
                usize::try_from(crate::memory_budget::shared_system_policy().system_ceiling())
                    .unwrap_or(usize::MAX);
            assert_eq!(active_image_budget_bytes(), expected);
            assert!(
                expected > 1024 * 1024 * 1024,
                "host performance ceiling ({expected}) must not be clamped to 1 GiB"
            );
        }

        // 3. YOLO mode removes software image budget caps completely.
        {
            let _guard = enter_local_config(BudgetConfig::new(ResourceMode::Yolo));
            assert_eq!(active_image_budget_bytes(), usize::MAX);
        }
    }

    #[test]
    fn decode_png_handles_more_than_8192_chunks() {
        let png = build_rgb_png_with_extra_chunks(4, 2, [0x12, 0x80, 0xE4], 9_000);
        let (w, h, pixels) =
            decode_png_rgba_f32(&png).expect("PNG with >8192 valid chunks must decode");
        assert_eq!((w, h), (4, 2));
        assert_eq!(pixels.len(), 8);
        assert!((pixels[0][0] - (0x12 as f32 / 255.0)).abs() < 1e-5);
        assert!((pixels[0][1] - (0x80 as f32 / 255.0)).abs() < 1e-5);
        assert!((pixels[0][2] - (0xE4 as f32 / 255.0)).abs() < 1e-5);
        assert_eq!(pixels[0][3], 1.0);
    }
}
