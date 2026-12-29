use super::{Rgba, R};

fn picture_budget(
    raw: usize,
    stride: usize,
    pixels: usize,
) -> R<crate::memory_budget::DispatchLease> {
    let required = raw
        .checked_add(
            stride
                .checked_mul(2)
                .ok_or("picture memory size overflow")?,
        )
        .and_then(|n| n.checked_add(pixels))
        .ok_or("picture memory size overflow")?;
    let policy = crate::memory_budget::shared_system_policy();
    crate::memory_budget::reserve_dispatch(
        &policy,
        u64::try_from(required).map_err(|_| "picture memory size overflow".to_string())?,
        None,
    )
}

fn grow(out: &mut Vec<u8>, additional: usize) -> R<()> {
    out.try_reserve(additional)
        .map_err(|_| "picture allocation exceeds available memory".to_string())
}

fn zeroed_bytes(len: usize) -> R<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| "picture allocation exceeds available memory".to_string())?;
    bytes.resize(len, 0);
    Ok(bytes)
}

fn blank_pixels(len: usize) -> R<Vec<Rgba>> {
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(len)
        .map_err(|_| "picture allocation exceeds available memory".to_string())?;
    pixels.resize(len, Rgba::transparent());
    Ok(pixels)
}

// ---------------------------------------------------------------------------

/// One decoded picture.
#[derive(Clone, Debug)]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    /// The pixels, straight alpha, row by row.
    pub pixels: Vec<Rgba>,
}

impl Picture {
    /// The picture of one flat colour.
    pub fn solid(width: u32, height: u32, color: Rgba) -> Self {
        Self {
            width,
            height,
            pixels: vec![color; width as usize * height as usize],
        }
    }

    /// The share of the full scale one pixel carries, or zero outside the
    /// picture.
    pub fn sample(&self, x: u32, y: u32) -> Rgba {
        if x >= self.width || y >= self.height {
            return Rgba::transparent();
        }
        self.pixels[y as usize * self.width as usize + x as usize]
    }
}

/// The bits of a compressed stream, read from the least significant end.
struct BitReader<'a> {
    data: &'a [u8],
    position: usize,
    held: u32,
    held_bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], position: usize) -> Self {
        Self {
            data,
            position,
            held: 0,
            held_bits: 0,
        }
    }

    fn bits(&mut self, count: u32) -> R<u32> {
        while self.held_bits < count {
            let byte = *self
                .data
                .get(self.position)
                .ok_or_else(|| "a compressed stream ends inside a code".to_string())?;
            self.position += 1;
            self.held |= u32::from(byte) << self.held_bits;
            self.held_bits += 8;
        }
        let value = self.held & ((1u32 << count) - 1);
        self.held >>= count;
        self.held_bits -= count;
        Ok(value)
    }

    fn align(&mut self) {
        self.held = 0;
        self.held_bits = 0;
    }
}

/// One Huffman code, held as the run lengths and symbol order a canonical
/// decode walks.
struct HuffmanCode {
    counts: Vec<u16>,
    symbols: Vec<u16>,
}

impl HuffmanCode {
    fn new(lengths: &[u8]) -> R<Self> {
        let longest = lengths.iter().copied().max().unwrap_or(0);
        let mut counts = vec![0u16; usize::from(longest) + 1];
        for length in lengths {
            if *length > 0 {
                counts[usize::from(*length)] += 1;
            }
        }
        let mut available = 1i32;
        for count in counts.iter().skip(1) {
            available = available.saturating_mul(2) - i32::from(*count);
            if available < 0 {
                return Err("a compressed stream has an oversubscribed code tree".to_string());
            }
        }
        let mut offsets = vec![0u16; counts.len() + 1];
        for index in 1..counts.len() {
            offsets[index] = offsets[index - 1] + counts[index - 1];
        }
        let total = usize::from(offsets[counts.len() - 1]) + usize::from(counts[counts.len() - 1]);
        let mut symbols = vec![0u16; total];
        for (symbol, length) in lengths.iter().enumerate() {
            if *length > 0 {
                let index = usize::from(offsets[usize::from(*length)]);
                symbols[index] = symbol as u16;
                offsets[usize::from(*length)] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, reader: &mut BitReader) -> R<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for length in 1..self.counts.len() {
            code |= reader.bits(1)? as i32;
            let count = i32::from(self.counts[length]);
            if code - first < count {
                let symbol = usize::try_from(index + (code - first))
                    .map_err(|_| "a compressed stream holds a broken code".to_string())?;
                return self
                    .symbols
                    .get(symbol)
                    .copied()
                    .ok_or_else(|| "a compressed stream holds a broken code".to_string());
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("a compressed stream holds an unknown code".to_string())
    }
}

/// The fixed literal and distance codes every compressed stream may use.
fn fixed_codes() -> (HuffmanCode, HuffmanCode) {
    let mut literal_lengths = vec![0u8; 288];
    for (symbol, length) in literal_lengths.iter_mut().enumerate() {
        *length = match symbol {
            0..=143 => 8,
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    let distance_lengths = vec![5u8; 30];
    let literals =
        HuffmanCode::new(&literal_lengths).expect("the fixed literal code is always well formed");
    let distances =
        HuffmanCode::new(&distance_lengths).expect("the fixed distance code is well formed");
    (literals, distances)
}

const LENGTH_BASE: [u32; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DISTANCE_BASE: [u32; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Undo the zlib wrapper and the compressed blocks inside it.
fn inflate(data: &[u8], expected: usize) -> R<Vec<u8>> {
    if data.len() < 2 {
        return Err("a compressed stream is too short to inflate".to_string());
    }
    if data[0] >> 4 != 8 || (u16::from(data[0]) << 8 | u16::from(data[1])) % 31 != 0 {
        return Err("a compressed stream does not carry a zlib header".to_string());
    }
    let mut reader = BitReader::new(data, 2);
    let mut out = Vec::new();
    loop {
        let final_block = reader.bits(1)? == 1;
        let kind = reader.bits(2)?;
        match kind {
            0 => {
                reader.align();
                if reader.position + 4 > data.len() {
                    return Err("a stored block is cut short".to_string());
                }
                let length =
                    u16::from_le_bytes([data[reader.position], data[reader.position + 1]]) as usize;
                reader.position += 4;
                if reader.position + length > data.len() {
                    return Err("a stored block runs past the stream".to_string());
                }
                if length > expected.saturating_sub(out.len()) {
                    return Err("a compressed picture exceeds its declared size".to_string());
                }
                grow(&mut out, length)?;
                out.extend_from_slice(&data[reader.position..reader.position + length]);
                reader.position += length;
            }
            1 => {
                let (literals, distances) = fixed_codes();
                inflate_block(&mut reader, &mut out, &literals, &distances, expected)?;
            }
            2 => {
                let (literals, distances) = read_dynamic_codes(&mut reader)?;
                inflate_block(&mut reader, &mut out, &literals, &distances, expected)?;
            }
            _ => return Err("a compressed block carries an unknown type".to_string()),
        }
        if final_block {
            break;
        }
    }
    if out.len() != expected {
        return Err("a compressed picture has the wrong decoded size".to_string());
    }
    Ok(out)
}

fn read_dynamic_codes(reader: &mut BitReader) -> R<(HuffmanCode, HuffmanCode)> {
    let literal_count = usize::try_from(reader.bits(5)? + 257)
        .map_err(|_| "a code length table is cut short".to_string())?;
    let distance_count = usize::try_from(reader.bits(5)? + 1)
        .map_err(|_| "a code length table is cut short".to_string())?;
    let code_count = usize::try_from(reader.bits(4)? + 4)
        .map_err(|_| "a code length table is cut short".to_string())?;
    let mut code_lengths = [0u8; 19];
    for slot in 0..code_count {
        let index = CODE_LENGTH_ORDER[slot];
        code_lengths[index] = reader.bits(3)? as u8;
    }
    let code_order = HuffmanCode::new(&code_lengths)
        .map_err(|_| "a code length table holds a broken code".to_string())?;
    let mut lengths = vec![0u8; literal_count + distance_count];
    let mut written = 0usize;
    while written < lengths.len() {
        let symbol = code_order.decode(reader)?;
        match symbol {
            0..=15 => {
                lengths[written] = symbol as u8;
                written += 1;
            }
            16 => {
                if written == 0 {
                    return Err("a code length table repeats before it holds a length".to_string());
                }
                let previous = lengths[written - 1];
                let repeat = 3 + reader.bits(2)?;
                for _ in 0..repeat {
                    if written >= lengths.len() {
                        break;
                    }
                    lengths[written] = previous;
                    written += 1;
                }
            }
            17 => {
                let repeat = 3 + reader.bits(3)?;
                written = (written + repeat as usize).min(lengths.len());
            }
            18 => {
                let repeat = 11 + reader.bits(7)?;
                written = (written + repeat as usize).min(lengths.len());
            }
            other => {
                return Err(format!(
                    "a code length table holds the unknown length code {other}"
                ))
            }
        }
    }
    let literals = HuffmanCode::new(&lengths[..literal_count])
        .map_err(|_| "a compressed stream holds a broken literal code".to_string())?;
    let distances = HuffmanCode::new(&lengths[literal_count..])
        .map_err(|_| "a compressed stream holds a broken distance code".to_string())?;
    Ok((literals, distances))
}

fn inflate_block(
    reader: &mut BitReader,
    out: &mut Vec<u8>,
    literals: &HuffmanCode,
    distances: &HuffmanCode,
    expected: usize,
) -> R<()> {
    loop {
        let symbol = literals.decode(reader)?;
        match symbol {
            0..=255 => {
                if out.len() >= expected {
                    return Err("a compressed picture exceeds its declared size".to_string());
                }
                grow(out, 1)?;
                out.push(symbol as u8);
            }
            256 => return Ok(()),
            other => {
                let index = usize::try_from(other - 257)
                    .map_err(|_| "a compressed stream names an unknown length".to_string())?;
                if index >= LENGTH_BASE.len() {
                    return Err(format!(
                        "a compressed stream names the length symbol {other}"
                    ));
                }
                let length = LENGTH_BASE[index] + reader.bits(LENGTH_EXTRA[index])?;
                let distance_symbol = distances.decode(reader)?;
                let distance_index = usize::try_from(distance_symbol)
                    .map_err(|_| "a compressed stream names an unknown distance".to_string())?;
                if distance_index >= DISTANCE_BASE.len() {
                    return Err(format!(
                        "a compressed stream names the distance symbol {distance_symbol}"
                    ));
                }
                let distance =
                    DISTANCE_BASE[distance_index] + reader.bits(DISTANCE_EXTRA[distance_index])?;
                let distance = usize::try_from(distance)
                    .map_err(|_| "a compressed stream names an impossible distance".to_string())?;
                if distance > out.len() {
                    return Err("a compressed stream copies from before its own start".to_string());
                }
                let start = out.len() - distance;
                let length = usize::try_from(length)
                    .map_err(|_| "a compressed stream names an impossible length".to_string())?;
                if length > expected.saturating_sub(out.len()) {
                    return Err("a compressed picture exceeds its declared size".to_string());
                }
                grow(out, length)?;
                for offset in 0..length {
                    let byte = out[start + offset];
                    out.push(byte);
                }
            }
        }
    }
}

fn read_u32_be(bytes: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Undo the PNG signature, read its chunks, and turn its scanlines into one
/// picture. Every filter this format carries is undone here.
pub fn decode_png(bytes: &[u8]) -> R<Picture> {
    const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    if bytes.len() < 8 || bytes[..8] != SIGNATURE {
        return Err("a PNG picture does not carry the PNG signature".to_string());
    }
    let mut position = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut palette: Vec<[u8; 4]> = Vec::new();
    let mut transparency: Option<[u8; 4]> = None;
    let mut compressed = Vec::new();
    while position + 8 <= bytes.len() {
        let length = read_u32_be(bytes, position) as usize;
        let kind = &bytes[position + 4..position + 8];
        let start = position + 8;
        let end = start
            .checked_add(length)
            .ok_or_else(|| "a PNG chunk names an impossible length".to_string())?;
        if end.checked_add(4).is_none_or(|stop| stop > bytes.len()) {
            return Err("a PNG chunk runs past the end of the file".to_string());
        }
        let data = &bytes[start..end];
        match kind {
            b"IHDR" => {
                if length < 13 {
                    return Err("a PNG header chunk is too short".to_string());
                }
                width = read_u32_be(data, 0);
                height = read_u32_be(data, 4);
                depth = data[8];
                color_type = data[9];
                interlace = data[12];
            }
            b"PLTE" => {
                if length % 3 != 0 || length > 768 {
                    return Err("a PNG palette does not hold whole entries".to_string());
                }
                palette = data
                    .chunks_exact(3)
                    .map(|entry| [entry[0], entry[1], entry[2], 255])
                    .collect();
            }
            b"tRNS" => {
                if color_type == 3 && !data.is_empty() {
                    for (index, alpha) in data.iter().enumerate() {
                        if let Some(entry) = palette.get_mut(index) {
                            entry[3] = *alpha;
                        }
                    }
                } else if color_type == 0 && length >= 2 {
                    transparency = Some([
                        data[0],
                        data[0],
                        data[0],
                        if u16::from_be_bytes([data[0], data[1]]) == 0 {
                            0
                        } else {
                            255
                        },
                    ]);
                } else if color_type == 4 && length >= 2 {
                    transparency = Some([0, 0, 0, data[1]]);
                }
            }
            b"IDAT" => {
                compressed
                    .try_reserve(data.len())
                    .map_err(|_| "picture allocation exceeds available memory".to_string())?;
                compressed.extend_from_slice(data);
            }
            _ => {}
        }
        position = end + 4;
    }
    if width == 0 || height == 0 {
        return Err("a PNG picture names no pixels".to_string());
    }
    if interlace != 0 {
        return Err(
            "an interlaced PNG is not carried; save the picture without interlacing".to_string(),
        );
    }
    if !matches!(depth, 8 | 16) {
        return Err(format!(
            "a PNG picture holds {depth}-bit samples and this renderer carries 8 and 16"
        ));
    }
    let channels = match color_type {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        other => {
            return Err(format!(
            "a PNG picture carries colour type {other} and this renderer carries 0, 2, 3, 4 and 6"
        ))
        }
    };
    if compressed.is_empty() {
        return Err("a PNG picture carries no image data".to_string());
    }
    let bytes_per_pixel = (channels as usize) * usize::from(depth) / 8;
    let stride = (width as usize)
        .checked_mul(bytes_per_pixel)
        .ok_or_else(|| "a PNG picture names an impossible stride".to_string())?;
    let row_length = stride
        .checked_add(1)
        .ok_or_else(|| "a PNG picture names an impossible row".to_string())?;
    let expected = row_length
        .checked_mul(height as usize)
        .ok_or_else(|| "a PNG picture names an impossible size".to_string())?;
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "a PNG picture names an impossible pixel count".to_string())?;
    let pixel_bytes = pixel_count
        .checked_mul(std::mem::size_of::<Rgba>())
        .ok_or_else(|| "a PNG picture names an impossible pixel size".to_string())?;
    if expected > compressed.len().saturating_mul(4096) {
        return Err(
            "a PNG picture declares more scanline data than its compressed stream can hold"
                .to_string(),
        );
    }
    let _memory = picture_budget(expected, stride, pixel_bytes)?;
    let raw = inflate(&compressed, expected)?;
    let mut previous = zeroed_bytes(stride)?;
    let mut current = zeroed_bytes(stride)?;
    let mut pixels = blank_pixels(pixel_count)?;
    for row in 0..height as usize {
        let base = row * row_length;
        let filter = raw[base];
        current.fill(0);
        current.copy_from_slice(&raw[base + 1..base + row_length]);
        for index in 0..stride {
            let left = if index >= bytes_per_pixel {
                usize::from(current[index - bytes_per_pixel])
            } else {
                0
            };
            let up = usize::from(previous[index]);
            let up_left = if index >= bytes_per_pixel {
                usize::from(previous[index - bytes_per_pixel])
            } else {
                0
            };
            current[index] = match filter {
                0 => current[index],
                1 => current[index].wrapping_add(left as u8),
                2 => current[index].wrapping_add(up as u8),
                3 => current[index].wrapping_add(((left + up) / 2) as u8),
                4 => {
                    let paeth_left = left as i32 + up as i32 - up_left as i32;
                    let left_distance = (paeth_left - left as i32).abs();
                    let up_distance = (paeth_left - up as i32).abs();
                    let corner_distance = (paeth_left - up_left as i32).abs();
                    let predictor =
                        if left_distance <= up_distance && left_distance <= corner_distance {
                            left
                        } else if up_distance <= corner_distance {
                            up
                        } else {
                            up_left
                        };
                    current[index].wrapping_add(predictor as u8)
                }
                other => return Err(format!("a PNG scanline carries the unknown filter {other}")),
            };
        }
        previous.clone_from_slice(&current);
        for column in 0..width as usize {
            let sample = &current[column * bytes_per_pixel..(column + 1) * bytes_per_pixel];
            let color = match color_type {
                0 => {
                    let gray = sample[0];
                    let alpha = match transparency {
                        Some([_, _, _, transparent])
                            if gray == transparency.map_or(0, |t| t[0]) =>
                        {
                            transparent
                        }
                        _ => 255,
                    };
                    Rgba::new(gray, gray, gray, alpha)
                }
                2 => Rgba::new(sample[0], sample[1], sample[2], 255),
                3 => {
                    let index = usize::from(sample[0]);
                    let entry = palette
                        .get(index)
                        .copied()
                        .ok_or_else(|| "a PNG palette index is out of range".to_string())?;
                    Rgba::new(entry[0], entry[1], entry[2], entry[3])
                }
                4 => Rgba::new(sample[0], sample[0], sample[0], sample[1]),
                _ => Rgba::new(sample[0], sample[1], sample[2], sample[3]),
            };
            let color = if depth == 16 {
                // Sixteen-bit samples are held big endian; the high byte is the
                // share the picture shows.
                let mut widened = [0u8; 4];
                for channel in 0..bytes_per_pixel.min(4) {
                    widened[channel] = if channel % 2 == 0 { sample[channel] } else { 0 };
                }
                match color_type {
                    0 => Rgba::new(widened[0], widened[0], widened[0], 255),
                    2 => Rgba::new(widened[0], widened[1], widened[2], 255),
                    4 => Rgba::new(widened[0], widened[0], widened[0], widened[1]),
                    _ => Rgba::new(widened[0], widened[1], widened[2], widened[3]),
                }
            } else {
                color
            };
            pixels[row * width as usize + column] = color;
        }
    }
    Ok(Picture {
        width,
        height,
        pixels,
    })
}

/// Read an uncompressed Windows bitmap. The rows run bottom up and are padded
/// to a whole number of four-byte words.
pub fn decode_bmp(bytes: &[u8]) -> R<Picture> {
    if bytes.len() < 54 || &bytes[..2] != b"BM" {
        return Err("a bitmap does not carry the bitmap signature".to_string());
    }
    let data_offset = read_u32_le(bytes, 10) as usize;
    let header_size = read_u32_le(bytes, 14);
    if header_size < 40 {
        return Err("a bitmap header is smaller than a core header".to_string());
    }
    let width = read_u32_le(bytes, 18) as i32;
    let height = read_u32_le(bytes, 22);
    // The plane count and the pixel depth are one word each in the file
    // header; reading them as whole words would pull the depth into the
    // plane count and the compression into the depth.
    let planes = u16::from_le_bytes([bytes[26], bytes[27]]);
    let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
    let compression = read_u32_le(bytes, 30);
    if width <= 0 || height == 0 {
        return Err("a bitmap names no pixels".to_string());
    }
    if planes != 1 {
        return Err(format!(
            "a bitmap holds {planes} planes and this renderer carries one"
        ));
    }
    if compression != 0 {
        return Err(format!(
            "a bitmap is compressed with type {compression} and this renderer carries uncompressed bitmaps"
        ));
    }
    if bpp != 24 && bpp != 32 {
        return Err(format!(
            "a bitmap holds {bpp} bits per pixel and this renderer carries 24 and 32"
        ));
    }
    let width =
        usize::try_from(width).map_err(|_| "a bitmap names an impossible width".to_string())?;
    let height =
        usize::try_from(height).map_err(|_| "a bitmap names an impossible height".to_string())?;
    let bytes_per_pixel = (bpp as usize) / 8;
    let stride = width
        .checked_mul(bytes_per_pixel)
        .and_then(|n| n.checked_add(3))
        .map(|n| n / 4 * 4)
        .ok_or_else(|| "a bitmap names an impossible stride".to_string())?;
    let pixel_count = width
        .checked_mul(height)
        .ok_or_else(|| "a bitmap names an impossible pixel count".to_string())?;
    let pixel_bytes = pixel_count
        .checked_mul(std::mem::size_of::<Rgba>())
        .ok_or_else(|| "a bitmap names an impossible pixel size".to_string())?;
    let image_bytes = stride
        .checked_mul(height)
        .ok_or_else(|| "a bitmap names an impossible size".to_string())?;
    let _memory = picture_budget(image_bytes, 0, pixel_bytes)?;
    let end = data_offset
        .checked_add(image_bytes)
        .ok_or_else(|| "a bitmap names an impossible offset".to_string())?;
    if end > bytes.len() {
        return Err("a bitmap runs past the end of the file".to_string());
    }
    let mut pixels = blank_pixels(pixel_count)?;
    for row in 0..height {
        let source = height - 1 - row;
        let base = data_offset + source * stride;
        if base + stride > bytes.len() {
            return Err("a bitmap runs past the end of the file".to_string());
        }
        for column in 0..width {
            let at = base + column * bytes_per_pixel;
            let color = if bytes_per_pixel == 3 {
                Rgba::new(bytes[at + 2], bytes[at + 1], bytes[at], 255)
            } else {
                Rgba::new(bytes[at + 2], bytes[at + 1], bytes[at], bytes[at + 3])
            };
            pixels[row * width + column] = color;
        }
    }
    Ok(Picture {
        width: u32::try_from(width)
            .map_err(|_| "a bitmap names an impossible width".to_string())?,
        height: u32::try_from(height)
            .map_err(|_| "a bitmap names an impossible height".to_string())?,
        pixels,
    })
}

fn read_u32_le(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Decode the picture a document or a source names, from the bytes it holds.
pub fn decode_picture(bytes: &[u8]) -> R<Picture> {
    if bytes.len() >= 8 && bytes[..8] == [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a] {
        return decode_png(bytes);
    }
    if bytes.len() >= 2 && &bytes[..2] == b"BM" {
        return decode_bmp(bytes);
    }
    if bytes.len() >= 3 && bytes[..3] == [0xff, 0xd8, 0xff] {
        return Err("a JPEG picture is not carried; save the picture as PNG or BMP".to_string());
    }
    if bytes.len() >= 6 && (&bytes[..6] == b"GIF87a" || &bytes[..6] == b"GIF89a") {
        return Err("a GIF picture is not carried; save the picture as PNG or BMP".to_string());
    }
    Err("the picture is neither a PNG nor an uncompressed bitmap".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        let mut crc = !0u32;
        for byte in kind.iter().chain(body) {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xedb8_8320u32 & (0u32.wrapping_sub(crc & 1)));
            }
        }
        out.extend_from_slice(&(!crc).to_be_bytes());
    }

    fn png(width: u32, height: u32, zlib: &[u8]) -> Vec<u8> {
        let mut out = vec![0x89, b'P', b'N', b'G', 13, 10, 26, 10];
        let mut header = Vec::new();
        header.extend_from_slice(&width.to_be_bytes());
        header.extend_from_slice(&height.to_be_bytes());
        header.extend_from_slice(&[8, 6, 0, 0, 0]);
        chunk(&mut out, b"IHDR", &header);
        chunk(&mut out, b"IDAT", zlib);
        chunk(&mut out, b"IEND", &[]);
        out
    }

    fn stored(blocks: &[&[u8]]) -> Vec<u8> {
        let mut out = vec![0x78, 0x01];
        let mut a = 1u32;
        let mut b = 0u32;
        for (index, block) in blocks.iter().enumerate() {
            out.push(if index + 1 == blocks.len() { 1 } else { 0 });
            let len = block.len() as u16;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(block);
            for byte in *block {
                a = (a + u32::from(*byte)) % 65521;
                b = (b + a) % 65521;
            }
        }
        out.extend_from_slice(&((b << 16) | a).to_be_bytes());
        out
    }

    #[test]
    fn decodes_valid_two_block_png() {
        let image = png(1, 1, &stored(&[&[0, 12], &[34, 56, 255]]));
        let picture = decode_picture(&image).unwrap();
        assert_eq!((picture.width, picture.height), (1, 1));
        assert_eq!(picture.pixels[0], Rgba::new(12, 34, 56, 255));
    }

    #[test]
    fn rejects_extra_inflate_output_in_later_block() {
        let image = png(1, 1, &stored(&[&[0, 12, 34, 56, 255], &[9]]));
        assert!(decode_png(&image).is_err());
    }

    #[test]
    fn rejects_truncated_and_oversized_png() {
        assert!(decode_png(&png(1, 1, &stored(&[&[0, 12]]))).is_err());
        assert!(decode_png(&png(u32::MAX, u32::MAX, &stored(&[&[]]))).is_err());
        let mut broken = png(1, 1, &stored(&[&[0, 12, 34, 56, 255]]));
        broken.truncate(broken.len() - 2);
        assert!(decode_png(&broken).is_err());
    }

    #[test]
    fn rejects_oversized_bmp_before_allocation() {
        let mut bmp = vec![0u8; 54];
        bmp[0..2].copy_from_slice(b"BM");
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&i32::MAX.to_le_bytes());
        bmp[22..26].copy_from_slice(&u32::MAX.to_le_bytes());
        bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
        bmp[28..30].copy_from_slice(&32u16.to_le_bytes());
        assert!(decode_bmp(&bmp).is_err());
    }

    #[test]
    fn decodes_bitmap_and_rejects_oversubscribed_codes() {
        let mut bmp = vec![0u8; 58];
        bmp[0..2].copy_from_slice(b"BM");
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&1u32.to_le_bytes());
        bmp[22..26].copy_from_slice(&1u32.to_le_bytes());
        bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        bmp[54..58].copy_from_slice(&[56, 34, 12, 0]);
        assert_eq!(
            decode_bmp(&bmp).unwrap().pixels[0],
            Rgba::new(12, 34, 56, 255)
        );
        assert!(HuffmanCode::new(&[1, 1, 1]).is_err());
    }
}

// ---------------------------------------------------------------------------
