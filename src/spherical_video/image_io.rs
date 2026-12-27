//! The pictures a graphic overlay carries: PNG and PPM pictures decoded to
//! RGBA, and the pictures the renderings write.

/// A picture with an alpha channel: one byte per channel per pixel.
#[derive(Clone, Debug)]
pub struct RgbaImage {
    /// The columns the picture spans.
    pub width: usize,
    /// The rows the picture spans.
    pub height: usize,
    /// One entry per pixel: red, green, blue and alpha, each 0 to 255.
    pub pixels: Vec<[u8; 4]>,
}

impl RgbaImage {
    /// The colour at a point of the picture, or nothing outside it.
    pub fn at(&self, x: i64, y: i64) -> Option<[u8; 4]> {
        if x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64 {
            return None;
        }
        Some(self.pixels[y as usize * self.width + x as usize])
    }
}

/// The picture a set of bytes carries, by its signature.
pub fn decode(data: &[u8]) -> Result<RgbaImage, String> {
    if data.starts_with(&[0x89, b'P', b'N', b'G']) {
        decode_png(data)
    } else if data.starts_with(b"P6") || data.starts_with(b"P3") {
        decode_ppm(data)
    } else {
        Err("The graphic carries a picture format the overlay does not read".into())
    }
}

/// The Cyclic Redundancy Check of a run of bytes, as the picture chunks
/// carry it.
pub(super) fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for index in 0..256u32 {
        let mut value = index;
        for _ in 0..8 {
            value = if value & 1 != 0 {
                0xEDB8_8320 ^ (value >> 1)
            } else {
                value >> 1
            };
        }
        table[index as usize] = value;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc = table[((crc ^ u32::from(byte)) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

/// The Adler-32 check of a run of bytes, as the zlib stream carries it.
fn adler32(data: &[u8]) -> u32 {
    let mut first = 1u32;
    let mut second = 0u32;
    for &byte in data {
        first = (first + u32::from(byte)) % 65_521;
        second = (second + first) % 65_521;
    }
    (second << 16) | first
}

/// A reader that pulls the stream one bit at a time, least significant bit
/// first, the way the deflate stream carries it.
struct BitReader<'a> {
    data: &'a [u8],
    position: usize,
    bit: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> BitReader<'a> {
        BitReader {
            data,
            position: 0,
            bit: 0,
        }
    }

    /// The next `count` bits, least significant first.
    fn bits(&mut self, count: u32) -> Result<u32, String> {
        let mut value = 0u32;
        for index in 0..count {
            if self.position >= self.data.len() {
                return Err("The compressed stream ends in the middle of a code".into());
            }
            let bit = (self.data[self.position] >> self.bit) & 1;
            value |= (bit as u32) << index;
            self.bit += 1;
            if self.bit == 8 {
                self.bit = 0;
                self.position += 1;
            }
        }
        Ok(value)
    }

    /// Step to the next byte boundary, the way a stored block begins.
    fn align(&mut self) {
        if self.bit != 0 {
            self.bit = 0;
            self.position += 1;
        }
    }
}

/// A canonical Huffman table: the count of codes of every length and the
/// symbols they stand for, sorted by length.
struct HuffTable {
    counts: Vec<u16>,
    symbols: Vec<u16>,
}

impl HuffTable {
    fn build(lengths: &[u8], symbols: &[u16]) -> HuffTable {
        let mut counts = vec![0u16; 16];
        for &length in lengths {
            counts[length as usize] += 1;
        }
        let mut offsets = vec![0u16; 16];
        for length in 1..16 {
            offsets[length] = offsets[length - 1] + counts[length - 1];
        }
        let mut sorted = vec![0u16; symbols.len()];
        for index in 0..symbols.len() {
            let length = lengths[index] as usize;
            sorted[offsets[length] as usize] = symbols[index];
            offsets[length] += 1;
        }
        HuffTable {
            counts,
            symbols: sorted,
        }
    }

    /// The symbol the next bits name.
    fn decode(&self, reader: &mut BitReader) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = i32::from(self.counts[0]);
        for length in 1..=15 {
            code |= reader.bits(1)? as i32;
            let count = self.counts[length] as i32;
            if code - first < count {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("The compressed stream holds a code longer than fifteen bits".into())
    }
}

/// The fixed literal and length table, as the stored-free blocks carry it.
fn fixed_literal_table() -> HuffTable {
    let mut lengths = Vec::new();
    let mut symbols = Vec::new();
    for symbol in 0..=287u16 {
        let length = match symbol {
            0..=143 => 8,
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
        lengths.push(length);
        symbols.push(symbol);
    }
    HuffTable::build(&lengths, &symbols)
}

/// The fixed distance table.
fn fixed_distance_table() -> HuffTable {
    let lengths = vec![5u8; 30];
    let symbols: Vec<u16> = (0..30).collect();
    HuffTable::build(&lengths, &symbols)
}

/// The base length and extra bits of every length code.
const LENGTH_BASE: [u32; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
/// The base distance and extra bits of every distance code.
const DISTANCE_BASE: [u32; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// The codes of one block, until the end code closes the block.
fn inflate_block(
    reader: &mut BitReader,
    literals: &HuffTable,
    distances: &HuffTable,
    out: &mut crate::memory_budget::AccountedVec<u8>,
    limit: usize,
) -> Result<(), String> {
    loop {
        let symbol = literals.decode(reader)?;
        match symbol {
            0..=255 if out.len() < limit => out.push(symbol as u8)?,
            0..=255 => return Err("Inflated picture exceeds its dimensions".into()),
            256 => return Ok(()),
            257..=285 => {
                let index = (symbol - 257) as usize;
                let extra = reader.bits(LENGTH_EXTRA[index])?;
                let length = (LENGTH_BASE[index] + extra) as usize;
                let distance = distances.decode(reader)?;
                if distance >= 30 {
                    return Err("The compressed stream holds an unknown distance code".into());
                }
                let distance_extra = reader.bits(DISTANCE_EXTRA[distance as usize])?;
                let distance = (DISTANCE_BASE[distance as usize] + distance_extra) as usize;
                if distance > out.len() {
                    return Err("The compressed stream copies from before its start".into());
                }
                let start = out.len() - distance;
                if length > limit - out.len() {
                    return Err("Inflated picture exceeds its dimensions".into());
                }
                for offset in 0..length {
                    let byte = out.as_slice()[start + offset];
                    out.push(byte)?;
                }
            }
            _ => return Err("The compressed stream holds a code past the length codes".into()),
        }
    }
}

/// The order the code lengths of a dynamic block are carried in.
const LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// The bytes a zlib stream holds, expanded.
fn inflate(data: &[u8], expected: usize) -> Result<crate::memory_budget::AccountedVec<u8>, String> {
    if data.len() < 6 {
        return Err("The compressed stream is too short".into());
    }
    let header = (u16::from(data[0]) << 8) | u16::from(data[1]);
    if data[0] & 0x0F != 8 || header % 31 != 0 {
        return Err("The stream does not start with a zlib header".into());
    }
    let end = data.len() - 4;
    let out = inflate_raw(&data[2..end], Some(expected))?;
    if adler32(out.as_slice()).to_be_bytes() != data[end..] {
        return Err("Invalid picture data checksum".into());
    }
    Ok(out)
}

pub(super) fn inflate_raw(
    data: &[u8],
    expected: Option<usize>,
) -> Result<crate::memory_budget::AccountedVec<u8>, String> {
    let mut reader = BitReader::new(data);
    let limit = expected.unwrap_or(usize::MAX);
    let mut out = crate::memory_budget::AccountedVec::try_with_exact_capacity(
        expected.unwrap_or(data.len()),
        "spherical_video",
        "deflate output",
        false,
    )?;
    loop {
        let final_block = reader.bits(1)? == 1;
        let kind = reader.bits(2)?;
        match kind {
            0 => {
                reader.align();
                let length = reader.bits(16)? as usize;
                let inverted = reader.bits(16)?;
                if length as u32 ^ inverted != 0xFFFF {
                    return Err("The compressed stream carries a broken stored block".into());
                }
                if length > limit - out.len() {
                    return Err("Inflated picture exceeds its dimensions".into());
                }
                for _ in 0..length {
                    out.push(reader.bits(8)? as u8)?;
                }
            }
            1 => {
                let literals = fixed_literal_table();
                let distances = fixed_distance_table();
                inflate_block(&mut reader, &literals, &distances, &mut out, limit)?;
            }
            2 => {
                let literal_count = reader.bits(5)? as usize + 257;
                let distance_count = reader.bits(5)? as usize + 1;
                let code_count = reader.bits(4)? as usize + 4;
                let mut code_lengths = [0u8; 19];
                for index in 0..code_count {
                    code_lengths[LENGTH_ORDER[index]] = reader.bits(3)? as u8;
                }
                let code_symbols: Vec<u16> = (0..19).collect();
                let code_table = HuffTable::build(&code_lengths, &code_symbols);
                let mut lengths: Vec<u8> = Vec::new();
                while lengths.len() < literal_count + distance_count {
                    let symbol = code_table.decode(&mut reader)?;
                    match symbol {
                        0..=15 => lengths.push(symbol as u8),
                        16 => {
                            let previous = *lengths.last().ok_or_else(|| {
                                "The compressed stream repeats before it holds a length".to_string()
                            })?;
                            let repeats = 3 + reader.bits(2)? as usize;
                            for _ in 0..repeats {
                                lengths.push(previous);
                            }
                        }
                        17 => {
                            let repeats = 3 + reader.bits(3)? as usize;
                            for _ in 0..repeats {
                                lengths.push(0);
                            }
                        }
                        18 => {
                            let repeats = 11 + reader.bits(7)? as usize;
                            for _ in 0..repeats {
                                lengths.push(0);
                            }
                        }
                        _ => {
                            return Err(
                                "The compressed stream holds a code past the length codes".into()
                            );
                        }
                    }
                }
                if lengths.len() != literal_count + distance_count {
                    return Err("Invalid compressed code lengths".into());
                }
                let literals = HuffTable::build(
                    &lengths[..literal_count],
                    &(0..literal_count as u16).collect::<Vec<_>>(),
                );
                let distances = HuffTable::build(
                    &lengths[literal_count..],
                    &(0..distance_count as u16).collect::<Vec<_>>(),
                );
                inflate_block(&mut reader, &literals, &distances, &mut out, limit)?;
            }
            _ => return Err("The compressed stream carries an unknown block kind".into()),
        }
        if final_block {
            break;
        }
    }
    Ok(out)
}

/// The prediction the Paeth filter takes from the neighbours of a byte.
fn paeth_predictor(left: i64, up: i64, up_left: i64) -> u8 {
    let estimate = left + up - up_left;
    let distance_left = (estimate - left).abs();
    let distance_up = (estimate - up).abs();
    let distance_up_left = (estimate - up_left).abs();
    if distance_left <= distance_up && distance_left <= distance_up_left {
        left as u8
    } else if distance_up <= distance_up_left {
        up as u8
    } else {
        up_left as u8
    }
}

/// The picture rows with their filters undone, one row per line of bytes.
fn unfilter(
    raw: &[u8],
    height: usize,
    row_bytes: usize,
    bytes_per_pixel: usize,
) -> Result<Vec<u8>, String> {
    let mut out = super::zeroed(height.checked_mul(row_bytes).ok_or("Image size overflow")?)?;
    let mut source = 0usize;
    for row in 0..height {
        if source >= raw.len() {
            return Err("The picture data ends before the picture does".into());
        }
        let filter = raw[source];
        source += 1;
        let end = (source + row_bytes).min(raw.len());
        let line = &raw[source..end];
        if line.len() < row_bytes {
            return Err("The picture data ends in the middle of a row".into());
        }
        source += row_bytes;
        let row_start = row * row_bytes;
        let (head, tail) = out.split_at_mut(row_start);
        let current = &mut tail[..row_bytes];
        current.copy_from_slice(line);
        let previous: &[u8] = if row > 0 {
            &head[row_start - row_bytes..row_start]
        } else {
            &[]
        };
        match filter {
            0 => {}
            1 => {
                for index in bytes_per_pixel..row_bytes {
                    current[index] = current[index].wrapping_add(current[index - bytes_per_pixel]);
                }
            }
            2 => {
                for index in 0..row_bytes {
                    current[index] = current[index].wrapping_add(previous[index]);
                }
            }
            3 => {
                for index in 0..row_bytes {
                    let left = if index >= bytes_per_pixel {
                        i64::from(current[index - bytes_per_pixel])
                    } else {
                        0
                    };
                    let up = i64::from(previous.get(index).copied().unwrap_or(0));
                    current[index] = current[index].wrapping_add(((left + up) / 2) as u8);
                }
            }
            4 => {
                for index in 0..row_bytes {
                    let left = if index >= bytes_per_pixel {
                        i64::from(current[index - bytes_per_pixel])
                    } else {
                        0
                    };
                    let up = i64::from(previous.get(index).copied().unwrap_or(0));
                    let up_left = if index >= bytes_per_pixel {
                        i64::from(previous.get(index - bytes_per_pixel).copied().unwrap_or(0))
                    } else {
                        0
                    };
                    current[index] =
                        current[index].wrapping_add(paeth_predictor(left, up, up_left));
                }
            }
            other => {
                return Err(format!(
                    "The picture row carries an unknown filter type {other}"
                ))
            }
        }
    }
    Ok(out)
}

/// The PNG picture a set of bytes carries.
pub fn decode_png(data: &[u8]) -> Result<RgbaImage, String> {
    const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    if data.len() < 8 || data[..8] != SIGNATURE {
        return Err("The picture does not start with a PNG signature".into());
    }
    let mut position = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut transparency: Vec<u8> = Vec::new();
    let mut compressed: Vec<u8> = Vec::new();
    let mut header_seen = false;
    while position + 8 <= data.len() {
        let length = u32::from_be_bytes(data[position..position + 4].try_into().unwrap()) as usize;
        let kind = [
            data[position + 4],
            data[position + 5],
            data[position + 6],
            data[position + 7],
        ];
        let body_start = position + 8;
        let body_end = body_start + length;
        if body_end + 4 > data.len() {
            return Err("The picture carries a chunk past its end".into());
        }
        let body = &data[body_start..body_end];
        let stored = u32::from_be_bytes(data[body_end..body_end + 4].try_into().unwrap());
        if crc32(&data[position + 4..body_end]) != stored {
            return Err("The picture carries a chunk with a bad checksum".into());
        }
        match &kind {
            b"IHDR" => {
                if length < 13 {
                    return Err("The picture header is too short".into());
                }
                width = u32::from_be_bytes(body[0..4].try_into().unwrap()) as usize;
                height = u32::from_be_bytes(body[4..8].try_into().unwrap()) as usize;
                bit_depth = body[8];
                color_type = body[9];
                interlace = body[12];
                header_seen = true;
            }
            b"PLTE" => {
                palette = body
                    .chunks_exact(3)
                    .map(|entry| [entry[0], entry[1], entry[2]])
                    .collect();
            }
            b"tRNS" => transparency = body.to_vec(),
            b"IDAT" => compressed.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        position = body_end + 4;
    }
    if !header_seen || width == 0 || height == 0 {
        return Err("The picture carries no header".into());
    }
    if !matches!(bit_depth, 8 | 16) {
        return Err(format!(
            "The picture carries a bit depth of {bit_depth}, and the overlay reads 8 or 16"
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
                "The picture carries an unknown colour type {other}"
            ))
        }
    };
    if interlace != 0 {
        return Err("The picture is interlaced, and the overlay reads plain pictures".into());
    }
    let bytes_per_pixel = (channels * usize::from(bit_depth)).div_ceil(8);
    let row_bytes = width * bytes_per_pixel;
    let expected = height
        .checked_mul(1 + row_bytes)
        .ok_or("Image size overflow")?;
    let raw = inflate(&compressed, expected)?;
    if raw.len() < expected {
        return Err("The picture data ends before the picture does".into());
    }
    let flat = unfilter(raw.as_slice(), height, row_bytes, bytes_per_pixel)?;
    let mut pixels = super::zeroed(width.checked_mul(height).ok_or("Image size overflow")?)?;
    for index in 0..width * height {
        let start = index * bytes_per_pixel;
        let sample = |offset: usize| -> u8 { flat[start + offset.min(bytes_per_pixel - 1)] };
        let pixel = match color_type {
            0 => {
                let value = sample(0);
                [value, value, value, 255]
            }
            2 => {
                let mut alpha = 255u8;
                if transparency.len() >= 6 {
                    let key = [
                        u16::from(transparency[0]) << 8 | u16::from(transparency[1]),
                        u16::from(transparency[2]) << 8 | u16::from(transparency[3]),
                        u16::from(transparency[4]) << 8 | u16::from(transparency[5]),
                    ];
                    if bit_depth == 16 {
                        let value = [
                            (u16::from(sample(0)) << 8) | u16::from(sample(1)),
                            (u16::from(sample(2)) << 8) | u16::from(sample(3)),
                            (u16::from(sample(4)) << 8) | u16::from(sample(5)),
                        ];
                        alpha = if value == key { 0 } else { 255 };
                    } else {
                        let value = [sample(0), sample(1), sample(2)];
                        alpha = if value
                            .iter()
                            .zip(key.iter())
                            .all(|(v, k)| u16::from(*v) * 257 == *k)
                        {
                            0
                        } else {
                            255
                        };
                    }
                }
                [sample(0), sample(1), sample(2), alpha]
            }
            3 => {
                let entry = if bit_depth == 16 {
                    (usize::from(sample(0)) << 8) | usize::from(sample(1))
                } else {
                    usize::from(sample(0))
                };
                let colour = palette.get(entry).copied().unwrap_or([0, 0, 0]);
                let alpha = if transparency.len() > entry {
                    if transparency[entry] == 0 {
                        0
                    } else {
                        255
                    }
                } else {
                    255
                };
                [colour[0], colour[1], colour[2], alpha]
            }
            4 => {
                let value = sample(0);
                [value, value, value, sample(1)]
            }
            _ => [sample(0), sample(1), sample(2), sample(3)],
        };
        pixels[index] = pixel;
    }
    Ok(RgbaImage {
        width,
        height,
        pixels,
    })
}

/// The words a picture header carries: the magic, the width, the height and
/// the largest value, with the offsets that follow them.
pub(super) fn ppm_header(data: &[u8]) -> Result<(String, usize, usize, usize, usize), String> {
    let mut tokens: Vec<(String, usize)> = Vec::new();
    let mut position = 0usize;
    while position < data.len() && tokens.len() < 4 {
        let byte = data[position];
        position += 1;
        match byte {
            b'#' => {
                while position < data.len() && data[position] != b'\n' {
                    position += 1;
                }
                if position < data.len() {
                    position += 1;
                }
            }
            b' ' | b'\t' | b'\r' | b'\n' | 0x0C => {}
            _ => {
                let start = position - 1;
                let mut end = start;
                while end < data.len() && !data[end].is_ascii_whitespace() && data[end] != b'#' {
                    end += 1;
                }
                tokens.push((
                    String::from_utf8_lossy(&data[start..end]).into_owned(),
                    start,
                ));
                position = end;
            }
        }
    }
    if tokens.len() < 4 {
        return Err("The picture header is incomplete".into());
    }
    let width = tokens[1]
        .0
        .parse::<usize>()
        .map_err(|_| "The picture header carries a broken width".to_string())?;
    let height = tokens[2]
        .0
        .parse::<usize>()
        .map_err(|_| "The picture header carries a broken height".to_string())?;
    let max_value = tokens[3]
        .0
        .parse::<usize>()
        .map_err(|_| "The picture header carries a broken largest value".to_string())?;
    let after = tokens[3].1 + tokens[3].0.len() + 1;
    Ok((tokens[0].0.clone(), width, height, max_value, after))
}

/// The PPM picture a set of bytes carries.
pub fn decode_ppm(data: &[u8]) -> Result<RgbaImage, String> {
    let (magic, width, height, max_value, after) = ppm_header(data)?;
    if max_value != 255 {
        return Err("The overlay reads pictures whose largest value is 255".into());
    }
    let count = width.checked_mul(height).ok_or("Image size overflow")?;
    if count == 0 || count > data.len() / 3 {
        return Err("Invalid PPM dimensions".into());
    }
    let mut pixels = super::zeroed(count)?;
    match magic.as_str() {
        "P6" => {
            let body = data
                .get(after..)
                .ok_or("The picture data ends before the picture does")?;
            if body.len() < width * height * 3 {
                return Err("The picture data ends before the picture does".into());
            }
            for index in 0..width * height {
                pixels[index] = [
                    body[index * 3],
                    body[index * 3 + 1],
                    body[index * 3 + 2],
                    255,
                ];
            }
        }
        "P3" => {
            let text = String::from_utf8_lossy(&data[after.min(data.len())..]);
            let values: Vec<&str> = text.split_whitespace().collect();
            if values.len() < width * height * 3 {
                return Err("The picture data ends before the picture does".into());
            }
            for index in 0..width * height {
                let read = |offset: usize| -> Result<u8, String> {
                    values[offset]
                        .parse::<u32>()
                        .ok()
                        .filter(|value| *value <= 255)
                        .map(|value| value as u8)
                        .ok_or_else(|| {
                            "The picture data carries a value outside 0 to 255".to_string()
                        })
                };
                pixels[index] = [
                    read(index * 3)?,
                    read(index * 3 + 1)?,
                    read(index * 3 + 2)?,
                    255,
                ];
            }
        }
        other => return Err(format!("The picture carries the unknown magic {other}")),
    }
    Ok(RgbaImage {
        width,
        height,
        pixels,
    })
}

/// One chunk of a PNG file.
fn png_chunk(kind: [u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 12);
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(&kind);
    out.extend_from_slice(body);
    let mut crc_input = Vec::with_capacity(kind.len() + body.len());
    crc_input.extend_from_slice(&kind);
    crc_input.extend_from_slice(body);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
    out
}

/// The PNG picture a grid of colours written as 0xRRGGBB words.
pub fn encode_png(width: usize, height: usize, pixels: &[u32]) -> Vec<u8> {
    let image = RgbaImage {
        width,
        height,
        pixels: pixels
            .iter()
            .map(|pixel| [(pixel >> 16) as u8, (pixel >> 8) as u8, *pixel as u8, 255])
            .collect(),
    };
    png_bytes(&image)
}

/// The bytes of a PNG picture.
fn png_bytes(image: &RgbaImage) -> Vec<u8> {
    let mut header = Vec::with_capacity(13);
    header.extend_from_slice(&(image.width as u32).to_be_bytes());
    header.extend_from_slice(&(image.height as u32).to_be_bytes());
    header.push(8);
    header.push(6);
    header.extend_from_slice(&[0, 0, 0]);
    let mut raw = Vec::with_capacity(image.width * image.height * 4 + image.height);
    for row in 0..image.height {
        raw.push(0);
        for column in 0..image.width {
            raw.extend_from_slice(&image.pixels[row * image.width + column]);
        }
    }
    let mut compressed = vec![0x78, 0x01];
    let mut position = 0usize;
    while position < raw.len() {
        let block = (raw.len() - position).min(65_535);
        let final_block = position + block >= raw.len();
        compressed.push(if final_block { 1 } else { 0 });
        compressed.extend_from_slice(&(block as u16).to_le_bytes());
        compressed.extend_from_slice(&(!(block as u16)).to_le_bytes());
        compressed.extend_from_slice(&raw[position..position + block]);
        position += block;
    }
    if raw.is_empty() {
        compressed.extend_from_slice(&[1, 0, 0xFF, 0xFF]);
    }
    compressed.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut out = Vec::with_capacity(8 + 12 + header.len() + 12 + compressed.len() + 12);
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    out.extend_from_slice(&png_chunk(*b"IHDR", &header));
    out.extend_from_slice(&png_chunk(*b"IDAT", &compressed));
    out.extend_from_slice(&png_chunk(*b"IEND", &[]));
    out
}
