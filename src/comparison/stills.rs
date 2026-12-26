struct Inflate<'a> {
    data: &'a [u8],
    pos: usize,
    cache: u64,
    count: u32,
    out: Vec<u8>,
    max_out: usize,
}

impl<'a> Inflate<'a> {
    fn fill(&mut self) {
        while self.count <= 56 && self.pos < self.data.len() {
            self.cache |= (self.data[self.pos] as u64) << self.count;
            self.pos += 1;
            self.count += 8;
        }
    }

    fn read_bits(&mut self, n: u32) -> R<u32> {
        if n == 0 {
            return Ok(0);
        }
        if self.count < n {
            self.fill();
        }
        if self.count < n {
            return Err("Truncated deflate stream".into());
        }
        let value = (self.cache & ((1u64 << n) - 1)) as u32;
        self.cache >>= n;
        self.count -= n;
        Ok(value)
    }

    /// Drop the partial byte the decoder is sitting in and rewind any whole
    /// unread bytes pulled ahead into the bit cache.
    fn align(&mut self) {
        let drop = self.count % 8;
        self.count -= drop;
        self.cache >>= drop;
        let unread_bytes = (self.count / 8) as usize;
        self.pos = self.pos.saturating_sub(unread_bytes);
        self.count = 0;
        self.cache = 0;
    }

    fn push_byte(&mut self, byte: u8) -> R<()> {
        if self.out.len() >= self.max_out {
            return Err(format!(
                "Deflate output exceeds expected size limit ({} bytes)",
                self.max_out
            ));
        }
        if self.out.len() == self.out.capacity() {
            self.out
                .try_reserve(1)
                .map_err(|_| "Deflate output allocation failed".to_string())?;
        }
        self.out.push(byte);
        Ok(())
    }
}

struct Huffman {
    counts: [u16; 16],
    symbols: [u16; 288],
    symbol_count: usize,
}

fn build_huffman(lengths: &[u8]) -> R<Huffman> {
    let mut counts = [0u16; 16];
    for &length in lengths {
        if length > 15 {
            return Err(format!("Invalid deflate Huffman code length {length}"));
        }
        counts[length as usize] += 1;
    }
    counts[0] = 0;
    let mut left: i32 = 1;
    for len in 1..=15 {
        left = (left << 1) - counts[len] as i32;
        if left < 0 {
            return Err("Over-subscribed deflate Huffman tree".into());
        }
    }
    let mut offsets = [0u16; 16];
    for i in 1..16 {
        offsets[i] = offsets[i - 1] + counts[i - 1];
    }
    let total: usize = lengths.iter().filter(|&&l| l > 0).count();
    let mut symbols = [0u16; 288];
    if total > symbols.len() {
        return Err("Deflate Huffman tree exceeds format limits".into());
    }
    for (symbol, &length) in lengths.iter().enumerate() {
        if length > 0 {
            symbols[offsets[length as usize] as usize] = symbol as u16;
            offsets[length as usize] += 1;
        }
    }
    Ok(Huffman {
        counts,
        symbols,
        symbol_count: total,
    })
}

impl Huffman {
    fn decode(&self, input: &mut Inflate) -> R<u16> {
        if self.symbol_count == 0 {
            return Err("Empty deflate Huffman table".into());
        }
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=15 {
            code |= input.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                let slot = (index - first + code) as usize;
                return self.symbols[..self.symbol_count]
                    .get(slot)
                    .copied()
                    .ok_or_else(|| "Malformed deflate Huffman index".into());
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
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DISTANCE_BASE: [u16; 30] = [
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

fn fixed_literal_tree() -> R<Huffman> {
    let mut lengths = [0u8; 288];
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
    build_huffman(&[5u8; 30])
}

fn inflate_raw_bounded(data: &[u8], max_out: usize) -> R<(Vec<u8>, usize)> {
    let literals = fixed_literal_tree()?;
    let distances = fixed_distance_tree()?;
    let mut out = Vec::new();
    out.try_reserve_exact(max_out)
        .map_err(|_| "Deflate output allocation failed".to_string())?;
    let mut input = Inflate {
        data,
        pos: 0,
        cache: 0,
        count: 0,
        out,
        max_out,
    };
    loop {
        check_cancelled()?;
        let final_block = input.read_bits(1)?;
        let kind = input.read_bits(2)?;
        match kind {
            0 => {
                input.align();
                if input
                    .pos
                    .checked_add(4)
                    .map_or(true, |end| end > input.data.len())
                {
                    return Err("Truncated stored deflate block".into());
                }
                let length =
                    u16::from_le_bytes([input.data[input.pos], input.data[input.pos + 1]]) as usize;
                let complement =
                    u16::from_le_bytes([input.data[input.pos + 2], input.data[input.pos + 3]]);
                if length as u16 ^ 0xFFFF != complement {
                    return Err("Corrupt stored deflate block".into());
                }
                input.pos += 4;
                if input
                    .pos
                    .checked_add(length)
                    .map_or(true, |end| end > input.data.len())
                {
                    return Err("Truncated stored deflate block".into());
                }
                if input
                    .out
                    .len()
                    .checked_add(length)
                    .map_or(true, |n| n > input.max_out)
                {
                    return Err(format!(
                        "Deflate output exceeds expected size limit ({} bytes)",
                        input.max_out
                    ));
                }
                input
                    .out
                    .try_reserve(length)
                    .map_err(|_| "Deflate output allocation failed".to_string())?;
                input
                    .out
                    .extend_from_slice(&input.data[input.pos..input.pos + length]);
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
            input.align();
            return Ok((input.out, input.pos));
        }
    }
}

#[cfg(test)]
fn inflate_raw(data: &[u8]) -> R<Vec<u8>> {
    inflate_raw_bounded(data, 64 * 1024 * 1024).map(|(out, _)| out)
}

fn read_dynamic_trees(input: &mut Inflate) -> R<(Huffman, Huffman)> {
    let literal_count = input.read_bits(5)? as usize + 257;
    let distance_count = input.read_bits(5)? as usize + 1;
    let code_length_count = input.read_bits(4)? as usize + 4;
    if literal_count > 286 || distance_count > 30 {
        return Err("Deflate tree exceeds the format limits".into());
    }
    let mut code_length_lengths = [0u8; 19];
    for slot in 0..code_length_count {
        code_length_lengths[CODE_LENGTH_ORDER[slot]] = input.read_bits(3)? as u8;
    }
    let code_length_tree = build_huffman(&code_length_lengths)?;
    let total = literal_count + distance_count;
    let mut lengths = [0u8; 320];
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
    if lengths[256] == 0 {
        return Err("Dynamic deflate literal tree omits end-of-block symbol".into());
    }
    let literal_tree = build_huffman(&lengths[..literal_count])?;
    let distance_tree = build_huffman(&lengths[literal_count..total])?;
    Ok((literal_tree, distance_tree))
}

fn decode_deflate_block(input: &mut Inflate, literals: &Huffman, distances: &Huffman) -> R<()> {
    loop {
        if input.out.len() & 0x3fff == 0 {
            check_cancelled()?;
        }
        let symbol = literals.decode(input)?;
        match symbol {
            256 => return Ok(()),
            0..=255 => input.push_byte(symbol as u8)?,
            257..=285 => {
                let index = (symbol - 257) as usize;
                let length =
                    LENGTH_BASE[index] as usize + input.read_bits(LENGTH_EXTRA[index])? as usize;
                let distance_symbol = distances.decode(input)? as usize;
                if distance_symbol >= DISTANCE_BASE.len() {
                    return Err("Reserved deflate distance code".into());
                }
                let distance = DISTANCE_BASE[distance_symbol] as usize
                    + input.read_bits(DISTANCE_EXTRA[distance_symbol])? as usize;
                if distance == 0 || distance > input.out.len() {
                    return Err("Deflate distance behind the output start".into());
                }
                if input
                    .out
                    .len()
                    .checked_add(length)
                    .map_or(true, |n| n > input.max_out)
                {
                    return Err(format!(
                        "Deflate output exceeds expected size limit ({} bytes)",
                        input.max_out
                    ));
                }
                input
                    .out
                    .try_reserve(length)
                    .map_err(|_| "Deflate output allocation failed".to_string())?;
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

fn adler32(bytes: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut a = 1u32;
    let mut b = 0u32;
    for chunk in bytes.chunks(5552) {
        for &byte in chunk {
            a += byte as u32;
            b += a;
        }
        a %= MOD_ADLER;
        b %= MOD_ADLER;
    }
    (b << 16) | a
}

/// Unwrap the zlib container PNG data sits in, inflate it with a strict upper
/// output bound, and verify the trailing Adler-32 checksum.
fn inflate_zlib(data: &[u8], max_out: usize) -> R<Vec<u8>> {
    if data.len() < 6 {
        return Err("Truncated zlib stream".into());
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
    if flg & 0x20 != 0 {
        return Err("PNG zlib preset dictionary (FDICT) is not supported".into());
    }
    let start = 2usize;
    if start + 4 > data.len() {
        return Err("Truncated zlib header".into());
    }
    let (out, consumed) = inflate_raw_bounded(&data[start..], max_out)?;
    let trailer = start + consumed;
    if trailer + 4 > data.len() {
        return Err("Truncated zlib Adler-32 checksum".into());
    }
    let expected = u32::from_be_bytes(data[trailer..trailer + 4].try_into().unwrap());
    let actual = adler32(&out);
    if actual != expected {
        return Err(format!(
            "PNG zlib Adler-32 checksum mismatch (expected {expected:#010x}, computed {actual:#010x})"
        ));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// PNG reading (1/2/4/8/16-bit, colour types 0/2/3/4/6, non-interlaced & Adam7)
// ---------------------------------------------------------------------------

fn crc32_parts(parts: &[&[u8]]) -> u32 {
    let mut table = [0u32; 256];
    for (i, entry) in table.iter_mut().enumerate() {
        let mut value = i as u32;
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
    for part in parts {
        for &byte in *part {
            crc = table[((crc ^ byte as u32) & 0xFF) as usize] ^ (crc >> 8);
        }
    }
    crc ^ 0xFFFF_FFFF
}

fn crc32(bytes: &[u8]) -> u32 {
    crc32_parts(&[bytes])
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

fn defilter_pass(
    raw: &[u8],
    stride: usize,
    height: usize,
    filter_bpp: usize,
    budget: &BudgetGuard,
) -> R<Vec<u8>> {
    let row_bytes = stride
        .checked_add(1)
        .ok_or_else(|| "PNG scanline stride overflows".to_string())?;
    let expected_raw = height
        .checked_mul(row_bytes)
        .ok_or_else(|| "PNG scanline byte count overflows".to_string())?;
    if raw.len() != expected_raw {
        return Err(format!(
            "PNG scanline data holds {} bytes, expected {expected_raw}",
            raw.len()
        ));
    }
    let out_bytes = stride
        .checked_mul(height)
        .ok_or_else(|| "PNG image stride overflows".to_string())?;
    let mut out = budget.alloc_zeroed(out_bytes, "PNG defilter buffer")?;
    for y in 0..height {
        check_cancelled()?;
        let row = &raw[y * row_bytes..(y + 1) * row_bytes];
        let filter = row[0];
        if filter > 4 {
            return Err(format!("Unknown PNG scanline filter {filter}"));
        }
        let base = y * stride;
        let up = if y == 0 { 0 } else { (y - 1) * stride };
        for x in 0..stride {
            let raw_byte = row[1 + x] as i32;
            let left = if x >= filter_bpp {
                out[base + x - filter_bpp] as i32
            } else {
                0
            };
            let above = if y == 0 { 0 } else { out[up + x] as i32 };
            let up_left = if x >= filter_bpp && y > 0 {
                out[up + x - filter_bpp] as i32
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

#[inline]
fn scale_u16_to_u8(sample: u16) -> u8 {
    ((u32::from(sample) * 255 + 32768) / 65535) as u8
}

#[inline]
fn scale_subbyte_grey(sample: u8, bit_depth: u8) -> u8 {
    match bit_depth {
        1 => sample * 255,
        2 => sample * 85,
        4 => sample * 17,
        _ => sample,
    }
}

#[inline]
fn read_packed_sample(row: &[u8], x: usize, bit_depth: u8) -> u8 {
    let shift_depth = bit_depth as usize;
    let bit_offset = x * shift_depth;
    let byte = row[bit_offset / 8];
    let shift = 8 - shift_depth - (bit_offset % 8);
    let mask = ((1u16 << bit_depth) - 1) as u8;
    (byte >> shift) & mask
}

fn png_samples_per_pixel(color_type: u8, bit_depth: u8) -> R<usize> {
    match (color_type, bit_depth) {
        (0, 1 | 2 | 4 | 8 | 16) => Ok(1),
        (2, 8 | 16) => Ok(3),
        (3, 1 | 2 | 4 | 8) => Ok(1),
        (4, 8 | 16) => Ok(2),
        (6, 8 | 16) => Ok(4),
        (0 | 2 | 3 | 4 | 6, other) => Err(format!(
            "PNG bit depth {other} is not valid for colour type {color_type}"
        )),
        (other, _) => Err(format!("PNG colour type {other} is not supported")),
    }
}

fn png_pass_stride(pass_width: usize, bits_per_pixel: usize) -> R<usize> {
    pass_width
        .checked_mul(bits_per_pixel)
        .and_then(|bits| bits.checked_add(7))
        .map(|bits| bits / 8)
        .ok_or_else(|| "PNG scanline width overflows".to_string())
}

#[allow(clippy::too_many_arguments)]
fn unpack_png_pass_into_rgb(
    pixels: &[u8],
    stride: usize,
    pass_w: usize,
    pass_h: usize,
    x_start: usize,
    y_start: usize,
    x_step: usize,
    y_step: usize,
    full_w: usize,
    color_type: u8,
    bit_depth: u8,
    palette: Option<&[u8]>,
    transparency: Option<&[u8]>,
    rgb: &mut [u8],
    mut precise: Option<&mut [[u16; 4]]>,
) -> R<()> {
    let palette_entries = palette.map_or(0, |p| p.len() / 3);
    for py in 0..pass_h {
        check_cancelled()?;
        let row = &pixels[py * stride..(py + 1) * stride];
        let dy = y_start + py * y_step;
        for px in 0..pass_w {
            let dx = x_start + px * x_step;
            let dst = (dy * full_w + dx) * 3;
            let (r, g, b) = match (color_type, bit_depth) {
                (0, 1 | 2 | 4) => {
                    let grey =
                        scale_subbyte_grey(read_packed_sample(row, px, bit_depth), bit_depth);
                    (grey, grey, grey)
                }
                (0, 8) => {
                    let grey = row[px];
                    (grey, grey, grey)
                }
                (0, 16) => {
                    let grey = scale_u16_to_u8(u16::from_be_bytes([row[px * 2], row[px * 2 + 1]]));
                    (grey, grey, grey)
                }
                (2, 8) => (row[px * 3], row[px * 3 + 1], row[px * 3 + 2]),
                (2, 16) => {
                    let base = px * 6;
                    (
                        scale_u16_to_u8(u16::from_be_bytes([row[base], row[base + 1]])),
                        scale_u16_to_u8(u16::from_be_bytes([row[base + 2], row[base + 3]])),
                        scale_u16_to_u8(u16::from_be_bytes([row[base + 4], row[base + 5]])),
                    )
                }
                (3, 1 | 2 | 4 | 8) => {
                    let idx = if bit_depth == 8 {
                        row[px] as usize
                    } else {
                        read_packed_sample(row, px, bit_depth) as usize
                    };
                    let pal =
                        palette.ok_or_else(|| "Indexed PNG carries no PLTE chunk".to_string())?;
                    if idx >= palette_entries {
                        return Err(format!(
                            "Indexed PNG pixel references palette index {idx} out of {palette_entries}"
                        ));
                    }
                    (pal[idx * 3], pal[idx * 3 + 1], pal[idx * 3 + 2])
                }
                (4, 8) => {
                    let grey = row[px * 2];
                    (grey, grey, grey)
                }
                (4, 16) => {
                    let base = px * 4;
                    let grey = scale_u16_to_u8(u16::from_be_bytes([row[base], row[base + 1]]));
                    (grey, grey, grey)
                }
                (6, 8) => {
                    let base = px * 4;
                    (row[base], row[base + 1], row[base + 2])
                }
                (6, 16) => {
                    let base = px * 8;
                    (
                        scale_u16_to_u8(u16::from_be_bytes([row[base], row[base + 1]])),
                        scale_u16_to_u8(u16::from_be_bytes([row[base + 2], row[base + 3]])),
                        scale_u16_to_u8(u16::from_be_bytes([row[base + 4], row[base + 5]])),
                    )
                }
                _ => return Err("Unsupported PNG pixel layout".into()),
            };
            rgb[dst] = r;
            rgb[dst + 1] = g;
            rgb[dst + 2] = b;
            if let Some(ref mut plane) = precise {
                let wide = |v: u8| u16::from(v) * 257;
                let mut rgba = [wide(r), wide(g), wide(b), u16::MAX];
                match (color_type, bit_depth) {
                    (0, 16) => {
                        let v = u16::from_be_bytes([row[px * 2], row[px * 2 + 1]]);
                        rgba[..3].fill(v);
                        if let Some(t) = transparency {
                            if v == u16::from_be_bytes([t[0], t[1]]) {
                                rgba[3] = 0;
                            }
                        }
                    }
                    (2, 16) => {
                        for c in 0..3 {
                            let p = px * 6 + c * 2;
                            rgba[c] = u16::from_be_bytes([row[p], row[p + 1]]);
                        }
                        if let Some(t) = transparency {
                            if (0..3)
                                .all(|c| rgba[c] == u16::from_be_bytes([t[c * 2], t[c * 2 + 1]]))
                            {
                                rgba[3] = 0;
                            }
                        }
                    }
                    (4, 8) => rgba[3] = wide(row[px * 2 + 1]),
                    (4, 16) => {
                        let p = px * 4;
                        rgba[..3].fill(u16::from_be_bytes([row[p], row[p + 1]]));
                        rgba[3] = u16::from_be_bytes([row[p + 2], row[p + 3]]);
                    }
                    (6, 8) => rgba[3] = wide(row[px * 4 + 3]),
                    (6, 16) => {
                        for c in 0..4 {
                            let p = px * 8 + c * 2;
                            rgba[c] = u16::from_be_bytes([row[p], row[p + 1]]);
                        }
                    }
                    (3, _) => {
                        let idx = if bit_depth == 8 {
                            row[px] as usize
                        } else {
                            read_packed_sample(row, px, bit_depth) as usize
                        };
                        if let Some(t) = transparency {
                            rgba[3] = wide(t.get(idx).copied().unwrap_or(255));
                        }
                    }
                    (0, _) => {
                        if let Some(t) = transparency {
                            let raw = if bit_depth == 8 {
                                row[px] as u16
                            } else {
                                read_packed_sample(row, px, bit_depth) as u16
                            };
                            if raw == u16::from_be_bytes([t[0], t[1]]) {
                                rgba[3] = 0;
                            }
                        }
                    }
                    (2, 8) => {
                        if let Some(t) = transparency {
                            if (0..3).all(|c| {
                                row[px * 3 + c] as u16
                                    == u16::from_be_bytes([t[c * 2], t[c * 2 + 1]])
                            }) {
                                rgba[3] = 0;
                            }
                        }
                    }
                    _ => {}
                }
                plane[dy * full_w + dx] = rgba;
            }
        }
    }
    Ok(())
}

/// Decode a PNG (1/2/4/8/16-bit, greyscale, truecolour, indexed palette,
/// greyscale+alpha, truecolour+alpha, non-interlaced or Adam7 interlaced)
/// into top-down 24-bit RGB while enforcing R16 memory budgets and checksums.
fn decode_png_with_budget(bytes: &[u8], budget: &BudgetGuard) -> R<Frame> {
    const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    const ADAM7: [(usize, usize, usize, usize); 7] = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];

    if bytes.len() < 8 || bytes[..8] != SIGNATURE {
        return Err("Not a PNG file".into());
    }
    let inner_budget = budget.with_reserved(bytes.len() as u64, "PNG input buffer")?;

    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut palette: Option<&[u8]> = None;
    let mut transparency: Option<&[u8]> = None;
    let mut idat_count = 0usize;
    let mut total_idat_len = 0usize;
    let mut have_ihdr = false;
    let mut image_end = None;
    let mut past_image_data = false;
    while pos + 8 <= bytes.len() {
        check_cancelled()?;
        let length = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let kind = &bytes[pos + 4..pos + 8];
        let chunk_end = pos
            .checked_add(12)
            .and_then(|n| n.checked_add(length))
            .ok_or_else(|| "PNG chunk length overflows".to_string())?;
        if chunk_end > bytes.len() {
            return Err("Truncated PNG chunk".into());
        }
        let data = &bytes[pos + 8..pos + 8 + length];
        let stored_crc = u32::from_be_bytes(bytes[pos + 8 + length..chunk_end].try_into().unwrap());
        if crc32_parts(&[kind, data]) != stored_crc {
            return Err(format!(
                "PNG chunk {:?} carries a bad CRC",
                std::str::from_utf8(kind).unwrap_or("?")
            ));
        }
        if idat_count != 0 && kind != b"IDAT" {
            past_image_data = true;
        }
        match kind {
            b"IHDR" => {
                if have_ihdr || length != 13 {
                    return Err("Malformed PNG IHDR".into());
                }
                width = u32::from_be_bytes(data[0..4].try_into().unwrap()) as usize;
                height = u32::from_be_bytes(data[4..8].try_into().unwrap()) as usize;
                bit_depth = data[8];
                color_type = data[9];
                interlace = data[12];
                if width == 0 || height == 0 {
                    return Err("PNG declares a zero dimension".into());
                }
                let _ = png_samples_per_pixel(color_type, bit_depth)?;
                if data[10] != 0 || data[11] != 0 {
                    return Err("PNG uses an unsupported compression or filter method".into());
                }
                if !matches!(interlace, 0 | 1) {
                    return Err(format!("PNG interlace method {interlace} is not supported"));
                }
                have_ihdr = true;
            }
            b"PLTE" => {
                if !have_ihdr {
                    return Err("PNG PLTE chunk appears before IHDR".into());
                }
                if palette.is_some() || length == 0 || length % 3 != 0 || length > 768 {
                    return Err("Malformed PNG PLTE chunk".into());
                }
                palette = Some(data);
            }
            b"IDAT" => {
                if past_image_data {
                    return Err("Nonconsecutive PNG IDAT chunks".into());
                }
                if !have_ihdr {
                    return Err("PNG IDAT chunk appears before IHDR".into());
                }
                total_idat_len = total_idat_len
                    .checked_add(data.len())
                    .ok_or_else(|| "PNG IDAT length overflows".to_string())?;
                idat_count += 1;
            }
            b"tRNS" => {
                if transparency.is_some() || !have_ihdr || idat_count != 0 {
                    return Err("Malformed PNG tRNS placement".into());
                }
                let valid = match color_type {
                    0 => length == 2,
                    2 => length == 6,
                    3 => palette.is_some() && length > 0 && length <= palette.unwrap().len() / 3,
                    _ => false,
                };
                if !valid {
                    return Err("Malformed PNG tRNS chunk".into());
                }
                transparency = Some(data);
            }
            b"IEND" => {
                if length != 0 {
                    return Err("Malformed PNG IEND".into());
                }
                image_end = Some(chunk_end);
                break;
            }
            _ => {
                if kind[0] & 0x20 == 0 {
                    return Err("Unknown critical PNG chunk".into());
                }
            }
        }
        pos = chunk_end;
    }
    let image_end = image_end.ok_or("PNG carries no complete IEND")?;
    if !have_ihdr {
        return Err("PNG carries no IHDR".into());
    }
    if color_type == 3 && palette.is_none() {
        return Err("Indexed PNG carries no PLTE chunk".into());
    }
    if total_idat_len == 0 {
        return Err("PNG carries no IDAT image data".into());
    }

    let samples_per_pixel = png_samples_per_pixel(color_type, bit_depth)?;
    let bits_per_pixel = samples_per_pixel
        .checked_mul(bit_depth as usize)
        .ok_or_else(|| "PNG pixel depth overflows".to_string())?;
    let filter_bpp = bits_per_pixel.div_ceil(8).max(1);
    let rgb_bytes = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| "PNG pixel buffer size overflows".to_string())?;

    let mut pass_buffer = [(0, 0, 0, 0, 0, 0, 0); 7];
    let mut pass_count = 0;
    if interlace == 0 {
        let stride = png_pass_stride(width, bits_per_pixel)?;
        pass_buffer[0] = (0, 0, 1, 1, width, height, stride);
        pass_count = 1;
    } else {
        for (xs, ys, xstep, ystep) in ADAM7 {
            let pw = if width > xs {
                (width - xs).div_ceil(xstep)
            } else {
                0
            };
            let ph = if height > ys {
                (height - ys).div_ceil(ystep)
            } else {
                0
            };
            if pw > 0 && ph > 0 {
                let stride = png_pass_stride(pw, bits_per_pixel)?;
                pass_buffer[pass_count] = (xs, ys, xstep, ystep, pw, ph, stride);
                pass_count += 1;
            }
        }
    }
    let passes = &pass_buffer[..pass_count];

    let mut expected_raw_bytes = 0usize;
    let mut max_pass_defilter_bytes = 0usize;
    for &(_, _, _, _, _, ph, stride) in passes {
        let row_bytes = stride
            .checked_add(1)
            .ok_or_else(|| "PNG scanline size overflows".to_string())?;
        let pass_raw = ph
            .checked_mul(row_bytes)
            .ok_or_else(|| "PNG raw image size overflows".to_string())?;
        expected_raw_bytes = expected_raw_bytes
            .checked_add(pass_raw)
            .ok_or_else(|| "PNG total raw byte size overflows".to_string())?;
        let pass_def = ph
            .checked_mul(stride)
            .ok_or_else(|| "PNG defiltered pass size overflows".to_string())?;
        max_pass_defilter_bytes = max_pass_defilter_bytes.max(pass_def);
    }

    let precise_bytes = if bit_depth == 16 || matches!(color_type, 4 | 6) || transparency.is_some()
    {
        width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(std::mem::size_of::<[u16; 4]>()))
            .ok_or_else(|| "PNG precise buffer size overflows".to_string())?
    } else {
        0
    };
    let idat_copy_bytes = if idat_count > 1 {
        total_idat_len as u64
    } else {
        0
    };
    let peak_bytes = (expected_raw_bytes as u64)
        .saturating_add(idat_copy_bytes as u64)
        .saturating_add(max_pass_defilter_bytes as u64)
        .saturating_add(rgb_bytes as u64)
        .saturating_add(precise_bytes as u64);
    inner_budget.check(peak_bytes, "PNG decode")?;

    let idat: Cow<'_, [u8]> = if idat_count == 1 {
        let mut p = 8usize;
        loop {
            let len = u32::from_be_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
            if &bytes[p + 4..p + 8] == b"IDAT" {
                break Cow::Borrowed(&bytes[p + 8..p + 8 + len]);
            }
            p += 12 + len;
        }
    } else {
        let mut assembled = inner_budget.alloc_vec_u8(total_idat_len, "PNG IDAT stream")?;
        let mut p = 8usize;
        while p + 8 <= image_end {
            check_cancelled()?;
            let len = u32::from_be_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
            if &bytes[p + 4..p + 8] == b"IDAT" {
                assembled.extend_from_slice(&bytes[p + 8..p + 8 + len]);
            }
            p += 12 + len;
            if p >= image_end {
                break;
            }
        }
        Cow::Owned(assembled)
    };
    let inflated = inflate_zlib(&idat, expected_raw_bytes)?;
    if inflated.len() != expected_raw_bytes {
        return Err(format!(
            "PNG inflated scanlines hold {} bytes, expected {expected_raw_bytes}",
            inflated.len()
        ));
    }

    let unpack_budget = inner_budget.with_reserved(
        inflated.capacity() as u64 + idat_copy_bytes,
        "PNG scanlines and IDAT",
    )?;
    let mut rgb = unpack_budget.alloc_zeroed(rgb_bytes, "PNG RGB frame")?;
    let pass_budget =
        unpack_budget.with_reserved((rgb.len() + precise_bytes) as u64, "PNG frame")?;
    let mut precise = if precise_bytes != 0 {
        let count = width * height;
        let mut plane = Vec::new();
        plane
            .try_reserve_exact(count)
            .map_err(|_| "PNG precise allocation failed".to_string())?;
        plane.resize(count, [0; 4]);
        Some(plane)
    } else {
        None
    };
    let mut raw_offset = 0usize;
    for &(xs, ys, xstep, ystep, pw, ph, stride) in passes {
        check_cancelled()?;
        let pass_raw_len = ph * (stride + 1);
        let pass_pixels = defilter_pass(
            &inflated[raw_offset..raw_offset + pass_raw_len],
            stride,
            ph,
            filter_bpp,
            &pass_budget,
        )?;
        raw_offset += pass_raw_len;
        unpack_png_pass_into_rgb(
            &pass_pixels,
            stride,
            pw,
            ph,
            xs,
            ys,
            xstep,
            ystep,
            width,
            color_type,
            bit_depth,
            palette,
            transparency,
            &mut rgb,
            precise.as_deref_mut(),
        )?;
    }
    let mut frame = Frame::new(width, height, rgb);
    frame.precise = precise;
    frame.bit_depth = bit_depth;
    Ok(frame)
}

#[cfg(test)]
fn decode_png(bytes: &[u8]) -> R<Frame> {
    decode_png_with_budget(bytes, &BudgetGuard::active())
}

// ---------------------------------------------------------------------------
// BMP reading (BI_RGB & BI_BITFIELDS, 16/24/32-bit, v1..v5) and writing
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct BitfieldMask {
    mask: u32,
    shift: u32,
    max_val: u32,
}

impl BitfieldMask {
    fn parse(mask: u32, bits: u16, label: &str) -> R<Self> {
        if mask == 0 {
            return Err(format!("BMP BI_BITFIELDS {label} channel mask is zero"));
        }
        if bits == 16 && (mask & !0xFFFF) != 0 {
            return Err(format!(
                "BMP BI_BITFIELDS {label} channel mask {mask:#x} exceeds 16-bit pixel width"
            ));
        }
        let shift = mask.trailing_zeros();
        let shifted = mask >> shift;
        let width = shifted.trailing_ones();
        if width == 0 || (width < 32 && shifted >> width != 0) {
            return Err(format!(
                "BMP BI_BITFIELDS {label} channel mask {mask:#x} is not contiguous"
            ));
        }
        let max_val = shifted;
        Ok(Self {
            mask,
            shift,
            max_val,
        })
    }

    #[inline]
    fn extract(self, pixel: u32) -> u8 {
        let value = (pixel & self.mask) >> self.shift;
        if self.max_val == 255 {
            value as u8
        } else {
            ((u64::from(value) * 255 + u64::from(self.max_val) / 2) / u64::from(self.max_val)) as u8
        }
    }
    fn extract_u16(self, pixel: u32) -> u16 {
        let value = (pixel & self.mask) >> self.shift;
        ((u64::from(value) * 65535 + u64::from(self.max_val) / 2) / u64::from(self.max_val)) as u16
    }
}

/// Decode an uncompressed 16/24/32-bit BI_RGB or 16/32-bit BI_BITFIELDS BMP
/// into top-down 24-bit RGB with checked arithmetic and R16 budget checks.
fn decode_bmp_with_budget(bytes: &[u8], budget: &BudgetGuard) -> R<Frame> {
    if bytes.len() < 54 || &bytes[..2] != b"BM" {
        return Err("Not a BMP file".into());
    }
    let data_offset = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
    let header_size = u32::from_le_bytes(bytes[14..18].try_into().unwrap()) as usize;
    if !matches!(header_size, 40 | 52 | 56 | 108 | 124) {
        return Err(format!("BMP header size {header_size} is not supported"));
    }
    let header_end = 14usize
        .checked_add(header_size)
        .ok_or_else(|| "BMP header size overflows".to_string())?;
    if bytes.len() < header_end {
        return Err("Truncated BMP header".into());
    }
    if data_offset < header_end {
        return Err("BMP pixel data overlaps header".into());
    }
    let inner_budget = budget.with_reserved(bytes.len() as u64, "BMP input buffer")?;
    let raw_width = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
    let raw_height = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
    let planes = u16::from_le_bytes(bytes[26..28].try_into().unwrap());
    let bits = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
    let compression = u32::from_le_bytes(bytes[30..34].try_into().unwrap());
    if raw_width <= 0 || raw_height == 0 {
        return Err("BMP declares a zero or negative width/height".into());
    }
    if planes != 1 {
        return Err(format!("BMP carries {planes} planes; one is required"));
    }
    if !matches!(bits, 16 | 24 | 32) {
        return Err(format!(
            "BMP depth {bits} is not supported; 16, 24 or 32 is required"
        ));
    }

    let masks: Option<(
        BitfieldMask,
        BitfieldMask,
        BitfieldMask,
        Option<BitfieldMask>,
    )> = match compression {
        0 => {
            if bits == 16 {
                Some((
                    BitfieldMask::parse(0x7C00, 16, "red")?,
                    BitfieldMask::parse(0x03E0, 16, "green")?,
                    BitfieldMask::parse(0x001F, 16, "blue")?,
                    None,
                ))
            } else {
                None
            }
        }
        3 | 6 => {
            if !matches!(bits, 16 | 32) {
                return Err(format!(
                    "BMP BI_BITFIELDS requires 16-bit or 32-bit pixels, got {bits}"
                ));
            }
            let has_alpha = if header_size == 40 {
                compression == 6 || data_offset >= 70
            } else {
                header_size >= 56
            };
            let mask_end = if has_alpha && header_size == 40 {
                70usize
            } else {
                66usize
            };
            if bytes.len() < mask_end || data_offset < mask_end {
                return Err("Truncated BMP BI_BITFIELDS channel masks".into());
            }
            let rm = u32::from_le_bytes(bytes[54..58].try_into().unwrap());
            let gm = u32::from_le_bytes(bytes[58..62].try_into().unwrap());
            let bm = u32::from_le_bytes(bytes[62..66].try_into().unwrap());
            let alpha_mask = if has_alpha {
                u32::from_le_bytes(bytes[66..70].try_into().unwrap())
            } else {
                0
            };
            if (rm & gm) != 0 || (rm & bm) != 0 || (gm & bm) != 0 {
                return Err("BMP BI_BITFIELDS RGB masks overlap".into());
            }
            if alpha_mask & (rm | gm | bm) != 0 {
                return Err("BMP alpha mask overlaps RGB masks".into());
            }
            Some((
                BitfieldMask::parse(rm, bits, "red")?,
                BitfieldMask::parse(gm, bits, "green")?,
                BitfieldMask::parse(bm, bits, "blue")?,
                if alpha_mask != 0 {
                    Some(BitfieldMask::parse(alpha_mask, bits, "alpha")?)
                } else {
                    None
                },
            ))
        }
        other => {
            return Err(format!(
                "BMP compression {other} is not supported; uncompressed BI_RGB or BI_BITFIELDS is required"
            ));
        }
    };

    let top_down = raw_height < 0;
    let width = raw_width as usize;
    let height = raw_height.unsigned_abs() as usize;
    let row_bits = width
        .checked_mul(bits as usize)
        .and_then(|b| b.checked_add(31))
        .ok_or_else(|| "BMP row stride overflows".to_string())?;
    let stride = (row_bits / 32)
        .checked_mul(4)
        .ok_or_else(|| "BMP row stride overflows".to_string())?;
    let pixel_data_bytes = height
        .checked_mul(stride)
        .ok_or_else(|| "BMP pixel data size overflows".to_string())?;
    let end = data_offset
        .checked_add(pixel_data_bytes)
        .ok_or_else(|| "BMP pixel data offset overflows".to_string())?;
    if end > bytes.len() {
        return Err("Truncated BMP pixel data".into());
    }
    let rgb_bytes = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| "BMP RGB buffer size overflows".to_string())?;
    let mut rgb = inner_budget.alloc_zeroed(rgb_bytes, "BMP decode")?;
    let precise_bytes = if bits == 16
        || masks
            .as_ref()
            .is_some_and(|m| m.3.is_some() || [m.0, m.1, m.2].iter().any(|v| v.max_val > 255))
    {
        width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(8))
            .ok_or_else(|| "BMP precise buffer size overflows".to_string())?
    } else {
        0
    };
    let mut precise = if precise_bytes != 0 {
        inner_budget
            .with_reserved(rgb_bytes as u64, "BMP RGB frame")?
            .check(precise_bytes as u64, "BMP precise frame")?;
        let mut plane = Vec::new();
        plane
            .try_reserve_exact(width * height)
            .map_err(|_| "BMP precise allocation failed".to_string())?;
        plane.resize(width * height, [0; 4]);
        Some(plane)
    } else {
        None
    };

    let pixel_bytes = (bits / 8) as usize;
    for y in 0..height {
        check_cancelled()?;
        let source_row = if top_down { y } else { height - 1 - y };
        let row =
            &bytes[data_offset + source_row * stride..data_offset + (source_row + 1) * stride];
        if let Some((rm, gm, bm, am)) = masks {
            for x in 0..width {
                let raw_px = if pixel_bytes == 2 {
                    u32::from(u16::from_le_bytes([row[x * 2], row[x * 2 + 1]]))
                } else {
                    u32::from_le_bytes([row[x * 4], row[x * 4 + 1], row[x * 4 + 2], row[x * 4 + 3]])
                };
                let dst = (y * width + x) * 3;
                rgb[dst] = rm.extract(raw_px);
                rgb[dst + 1] = gm.extract(raw_px);
                rgb[dst + 2] = bm.extract(raw_px);
                if let Some(ref mut plane) = precise {
                    plane[y * width + x] = [
                        rm.extract_u16(raw_px),
                        gm.extract_u16(raw_px),
                        bm.extract_u16(raw_px),
                        am.map_or(u16::MAX, |mask| mask.extract_u16(raw_px)),
                    ];
                }
            }
        } else {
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
    }
    let mut frame = Frame::new(width, height, rgb);
    frame.precise = precise;
    frame.bit_depth = masks
        .map(|(rm, gm, bm, _)| {
            [rm.max_val, gm.max_val, bm.max_val]
                .into_iter()
                .map(|m| m.trailing_ones() as u8)
                .max()
                .unwrap_or(8)
        })
        .unwrap_or(8);
    Ok(frame)
}

#[cfg(test)]
fn decode_bmp(bytes: &[u8]) -> R<Frame> {
    decode_bmp_with_budget(bytes, &BudgetGuard::active())
}

#[cfg(test)]
mod still_regressions {
    use super::*;

    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        out.extend_from_slice(&crc32_parts(&[kind, payload]).to_be_bytes());
    }

    fn png(
        color: u8,
        depth: u8,
        raw: &[u8],
        transparent: Option<&[u8]>,
        empty_idat: usize,
        critical: bool,
    ) -> Vec<u8> {
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        chunk(
            &mut out,
            b"IHDR",
            &[0, 0, 0, 1, 0, 0, 0, 1, depth, color, 0, 0, 0],
        );
        if critical {
            chunk(&mut out, b"ABCD", &[]);
        }
        if let Some(t) = transparent {
            chunk(&mut out, b"tRNS", t);
        }
        let mut zlib = vec![0x78, 0x01, 0x01];
        zlib.extend_from_slice(&(raw.len() as u16).to_le_bytes());
        zlib.extend_from_slice(&(!(raw.len() as u16)).to_le_bytes());
        zlib.extend_from_slice(raw);
        zlib.extend_from_slice(&adler32(raw).to_be_bytes());
        for _ in 0..empty_idat {
            chunk(&mut out, b"IDAT", &[]);
        }
        chunk(&mut out, b"IDAT", &zlib);
        chunk(&mut out, b"IEND", &[]);
        out
    }

    #[test]
    fn png_high_depth_and_alpha_remain_distinct() {
        let first = decode_png(&png(2, 16, &[0, 0x80, 0, 0, 0, 0, 0], None, 0, false)).unwrap();
        let second = decode_png(&png(2, 16, &[0, 0x80, 1, 0, 0, 0, 0], None, 0, false)).unwrap();
        assert_ne!(first.precise, second.precise);
        let transparent = decode_png(&png(
            2,
            8,
            &[0, 10, 20, 30],
            Some(&[0, 10, 0, 20, 0, 30]),
            0,
            false,
        ))
        .unwrap();
        assert_eq!(transparent.precise.unwrap()[0][3], 0);
    }

    #[test]
    fn png_chunk_index_is_not_required_and_critical_is_rejected() {
        let bytes = png(2, 8, &[0, 10, 20, 30], None, 10_000, false);
        assert_eq!(decode_png(&bytes).unwrap().rgb, vec![10, 20, 30]);
        assert!(decode_png(&png(2, 8, &[0, 10, 20, 30], None, 0, true)).is_err());
    }
}
