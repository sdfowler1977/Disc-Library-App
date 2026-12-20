//! The owned reading of a portable network graphic picture.
//!
//! The product writes portable network graphic pictures with its own writer,
//! and the scope surfaces read pictures of any shape, so this reader carries
//! the whole of the format: every colour type, every bit depth, the
//! interlaced form and the two ways the data can be compressed. The
//! compressed data is read with an owned inflate, so nothing outside the
//! program is needed to read a picture.

type R<T> = Result<T, String>;

/// The eight bytes every portable network graphic file begins with.
const SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

/// The largest width or height a portable network graphic picture may hold.
const LARGEST_EDGE: u32 = 1 << 15;

/// A picture read from a portable network graphic file.
///
/// The picture is held as three eight bit planes, so the scope engine can
/// lift it into its own sixteen bit planes without another pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    /// The width of the picture in pixels.
    pub width: usize,
    /// The height of the picture in pixels.
    pub height: usize,
    /// The red samples, row by row, left to right.
    pub red: Vec<u8>,
    /// The green samples, row by row, left to right.
    pub green: Vec<u8>,
    /// The blue samples, row by row, left to right.
    pub blue: Vec<u8>,
}

/// Whether the bytes begin with the signature of a portable network graphic.
pub fn is_png(bytes: &[u8]) -> bool {
    bytes.len() >= SIGNATURE.len() && bytes[..SIGNATURE.len()] == SIGNATURE
}

/// Reads a portable network graphic picture.
///
/// The picture is returned as three eight bit planes. A picture that carries
/// an alpha channel is read over a black ground, so a transparent area reads
/// as the black it is shown against.
pub fn read(bytes: &[u8]) -> R<Picture> {
    if !is_png(bytes) {
        return Err("The file does not begin with a portable network graphic signature".into());
    }
    let mut reader = ChunkReader { bytes, at: SIGNATURE.len() };
    let mut header: Option<Header> = None;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut transparency: Vec<u8> = Vec::new();
    let mut data: Vec<u8> = Vec::new();
    loop {
        let (kind, body) = reader.next_chunk()?;
        match kind.as_str() {
            "IHDR" => {
                if header.is_some() {
                    return Err("The picture carries more than one header".into());
                }
                header = Some(Header::read(&body)?);
            }
            "PLTE" => {
                palette = body
                    .chunks_exact(3)
                    .map(|entry| [entry[0], entry[1], entry[2]])
                    .collect();
            }
            "tRNS" => transparency = body.clone(),
            "IDAT" => data.extend_from_slice(&body),
            "IEND" => break,
            _ => {}
        }
    }
    let header = header.ok_or("The picture carries no header")?;
    if data.is_empty() {
        return Err("The picture carries no picture data".into());
    }
    let raw = inflate(&data)?;
    let (red, green, blue) = header.unpack(&raw, &palette, &transparency)?;
    Ok(Picture {
        width: header.width,
        height: header.height,
        red,
        green,
        blue,
    })
}

/// The header of a portable network graphic picture.
struct Header {
    width: usize,
    height: usize,
    depth: usize,
    colour: usize,
    interlaced: bool,
}

impl Header {
    /// Reads a header from the bytes of the chunk.
    fn read(body: &[u8]) -> R<Header> {
        if body.len() < 13 {
            return Err("The header of the picture is too short".into());
        }
        let width = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
        let height = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
        if width == 0 || height == 0 {
            return Err("The picture has no size".into());
        }
        if width > LARGEST_EDGE || height > LARGEST_EDGE {
            return Err("The picture is larger than the format allows".into());
        }
        let depth = body[8] as usize;
        let colour = body[9] as usize;
        if body[10] != 0 {
            return Err("The picture uses a compression the format does not define".into());
        }
        if body[11] != 0 {
            return Err("The picture uses a filtering the format does not define".into());
        }
        let interlaced = match body[12] {
            0 => false,
            1 => true,
            _ => return Err("The picture uses an interlacing the format does not define".into()),
        };
        let allowed: &[usize] = match colour {
            0 => &[1, 2, 4, 8, 16],
            3 => &[1, 2, 4, 8],
            2 | 4 | 6 => &[8, 16],
            _ => return Err("The picture uses a colour type the format does not define".into()),
        };
        if !allowed.contains(&depth) {
            return Err("The picture uses a bit depth the format does not define".into());
        }
        Ok(Header {
            width: width as usize,
            height: height as usize,
            depth,
            colour,
            interlaced,
        })
    }

    /// The number of channels the colour type holds.
    fn channels(&self) -> usize {
        match self.colour {
            0 | 3 => 1,
            2 => 3,
            4 => 2,
            _ => 4,
        }
    }

    /// Unpacks the picture data into three eight bit planes.
    fn unpack(
        &self,
        raw: &[u8],
        palette: &[[u8; 3]],
        transparency: &[u8],
    ) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        let mut red = vec![0u8; self.width * self.height];
        let mut green = vec![0u8; self.width * self.height];
        let mut blue = vec![0u8; self.width * self.height];
        if self.interlaced {
            self.unpack_interlaced(raw, palette, transparency, &mut red, &mut green, &mut blue)?;
        } else {
            let mut offset = 0usize;
            self.unpack_pass(
                raw,
                &mut offset,
                palette,
                transparency,
                &mut red,
                &mut green,
                &mut blue,
                0,
                0,
                1,
                1,
                self.width,
                self.height,
            )?;
        }
        Ok((red, green, blue))
    }

    /// Unpacks the seven passes of the interlaced form.
    #[allow(clippy::too_many_arguments)]
    fn unpack_interlaced(
        &self,
        raw: &[u8],
        palette: &[[u8; 3]],
        transparency: &[u8],
        red: &mut [u8],
        green: &mut [u8],
        blue: &mut [u8],
    ) -> R<()> {
        // The seven passes of the interlaced form, each with the column and
        // row step and the first column and row it starts at.
        const PASSES: [(usize, usize, usize, usize); 7] = [
            (8, 8, 0, 0),
            (8, 8, 4, 0),
            (4, 8, 0, 4),
            (4, 4, 2, 0),
            (2, 4, 0, 2),
            (2, 2, 1, 0),
            (1, 2, 0, 1),
        ];
        let mut offset = 0usize;
        for (column_step, row_step, first_column, first_row) in PASSES {
            let pass_width = if self.width > first_column {
                (self.width - first_column + column_step - 1) / column_step
            } else {
                0
            };
            let pass_height = if self.height > first_row {
                (self.height - first_row + row_step - 1) / row_step
            } else {
                0
            };
            if pass_width == 0 || pass_height == 0 {
                continue;
            }
            self.unpack_pass(
                raw,
                &mut offset,
                palette,
                transparency,
                red,
                green,
                blue,
                first_column,
                first_row,
                column_step,
                row_step,
                pass_width,
                pass_height,
            )?;
        }
        Ok(())
    }

    /// Unpacks one pass of the picture.
    #[allow(clippy::too_many_arguments)]
    fn unpack_pass(
        &self,
        raw: &[u8],
        offset: &mut usize,
        palette: &[[u8; 3]],
        transparency: &[u8],
        red: &mut [u8],
        green: &mut [u8],
        blue: &mut [u8],
        first_column: usize,
        first_row: usize,
        column_step: usize,
        row_step: usize,
        pass_width: usize,
        pass_height: usize,
    ) -> R<()> {
        let channels = self.channels();
        let bits_per_pixel = channels * self.depth;
        let stride = (pass_width * bits_per_pixel).div_ceil(8);
        let filter_step = (bits_per_pixel / 8).max(1);
        let mut previous = vec![0u8; stride];
        let mut current = vec![0u8; stride];
        for row in 0..pass_height {
            if *offset >= raw.len() {
                return Err("The picture data ends before the picture does".into());
            }
            let filter = raw[*offset];
            *offset += 1;
            if *offset + stride > raw.len() {
                return Err("The picture data ends before the picture does".into());
            }
            current.copy_from_slice(&raw[*offset..*offset + stride]);
            *offset += stride;
            unfilter(filter, &mut current, &previous, filter_step)?;
            let at_row = first_row + row * row_step;
            for column in 0..pass_width {
                let at_column = first_column + column * column_step;
                let index = at_row * self.width + at_column;
                let mut samples = [0u16; 4];
                for channel in 0..channels {
                    samples[channel] = read_sample(
                        &current,
                        column * channels + channel,
                        self.depth,
                    );
                }
                let (r, g, b) = self.colours(samples, palette, transparency)?;
                red[index] = r;
                green[index] = g;
                blue[index] = b;
            }
            previous.copy_from_slice(&current);
        }
        Ok(())
    }

    /// The colour of one pixel of the picture.
    fn colours(
        &self,
        samples: [u16; 4],
        palette: &[[u8; 3]],
        transparency: &[u8],
    ) -> R<(u8, u8, u8)> {
        let scaled = |value: u16| -> u8 {
            match self.depth {
                16 => (value >> 8) as u8,
                8 => value as u8,
                4 => (value * 17) as u8,
                2 => (value * 85) as u8,
                _ => (value * 255) as u8,
            }
        };
        match self.colour {
            0 => {
                let grey = scaled(samples[0]);
                // The transparent grey is held as sixteen bits whatever the
                // depth of the picture is.
                let alpha = if transparency.len() >= 2 {
                    let transparent = u16::from_be_bytes([transparency[0], transparency[1]]);
                    if samples[0] == transparent {
                        0
                    } else {
                        255
                    }
                } else {
                    255
                };
                Ok((over(grey, alpha), over(grey, alpha), over(grey, alpha)))
            }
            2 => {
                let red = scaled(samples[0]);
                let green = scaled(samples[1]);
                let blue = scaled(samples[2]);
                let alpha = match transparency.len() {
                    6 => {
                        let transparent = [samples[0], samples[1], samples[2]];
                        if transparent == [u16::from_be_bytes([transparency[0], transparency[1]]), u16::from_be_bytes([transparency[2], transparency[3]]), u16::from_be_bytes([transparency[4], transparency[5]])] {
                            0
                        } else {
                            255
                        }
                    }
                    3 => {
                        if [samples[0], samples[1], samples[2]]
                            == [
                                transparency[0] as u16,
                                transparency[1] as u16,
                                transparency[2] as u16,
                            ]
                        {
                            0
                        } else {
                            255
                        }
                    }
                    _ => 255,
                };
                Ok((over(red, alpha), over(green, alpha), over(blue, alpha)))
            }
            3 => {
                let index = samples[0] as usize;
                let entry = palette
                    .get(index)
                    .ok_or("The picture names a colour the palette does not hold")?;
                let alpha = transparency.get(index).copied().unwrap_or(255);
                Ok((
                    over(entry[0], alpha),
                    over(entry[1], alpha),
                    over(entry[2], alpha),
                ))
            }
            4 => {
                let grey = scaled(samples[0]);
                let alpha = scaled(samples[1]);
                Ok((over(grey, alpha), over(grey, alpha), over(grey, alpha)))
            }
            _ => {
                let red = scaled(samples[0]);
                let green = scaled(samples[1]);
                let blue = scaled(samples[2]);
                let alpha = scaled(samples[3]);
                Ok((over(red, alpha), over(green, alpha), over(blue, alpha)))
            }
        }
    }
}

/// A colour laid over a black ground.
fn over(colour: u8, alpha: u8) -> u8 {
    ((colour as u32 * alpha as u32) / 255) as u8
}

/// Reads the sample of a channel out of a row of the picture.
fn read_sample(row: &[u8], index: usize, depth: usize) -> u16 {
    match depth {
        16 => {
            let at = index * 2;
            if at + 1 >= row.len() {
                return 0;
            }
            u16::from_be_bytes([row[at], row[at + 1]])
        }
        8 => row.get(index).copied().unwrap_or(0) as u16,
        4 => {
            let byte = row.get(index / 2).copied().unwrap_or(0);
            let shift = if index % 2 == 0 { 4 } else { 0 };
            ((byte >> shift) & 0x0F) as u16
        }
        2 => {
            let byte = row.get(index / 4).copied().unwrap_or(0);
            let shift = 6 - 2 * (index % 4);
            ((byte >> shift) & 0x03) as u16
        }
        _ => {
            let byte = row.get(index / 8).copied().unwrap_or(0);
            let shift = 7 - (index % 8);
            ((byte >> shift) & 0x01) as u16
        }
    }
}

/// Undoes the filter of one row of the picture.
fn unfilter(filter: u8, row: &mut [u8], previous: &[u8], step: usize) -> R<()> {
    match filter {
        0 => {}
        1 => {
            for index in step..row.len() {
                row[index] = row[index].wrapping_add(row[index - step]);
            }
        }
        2 => {
            for index in 0..row.len() {
                row[index] = row[index].wrapping_add(previous.get(index).copied().unwrap_or(0));
            }
        }
        3 => {
            for index in 0..row.len() {
                let left = if index >= step { row[index - step] as u16 } else { 0 };
                let above = previous.get(index).copied().unwrap_or(0) as u16;
                row[index] = row[index].wrapping_add(((left + above) / 2) as u8);
            }
        }
        4 => {
            for index in 0..row.len() {
                let left = if index >= step { row[index - step] as i16 } else { 0 };
                let above = previous.get(index).copied().unwrap_or(0) as i16;
                let corner = if index >= step {
                    previous.get(index - step).copied().unwrap_or(0) as i16
                } else {
                    0
                };
                let estimate = left + above - corner;
                let left_distance = (estimate - left).abs();
                let above_distance = (estimate - above).abs();
                let corner_distance = (estimate - corner).abs();
                let predictor = if left_distance <= above_distance && left_distance <= corner_distance {
                    left
                } else if above_distance <= corner_distance {
                    above
                } else {
                    corner
                };
                row[index] = row[index].wrapping_add(predictor as u8);
            }
        }
        _ => return Err("The picture data carries a filter the format does not define".into()),
    }
    Ok(())
}

/// The reader of the chunks of a portable network graphic file.
struct ChunkReader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> ChunkReader<'a> {
    /// Reads the next chunk of the file.
    fn next_chunk(&mut self) -> R<(String, Vec<u8>)> {
        if self.at + 8 > self.bytes.len() {
            return Err("The picture ends in the middle of a chunk".into());
        }
        let length = u32::from_be_bytes([
            self.bytes[self.at],
            self.bytes[self.at + 1],
            self.bytes[self.at + 2],
            self.bytes[self.at + 3],
        ]) as usize;
        let kind = String::from_utf8_lossy(&self.bytes[self.at + 4..self.at + 8]).to_string();
        let start = self.at + 8;
        if start + length > self.bytes.len() {
            return Err("The picture ends in the middle of a chunk".into());
        }
        let body = self.bytes[start..start + length].to_vec();
        self.at = start + length + 4;
        Ok((kind, body))
    }
}

/// The reader of the bits of a compressed stream.
struct BitReader<'a> {
    bytes: &'a [u8],
    at: usize,
    bit: u32,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        BitReader {
            bytes,
            at: 0,
            bit: 0,
        }
    }

    /// Reads one bit, the lowest bit first.
    fn bit(&mut self) -> R<u32> {
        let byte = *self
            .bytes
            .get(self.at)
            .ok_or("The compressed data ends before the data does")?;
        let value = (byte >> self.bit) & 1;
        self.bit += 1;
        if self.bit == 8 {
            self.bit = 0;
            self.at += 1;
        }
        Ok(value as u32)
    }

    /// Reads a number of bits, the lowest first.
    fn bits(&mut self, count: u32) -> R<u32> {
        let mut value = 0u32;
        for index in 0..count {
            value |= self.bit()? << index;
        }
        Ok(value)
    }

    /// Drops the bits of the current byte.
    fn align(&mut self) {
        if self.bit != 0 {
            self.bit = 0;
            self.at += 1;
        }
    }
}

/// The decoding table of a Huffman code.
struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huffman {
    /// Builds the table from the length of every symbol.
    fn build(lengths: &[u8]) -> Huffman {
        let mut counts = [0u16; 16];
        for length in lengths {
            counts[*length as usize] += 1;
        }
        counts[0] = 0;
        let mut offsets = [0u16; 16];
        for length in 1..16 {
            offsets[length] = offsets[length - 1] + counts[length - 1];
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (symbol, length) in lengths.iter().enumerate() {
            if *length != 0 {
                symbols[offsets[*length as usize] as usize] = symbol as u16;
                offsets[*length as usize] += 1;
            }
        }
        Huffman { counts, symbols }
    }

    /// Reads one symbol of the code.
    fn decode(&self, reader: &mut BitReader) -> R<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for length in 1..16 {
            code |= reader.bit()? as i32;
            let count = self.counts[length] as i32;
            if code - first < count {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("The compressed data holds a code that is not in the table".into())
    }
}

/// The lengths the fixed code gives its symbols.
fn fixed_lengths() -> Vec<u8> {
    let mut lengths = vec![8u8; 288];
    for length in lengths.iter_mut().take(256).skip(144) {
        *length = 9;
    }
    for length in lengths.iter_mut().take(280).skip(256) {
        *length = 7;
    }
    lengths
}

/// The lengths of the distance code of the fixed code.
fn fixed_distance_lengths() -> Vec<u8> {
    vec![5u8; 30]
}

/// The first length of every symbol of the distance code.
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
/// The extra bits of every symbol of the distance code.
const DISTANCE_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
/// The first length of every symbol of the length code.
const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
/// The extra bits of every symbol of the length code.
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
/// The order the code lengths of the code length code are read in.
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Reads a compressed stream.
fn inflate(bytes: &[u8]) -> R<Vec<u8>> {
    if bytes.len() < 2 {
        return Err("The compressed data is too short".into());
    }
    let method = bytes[0];
    if method & 0x0F != 8 {
        return Err("The compressed data does not use the deflate method".into());
    }
    if bytes[1] & 0x20 != 0 {
        return Err("The compressed data carries a dictionary the format does not define".into());
    }
    let mut reader = BitReader::new(&bytes[2..]);
    let mut out: Vec<u8> = Vec::new();
    loop {
        let last = reader.bit()?;
        let kind = reader.bits(2)?;
        match kind {
            0 => {
                reader.align();
                if reader.at + 4 > reader.bytes.len() {
                    return Err("The compressed data ends in the middle of a block".into());
                }
                let length = u16::from_le_bytes([reader.bytes[reader.at], reader.bytes[reader.at + 1]])
                    as usize;
                reader.at += 4;
                if reader.at + length > reader.bytes.len() {
                    return Err("The compressed data ends in the middle of a block".into());
                }
                out.extend_from_slice(&reader.bytes[reader.at..reader.at + length]);
                reader.at += length;
            }
            1 => {
                let lengths = Huffman::build(&fixed_lengths());
                let distances = Huffman::build(&fixed_distance_lengths());
                inflate_block(&mut reader, &lengths, &distances, &mut out)?;
            }
            2 => {
                let literal_count = reader.bits(5)? as usize + 257;
                let distance_count = reader.bits(5)? as usize + 1;
                let code_count = reader.bits(4)? as usize + 4;
                let mut code_lengths = [0u8; 19];
                for index in 0..code_count {
                    code_lengths[CODE_LENGTH_ORDER[index]] = reader.bits(3)? as u8;
                }
                let code_table = Huffman::build(&code_lengths);
                let mut lengths = vec![0u8; literal_count + distance_count];
                let mut index = 0usize;
                while index < lengths.len() {
                    let symbol = code_table.decode(&mut reader)?;
                    match symbol {
                        0..=15 => {
                            lengths[index] = symbol as u8;
                            index += 1;
                        }
                        16 => {
                            if index == 0 {
                                return Err("The compressed data repeats a length it does not have".into());
                            }
                            let previous = lengths[index - 1];
                            let repeat = 3 + reader.bits(2)? as usize;
                            for _ in 0..repeat {
                                if index >= lengths.len() {
                                    return Err("The compressed data repeats past its own end".into());
                                }
                                lengths[index] = previous;
                                index += 1;
                            }
                        }
                        17 => {
                            let repeat = 3 + reader.bits(3)? as usize;
                            index = (index + repeat).min(lengths.len());
                        }
                        18 => {
                            let repeat = 11 + reader.bits(7)? as usize;
                            index = (index + repeat).min(lengths.len());
                        }
                        _ => return Err("The compressed data holds a code that is not in the table".into()),
                    }
                }
                let literals = Huffman::build(&lengths[..literal_count]);
                let distances = Huffman::build(&lengths[literal_count..]);
                inflate_block(&mut reader, &literals, &distances, &mut out)?;
            }
            _ => return Err("The compressed data holds a block the format does not define".into()),
        }
        if last == 1 {
            break;
        }
    }
    Ok(out)
}

/// Reads one block of a compressed stream.
fn inflate_block(
    reader: &mut BitReader,
    literals: &Huffman,
    distances: &Huffman,
    out: &mut Vec<u8>,
) -> R<()> {
    loop {
        let symbol = literals.decode(reader)?;
        match symbol {
            0..=255 => out.push(symbol as u8),
            256 => return Ok(()),
            257..=285 => {
                let index = symbol as usize - 257;
                let length =
                    LENGTH_BASE[index] as usize + reader.bits(LENGTH_EXTRA[index] as u32)? as usize;
                let distance_symbol = distances.decode(reader)? as usize;
                if distance_symbol >= DISTANCE_BASE.len() {
                    return Err("The compressed data holds a distance that is not in the table".into());
                }
                let distance = DISTANCE_BASE[distance_symbol] as usize
                    + reader.bits(DISTANCE_EXTRA[distance_symbol] as u32)? as usize;
                if distance == 0 || distance > out.len() {
                    return Err("The compressed data reaches back past its own start".into());
                }
                let start = out.len() - distance;
                for offset in 0..length {
                    let byte = out[start + offset];
                    out.push(byte);
                }
            }
            _ => return Err("The compressed data holds a symbol that is not in the table".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_picture(width: usize, height: usize) -> Vec<u8> {
        let mut pixels = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let red = (x * 16 + y * 8) as u32;
                let green = (y * 16) as u32;
                let blue = (x * 8) as u32;
                pixels.push((red << 16) | (green << 8) | blue);
            }
        }
        crate::snapshot_png::encode(width, height, &pixels, &[])
    }

    #[test]
    fn the_writer_and_the_reader_agree() {
        let bytes = write_picture(9, 7);
        assert!(is_png(&bytes));
        let picture = read(&bytes).expect("the picture is read");
        assert_eq!(picture.width, 9);
        assert_eq!(picture.height, 7);
        for y in 0..7 {
            for x in 0..9 {
                let index = y * 9 + x;
                assert_eq!(picture.red[index], (x * 16 + y * 8) as u8);
                assert_eq!(picture.green[index], (y * 16) as u8);
                assert_eq!(picture.blue[index], (x * 8) as u8);
            }
        }
    }

    #[test]
    fn a_file_that_is_not_a_picture_is_reported() {
        assert!(read(b"not a picture at all").is_err());
    }
}
