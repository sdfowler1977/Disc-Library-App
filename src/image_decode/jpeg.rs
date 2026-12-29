//! Baseline JPEG decoding.
//!
//! The photographs a slideshow shows are mostly JPEG, and the product ships
//! its own baseline JPEG encoder for the capture snapshots. This decoder
//! reads the same format back: a sequential DCT frame, Huffman coded
//! coefficients, one to four components. Progressive frames are named
//! clearly instead of being decoded wrongly.

use crate::R;

/// A decoded JPEG picture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decoded {
    /// The picture width in pixels.
    pub width: u32,
    /// The picture height in pixels.
    pub height: u32,
    /// The pixels, top-down, four bytes per pixel in red, green, blue, alpha
    /// order.
    pub rgba: Vec<u8>,
}

/// The zigzag order the entropy-coded coefficients arrive in.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// The largest picture edge the decoder accepts.
const MAX_EDGE: u32 = 16_384;

/// One Huffman table in the form the decoder walks it: the smallest and the
/// largest code of every length, and the value every code stands for.
struct HuffmanTable {
    /// The smallest code of every length. A length that carries no code
    /// holds `-1`.
    min_code: [i32; 17],
    /// The largest code of every length, `-1` when the length carries none.
    max_code: [i32; 17],
    /// The index of the first value of every length.
    val_ptr: [i32; 17],
    /// The values, in code order.
    values: Vec<u8>,
}

impl HuffmanTable {
    /// Build the table from the sixteen code counts and the values.
    fn build(counts: &[u8; 16], values: Vec<u8>) -> R<HuffmanTable> {
        let mut min_code = [-1i32; 17];
        let mut max_code = [-1i32; 17];
        let mut val_ptr = [0i32; 17];
        let mut code = 0i32;
        let mut index = 0i32;
        for length in 1..=16usize {
            let count = i32::from(counts[length - 1]);
            if count > 0 {
                val_ptr[length] = index;
                min_code[length] = code;
                max_code[length] = code + count - 1;
                index += count;
                code += count;
            }
            code <<= 1;
        }
        if index as usize != values.len() {
            return Err("the Huffman table holds fewer values than its code counts name".into());
        }
        Ok(HuffmanTable {
            min_code,
            max_code,
            val_ptr,
            values,
        })
    }

    /// The value the next code stands for.
    fn decode(&self, reader: &mut BitReader) -> R<u8> {
        let mut code = reader.read_bit()? as i32;
        let mut length = 1usize;
        while length <= 16 {
            if self.max_code[length] >= 0 && code <= self.max_code[length] {
                let at = self.val_ptr[length] + (code - self.min_code[length]);
                return self
                    .values
                    .get(at as usize)
                    .copied()
                    .ok_or_else(|| "the Huffman code names a value the table does not hold".to_owned());
            }
            code = (code << 1) | reader.read_bit()? as i32;
            length += 1;
        }
        Err("the entropy-coded data carries a code no Huffman table holds".into())
    }
}

/// The entropy-coded bit stream, read most significant bit first.
struct BitReader<'a> {
    /// The bytes the stream is read from.
    data: &'a [u8],
    /// The next byte the stream is read from.
    pos: usize,
    /// The bits of the byte being read.
    bits: u32,
    /// How many bits of `bits` are still unread.
    count: u32,
}

impl<'a> BitReader<'a> {
    /// A reader over the given bytes.
    fn new(data: &'a [u8]) -> Self {
        BitReader {
            data,
            pos: 0,
            bits: 0,
            count: 0,
        }
    }

    /// The next bit of the stream.
    fn read_bit(&mut self) -> R<u32> {
        if self.count == 0 {
            let byte = *self
                .data
                .get(self.pos)
                .ok_or_else(|| "the entropy-coded data ended before the picture did".to_owned())?;
            self.pos += 1;
            if byte == 0xFF {
                match self.data.get(self.pos) {
                    Some(0x00) => self.pos += 1,
                    Some(_) => {
                        return Err(
                            "the entropy-coded data carries a marker where samples belong".to_owned()
                        )
                    }
                    None => return Err("the entropy-coded data ends inside a marker".to_owned()),
                }
            }
            self.bits = u32::from(byte);
            self.count = 8;
        }
        self.count -= 1;
        Ok((self.bits >> self.count) & 1)
    }

    /// The next `count` bits, as a number.
    fn receive(&mut self, count: u32) -> R<i32> {
        let mut value = 0i32;
        for _ in 0..count {
            value = (value << 1) | self.read_bit()? as i32;
        }
        Ok(value)
    }

    /// Drop the bits left over in the current byte.
    fn align(&mut self) {
        self.count = 0;
    }
}

/// One component of the frame: its sampling, its quantisation table and the
/// plane its samples land in.
struct Component {
    /// The identifier the scan names the component by.
    id: u8,
    /// The horizontal sampling factor.
    h: usize,
    /// The vertical sampling factor.
    v: usize,
    /// The quantisation table the component's coefficients are scaled by.
    quant: usize,
    /// The samples, one plane of the component's own size.
    plane: Vec<u8>,
    /// The width of the plane.
    plane_width: usize,
    /// The height of the plane.
    plane_height: usize,
}

/// The decoder of one baseline JPEG.
struct Decoder<'a> {
    /// The bytes of the file.
    data: &'a [u8],
    /// The next byte read.
    pos: usize,
    /// The quantisation tables, in zigzag order.
    quant: [[u16; 64]; 4],
    /// The direct-current Huffman tables.
    dc_tables: [Option<HuffmanTable>; 4],
    /// The alternating-current Huffman tables.
    ac_tables: [Option<HuffmanTable>; 4],
    /// The width of the frame.
    width: u32,
    /// The height of the frame.
    height: u32,
    /// The components of the frame.
    components: Vec<Component>,
    /// The horizontal sampling factor of the widest component.
    h_max: usize,
    /// The vertical sampling factor of the tallest component.
    v_max: usize,
    /// The number of blocks between restart markers, zero when there are none.
    restart_interval: u32,
    /// The direct-current predictor of every component.
    dc_predictors: Vec<i32>,
    /// The cosine table the inverse transform reads.
    cos: [[f64; 8]; 8],
}

impl<'a> Decoder<'a> {
    /// A decoder over the given bytes.
    fn new(data: &'a [u8]) -> Self {
        let mut cos = [[0.0f64; 8]; 8];
        for u in 0..8usize {
            for x in 0..8usize {
                cos[u][x] = (((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI) / 16.0).cos();
            }
        }
        Decoder {
            data,
            pos: 0,
            quant: [[1u16; 64]; 4],
            dc_tables: [None, None, None, None],
            ac_tables: [None, None, None, None],
            width: 0,
            height: 0,
            components: Vec::new(),
            h_max: 1,
            v_max: 1,
            restart_interval: 0,
            dc_predictors: Vec::new(),
            cos,
        }
    }

    /// The two bytes of a marker.
    fn marker(&mut self) -> R<(u8, u8)> {
        let mut at = self.pos;
        while at + 1 < self.data.len() {
            if self.data[at] == 0xFF && self.data[at + 1] != 0x00 && self.data[at + 1] != 0xFF {
                break;
            }
            at += 1;
        }
        if at + 1 >= self.data.len() {
            return Err("the JPEG ends without an end-of-image marker".into());
        }
        self.pos = at + 2;
        Ok((self.data[at], self.data[at + 1]))
    }

    /// The length of the segment that follows, and the bytes it covers.
    fn segment(&mut self) -> R<&'a [u8]> {
        let at = self.pos;
        let len = self
            .data
            .get(at..at + 2)
            .ok_or_else(|| "the JPEG ends inside a segment header".to_owned())?;
        let len = u16::from_be_bytes([len[0], len[1]]) as usize;
        if len < 2 {
            return Err("a JPEG segment declares a length below its own header".into());
        }
        let body = self
            .data
            .get(at + 2..at + len)
            .ok_or_else(|| "the JPEG ends inside a segment".to_owned())?;
        self.pos = at + len;
        Ok(body)
    }

    /// Read the quantisation tables.
    fn read_quant(&mut self) -> R<()> {
        let body = self.segment()?;
        let mut at = 0usize;
        while at < body.len() {
            let spec = body[at];
            at += 1;
            let precision = spec >> 4;
            let id = (spec & 0x0F) as usize;
            if id > 3 {
                return Err("the JPEG names a quantisation table outside the four it has".into());
            }
            let table = &mut self.quant[id];
            for slot in table.iter_mut() {
                *slot = if precision == 0 {
                    let value = *body
                        .get(at)
                        .ok_or_else(|| "the JPEG ends inside a quantisation table".to_owned())?;
                    at += 1;
                    u16::from(value)
                } else {
                    let pair = body
                        .get(at..at + 2)
                        .ok_or_else(|| "the JPEG ends inside a quantisation table".to_owned())?;
                    at += 2;
                    u16::from_be_bytes([pair[0], pair[1]])
                };
                if *slot == 0 {
                    return Err("a quantisation table holds a zero divisor".into());
                }
            }
        }
        Ok(())
    }

    /// Read the Huffman tables.
    fn read_huffman(&mut self) -> R<()> {
        let body = self.segment()?;
        let mut at = 0usize;
        while at < body.len() {
            let spec = body[at];
            at += 1;
            let class = spec >> 4;
            let id = (spec & 0x0F) as usize;
            if id > 3 {
                return Err("the JPEG names a Huffman table outside the four it has".into());
            }
            let counts_slice = body
                .get(at..at + 16)
                .ok_or_else(|| "the JPEG ends inside a Huffman table".to_owned())?;
            at += 16;
            let mut counts = [0u8; 16];
            counts.copy_from_slice(counts_slice);
            let total: usize = counts.iter().map(|&c| usize::from(c)).sum();
            let values_slice = body
                .get(at..at + total)
                .ok_or_else(|| "the JPEG ends inside a Huffman table".to_owned())?;
            at += total;
            let table = HuffmanTable::build(&counts, values_slice.to_vec())?;
            match class {
                0 => self.dc_tables[id] = Some(table),
                1 => self.ac_tables[id] = Some(table),
                _ => return Err("the JPEG names a Huffman table of a class it does not have".into()),
            }
        }
        Ok(())
    }

    /// Read the frame header.
    fn read_frame(&mut self, marker: u8) -> R<()> {
        match marker {
            0xC0 => {}
            0xC1 => {
                return Err("the JPEG uses an extended sequential frame the decoder does not read".into())
            }
            0xC2 => return Err("the JPEG is progressive; the decoder reads baseline frames only".into()),
            0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                return Err("the JPEG uses a frame kind the decoder does not read".into())
            }
            _ => return Err("the JPEG names a frame header it does not carry".into()),
        }
        let body = self.segment()?;
        if body.len() < 6 {
            return Err("the JPEG frame header is truncated".into());
        }
        let precision = body[0];
        if precision != 8 {
            return Err(format!("the JPEG carries {precision}-bit samples; the decoder reads 8-bit"));
        }
        self.height = u32::from(u16::from_be_bytes([body[1], body[2]]));
        self.width = u32::from(u16::from_be_bytes([body[3], body[4]]));
        let count = body[5] as usize;
        if self.width == 0 || self.height == 0 {
            return Err("the JPEG frame declares an empty picture".into());
        }
        if self.width > MAX_EDGE || self.height > MAX_EDGE {
            return Err(format!(
                "the JPEG frame is {}x{}, beyond the {} pixel edge the decoder reads",
                self.width, self.height, MAX_EDGE
            ));
        }
        if !(1..=4).contains(&count) {
            return Err(format!("the JPEG frame carries {count} components"));
        }
        let specs = body
            .get(6..6 + count * 3)
            .ok_or_else(|| "the JPEG frame header is truncated".to_owned())?;
        self.components.clear();
        for spec in specs.chunks_exact(3) {
            let h = (spec[1] >> 4) as usize;
            let v = (spec[1] & 0x0F) as usize;
            if h == 0 || v == 0 || h > 4 || v > 4 {
                return Err("the JPEG frame names a sampling factor outside one to four".into());
            }
            let quant = spec[2] as usize;
            if quant > 3 {
                return Err("the JPEG frame names a quantisation table outside the four it has".into());
            }
            self.components.push(Component {
                id: spec[0],
                h,
                v,
                quant,
                plane: Vec::new(),
                plane_width: 0,
                plane_height: 0,
            });
        }
        self.h_max = self.components.iter().map(|c| c.h).max().unwrap_or(1);
        self.v_max = self.components.iter().map(|c| c.v).max().unwrap_or(1);
        Ok(())
    }

    /// Read the restart interval.
    fn read_restart(&mut self) -> R<()> {
        let body = self.segment()?;
        if body.len() < 2 {
            return Err("the JPEG restart interval is truncated".into());
        }
        self.restart_interval = u32::from(u16::from_be_bytes([body[0], body[1]]));
        Ok(())
    }

    /// Read one scan and decode its entropy-coded data.
    fn read_scan(&mut self) -> R<()> {
        let body = self.segment()?;
        if body.is_empty() {
            return Err("the JPEG scan header is empty".into());
        }
        let count = body[0] as usize;
        let specs = body
            .get(1..1 + count * 2)
            .ok_or_else(|| "the JPEG scan header is truncated".to_owned())?;
        if count == 0 || count > self.components.len() {
            return Err("the JPEG scan names components the frame does not carry".into());
        }
        let mut in_scan = Vec::with_capacity(count);
        for spec in specs.chunks_exact(2) {
            let id = spec[0];
            let dc = (spec[1] >> 4) as usize;
            let ac = (spec[1] & 0x0F) as usize;
            if dc > 3 || ac > 3 {
                return Err("the JPEG scan names a Huffman table outside the four it has".into());
            }
            let index = self
                .components
                .iter()
                .position(|c| c.id == id)
                .ok_or_else(|| "the JPEG scan names a component the frame does not carry".to_owned())?;
            in_scan.push((index, dc, ac));
        }
        let tail = body
            .get(1 + count * 2..)
            .ok_or_else(|| "the JPEG scan header is truncated".to_owned())?;
        if tail.len() < 3 {
            return Err("the JPEG scan header is truncated".into());
        }
        let spectral_start = tail[0];
        let spectral_end = tail[1];
        let approx = tail[2];
        if spectral_start != 0 || spectral_end != 63 || approx != 0 {
            return Err("the JPEG scan is progressive; the decoder reads baseline scans only".into());
        }
        self.decode_scan(&in_scan)
    }

    /// Decode the entropy-coded data of one scan.
    fn decode_scan(&mut self, in_scan: &[(usize, usize, usize)]) -> R<()> {
        let mcus_x = ((self.width as usize) + self.h_max * 8 - 1) / (self.h_max * 8);
        let mcus_y = ((self.height as usize) + self.v_max * 8 - 1) / (self.v_max * 8);
        for component in self.components.iter_mut() {
            component.plane_width = mcus_x * component.h * 8;
            component.plane_height = mcus_y * component.v * 8;
            let area = component
                .plane_width
                .checked_mul(component.plane_height)
                .ok_or_else(|| "the JPEG picture is too large to hold".to_owned())?;
            component.plane = vec![0u8; area];
        }
        self.dc_predictors = vec![0i32; self.components.len()];

        let mut reader = BitReader::new(&self.data[self.pos..]);
        let mut block = [0f64; 64];
        let mut pixels = [0u8; 64];
        let mut mcu = 0u32;
        for my in 0..mcus_y {
            for mx in 0..mcus_x {
                for &(index, dc, ac) in in_scan {
                    let (h, v) = {
                        let component = &self.components[index];
                        (component.h, component.v)
                    };
                    for by in 0..v {
                        for bx in 0..h {
                            block.fill(0.0);
                            self.decode_block(&mut reader, index, dc, ac, &mut block)?;
                            self.idct(&block, &mut pixels);
                            self.place_block(index, mx, my, bx, by, &pixels);
                        }
                    }
                }
                mcu += 1;
                if self.restart_interval > 0 && mcu % self.restart_interval == 0 {
                    reader.align();
                    let at = self.pos + reader.pos;
                    let marker = self
                        .data
                        .get(at..at + 2)
                        .ok_or_else(|| "the JPEG ends where a restart marker belongs".to_owned())?;
                    if marker[0] != 0xFF || !(0xD0..=0xD7).contains(&marker[1]) {
                        return Err("the JPEG entropy-coded data misses a restart marker".into());
                    }
                    reader.pos += 2;
                    self.dc_predictors.iter_mut().for_each(|value| *value = 0);
                }
            }
        }
        reader.align();
        self.pos += reader.pos;
        Ok(())
    }

    /// Decode the coefficients of one block into the natural order.
    fn decode_block(
        &mut self,
        reader: &mut BitReader,
        index: usize,
        dc: usize,
        ac: usize,
        block: &mut [f64; 64],
    ) -> R<()> {
        let dc_table = self
            .dc_tables[dc]
            .as_ref()
            .ok_or_else(|| "the JPEG scan names a direct-current Huffman table it does not carry".to_owned())?;
        let ac_table = self
            .ac_tables[ac]
            .as_ref()
            .ok_or_else(|| "the JPEG scan names an alternating-current Huffman table it does not carry".to_owned())?;
        let quant = &self.quant[self.components[index].quant];

        let size = u32::from(dc_table.decode(reader)?);
        let diff = extend(reader.receive(size)?, size);
        self.dc_predictors[index] += diff;
        block[0] = f64::from(self.dc_predictors[index]) * f64::from(quant[0]);

        let mut k = 1usize;
        while k < 64 {
            let symbol = ac_table.decode(reader)?;
            let run = usize::from(symbol >> 4);
            let size = u32::from(symbol & 0x0F);
            if size == 0 {
                if run == 15 {
                    k += 16;
                    continue;
                }
                break;
            }
            k += run;
            if k > 63 {
                break;
            }
            let value = extend(reader.receive(size)?, size);
            block[ZIGZAG[k]] = f64::from(value) * f64::from(quant[k]);
            k += 1;
        }
        Ok(())
    }

    /// The inverse discrete cosine transform of one block, into eight-bit
    /// samples with the level shift already applied.
    ///
    /// The transform is separable: the vertical frequencies are folded into
    /// eight spatial values first, and the horizontal frequencies are folded
    /// into those afterwards.
    fn idct(&self, block: &[f64; 64], out: &mut [u8; 64]) {
        let mut folded = [0f64; 64];
        for u in 0..8usize {
            for y in 0..8usize {
                let mut sum = 0.0;
                for v in 0..8usize {
                    let scale = if v == 0 {
                        std::f64::consts::FRAC_1_SQRT_2
                    } else {
                        1.0
                    };
                    sum += scale * block[u * 8 + v] * self.cos[v][y];
                }
                folded[u * 8 + y] = sum;
            }
        }
        for y in 0..8usize {
            for x in 0..8usize {
                let mut sum = 0.0;
                for u in 0..8usize {
                    let scale = if u == 0 {
                        std::f64::consts::FRAC_1_SQRT_2
                    } else {
                        1.0
                    };
                    sum += scale * folded[u * 8 + y] * self.cos[u][x];
                }
                out[y * 8 + x] = (sum * 0.25 + 128.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    /// Put the samples of one block into the plane of its component.
    fn place_block(
        &mut self,
        index: usize,
        mx: usize,
        my: usize,
        bx: usize,
        by: usize,
        pixels: &[u8; 64],
    ) {
        let component = &mut self.components[index];
        let left = (mx * component.h + bx) * 8;
        let top = (my * component.v + by) * 8;
        for r in 0..8usize {
            let row = top + r;
            if row >= component.plane_height {
                break;
            }
            for c in 0..8usize {
                let column = left + c;
                if column >= component.plane_width {
                    break;
                }
                component.plane[row * component.plane_width + column] = pixels[r * 8 + c];
            }
        }
    }

    /// The colour the samples of the frame make.
    fn assemble(&self) -> R<Decoded> {
        let width = self.width as usize;
        let height = self.height as usize;
        let mut rgba = vec![255u8; width * height * 4];
        let sample = |component: &Component, x: usize, y: usize| -> u8 {
            let column = x * component.h / self.h_max;
            let row = y * component.v / self.v_max;
            let column = column.min(component.plane_width.saturating_sub(1));
            let row = row.min(component.plane_height.saturating_sub(1));
            component.plane[row * component.plane_width + column]
        };
        match self.components.len() {
            1 => {
                let component = &self.components[0];
                for y in 0..height {
                    for x in 0..width {
                        let value = sample(component, x, y);
                        let at = (y * width + x) * 4;
                        rgba[at] = value;
                        rgba[at + 1] = value;
                        rgba[at + 2] = value;
                        rgba[at + 3] = 255;
                    }
                }
            }
            3 => {
                let red = self
                    .components
                    .iter()
                    .find(|c| c.id == b'R')
                    .or_else(|| self.components.iter().find(|c| c.id == 1));
                let green = self.components.iter().find(|c| c.id == b'G');
                let blue = self.components.iter().find(|c| c.id == b'B');
                if green.is_some() && blue.is_some() && red.is_some() {
                    let (red, green, blue) = (red.unwrap(), green.unwrap(), blue.unwrap());
                    for y in 0..height {
                        for x in 0..width {
                            let at = (y * width + x) * 4;
                            rgba[at] = sample(red, x, y);
                            rgba[at + 1] = sample(green, x, y);
                            rgba[at + 2] = sample(blue, x, y);
                            rgba[at + 3] = 255;
                        }
                    }
                } else {
                    let luma = &self.components[0];
                    let cb = &self.components[1];
                    let cr = &self.components[2];
                    for y in 0..height {
                        for x in 0..width {
                            let y_value = f32::from(sample(luma, x, y));
                            let cb_value = f32::from(sample(cb, x, y)) - 128.0;
                            let cr_value = f32::from(sample(cr, x, y)) - 128.0;
                            let at = (y * width + x) * 4;
                            rgba[at] = (y_value + 1.402 * cr_value).round().clamp(0.0, 255.0) as u8;
                            rgba[at + 1] = (y_value - 0.344_136 * cb_value - 0.714_136 * cr_value)
                                .round()
                                .clamp(0.0, 255.0) as u8;
                            rgba[at + 2] = (y_value + 1.772 * cb_value).round().clamp(0.0, 255.0) as u8;
                            rgba[at + 3] = 255;
                        }
                    }
                }
            }
            _ => {
                return Err(format!(
                    "the JPEG carries {} colour components; the decoder reads one or three",
                    self.components.len()
                ))
            }
        }
        Ok(Decoded {
            width: self.width,
            height: self.height,
            rgba,
        })
    }

    /// Read the whole file.
    fn run(mut self) -> R<Decoded> {
        if self.data.len() < 4 || self.data[0] != 0xFF || self.data[1] != 0xD8 {
            return Err("the JPEG does not start with a start-of-image marker".into());
        }
        self.pos = 2;
        let mut seen_frame = false;
        loop {
            let (marker, code) = self.marker()?;
            match code {
                0xD8 => continue,
                0xD9 => break,
                0x01 | 0xD0..=0xD7 => continue,
                0xDB => self.read_quant()?,
                0xC4 => self.read_huffman()?,
                0xDD => self.read_restart()?,
                0xDA => {
                    if !seen_frame {
                        return Err("the JPEG carries a scan before its frame header".into());
                    }
                    self.read_scan()?;
                }
                0xC0..=0xCF if code != 0xC4 && code != 0xC8 && code != 0xCC => {
                    self.read_frame(code)?;
                    seen_frame = true;
                }
                0xE0..=0xEF | 0xFE => {
                    self.segment()?;
                }
                _ => {
                    let _ = marker;
                    return Err(format!("the JPEG names marker 0x{code:02X} it does not carry"));
                }
            }
        }
        if !seen_frame {
            return Err("the JPEG carries no frame header".into());
        }
        self.assemble()
    }
}

/// The value a Huffman-coded magnitude stands for, widened to its signed
/// range.
fn extend(value: i32, size: u32) -> i32 {
    if size == 0 {
        return 0;
    }
    if value < (1 << (size - 1)) {
        value - (1 << size) + 1
    } else {
        value
    }
}

/// Decode a baseline JPEG.
pub fn decode(data: &[u8]) -> R<Decoded> {
    Decoder::new(data).run()
}
