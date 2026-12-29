//! The product's own JPEG encoder.
//!
//! The encoder writes a picture as a JPEG stream: the baseline stream every
//! reader understands, and the progressive stream that carries the
//! coefficients in several scans so a reader can show the picture before the
//! last byte arrives. The quality, the chroma subsampling, the mode, the
//! restart interval and the colour range are the caller's to choose.
//!
//! Everything the format needs is written here: the quantisation tables, the
//! default Huffman codes, the frame header, the scan headers and the
//! entropy-coded data. The only metadata the file carries is the JFIF header
//! a reader needs to know that the samples are full-range BT.601 luma and
//! chrominance - no comment, no thumbnail, no timestamp, no writer's name.

use super::tables::{
    scaled_quant, AC_CHROMA_BITS, AC_CHROMA_VALUES, AC_LUMA_BITS, AC_LUMA_VALUES, CHROMA_QUANT,
    DC_CHROMA_BITS, DC_CHROMA_VALUES, DC_LUMA_BITS, DC_LUMA_VALUES, LUMA_QUANT, ZIGZAG,
};

/// How the pictures are encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JpegMode {
    /// One scan carries every coefficient of every block.
    Baseline,
    /// The coefficients travel in several scans, the differences first.
    Progressive,
}

impl JpegMode {
    /// The name the operation and the settings use.
    pub fn label(self) -> &'static str {
        match self {
            JpegMode::Baseline => "baseline",
            JpegMode::Progressive => "progressive",
        }
    }
}

/// How the chrominance planes are sampled against the luma plane.
///
/// The format names these 4:4:4, 4:2:2 and 4:2:0; the product spells them
/// the way the operations panel and the settings store carry a choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JpegSubsampling {
    /// Every luma sample carries its own chrominance samples.
    FourFourFour,
    /// Two luma samples in a row share one chrominance sample.
    FourTwoTwo,
    /// Four luma samples in a square share one chrominance sample.
    FourTwoZero,
}

impl JpegSubsampling {
    /// The name the operation and the settings use.
    pub fn label(self) -> &'static str {
        match self {
            JpegSubsampling::FourFourFour => "444",
            JpegSubsampling::FourTwoTwo => "422",
            JpegSubsampling::FourTwoZero => "420",
        }
    }

    /// The sampling factors the frame header gives the luma plane.
    ///
    /// The luma plane carries the frame's factors and the chrominance planes
    /// carry one sample against a group of luma samples, so the two factors
    /// name both the frame's unit and the share the chrominance takes.
    pub fn frame_factors(self) -> (usize, usize) {
        match self {
            JpegSubsampling::FourFourFour => (1, 1),
            JpegSubsampling::FourTwoTwo => (2, 1),
            JpegSubsampling::FourTwoZero => (2, 2),
        }
    }
}

/// The range the luma and chrominance samples carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JpegColorRange {
    /// The luma samples run from 0 to 255, as the JFIF header states.
    Full,
    /// The luma samples run from 16 to 235, as a studio signal does.
    Limited,
}

impl JpegColorRange {
    /// The name the operation and the settings use.
    pub fn label(self) -> &'static str {
        match self {
            JpegColorRange::Full => "full",
            JpegColorRange::Limited => "limited",
        }
    }
}

/// Everything the encoder needs to know before it writes a picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JpegEncoderConfig {
    /// The quality of the picture, from 1 (coarsest) to 100 (finest).
    pub quality: u8,
    /// How the chrominance planes are sampled.
    pub subsampling: JpegSubsampling,
    /// Whether the stream is baseline or progressive.
    pub mode: JpegMode,
    /// The number of units between two restart markers, or zero for none.
    pub restart_interval: u16,
    /// The range the samples carry.
    pub color_range: JpegColorRange,
}

impl Default for JpegEncoderConfig {
    fn default() -> Self {
        Self {
            quality: 85,
            subsampling: JpegSubsampling::FourTwoZero,
            mode: JpegMode::Baseline,
            restart_interval: 0,
            color_range: JpegColorRange::Full,
        }
    }
}

/// The bands the progressive scans carry the coefficients in.
///
/// The first band is the low frequencies a reader can show first, the last
/// one the high frequencies that carry the detail.
const AC_BANDS: [(u8, u8); 4] = [(1, 5), (6, 9), (10, 15), (16, 63)];

/// The largest magnitude the standard's Huffman tables carry.
const MAX_MAGNITUDE: f32 = 1023.0;

/// One plane of samples and the blocks it is cut into.
struct Component {
    /// The identifier the frame header gives the component.
    id: u8,
    /// The horizontal sampling factor the frame header gives the component.
    h: usize,
    /// The vertical sampling factor the frame header gives the component.
    v: usize,
    /// The quantisation table the component's coefficients are scaled with.
    quant: usize,
    /// The number of blocks the component is cut into, across.
    blocks_w: usize,
    /// The number of blocks the component is cut into, down.
    blocks_h: usize,
    /// The number of blocks that carry picture, across.
    live_w: usize,
    /// The number of blocks that carry picture, down.
    live_h: usize,
    /// The samples of the plane, padded to the block grid.
    samples: Vec<u8>,
}

impl Component {
    /// The samples of one block of the plane.
    ///
    /// The blocks of a plane stand next to each other, so a block is one run
    /// of sixty-four samples in the order the transform reads.
    fn block(&self, index: usize) -> &[u8] {
        let start = index * 64;
        &self.samples[start..start + 64]
    }
}

/// The default Huffman code of the format.
struct HuffmanTable {
    codes: [u16; 256],
    sizes: [u8; 256],
}

impl HuffmanTable {
    fn build(bits: &[u8; 16], values: &[u8]) -> Self {
        let mut codes = [0u16; 256];
        let mut sizes = [0u8; 256];
        let mut code = 0u16;
        let mut index = 0usize;
        for length in 1..=16usize {
            for _ in 0..bits[length - 1] {
                let value = values[index] as usize;
                codes[value] = code;
                sizes[value] = length as u8;
                code += 1;
                index += 1;
            }
            code <<= 1;
        }
        HuffmanTable { codes, sizes }
    }

    /// Write the code of one symbol.
    fn encode(&self, writer: &mut BitWriter, symbol: u8) {
        let length = u32::from(self.sizes[symbol as usize]);
        writer.write_bits(u32::from(self.codes[symbol as usize]), length);
    }
}

/// The entropy-coded segment of a scan.
struct BitWriter {
    bytes: Vec<u8>,
    buffer: u64,
    count: u32,
}

impl BitWriter {
    fn new() -> Self {
        BitWriter {
            bytes: Vec::new(),
            buffer: 0,
            count: 0,
        }
    }

    /// Write `length` bits of `value`, most significant bit first.
    fn write_bits(&mut self, value: u32, length: u32) {
        if length == 0 {
            return;
        }
        let mask = if length >= 32 {
            u32::MAX
        } else {
            (1u32 << length) - 1
        };
        // The bits sit at the top of the buffer, so the first bit written is
        // the first bit of the byte that leaves.
        let bits = (u64::from(value & mask)) << (64 - length);
        self.buffer |= bits >> self.count;
        self.count += length;
        while self.count >= 8 {
            let byte = (self.buffer >> 56) as u8;
            self.bytes.push(byte);
            // A byte of all ones in the entropy data is followed by a zero, so
            // that the segment can never be read as a marker.
            if byte == 0xFF {
                self.bytes.push(0x00);
            }
            self.buffer <<= 8;
            self.count -= 8;
        }
    }

    /// Fill the last byte with ones, as the format asks for.
    fn pad(&mut self) {
        if self.count > 0 {
            let fill = 8 - self.count;
            self.write_bits((1u32 << fill) - 1, fill);
        }
    }

    /// Write a marker, which is never stuffed.
    fn write_marker(&mut self, marker: u8) {
        self.pad();
        self.bytes.push(0xFF);
        self.bytes.push(marker);
    }
}

/// The number of bits a value needs, and the bits themselves.
///
/// A value is written as the smallest number of bits that carries its
/// magnitude. A negative value is written the way the standard asks for: the
/// magnitude's bits, with the value shifted up by the largest value those
/// bits can hold, so that the reader reads the magnitude back with the sign
/// the value had.
fn encode_value(value: i32) -> (u8, u32) {
    if value == 0 {
        return (0, 0);
    }
    let magnitude = value.unsigned_abs();
    let size = (32 - magnitude.leading_zeros()) as u8;
    // A negative value is written in as many bits as its magnitude needs,
    // shifted by the largest value those bits can hold.
    let bits = if value > 0 {
        value as u32
    } else {
        (value as u32).wrapping_add((1u32 << size) - 1)
    };
    (size, bits)
}

/// The forward discrete cosine transform of one block.
///
/// The transform is the one the standard defines: the coefficients come out
/// in the order the block is written in, and the block is read with the
/// samples moved to the middle of the range first.
fn forward_dct(input: &[u8; 64], table: &[[f64; 8]; 8]) -> [f32; 64] {
    let mut rows = [0f64; 64];
    for x in 0..8 {
        for v in 0..8 {
            let mut sum = 0.0;
            for y in 0..8 {
                sum += f64::from(input[y * 8 + x] as i32 - 128) * table[v][y];
            }
            rows[v * 8 + x] = sum;
        }
    }
    let mut out = [0f32; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for x in 0..8 {
                sum += rows[v * 8 + x] * table[u][x];
            }
            out[v * 8 + u] = (0.25 * sum) as f32;
        }
    }
    out
}

/// The cosine table the transform works with.
fn cosine_table() -> [[f64; 8]; 8] {
    let mut table = [[0f64; 8]; 8];
    for (u, row) in table.iter_mut().enumerate() {
        let scale = if u == 0 { 1.0 / 2f64.sqrt() } else { 1.0 };
        for (x, value) in row.iter_mut().enumerate() {
            *value = scale * ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos();
        }
    }
    table
}

/// The luma and chrominance planes of the picture.
fn to_planes(
    rgb: &[u8],
    width: usize,
    height: usize,
    range: JpegColorRange,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let count = width * height;
    let mut luma = Vec::with_capacity(count);
    let mut blue = Vec::with_capacity(count);
    let mut red = Vec::with_capacity(count);
    for pixel in rgb.chunks_exact(3).take(count) {
        let (r, g, b) = (pixel[0] as i32, pixel[1] as i32, pixel[2] as i32);
        let (y, cb, cr) = match range {
            JpegColorRange::Full => (
                (19595 * r + 38470 * g + 7471 * b + 32768) >> 16,
                (-11056 * r - 21712 * g + 32768 * b + 8388608) >> 16,
                (32768 * r - 27440 * g - 5328 * b + 8388608) >> 16,
            ),
            JpegColorRange::Limited => (
                16 + ((16829 * r + 33038 * g + 6416 * b + 32768) >> 16),
                128 + ((-9714 * r - 19071 * g + 28784 * b + 32768) >> 16),
                128 + ((28784 * r - 24104 * g - 4681 * b + 32768) >> 16),
            ),
        };
        luma.push(y.clamp(0, 255) as u8);
        blue.push(cb.clamp(0, 255) as u8);
        red.push(cr.clamp(0, 255) as u8);
    }
    (luma, blue, red)
}

/// Halve a plane in one direction, or in both.
///
/// A chrominance sample stands for the group of luma samples the frame's
/// factors name: two across, and two down as well when the plane is halved
/// in both directions.
fn halve(plane: &[u8], width: usize, height: usize, both: bool) -> (Vec<u8>, usize, usize) {
    let out_w = width.div_ceil(2);
    let out_h = if both { height.div_ceil(2) } else { height };
    let mut out = Vec::with_capacity(out_w * out_h);
    for y in 0..out_h {
        for x in 0..out_w {
            let rows: &[usize] = if both { &[y * 2, y * 2 + 1] } else { &[y] };
            let mut sum = 0i32;
            let mut count = 0i32;
            for row in rows {
                if *row >= height {
                    continue;
                }
                for column in [x * 2, x * 2 + 1] {
                    if column >= width {
                        continue;
                    }
                    sum += i32::from(plane[row * width + column]);
                    count += 1;
                }
            }
            out.push(((sum + count / 2) / count) as u8);
        }
    }
    (out, out_w, out_h)
}

/// Cut a plane into the blocks the transform reads.
///
/// The samples of a block sit next to each other, so that a block is one run
/// of sixty-four samples. The grid the blocks stand on is larger than the
/// picture when the picture does not fill a whole block; the padding repeats
/// the picture's last row and column.
fn cut_into_blocks(
    samples: &[u8],
    width: usize,
    height: usize,
    blocks_w: usize,
    blocks_h: usize,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks_w * blocks_h * 64);
    for block_row in 0..blocks_h {
        for block_column in 0..blocks_w {
            for row in 0..8 {
                let y = (block_row * 8 + row).min(height.saturating_sub(1));
                for column in 0..8 {
                    let x = (block_column * 8 + column).min(width.saturating_sub(1));
                    out.push(samples[y * width + x]);
                }
            }
        }
    }
    out
}

/// The components of the frame, with their planes cut into blocks.
fn build_components(
    rgb: &[u8],
    width: usize,
    height: usize,
    config: &JpegEncoderConfig,
) -> Vec<Component> {
    let (luma, blue, red) = to_planes(rgb, width, height, config.color_range);
    let (max_h, max_v) = config.subsampling.frame_factors();
    // The unit of the frame is the block of luma samples the frame's factors
    // name: eight luma samples across, times the factors.
    let mcu_w = width.div_ceil(max_h * 8);
    let mcu_h = height.div_ceil(max_v * 8);

    let mut components = Vec::with_capacity(3);
    for (index, (plane, plane_w, plane_h)) in [
        (luma, width, height),
        (blue, width, height),
        (red, width, height),
    ]
    .into_iter()
    .enumerate()
    {
        // The luma plane carries the frame's factors; the chrominance planes
        // carry one sample against a group of luma samples.
        let (h, v) = if index == 0 { (max_h, max_v) } else { (1, 1) };
        let (samples, sample_w, sample_h) = if index == 0 {
            (plane, plane_w, plane_h)
        } else {
            match config.subsampling {
                JpegSubsampling::FourFourFour => (plane, plane_w, plane_h),
                JpegSubsampling::FourTwoTwo => halve(&plane, plane_w, plane_h, false),
                JpegSubsampling::FourTwoZero => halve(&plane, plane_w, plane_h, true),
            }
        };
        let blocks_w = mcu_w * h;
        let blocks_h = mcu_h * v;
        // The blocks that carry picture are the ones a reader decodes; the
        // rest of the grid is the padding that rounds the picture up to a
        // whole unit.
        let live_w = width.div_ceil((max_h * 8) / h).min(blocks_w).max(1);
        let live_h = height.div_ceil((max_v * 8) / v).min(blocks_h).max(1);
        components.push(Component {
            id: index as u8 + 1,
            h,
            v,
            quant: if index == 0 { 0 } else { 1 },
            blocks_w,
            blocks_h,
            live_w,
            live_h,
            samples: cut_into_blocks(&samples, sample_w, sample_h, blocks_w, blocks_h),
        });
    }
    components
}

/// The number of units the frame is cut into, across and down.
///
/// A unit is the group of luma samples the frame's factors name; every
/// component carries its own blocks inside it.
fn frame_units(components: &[Component]) -> (usize, usize) {
    let luma = &components[0];
    (luma.blocks_w / luma.h, luma.blocks_h / luma.v)
}

/// The quantised coefficients of every block of a component.
fn quantise(component: &Component, steps: &[u16; 64], table: &[[f64; 8]; 8]) -> Vec<[i16; 64]> {
    let mut blocks = Vec::with_capacity(component.blocks_w * component.blocks_h);
    for index in 0..component.blocks_w * component.blocks_h {
        let mut raw = [0u8; 64];
        raw.copy_from_slice(component.block(index));
        let coefficients = forward_dct(&raw, table);
        let mut block = [0i16; 64];
        // The coefficients come out of the transform in the order the block
        // is written in, and the steps are read in that same order.
        for (position, coefficient) in coefficients.iter().enumerate() {
            let step = f32::from(steps[position]);
            let quantised = (coefficient / step).round();
            // The Huffman tables of the standard name a limited range of
            // magnitudes. Clamping here keeps every value nameable: the
            // difference of two luma coefficients stays inside the largest
            // category the table carries.
            block[position] = quantised.clamp(-MAX_MAGNITUDE, MAX_MAGNITUDE) as i16;
        }
        blocks.push(block);
    }
    blocks
}

/// The state the entropy-coded segments share.
struct ScanWriter<'a> {
    writer: BitWriter,
    dc_tables: &'a [HuffmanTable; 2],
    ac_tables: &'a [HuffmanTable; 2],
    restart_interval: u16,
    restart_index: u8,
    predictors: [i32; 3],
}

impl<'a> ScanWriter<'a> {
    fn new(
        dc_tables: &'a [HuffmanTable; 2],
        ac_tables: &'a [HuffmanTable; 2],
        restart_interval: u16,
    ) -> Self {
        ScanWriter {
            writer: BitWriter::new(),
            dc_tables,
            ac_tables,
            restart_interval,
            restart_index: 0,
            predictors: [0; 3],
        }
    }

    /// Write the restart marker that starts a new interval.
    fn restart(&mut self) {
        self.writer.pad();
        self.writer.write_marker(0xD0 + self.restart_index);
        self.restart_index = (self.restart_index + 1) % 8;
        self.predictors = [0; 3];
    }

    /// Write the restart marker the unit number calls for.
    fn maybe_restart(&mut self, unit: u64) {
        if self.restart_interval > 0 && unit > 0 && unit % u64::from(self.restart_interval) == 0 {
            self.restart();
        }
    }

    /// Write the difference of a luma or chrominance coefficient.
    fn write_difference(&mut self, component: usize, value: i32, table: usize) {
        let difference = value - self.predictors[component];
        self.predictors[component] = value;
        let (size, bits) = encode_value(difference);
        self.dc_tables[table].encode(&mut self.writer, size);
        if size > 0 {
            self.writer.write_bits(bits, u32::from(size));
        }
    }

    /// Write the coefficients of one block, from `first` to `last`.
    fn write_coefficients(&mut self, block: &[i16; 64], table: usize, first: u8, last: u8) {
        let mut run = 0u8;
        for position in first..=last {
            let value = i32::from(block[ZIGZAG[position as usize]]);
            if value == 0 {
                run += 1;
                continue;
            }
            while run > 15 {
                self.ac_tables[table].encode(&mut self.writer, 0xF0);
                run -= 16;
            }
            let (size, bits) = encode_value(value);
            self.ac_tables[table].encode(&mut self.writer, (run << 4) | size);
            self.writer.write_bits(bits, u32::from(size));
            run = 0;
        }
        if run > 0 {
            self.ac_tables[table].encode(&mut self.writer, 0x00);
        }
    }
}

/// The header of a frame, and the tables it names.
fn write_frame_header(
    out: &mut Vec<u8>,
    components: &[Component],
    mode: JpegMode,
    width: usize,
    height: usize,
) {
    let marker = match mode {
        JpegMode::Baseline => 0xC0,
        JpegMode::Progressive => 0xC2,
    };
    let mut body = Vec::with_capacity(15);
    body.push(8);
    body.extend_from_slice(&(height as u16).to_be_bytes());
    body.extend_from_slice(&(width as u16).to_be_bytes());
    body.push(components.len() as u8);
    for component in components {
        body.push(component.id);
        body.push(((component.h as u8) << 4) | component.v as u8);
        body.push(component.quant as u8);
    }
    out.extend_from_slice(&[0xFF, marker]);
    out.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(&body);
}

/// The JFIF header a reader needs to know the samples' meaning.
fn write_application_header(out: &mut Vec<u8>) {
    out.extend_from_slice(&[0xFF, 0xE0]);
    out.extend_from_slice(&16u16.to_be_bytes());
    out.extend_from_slice(b"JFIF\0");
    out.extend_from_slice(&[1, 1]);
    out.extend_from_slice(&[0]);
    out.extend_from_slice(&1u16.to_be_bytes());
    out.extend_from_slice(&1u16.to_be_bytes());
    out.extend_from_slice(&[0, 0]);
}

/// The quantisation table of one component.
fn write_quantisation_table(out: &mut Vec<u8>, identifier: u8, steps: &[u16; 64]) {
    let mut body = Vec::with_capacity(65);
    body.push(identifier);
    for position in 0..64 {
        body.push(steps[ZIGZAG[position]] as u8);
    }
    out.extend_from_slice(&[0xFF, 0xDB]);
    out.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(&body);
}

/// The Huffman code of one table.
fn write_huffman_table(
    out: &mut Vec<u8>,
    class: u8,
    identifier: u8,
    bits: &[u8; 16],
    values: &[u8],
) {
    let mut body = Vec::with_capacity(17 + values.len());
    body.push((class << 4) | identifier);
    body.extend_from_slice(bits);
    body.extend_from_slice(values);
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(&body);
}

/// The restart interval the scans carry.
fn write_restart_interval(out: &mut Vec<u8>, interval: u16) {
    out.extend_from_slice(&[0xFF, 0xDD]);
    out.extend_from_slice(&4u16.to_be_bytes());
    out.extend_from_slice(&interval.to_be_bytes());
}

/// The header of a scan, naming the components it carries.
fn write_scan_header(
    out: &mut Vec<u8>,
    components: &[usize],
    tables: &[u8],
    start: u8,
    end: u8,
    approximation: u8,
) {
    let mut body = Vec::with_capacity(4 + components.len() * 2);
    body.push(components.len() as u8);
    for (position, component) in components.iter().enumerate() {
        body.push(*component as u8 + 1);
        body.push(tables[position]);
    }
    body.push(start);
    body.push(end);
    body.push(approximation);
    out.extend_from_slice(&[0xFF, 0xDA]);
    out.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(&body);
}

/// The quantised coefficients of every component.
struct Coefficients {
    luma: Vec<[i16; 64]>,
    chroma_blue: Vec<[i16; 64]>,
    chroma_red: Vec<[i16; 64]>,
}

impl Coefficients {
    fn of(&self, index: usize) -> &Vec<[i16; 64]> {
        match index {
            0 => &self.luma,
            1 => &self.chroma_blue,
            _ => &self.chroma_red,
        }
    }
}

/// Write the picture as a JPEG stream.
pub fn encode(
    rgb: &[u8],
    width: usize,
    height: usize,
    config: &JpegEncoderConfig,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("A JPEG picture needs a width and a height".into());
    }
    if width > u16::MAX as usize || height > u16::MAX as usize {
        return Err(format!(
            "A JPEG picture cannot be wider or taller than 65535 pixels (got {width}x{height})"
        ));
    }
    let pixels = width
        .checked_mul(height)
        .and_then(|count| count.checked_mul(3))
        .ok_or("The picture is too large to encode")?;
    if rgb.len() < pixels {
        return Err("The picture carries fewer samples than its size needs".into());
    }
    let components = build_components(&rgb[..pixels], width, height, config);
    let quant = [
        scaled_quant(&LUMA_QUANT, config.quality),
        scaled_quant(&CHROMA_QUANT, config.quality),
    ];
    let dc_tables = [
        HuffmanTable::build(&DC_LUMA_BITS, &DC_LUMA_VALUES),
        HuffmanTable::build(&DC_CHROMA_BITS, &DC_CHROMA_VALUES),
    ];
    let ac_tables = [
        HuffmanTable::build(&AC_LUMA_BITS, &AC_LUMA_VALUES),
        HuffmanTable::build(&AC_CHROMA_BITS, &AC_CHROMA_VALUES),
    ];
    let table = cosine_table();
    let coefficients = Coefficients {
        luma: quantise(&components[0], &quant[0], &table),
        chroma_blue: quantise(&components[1], &quant[1], &table),
        chroma_red: quantise(&components[2], &quant[1], &table),
    };

    let mut out = Vec::with_capacity(pixels / 4);
    out.extend_from_slice(&[0xFF, 0xD8]);
    write_application_header(&mut out);
    write_quantisation_table(&mut out, 0, &quant[0]);
    write_quantisation_table(&mut out, 1, &quant[1]);
    write_frame_header(&mut out, &components, config.mode, width, height);
    write_huffman_table(&mut out, 0, 0, &DC_LUMA_BITS, &DC_LUMA_VALUES);
    write_huffman_table(&mut out, 0, 1, &DC_CHROMA_BITS, &DC_CHROMA_VALUES);
    write_huffman_table(&mut out, 1, 0, &AC_LUMA_BITS, &AC_LUMA_VALUES);
    write_huffman_table(&mut out, 1, 1, &AC_CHROMA_BITS, &AC_CHROMA_VALUES);
    if config.restart_interval > 0 {
        write_restart_interval(&mut out, config.restart_interval);
    }

    match config.mode {
        JpegMode::Baseline => {
            write_baseline_scan(
                &mut out,
                &components,
                &coefficients,
                &dc_tables,
                &ac_tables,
                config.restart_interval,
            );
        }
        JpegMode::Progressive => {
            write_progressive_scans(
                &mut out,
                &components,
                &coefficients,
                &dc_tables,
                &ac_tables,
                config.restart_interval,
            );
        }
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    Ok(out)
}

/// The one scan a baseline stream carries.
fn write_baseline_scan(
    out: &mut Vec<u8>,
    components: &[Component],
    coefficients: &Coefficients,
    dc_tables: &[HuffmanTable; 2],
    ac_tables: &[HuffmanTable; 2],
    restart_interval: u16,
) {
    write_scan_header(out, &[0, 1, 2], &[0x00, 0x11, 0x11], 0, 63, 0);
    let mut scan = ScanWriter::new(dc_tables, ac_tables, restart_interval);
    let (mcu_w, mcu_h) = frame_units(&components);
    for my in 0..mcu_h {
        for mx in 0..mcu_w {
            scan.maybe_restart((my * mcu_w + mx) as u64);
            for (index, component) in components.iter().enumerate() {
                let table = component.quant;
                for dv in 0..component.v {
                    for dh in 0..component.h {
                        let block =
                            (my * component.v + dv) * component.blocks_w + mx * component.h + dh;
                        let values = coefficients.of(index);
                        scan.write_difference(index, i32::from(values[block][0]), table);
                        scan.write_coefficients(&values[block], table, 1, 63);
                    }
                }
            }
        }
    }
    scan.writer.pad();
    out.extend_from_slice(&scan.writer.bytes);
}

/// The scans a progressive stream carries.
fn write_progressive_scans(
    out: &mut Vec<u8>,
    components: &[Component],
    coefficients: &Coefficients,
    dc_tables: &[HuffmanTable; 2],
    ac_tables: &[HuffmanTable; 2],
    restart_interval: u16,
) {
    // The differences of every component travel first, in one scan.
    write_scan_header(out, &[0, 1, 2], &[0x00, 0x11, 0x11], 0, 0, 0);
    let mut scan = ScanWriter::new(dc_tables, ac_tables, restart_interval);
    let (mcu_w, mcu_h) = frame_units(&components);
    for my in 0..mcu_h {
        for mx in 0..mcu_w {
            scan.maybe_restart((my * mcu_w + mx) as u64);
            for (index, component) in components.iter().enumerate() {
                let table = component.quant;
                for dv in 0..component.v {
                    for dh in 0..component.h {
                        let block =
                            (my * component.v + dv) * component.blocks_w + mx * component.h + dh;
                        let values = coefficients.of(index);
                        scan.write_difference(index, i32::from(values[block][0]), table);
                    }
                }
            }
        }
    }
    scan.writer.pad();
    out.extend_from_slice(&scan.writer.bytes);

    // The coefficients of each component travel afterwards, band by band.
    for (index, component) in components.iter().enumerate() {
        let values = coefficients.of(index);
        for (first, last) in AC_BANDS {
            let table = if component.quant == 0 { 0x00 } else { 0x11 };
            write_scan_header(out, &[index], &[table], first, last, 0);
            let mut scan = ScanWriter::new(dc_tables, ac_tables, restart_interval);
            let mut unit = 0u64;
            for by in 0..component.live_h {
                for bx in 0..component.live_w {
                    scan.maybe_restart(unit);
                    let block = by * component.blocks_w + bx;
                    scan.write_coefficients(&values[block], component.quant, first, last);
                    unit += 1;
                }
            }
            scan.writer.pad();
            out.extend_from_slice(&scan.writer.bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(width: usize, height: usize) -> Vec<u8> {
        let mut rgb = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            for x in 0..width {
                rgb.push((x * 255 / width.max(1)) as u8);
                rgb.push((y * 255 / height.max(1)) as u8);
                rgb.push(((x + y) * 255 / (width + height).max(1)) as u8);
            }
        }
        rgb
    }

    #[test]
    fn a_value_is_written_with_the_bits_that_carry_it() {
        assert_eq!(encode_value(0), (0, 0));
        assert_eq!(encode_value(1), (1, 1));
        assert_eq!(encode_value(2), (2, 2));
        assert_eq!(encode_value(-1), (1, 0));
        assert_eq!(encode_value(-2), (2, 1));
        assert_eq!(encode_value(-3), (2, 0));
        assert_eq!(encode_value(-4), (3, 3));
    }

    #[test]
    fn the_entropy_segment_never_holds_a_marker() {
        let mut writer = BitWriter::new();
        writer.write_bits(0xFFFF, 16);
        writer.write_bits(0xFFFF, 16);
        writer.pad();
        // A byte of all ones in the entropy data is followed by a zero, so
        // that the segment can never be read as a marker.
        for (index, byte) in writer.bytes.iter().enumerate() {
            if *byte == 0xFF {
                assert_eq!(
                    writer.bytes.get(index + 1),
                    Some(&0x00),
                    "a marker byte reached the segment"
                );
            }
        }
    }

    #[test]
    fn a_picture_is_written_with_the_markers_the_format_asks_for() {
        let rgb = gradient(32, 32);
        let bytes = encode(&rgb, 32, 32, &JpegEncoderConfig::default()).expect("encode");
        assert_eq!(&bytes[..2], &[0xFF, 0xD8]);
        assert_eq!(&bytes[bytes.len() - 2..], &[0xFF, 0xD9]);
        assert!(bytes.windows(2).any(|pair| pair == [0xFF, 0xC0]));
        assert!(!bytes.windows(2).any(|pair| pair == [0xFF, 0xC2]));
    }

    #[test]
    fn a_progressive_picture_carries_several_scans() {
        let rgb = gradient(32, 32);
        let config = JpegEncoderConfig {
            mode: JpegMode::Progressive,
            ..JpegEncoderConfig::default()
        };
        let bytes = encode(&rgb, 32, 32, &config).expect("encode");
        assert!(bytes.windows(2).any(|pair| pair == [0xFF, 0xC2]));
        let scans = bytes
            .windows(2)
            .filter(|pair| *pair == [0xFF, 0xDA])
            .count();
        assert_eq!(scans, 1 + 3 * AC_BANDS.len());
    }

    #[test]
    fn the_subsampling_decides_the_size_of_the_planes() {
        let rgb = gradient(32, 32);
        for (subsampling, expected) in [
            (JpegSubsampling::FourFourFour, (1usize, 1usize)),
            (JpegSubsampling::FourTwoTwo, (2, 1)),
            (JpegSubsampling::FourTwoZero, (2, 2)),
        ] {
            let config = JpegEncoderConfig {
                subsampling,
                ..JpegEncoderConfig::default()
            };
            let bytes = encode(&rgb, 32, 32, &config).expect("encode");
            // The frame header states the sampling factors of the luma
            // component next to the chrominance ones.
            let frame = bytes
                .windows(2)
                .position(|pair| pair == [0xFF, 0xC0])
                .expect("frame header");
            let luma = bytes[frame + 11];
            let chrominance = bytes[frame + 14];
            assert_eq!(luma >> 4, expected.0 as u8);
            assert_eq!(luma & 0x0F, expected.1 as u8);
            // The chrominance planes carry one sample against a group of
            // luma samples.
            assert_eq!(chrominance, 0x11);
        }
    }

    #[test]
    fn a_unit_never_carries_more_than_ten_blocks() {
        // The format allows ten blocks in a unit; a frame that named more
        // would be refused by a reader.
        let rgb = gradient(32, 32);
        for subsampling in [
            JpegSubsampling::FourFourFour,
            JpegSubsampling::FourTwoTwo,
            JpegSubsampling::FourTwoZero,
        ] {
            let config = JpegEncoderConfig {
                subsampling,
                ..JpegEncoderConfig::default()
            };
            let bytes = encode(&rgb, 32, 32, &config).expect("encode");
            let frame = bytes
                .windows(2)
                .position(|pair| pair == [0xFF, 0xC0])
                .expect("frame header");
            let count = bytes[frame + 9];
            let mut blocks = 0usize;
            for component in 0..count as usize {
                let factors = bytes[frame + 11 + component * 3];
                blocks += usize::from(factors >> 4) * usize::from(factors & 0x0F);
            }
            assert!(blocks <= 10, "a unit carries {blocks} blocks");
        }
    }

    #[test]
    fn dimensions_above_65535_are_refused_and_the_limit_is_encoded() {
        for mode in [JpegMode::Baseline, JpegMode::Progressive] {
            let config = JpegEncoderConfig {
                mode,
                ..JpegEncoderConfig::default()
            };
            for (width, height) in [(65536, 1), (1, 65536), (65536, 65536)] {
                let error = encode(&[], width, height, &config).expect_err("oversized picture");
                assert!(error.contains("65535"), "{error}");
            }
            for (width, height) in [(65535, 1), (1, 65535)] {
                let rgb = vec![128; width * height * 3];
                let bytes = encode(&rgb, width, height, &config).expect("maximum dimension");
                let marker = if mode == JpegMode::Baseline {
                    0xC0
                } else {
                    0xC2
                };
                let frame = bytes
                    .windows(2)
                    .position(|pair| pair == [0xFF, marker])
                    .expect("frame header");
                assert_eq!(
                    u16::from_be_bytes([bytes[frame + 5], bytes[frame + 6]]),
                    height as u16
                );
                assert_eq!(
                    u16::from_be_bytes([bytes[frame + 7], bytes[frame + 8]]),
                    width as u16
                );
            }
        }
    }
}
