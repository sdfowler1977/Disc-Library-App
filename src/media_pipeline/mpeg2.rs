//! Owned MPEG-2 video (ISO/IEC 13818-2) intra/predicted clip generator and decoder.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoAspect {
    Ratio4x3,
    Ratio16x9,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mpeg2ClipSpec {
    pub width: u16,
    pub height: u16,
    pub aspect: VideoAspect,
    pub frame_count: u32,
    pub telecined: bool,
    pub letterboxed: bool,
    pub luma_level: u8,
}

struct BitWriter {
    out: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bits(&mut self, val: u32, count: u8) {
        for i in (0..count).rev() {
            let bit = ((val >> i) & 1) as u8;
            self.cur = (self.cur << 1) | bit;
            self.bits += 1;
            if self.bits == 8 {
                self.out.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn align_byte(&mut self) {
        if self.bits > 0 {
            self.cur <<= 8 - self.bits;
            self.out.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn write_start_code(&mut self, code: u8) {
        self.align_byte();
        self.out.extend_from_slice(&[0x00, 0x00, 0x01, code]);
    }

    fn finish(mut self) -> Vec<u8> {
        self.align_byte();
        self.out
    }
}

/// Luma DC size VLC (ISO/IEC 13818-2 Table B-12): (code, bits).
const LUMA_DC_SIZE: [(u32, u8); 12] = [
    (0b100, 3),
    (0b00, 2),
    (0b01, 2),
    (0b101, 3),
    (0b110, 3),
    (0b1110, 4),
    (0b11110, 5),
    (0b111110, 6),
    (0b1111110, 7),
    (0b11111110, 8),
    (0b111111110, 9),
    (0b111111111, 9),
];

/// Chroma DC size VLC (Table B-13).
const CHROMA_DC_SIZE: [(u32, u8); 12] = [
    (0b00, 2),
    (0b01, 2),
    (0b10, 2),
    (0b110, 3),
    (0b1110, 4),
    (0b11110, 5),
    (0b111110, 6),
    (0b1111110, 7),
    (0b11111110, 8),
    (0b111111110, 9),
    (0b1111111110, 10),
    (0b1111111111, 10),
];

fn dc_size(diff: i32) -> u8 {
    let a = diff.unsigned_abs();
    let mut s = 0u8;
    while (1u32 << s) <= a {
        s += 1;
    }
    s
}

fn write_dc(bw: &mut BitWriter, diff: i32, luma: bool) {
    let size = dc_size(diff);
    let (code, bits) = if luma {
        LUMA_DC_SIZE[size as usize]
    } else {
        CHROMA_DC_SIZE[size as usize]
    };
    bw.write_bits(code, bits);
    if size > 0 {
        let value = if diff > 0 {
            diff as u32
        } else {
            (diff + (1 << size) - 1) as u32
        };
        bw.write_bits(value, size);
    }
}

fn write_sequence_header(bw: &mut BitWriter, spec: &Mpeg2ClipSpec) {
    bw.write_start_code(0xB3);
    bw.write_bits(u32::from(spec.width) & 0xfff, 12);
    bw.write_bits(u32::from(spec.height) & 0xfff, 12);
    let aspect_code = match spec.aspect {
        VideoAspect::Ratio4x3 => 2,
        VideoAspect::Ratio16x9 => 3,
    };
    bw.write_bits(aspect_code, 4);
    bw.write_bits(4, 4); // 29.97 fps
    bw.write_bits(15_000, 18);
    bw.write_bits(1, 1);
    bw.write_bits(112, 10);
    bw.write_bits(0, 1);
    bw.write_bits(0, 1);
    bw.write_bits(0, 1);
    bw.align_byte();

    bw.write_start_code(0xB5);
    bw.write_bits(1, 4);
    bw.write_bits(0x48, 8);
    bw.write_bits(u32::from(!spec.telecined), 1);
    bw.write_bits(1, 2); // 4:2:0
    bw.write_bits(u32::from(spec.width) >> 12, 2);
    bw.write_bits(u32::from(spec.height) >> 12, 2);
    bw.write_bits(0, 12);
    bw.write_bits(1, 1);
    bw.write_bits(0, 8);
    bw.write_bits(0, 1);
    bw.write_bits(0, 2);
    bw.write_bits(0, 5);
    bw.align_byte();
}

fn write_gop_header(bw: &mut BitWriter, frame_idx: u32) {
    bw.write_start_code(0xB8);
    let secs = frame_idx / 30;
    let mins = (secs / 60) % 60;
    let hours = (secs / 3600) % 24;
    let sec = secs % 60;
    let pic = frame_idx % 30;
    bw.write_bits(0, 1);
    bw.write_bits(hours, 5);
    bw.write_bits(mins, 6);
    bw.write_bits(1, 1);
    bw.write_bits(sec, 6);
    bw.write_bits(pic, 6);
    bw.write_bits(1, 1);
    bw.write_bits(0, 1);
    bw.align_byte();
}

fn write_picture_header(
    bw: &mut BitWriter,
    spec: &Mpeg2ClipSpec,
    temporal_ref: u32,
    coding_type: u32,
) {
    bw.write_start_code(0x00);
    bw.write_bits(temporal_ref & 0x3FF, 10);
    bw.write_bits(coding_type, 3);
    bw.write_bits(0xFFFF, 16);
    for _ in 1..coding_type {
        // The legacy forward (P/B) and backward (B) fields precede extra_bit_picture.
        bw.write_bits(0, 1); // full_pel_vector
        bw.write_bits(7, 3); // f_code
    }
    bw.write_bits(0, 1); // extra_bit_picture
    bw.align_byte();

    bw.write_start_code(0xB5);
    bw.write_bits(8, 4);
    // Both axes use f_code 1 for active directions and 15 for unused ones.
    bw.write_bits(if coding_type >= 2 { 0x11 } else { 0xff }, 8);
    bw.write_bits(if coding_type == 3 { 0x11 } else { 0xff }, 8);
    bw.write_bits(0, 2); // intra_dc_precision 8-bit
    bw.write_bits(3, 2); // frame picture
    let (tff, rff) = if spec.telecined {
        match temporal_ref % 4 {
            0 => (1, 0),
            1 => (1, 1),
            2 => (0, 0),
            _ => (0, 1),
        }
    } else {
        (0, 0)
    };
    bw.write_bits(tff, 1);
    bw.write_bits(1, 1); // frame_pred_frame_dct
    bw.write_bits(0, 1);
    bw.write_bits(0, 1);
    bw.write_bits(0, 1); // intra_vlc_format = 0 (Table B-14)
    bw.write_bits(0, 1);
    bw.write_bits(rff, 1);
    // Pulldown repeats fields of progressive frames in an interlaced sequence.
    bw.write_bits(1, 1); // chroma_420_type
    bw.write_bits(1, 1); // progressive_frame
    bw.write_bits(0, 1);
    bw.align_byte();
}

/// Picture content authored for one frame. Returns (Y, Cb, Cr) sample values for a macroblock.
fn macroblock_colour(
    spec: &Mpeg2ClipSpec,
    frame: u32,
    row: u32,
    col: u32,
    rows: u32,
) -> (i32, i32, i32) {
    if spec.letterboxed && (row < 4 || row + 4 >= rows) {
        return (16, 128, 128);
    }
    let base = 48 + i32::from(spec.luma_level & 0x07) * 8;
    let y = base + ((col * 5 + row * 3 + frame * 7) % 96) as i32;
    let cb = 96 + ((col * 3 + frame * 2) % 64) as i32;
    let cr = 160 - ((row * 4 + frame) % 64) as i32;
    (y.clamp(16, 235), cb, cr)
}

fn write_intra_macroblock(bw: &mut BitWriter, y: i32, cb: i32, cr: i32, pred: &mut [i32; 3]) {
    bw.write_bits(1, 1); // macroblock_address_increment = 1
    bw.write_bits(1, 1); // I: intra
    for _ in 0..4 {
        write_dc(bw, y - pred[0], true);
        pred[0] = y;
        bw.write_bits(0b10, 2); // EOB, Table B-14
    }
    write_dc(bw, cb - pred[1], false);
    pred[1] = cb;
    bw.write_bits(0b10, 2);
    write_dc(bw, cr - pred[2], false);
    pred[2] = cr;
    bw.write_bits(0b10, 2);
}

fn write_slice_header(bw: &mut BitWriter, height: u16, row: u32) {
    let tall = height > 2800;
    bw.write_start_code(if tall {
        ((row & 127) + 1) as u8
    } else {
        (row + 1) as u8
    });
    if tall {
        bw.write_bits(row >> 7, 3);
    }
    bw.write_bits(8, 5);
    bw.write_bits(0, 1);
}

fn write_i_picture(bw: &mut BitWriter, spec: &Mpeg2ClipSpec, frame: u32, temporal_ref: u32) {
    write_picture_header(bw, spec, temporal_ref, 1);
    let rows = if spec.telecined {
        u32::from(spec.height).div_ceil(32) * 2
    } else {
        u32::from(spec.height).div_ceil(16)
    };
    let cols = u32::from(spec.width).div_ceil(16);
    for row in 0..rows {
        write_slice_header(bw, spec.height, row);
        let mut pred = [128i32; 3];
        for col in 0..cols {
            let (y, cb, cr) = macroblock_colour(spec, frame, row, col, rows);
            write_intra_macroblock(bw, y, cb, cr, &mut pred);
        }
        bw.align_byte();
    }
}

/// P picture with explicit zero motion and no residual.
fn write_p_picture(bw: &mut BitWriter, spec: &Mpeg2ClipSpec, frame: u32, temporal_ref: u32) {
    write_picture_header(bw, spec, temporal_ref, 2);
    let rows = if spec.telecined {
        u32::from(spec.height).div_ceil(32) * 2
    } else {
        u32::from(spec.height).div_ceil(16)
    };
    let cols = u32::from(spec.width).div_ceil(16);
    for row in 0..rows {
        write_slice_header(bw, spec.height, row);
        for _col in 0..cols {
            bw.write_bits(1, 1); // address increment 1
            bw.write_bits(0b001, 3);
            // Table B-3: '001' = MC, not coded. Motion vector follows.
            bw.write_bits(1, 1); // motion_code horizontal = 0
            bw.write_bits(1, 1); // motion_code vertical = 0
        }
        bw.align_byte();
    }
    let _ = frame;
}

/// Generates an MPEG-2 elementary stream. Every 12th picture is intra; the rest are
/// predicted pictures with zero motion so they repeat the reference picture.
pub fn generate_mpeg2_clip(spec: &Mpeg2ClipSpec) -> Vec<u8> {
    let mut bw = BitWriter::new();
    let frames = spec.frame_count.max(1);
    for f in 0..frames {
        if f % 12 == 0 {
            write_sequence_header(&mut bw, spec);
            write_gop_header(&mut bw, f);
            write_i_picture(&mut bw, spec, f, 0);
        } else {
            write_p_picture(&mut bw, spec, f, f % 12);
        }
    }
    bw.write_start_code(0xB7);
    bw.finish()
}

// ---------------- decoder ----------------

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize, // bit position
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn bit(&mut self) -> Result<u32, String> {
        let byte = self.pos / 8;
        if byte >= self.data.len() {
            return Err("unexpected end of MPEG-2 stream".into());
        }
        let b = (self.data[byte] >> (7 - (self.pos % 8))) & 1;
        self.pos += 1;
        Ok(u32::from(b))
    }
    fn bits(&mut self, n: u8) -> Result<u32, String> {
        let mut v = 0;
        for _ in 0..n {
            v = (v << 1) | self.bit()?;
        }
        Ok(v)
    }
    fn peek(&self, n: u8) -> Result<u32, String> {
        if n > 24 || self.pos + n as usize > self.data.len() * 8 {
            return Err("truncated MPEG-2 VLC".into());
        }
        let mut v = 0;
        for p in self.pos..self.pos + n as usize {
            v = (v << 1) | u32::from((self.data[p / 8] >> (7 - p % 8)) & 1);
        }
        Ok(v)
    }
    fn skip(&mut self, n: u8) -> Result<(), String> {
        self.peek(n)?;
        self.pos += n as usize;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct DecodedFrame {
    pub coding_type: u8,
    pub width: usize,
    pub height: usize,
    pub y: Vec<u8>,
    pub cb: Vec<u8>,
    pub cr: Vec<u8>,
    pub top_field_first: bool,
    pub repeat_first_field: bool,
    pub progressive_frame: bool,
}

fn read_vlc_dc_size(br: &mut BitReader, luma: bool) -> Result<u8, String> {
    let table = if luma { &LUMA_DC_SIZE } else { &CHROMA_DC_SIZE };
    let mut code = 0u32;
    for len in 1..=10u8 {
        code = (code << 1) | br.bit()?;
        for (size, &(c, bits)) in table.iter().enumerate() {
            if bits == len && c == code {
                return Ok(size as u8);
            }
        }
    }
    Err("invalid DC size VLC".into())
}

fn read_dc_diff(br: &mut BitReader, luma: bool) -> Result<i32, String> {
    let size = read_vlc_dc_size(br, luma)?;
    if size == 0 {
        return Ok(0);
    }
    let v = br.bits(size)? as i32;
    if v & (1 << (size - 1)) != 0 {
        Ok(v)
    } else {
        Ok(v - (1 << size) + 1)
    }
}

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];
const ALTERNATE_SCAN: [usize; 64] = [
    0, 8, 16, 24, 1, 9, 2, 10, 17, 25, 32, 40, 48, 56, 57, 49, 41, 33, 26, 18, 3, 11, 4, 12, 19,
    27, 34, 42, 50, 58, 35, 43, 51, 59, 20, 28, 5, 13, 6, 14, 21, 29, 36, 44, 52, 60, 37, 45, 53,
    61, 22, 30, 7, 15, 23, 31, 38, 46, 54, 62, 39, 47, 55, 63,
];
const DEFAULT_INTRA_MATRIX: [i32; 64] = [
    8, 16, 19, 22, 26, 27, 29, 34, 16, 16, 22, 24, 27, 29, 34, 37, 19, 22, 26, 27, 29, 34, 34, 38,
    22, 22, 26, 27, 29, 34, 37, 40, 22, 26, 27, 29, 32, 35, 40, 48, 26, 27, 29, 32, 35, 40, 48, 58,
    26, 27, 29, 34, 38, 46, 56, 69, 27, 29, 35, 38, 46, 56, 69, 83,
];

// MPEG-2 Table B-14 entries common to intra and non-intra blocks. The
// first coefficient of a non-intra block has its own short code.
const DCT_B14: &[(u32, u8, u8, u8)] = &[
    (0b11, 2, 0, 1),
    (0b011, 3, 1, 1),
    (0b0100, 4, 0, 2),
    (0b0101, 4, 2, 1),
    (0b00101, 5, 0, 3),
    (0b00111, 5, 3, 1),
    (0b00110, 5, 4, 1),
    (0b000110, 6, 1, 2),
    (0b000111, 6, 5, 1),
    (0b000101, 6, 6, 1),
    (0b000100, 6, 7, 1),
    (0b0000110, 7, 0, 4),
    (0b0000100, 7, 2, 2),
    (0b0000111, 7, 8, 1),
    (0b0000101, 7, 9, 1),
    (0b00100110, 8, 0, 5),
    (0b00100001, 8, 0, 6),
    (0b00100101, 8, 1, 3),
    (0b00100100, 8, 3, 2),
    (0b00100111, 8, 10, 1),
    (0b00100011, 8, 11, 1),
    (0b00100010, 8, 12, 1),
    (0b00100000, 8, 13, 1),
    (0b0000001010, 10, 0, 7),
    (0b0000001100, 10, 1, 4),
    (0b0000001011, 10, 2, 3),
    (0b0000001111, 10, 4, 2),
    (0b0000001001, 10, 5, 2),
    (0b0000001110, 10, 14, 1),
    (0b0000001101, 10, 15, 1),
    (0b0000001000, 10, 16, 1),
    (0b000000011101, 12, 0, 8),
    (0b000000011000, 12, 0, 9),
    (0b000000010011, 12, 0, 10),
    (0b000000010000, 12, 0, 11),
    (0b000000011011, 12, 1, 5),
    (0b000000010100, 12, 2, 4),
    (0b000000011100, 12, 3, 3),
    (0b000000010010, 12, 4, 3),
    (0b000000011110, 12, 6, 2),
    (0b000000010101, 12, 7, 2),
    (0b000000010001, 12, 8, 2),
    (0b000000011111, 12, 17, 1),
    (0b000000011010, 12, 18, 1),
    (0b000000011001, 12, 19, 1),
    (0b000000010111, 12, 20, 1),
    (0b000000010110, 12, 21, 1),
    (0b0000000011010, 13, 0, 12),
    (0b0000000011001, 13, 0, 13),
    (0b0000000011000, 13, 0, 14),
    (0b0000000010111, 13, 0, 15),
    (0b0000000010110, 13, 1, 6),
    (0b0000000010101, 13, 1, 7),
    (0b0000000010100, 13, 2, 5),
    (0b0000000010011, 13, 3, 4),
    (0b0000000010010, 13, 5, 3),
    (0b0000000010001, 13, 9, 2),
    (0b0000000010000, 13, 10, 2),
    (0b0000000011111, 13, 22, 1),
    (0b0000000011110, 13, 23, 1),
    (0b0000000011101, 13, 24, 1),
    (0b0000000011100, 13, 25, 1),
    (0b0000000011011, 13, 26, 1),
];
const DCT_B15_CHANGES: &[(u32, u8, u8, u8)] = &[
    (0b10, 2, 0, 1),
    (0b010, 3, 1, 1),
    (0b110, 3, 0, 2),
    (0b00101, 5, 2, 1),
    (0b0111, 4, 0, 3),
    (0b000110, 6, 4, 1),
    (0b00110, 5, 1, 2),
    (0b0000110, 7, 6, 1),
    (0b0000100, 7, 7, 1),
    (0b11100, 5, 0, 4),
    (0b0000111, 7, 2, 2),
    (0b0000101, 7, 8, 1),
    (0b1111000, 7, 9, 1),
    (0b11101, 5, 0, 5),
    (0b000101, 6, 0, 6),
    (0b1111001, 7, 1, 3),
    (0b00100110, 8, 3, 2),
    (0b1111010, 7, 10, 1),
    (0b00100001, 8, 11, 1),
    (0b00100101, 8, 12, 1),
    (0b00100100, 8, 13, 1),
    (0b000100, 6, 0, 7),
    (0b00100111, 8, 1, 4),
    (0b11111100, 8, 2, 3),
    (0b11111101, 8, 4, 2),
    (0b000000100, 9, 5, 2),
    (0b000000101, 9, 14, 1),
    (0b000000111, 9, 15, 1),
    (0b0000001101, 10, 16, 1),
    (0b1111011, 7, 0, 8),
    (0b1111100, 7, 0, 9),
    (0b00100011, 8, 0, 10),
    (0b00100010, 8, 0, 11),
    (0b00100000, 8, 1, 5),
    (0b0000001100, 10, 2, 4),
    (0b11111010, 8, 0, 12),
    (0b11111011, 8, 0, 13),
    (0b11111110, 8, 0, 14),
    (0b11111111, 8, 0, 15),
];

// The short run/level codes share a 13-bit prefix space. The remaining
// 14 to 16 bit codes form contiguous ranges common to both alphabets.
fn coefficient_prefix(table_one: bool, index: usize) -> (u8, u8, u8) {
    type Lookup = Vec<(u8, u8, u8)>;
    static TABLES: [std::sync::OnceLock<Lookup>; 2] =
        [std::sync::OnceLock::new(), std::sync::OnceLock::new()];
    TABLES[table_one as usize].get_or_init(|| {
        let mut entries = vec![(0, 0, 0); 8192];
        for &(code, n, run, level) in DCT_B14 {
            let (c, bits, _, _) = if table_one {
                DCT_B15_CHANGES
                    .iter()
                    .copied()
                    .find(|&(_, _, r, l)| r == run && l == level)
                    .unwrap_or((code, n, run, level))
            } else {
                (code, n, run, level)
            };
            let span = 1usize << (13 - bits);
            entries[c as usize * span..(c as usize + 1) * span].fill((bits, run, level));
        }
        entries
    })[index]
}

fn read_coefficient(
    br: &mut BitReader,
    first_non_intra: bool,
    table_one: bool,
) -> Result<Option<(usize, i32)>, String> {
    if first_non_intra && br.peek(1)? == 1 {
        br.skip(1)?;
        return Ok(Some((0, if br.bit()? == 0 { 1 } else { -1 })));
    }
    if table_one {
        if br.peek(4)? == 0b0110 {
            br.skip(4)?;
            return Ok(None);
        }
    } else if br.peek(2)? == 0b10 {
        br.skip(2)?;
        return Ok(None);
    }
    if br.data.len() * 8 - br.pos >= 6 && br.peek(6)? == 0b000001 {
        br.skip(6)?;
        let run = br.bits(6)? as usize;
        let level = br.bits(12)? as i32;
        let signed = if level & 0x800 != 0 {
            level - 4096
        } else {
            level
        };
        if signed == 0 || signed == -2048 {
            return Err("invalid DCT escape level".into());
        }
        return Ok(Some((run, signed)));
    }
    let bits = (br.data.len() * 8 - br.pos).min(13) as u8;
    let index = (br.peek(bits)? as usize) << (13 - bits);
    let (len, run, level) = coefficient_prefix(table_one, index);
    if len != 0 {
        br.skip(len)?;
        return Ok(Some((
            run as usize,
            if br.bit()? == 0 {
                level as i32
            } else {
                -(level as i32)
            },
        )));
    }
    for len in 14..=16u8 {
        let code = br.peek(len)?;
        let tail = match (len, code) {
            (14, 16..=31) => Some((0, 47 - code as i32)),
            (15, 25..=31) => Some((1, 39 - code as i32)),
            (15, 16..=24) => Some((0, 56 - code as i32)),
            (16, 27..=31) => Some(((58 - code) as usize, 1)),
            (16, 21..=26) => Some(((37 - code) as usize, 2)),
            (16, 20) => Some((6, 3)),
            (16, 16..=19) => Some((1, 34 - code as i32)),
            _ => None,
        };
        if let Some((run, level)) = tail {
            br.skip(len)?;
            return Ok(Some((run, if br.bit()? == 0 { level } else { -level })));
        }
    }
    Err("invalid DCT coefficient VLC".into())
}

fn inverse_quantize(level: i32, matrix: i32, qscale: i32, intra: bool) -> i32 {
    let magnitude = level.abs();
    let v = if intra {
        magnitude * matrix * qscale / 16
    } else {
        (2 * magnitude + 1) * matrix * qscale / 32
    };
    (if level < 0 { -v } else { v }).clamp(-2048, 2047)
}

fn idct(coeff: &[i32; 64]) -> [i16; 64] {
    let mut out = [0i16; 64];
    if coeff[1..63].iter().all(|&v| v == 0) && coeff[63].abs() <= 1 && coeff[0] % 8 == 0 {
        out.fill((coeff[0] as f64 / 8.0).round().clamp(-2048.0, 2047.0) as i16);
        return out;
    }
    static BASIS: std::sync::OnceLock<[[f64; 8]; 8]> = std::sync::OnceLock::new();
    let basis = BASIS.get_or_init(|| {
        std::array::from_fn(|x| {
            std::array::from_fn(|u| {
                let scale = if u == 0 {
                    std::f64::consts::FRAC_1_SQRT_2
                } else {
                    1.0
                };
                scale * (((2 * x + 1) * u) as f64 * std::f64::consts::PI / 16.0).cos() / 2.0
            })
        })
    });
    let mut tmp = [[0.0f64; 8]; 8];
    for v in 0..8 {
        for x in 0..8 {
            for u in 0..8 {
                tmp[v][x] += coeff[v * 8 + u] as f64 * basis[x][u];
            }
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0f64;
            for v in 0..8 {
                sum += tmp[v][x] * basis[y][v];
            }
            out[y * 8 + x] = sum.round().clamp(-2048.0, 2047.0) as i16;
        }
    }
    out
}

fn read_block(
    br: &mut BitReader,
    intra: bool,
    luma: bool,
    dc_pred: &mut i32,
    dc_precision: u32,
    matrix: &[i32; 64],
    qscale: i32,
    alternate: bool,
    table_one: bool,
    mut ac: Option<&mut [u64; 64]>,
) -> Result<[i16; 64], String> {
    let mut coeff = [0i32; 64];
    if intra {
        *dc_pred += read_dc_diff(br, luma)?;
        coeff[0] = *dc_pred << (3 - dc_precision);
    }
    coeff[0] = coeff[0].clamp(-2048, 2047);
    let mut scan_pos = if intra { 0usize } else { usize::MAX };
    let mut count = 0;
    loop {
        let Some((run, level)) = read_coefficient(br, !intra && count == 0, intra && table_one)?
        else {
            break;
        };
        scan_pos = scan_pos.wrapping_add(run + 1);
        if scan_pos >= 64 {
            return Err("DCT run exceeds block".into());
        }
        let idx = if alternate {
            ALTERNATE_SCAN[scan_pos]
        } else {
            ZIGZAG[scan_pos]
        };
        if idx != 0 {
            if let Some(hist) = ac.as_deref_mut() {
                if let Some(bin) = hist.get_mut(level.unsigned_abs() as usize) {
                    *bin += 1;
                }
            }
        }
        coeff[idx] = inverse_quantize(level, matrix[idx], qscale, intra);
        count += 1;
        if count > 64 {
            return Err("DCT coefficient overflow".into());
        }
    }
    // MPEG-2 mismatch control requires odd coefficient sum.
    if coeff.iter().sum::<i32>() & 1 == 0 {
        coeff[63] ^= 1;
    }
    Ok(idct(&coeff))
}

fn read_motion_vector(br: &mut BitReader, previous: i32, f_code: u8) -> Result<i32, String> {
    if !(1..=9).contains(&f_code) && f_code != 15 {
        return Err("invalid motion f_code".into());
    }
    let code = read_motion_code(br)?;
    if code == 0 {
        return Ok(previous);
    }
    if f_code == 15 {
        return Err("invalid motion f_code".into());
    }
    let residual_bits = f_code - 1;
    let residual = if residual_bits == 0 {
        0
    } else {
        br.bits(residual_bits)? as i32
    };
    let magnitude = ((code.abs() - 1) << residual_bits) + residual + 1;
    let range = 16 << residual_bits;
    let mut value = previous + magnitude * code.signum();
    if value >= range {
        value -= range * 2;
    }
    if value < -range {
        value += range * 2;
    }
    Ok(value)
}

fn read_cbp(br: &mut BitReader) -> Result<u8, String> {
    const GROUPS: [&[u8]; 7] = [
        &[60],
        &[4, 8, 16, 32],
        &[12, 48, 20, 40, 28, 44, 52, 56, 1, 61, 2, 62],
        &[24, 36, 3, 63],
        &[5, 9, 17, 33, 6, 10, 18, 34],
        &[
            7, 11, 19, 35, 13, 49, 21, 41, 14, 50, 22, 42, 15, 51, 23, 43, 25, 37, 26, 38, 29, 45,
            53, 57, 30, 46, 54, 58,
        ],
        &[31, 47, 55, 59, 27, 39, 0],
    ];
    const START: [u32; 7] = [7, 13, 19, 15, 23, 31, 7];
    let mut code = 0;
    for len in 1..=9u8 {
        code = (code << 1) | br.bit()?;
        if len >= 3 {
            let group = (len - 3) as usize;
            if code <= START[group] {
                let offset = START[group] - code;
                if let Some(&value) = GROUPS[group].get(offset as usize) {
                    return Ok(value);
                }
            }
        }
    }
    Err("invalid coded block pattern".into())
}

fn read_motion_code(br: &mut BitReader) -> Result<i32, String> {
    const CODES: [(u32, u8); 17] = [
        (1, 1),
        (1, 2),
        (1, 3),
        (1, 4),
        (3, 6),
        (5, 7),
        (4, 7),
        (3, 7),
        (11, 9),
        (10, 9),
        (9, 9),
        (17, 10),
        (16, 10),
        (15, 10),
        (14, 10),
        (13, 10),
        (12, 10),
    ];
    let mut code = 0;
    for len in 1..=10 {
        code = (code << 1) | br.bit()?;
        for (n, &(value, bits)) in CODES.iter().enumerate() {
            if bits == len && value == code {
                return if n == 0 {
                    Ok(0)
                } else {
                    Ok(if br.bit()? == 0 {
                        n as i32
                    } else {
                        -(n as i32)
                    })
                };
            }
        }
    }
    Err("invalid motion code VLC".into())
}

fn read_address_increment(br: &mut BitReader) -> Result<usize, String> {
    const CODES: [(u32, u8); 33] = [
        (1, 1),
        (3, 3),
        (2, 3),
        (3, 4),
        (2, 4),
        (3, 5),
        (2, 5),
        (7, 7),
        (6, 7),
        (11, 8),
        (10, 8),
        (9, 8),
        (8, 8),
        (7, 8),
        (6, 8),
        (23, 10),
        (22, 10),
        (21, 10),
        (20, 10),
        (19, 10),
        (18, 10),
        (35, 11),
        (34, 11),
        (33, 11),
        (32, 11),
        (31, 11),
        (30, 11),
        (29, 11),
        (28, 11),
        (27, 11),
        (26, 11),
        (25, 11),
        (24, 11),
    ];
    let mut total = 0usize;
    loop {
        let mut code = 0;
        let mut found = false;
        for len in 1..=11 {
            code = (code << 1) | br.bit()?;
            if len == 11 && code == 8 {
                total += 33;
                found = true;
                break;
            }
            if len == 11 && code == 15 {
                found = true;
                break;
            } // stuffing
            for (index, &(value, bits)) in CODES.iter().enumerate() {
                if bits == len && value == code {
                    return Ok(total + index + 1);
                }
            }
        }
        if !found || total > 2048 {
            return Err("invalid macroblock address increment".into());
        }
    }
}

/// The picture geometry and frame rate carried by an MPEG-2 sequence header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequenceInfo {
    pub width: usize,
    pub height: usize,
    pub aspect: VideoAspect,
    pub aspect_ratio_code: u8,
    pub is_mpeg2: bool,
    pub display_size: Option<(usize, usize)>,
    pub frame_rate_num: u32,
    pub frame_rate_den: u32,
    pub color_primaries: Option<u8>,
    pub transfer_characteristics: Option<u8>,
    pub matrix_coefficients: Option<u8>,
}

impl SequenceInfo {
    /// Derive the reduced pixel aspect ratio `(horizontal, vertical)` signalled
    /// by this sequence header (ISO/IEC 13818-2 §6.3.3 Table 6-3 for MPEG-2, or
    /// ISO/IEC 11172-2 §2.4.3.2 `pel_aspect_ratio` for MPEG-1).
    ///
    /// For MPEG-2, `aspect_ratio_information` codes 2–4 signal the display
    /// aspect ratio of the coded picture, so the coded pixel aspect ratio is
    /// derived from the coded raster `(self.width, self.height)` rather than
    /// `self.display_size`.
    #[allow(dead_code)]
    pub fn pixel_aspect(&self) -> (u32, u32) {
        fn reduce(num: u64, den: u64) -> (u32, u32) {
            if num == 0 || den == 0 {
                return (1, 1);
            }
            let mut a = num;
            let mut b = den;
            while b != 0 {
                let r = a % b;
                a = b;
                b = r;
            }
            let g = a.max(1);
            match (u32::try_from(num / g), u32::try_from(den / g)) {
                (Ok(n), Ok(d)) if n > 0 && d > 0 => (n, d),
                _ => (1, 1),
            }
        }
        if self.width == 0 || self.height == 0 {
            return (1, 1);
        }
        if self.is_mpeg2 {
            let (coded_w, coded_h) = (self.width as u64, self.height as u64);
            match self.aspect_ratio_code {
                1 => (1, 1),
                2 => reduce(4u64.saturating_mul(coded_h), 3u64.saturating_mul(coded_w)),
                3 => reduce(16u64.saturating_mul(coded_h), 9u64.saturating_mul(coded_w)),
                4 => reduce(
                    221u64.saturating_mul(coded_h),
                    100u64.saturating_mul(coded_w),
                ),
                _ => (1, 1),
            }
        } else {
            // ISO/IEC 11172-2 §2.4.3.2 defines 4-bit pel_aspect_ratio (codes
            // 1..=14; 0 forbidden, 15 reserved) as height/width; invert to
            // obtain horizontal/vertical pixel aspect ratio.
            match self.aspect_ratio_code {
                1 => (1, 1),
                2 => reduce(10_000, 6_735),
                3 => reduce(10_000, 7_031),
                4 => reduce(10_000, 7_615),
                5 => reduce(10_000, 8_055),
                6 => reduce(10_000, 8_437),
                7 => reduce(10_000, 8_935),
                8 => reduce(10_000, 9_157),
                9 => reduce(10_000, 9_815),
                10 => reduce(10_000, 10_255),
                11 => reduce(10_000, 10_695),
                12 => reduce(10_000, 10_950),
                13 => reduce(10_000, 11_575),
                14 => reduce(10_000, 12_015),
                _ => (1, 1),
            }
        }
    }
}

/// The frame rates MPEG-2 can signal, as numerator and denominator.
const FRAME_RATES: [(u32, u32); 9] = [
    (0, 1),
    (24000, 1001),
    (24, 1),
    (25, 1),
    (30000, 1001),
    (30, 1),
    (50, 1),
    (60000, 1001),
    (60, 1),
];

type VideoResult<T> = Result<T, String>;
fn prefix(data: &[u8]) -> Option<usize> {
    data.windows(3).position(|p| p == [0, 0, 1])
}

fn matrix(br: &mut BitReader, dst: &mut [i32; 64]) -> VideoResult<()> {
    if br.bit()? != 0 {
        for i in ZIGZAG {
            dst[i] = br.bits(8)? as i32;
            if dst[i] == 0 {
                return Err("zero quantization weight".into());
            }
        }
    }
    Ok(())
}

struct Sequence {
    info: SequenceInfo,
    progressive: bool,
    matrices: [[i32; 64]; 2],
}
impl Sequence {
    fn parse(data: &[u8]) -> VideoResult<Self> {
        let mut b = BitReader::new(data);
        let width = b.bits(12)? as usize;
        let height = b.bits(12)? as usize;
        let aspect_ratio_code = b.bits(4)? as u8;
        let aspect = if aspect_ratio_code == 3 {
            VideoAspect::Ratio16x9
        } else {
            VideoAspect::Ratio4x3
        };
        let (frame_rate_num, frame_rate_den) = *FRAME_RATES
            .get(b.bits(4)? as usize)
            .filter(|r| r.0 != 0)
            .ok_or("invalid frame rate")?;
        b.skip(18)?;
        if b.bit()? != 1 {
            return Err("missing sequence marker".into());
        }
        b.skip(11)?;
        let mut intra = DEFAULT_INTRA_MATRIX;
        let mut inter = [16; 64];
        matrix(&mut b, &mut intra)?;
        matrix(&mut b, &mut inter)?;
        Ok(Self {
            info: SequenceInfo {
                width,
                height,
                aspect,
                aspect_ratio_code,
                is_mpeg2: false,
                display_size: None,
                frame_rate_num,
                frame_rate_den,
                color_primaries: None,
                transfer_characteristics: None,
                matrix_coefficients: None,
            },
            progressive: true,
            matrices: [intra, inter],
        })
    }
    fn extension(&mut self, b: &mut BitReader) -> VideoResult<()> {
        b.skip(8)?;
        self.progressive = b.bit()? != 0;
        if b.bits(2)? != 1 {
            return Err("expected MPEG-2 4:2:0 chroma".into());
        }
        self.info.width |= (b.bits(2)? as usize) << 12;
        self.info.height |= (b.bits(2)? as usize) << 12;
        b.skip(12)?;
        if b.bit()? != 1 {
            return Err("missing sequence extension marker".into());
        }
        b.skip(9)?;
        self.info.frame_rate_num *= 1 + b.bits(2)?;
        self.info.frame_rate_den *= 1 + b.bits(5)?;
        self.info.is_mpeg2 = true;
        Ok(())
    }
    fn display_extension(&mut self, b: &mut BitReader) -> VideoResult<()> {
        let _video_format = b.bits(3)?;
        let colour_description = b.bit()? != 0;
        if colour_description {
            let primaries = b.bits(8)? as u8;
            let transfer = b.bits(8)? as u8;
            let matrix = b.bits(8)? as u8;
            self.info.color_primaries = Some(primaries);
            self.info.transfer_characteristics = Some(transfer);
            self.info.matrix_coefficients = Some(matrix);
        }
        if let (Ok(dw), Ok(1), Ok(dh)) = (b.bits(14), b.bit(), b.bits(14)) {
            if dw > 0 && dh > 0 {
                self.info.display_size = Some((dw as usize, dh as usize));
            }
        }
        Ok(())
    }
    fn size(&self) -> VideoResult<(usize, usize)> {
        let (w, h) = (self.info.width, self.info.height);
        if w == 0 || h == 0 || w > 4096 || h > 4096 {
            return Err("unsupported MPEG-2 dimensions".into());
        }
        let unit = if self.progressive { 16 } else { 32 };
        Ok((w.next_multiple_of(16), h.next_multiple_of(unit)))
    }
}

#[derive(Default)]
struct Picture {
    kind: u8,
    time: u32,
    f: [[u8; 2]; 2],
    dc: u32,
    structure: usize,
    top: bool,
    frame_only: bool,
    conceal: bool,
    nonlinear: bool,
    table: bool,
    alternate: bool,
    repeat: bool,
    progressive_frame: bool,
}
impl Picture {
    fn parse(data: &[u8]) -> VideoResult<Self> {
        let mut b = BitReader::new(data);
        let time = b.bits(10)?;
        let kind = b.bits(3)? as u8;
        if !(1..=3).contains(&kind) {
            return Err(format!("unsupported picture coding type {kind}"));
        }
        b.skip(16)?;
        for _ in 1..kind {
            b.skip(4)?
        }
        while b.bit()? != 0 {
            b.skip(8)?
        }
        Ok(Self {
            time,
            kind,
            ..Self::default()
        })
    }
    fn extension(&mut self, b: &mut BitReader) -> VideoResult<()> {
        for pair in &mut self.f {
            for value in pair {
                *value = b.bits(4)? as u8;
            }
        }
        self.dc = b.bits(2)?;
        self.structure = b.bits(2)? as usize;
        if self.structure == 0 {
            return Err("invalid picture structure".into());
        }
        self.top = b.bit()? != 0;
        self.frame_only = b.bit()? != 0;
        self.conceal = b.bit()? != 0;
        self.nonlinear = b.bit()? != 0;
        self.table = b.bit()? != 0;
        self.alternate = b.bit()? != 0;
        self.repeat = b.bit()? != 0;
        let _chroma_420_type = b.bit()?;
        self.progressive_frame = b.bit()? != 0;
        if b.bit()? != 0 {
            b.skip(20)?
        }
        Ok(())
    }
    fn field(&self) -> bool {
        self.structure != 3
    }
    // Display offsets count whole frames in a progressive sequence, fields
    // otherwise. This is also the presentation duration of this picture.
    fn display_offsets(&self, progressive_sequence: bool) -> u8 {
        if progressive_sequence {
            if self.repeat {
                if self.top { 3 } else { 2 }
            } else {
                1
            }
        } else if self.field() {
            1
        } else if self.repeat {
            3
        } else {
            2
        }
    }
    fn display_extension(&self, b: &mut BitReader, progressive_sequence: bool) -> VideoResult<()> {
        if self.structure == 0 {
            return Err("picture display extension before picture coding extension".into());
        }
        for _ in 0..self.display_offsets(progressive_sequence) {
            b.bits(16)?; // signed horizontal offset
            if b.bit()? != 1 {
                return Err("missing picture display marker".into());
            }
            b.bits(16)?; // signed vertical offset
            if b.bit()? != 1 {
                return Err("missing picture display marker".into());
            }
        }
        Ok(())
    }
    fn parity(&self) -> usize {
        usize::from(self.structure == 2)
    }
    fn quant(&self, b: &mut BitReader) -> VideoResult<i32> {
        const SCALE: [i32; 32] = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 44, 48, 52,
            56, 64, 72, 80, 88, 96, 104, 112,
        ];
        let i = b.bits(5)?;
        if i == 0 {
            return Err("zero quantizer scale".into());
        }
        Ok(if self.nonlinear {
            SCALE[i as usize]
        } else {
            2 * i as i32
        })
    }
}

const INTRA: u8 = 1;
const PATTERN: u8 = 2;
const FORWARD: u8 = 4;
const BACKWARD: u8 = 8;
const QUANT: u8 = 16;
fn mb_type(b: &mut BitReader, kind: u8) -> VideoResult<u8> {
    const P: &[(u32, u8, u8)] = &[
        (1, 1, FORWARD | PATTERN),
        (1, 2, PATTERN),
        (1, 3, FORWARD),
        (3, 5, INTRA),
        (2, 5, QUANT | FORWARD | PATTERN),
        (1, 5, QUANT | PATTERN),
        (1, 6, QUANT | INTRA),
    ];
    const B: &[(u32, u8, u8)] = &[
        (2, 2, FORWARD | BACKWARD),
        (3, 2, FORWARD | BACKWARD | PATTERN),
        (2, 3, BACKWARD),
        (3, 3, BACKWARD | PATTERN),
        (2, 4, FORWARD),
        (3, 4, FORWARD | PATTERN),
        (3, 5, INTRA),
        (2, 5, QUANT | FORWARD | BACKWARD | PATTERN),
        (3, 6, QUANT | FORWARD | PATTERN),
        (2, 6, QUANT | BACKWARD | PATTERN),
        (1, 6, QUANT | INTRA),
    ];
    let table = match kind {
        1 => &[(1, 1, INTRA), (1, 2, INTRA | QUANT)][..],
        2 => P,
        3 => B,
        _ => return Err("invalid picture coding type for macroblock".into()),
    };
    let mut code = 0;
    for n in 1..=6 {
        code = (code << 1) | b.bit()?;
        if let Some(&(_, _, flags)) = table.iter().find(|&&(c, l, _)| c == code && l == n) {
            return Ok(flags);
        }
    }
    Err("invalid macroblock type".into())
}

type Vector = [i32; 2];
#[derive(Clone, Copy, Default)]
struct Motion {
    vectors: [[Vector; 2]; 2],
    select: [[usize; 2]; 2],
    delta: Vector,
    mode: u32,
    dirs: u8,
}
impl Motion {
    fn zero(pic: &Picture) -> Self {
        Self {
            dirs: FORWARD,
            select: [[pic.parity(); 2]; 2],
            mode: if pic.field() { 1 } else { 2 },
            ..Self::default()
        }
    }
    fn read(&mut self, b: &mut BitReader, pic: &Picture, d: usize) -> VideoResult<()> {
        let field_units = pic.field() || self.mode != 2;
        let count = if self.mode == 1 && !pic.field() || self.mode == 2 && pic.field() {
            2
        } else {
            1
        };
        for i in 0..count {
            if field_units && self.mode != 3 {
                self.select[d][i] = b.bit()? as usize
            }
            for axis in 0..2 {
                let half = usize::from(axis == 1 && field_units && !pic.field());
                let pmv = &mut self.vectors[d][i][axis];
                *pmv = read_motion_vector(b, *pmv >> half, pic.f[d][axis])? << half;
                if self.mode == 3 {
                    self.delta[axis] = if b.bit()? == 0 {
                        0
                    } else if b.bit()? == 0 {
                        1
                    } else {
                        -1
                    }
                }
            }
        }
        if count == 1 {
            self.vectors[d][1] = self.vectors[d][0];
            self.select[d][1] = self.select[d][0]
        }
        Ok(())
    }
}

type Pixels = [u8; 384];
/// The prediction direction and first vector a decoded macroblock used, kept
/// so a neighbouring macroblock lost to damage can borrow its motion.
type MbMotion = Option<(usize, Vector)>;
fn mb_motion(m: &Motion) -> MbMotion {
    let d = if m.dirs & FORWARD != 0 {
        0
    } else if m.dirs & BACKWARD != 0 {
        1
    } else {
        return None;
    };
    Some((d, m.vectors[d][0]))
}
struct Reconstruction<'a> {
    seq: &'a Sequence,
    pic: &'a Picture,
    refs: [Option<&'a DecodedFrame>; 2],
    first: Option<&'a DecodedFrame>,
    cols: usize,
    rows: usize,
}
fn planes(frame: &DecodedFrame) -> [&[u8]; 3] {
    [&frame.y, &frame.cb, &frame.cr]
}

fn sample(plane: &[u8], width: usize, step: usize, parity: usize, x: i32, y: i32) -> u8 {
    let stride = width * step;
    let last = (plane.len() / stride - 1) as i32;
    let y0 = (y >> 1).clamp(0, last) as usize * stride + parity * width;
    let y1 = ((y >> 1) + 1).clamp(0, last) as usize * stride + parity * width;
    let x0 = (x >> 1).clamp(0, width as i32 - 1) as usize;
    let x1 = ((x >> 1) + 1).clamp(0, width as i32 - 1) as usize;
    let a = plane[y0 + x0] as u16;
    match (x & 1, y & 1) {
        (0, 0) => a as u8,
        (1, 0) => ((a + plane[y0 + x1] as u16 + 1) >> 1) as u8,
        (0, 1) => ((a + plane[y1 + x0] as u16 + 1) >> 1) as u8,
        _ => {
            ((a + plane[y0 + x1] as u16 + plane[y1 + x0] as u16 + plane[y1 + x1] as u16 + 2) >> 2)
                as u8
        }
    }
}

enum SliceError {
    MissingReference(String),
    Syntax(String),
}
impl From<String> for SliceError {
    fn from(message: String) -> Self {
        Self::Syntax(message)
    }
}
impl From<&str> for SliceError {
    fn from(message: &str) -> Self {
        Self::Syntax(message.into())
    }
}
type SliceResult<T> = Result<T, SliceError>;
fn slice_context(error: SliceError, data: &[u8], pos: usize, col: usize, row: usize) -> SliceError {
    let (message, missing) = match error {
        SliceError::Syntax(message) => (message, false),
        SliceError::MissingReference(message) => (message, true),
    };
    let available = (data.len() * 8).saturating_sub(pos).min(16);
    let next = if available == 0 {
        "unavailable at EOF".to_owned()
    } else {
        let mut reader = BitReader::new(data);
        reader.pos = pos;
        let bits = reader.peek(available as u8).expect("available slice bits");
        format!("{bits:0available$b}")
    };
    let context =
        format!("{message} at MB column {col} row {row}, slice bit offset {pos}, next bits {next}");
    if missing {
        SliceError::MissingReference(context)
    } else {
        SliceError::Syntax(context)
    }
}
impl Reconstruction<'_> {
    fn predict(&self, addr: usize, m: &Motion) -> SliceResult<Pixels> {
        let mut dst = [0; 384];
        let p = self.pic;
        let field = p.field() || m.mode != 2;
        let dual = m.mode == 3;
        let mut average = false;
        for d in 0..2 {
            if !dual && m.dirs & (FORWARD << d) == 0 {
                continue;
            }
            for (plane, offset) in [0, 256, 320].into_iter().enumerate() {
                let scale = if plane == 0 { 1 } else { 2 };
                let side = 16 / scale;
                for y in 0..side {
                    let parity = if p.field() {
                        p.parity()
                    } else if field {
                        y & 1
                    } else {
                        0
                    };
                    let i = if p.field() && m.mode == 2 {
                        y / (side / 2)
                    } else if !p.field() && field {
                        parity
                    } else {
                        0
                    };
                    let dir = if dual { 0 } else { d };
                    let selected = if dual {
                        parity ^ d
                    } else if field {
                        m.select[d][i]
                    } else {
                        0
                    };
                    let src =
                        if p.field() && p.kind == 2 && selected != parity && self.first.is_some() {
                            self.first
                        } else {
                            self.refs[dir]
                        }
                        .ok_or_else(|| {
                            SliceError::MissingReference("missing prediction reference".into())
                        })?;
                    let mut mv = m.vectors[dir][i];
                    if field && !p.field() {
                        mv[1] >>= 1;
                    }
                    if dual && d == 1 {
                        // Dual-prime derives the opposite-parity vector from the
                        // temporal field distance, then corrects the line origin.
                        let factor = if p.field() || p.top == (parity == 0) {
                            1
                        } else {
                            3
                        };
                        for axis in 0..2 {
                            mv[axis] = ((mv[axis] * factor + i32::from(mv[axis] > 0)) >> 1)
                                + m.delta[axis];
                        }
                        mv[1] += 2 * parity as i32 - 1;
                    }
                    let step = 1 + usize::from(field);
                    let sy =
                        (addr / self.cols * side + y) / if field && !p.field() { 2 } else { 1 };
                    let sx = addr % self.cols * side;
                    let y2 = 2 * sy as i32 + mv[1] / scale as i32;
                    let x2 = 2 * sx as i32 + mv[0] / scale as i32;
                    let row = &mut dst[offset + y * side..][..side];
                    for (x, v) in row.iter_mut().enumerate() {
                        let val = sample(
                            planes(src)[plane],
                            src.width / scale,
                            step,
                            selected,
                            x2 + 2 * x as i32,
                            y2,
                        );
                        *v = if average {
                            ((*v as u16 + val as u16 + 1) >> 1) as u8
                        } else {
                            val
                        };
                    }
                }
            }
            average = true;
        }
        if !average {
            return Err("missing motion direction".into());
        }
        Ok(dst)
    }
    fn slice(&self, row: usize, data: &[u8]) -> SliceResult<(usize, Vec<Pixels>, Vec<MbMotion>)> {
        self.slice_with_coding(row, data, None)
    }

    fn slice_with_coding(
        &self,
        row: usize,
        data: &[u8],
        mut coding: Option<&mut MpegCodingStats>,
    ) -> SliceResult<(usize, Vec<Pixels>, Vec<MbMotion>)> {
        let p = self.pic;
        let mut b = BitReader::new(data);
        if self.seq.info.height > 2800 {
            b.skip(3)?;
        }
        let mut q = p.quant(&mut b)?;
        // The leading one opens the optional intra-slice fields; a zero
        // terminates the extra-information loop directly.
        if b.bit()? != 0 {
            b.skip(8)?;
            while b.bit()? != 0 {
                b.skip(8)?
            }
        }
        let base = [128 << p.dc; 3];
        let mut dc = base;
        let mut m = Motion::default();
        let address_pos = b.pos;
        let start = row * self.cols
            + read_address_increment(&mut b)
                .map_err(|e| slice_context(e.into(), data, address_pos, 1, row + 1))?
            - 1;
        if start / self.cols != row {
            return Err(slice_context(
                "slice starts outside row".into(),
                data,
                address_pos,
                1,
                row + 1,
            ));
        }
        let mut blocks = Vec::new();
        let mut motions: Vec<MbMotion> = Vec::new();
        if row >= self.rows {
            return Err("slice outside picture".into());
        }
        let limit = self.cols * (row + 1);
        let mut previous_coded = None;
        let mut current_address_pos = address_pos;
        loop {
            let addr = start + blocks.len();
            if addr >= limit {
                return Err("macroblock outside picture".into());
            }
            let type_pos = b.pos;
            let flags = mb_type(&mut b, p.kind).map_err(|error| {
                let prior = previous_coded.map_or_else(
                    || "none".to_owned(),
                    |(address, address_bit, type_bit): (usize, usize, usize)| {
                        format!(
                            "column {}, address bit {}, type bit {}",
                            address % self.cols + 1,
                            address_bit,
                            type_bit
                        )
                    },
                );
                match slice_context(error.into(), data, type_pos, addr % self.cols + 1, row + 1) {
                    SliceError::Syntax(mut message) => {
                        message.push_str(&format!(
                            "; prior coded MB {prior}; current address bit {current_address_pos}"
                        ));
                        SliceError::Syntax(message)
                    }
                    other => other,
                }
            })?;
            let decode = (|| -> SliceResult<Pixels> {
                let intra = flags & INTRA != 0;
                m.dirs = flags & (FORWARD | BACKWARD);
                if m.dirs != 0 {
                    m.mode = if !p.field() && p.frame_only {
                        2
                    } else {
                        b.bits(2)?
                    };
                    if m.mode == 0 || m.mode == 3 && p.kind != 2 {
                        return Err("invalid motion type".into());
                    }
                }
                let field_dct =
                    !p.field() && !p.frame_only && (intra || flags & PATTERN != 0) && b.bit()? != 0;
                if flags & QUANT != 0 {
                    q = p.quant(&mut b)?
                }
                let mut pixels = if intra {
                    if p.conceal {
                        m.mode = if p.field() { 1 } else { 2 };
                        m.read(&mut b, p, 0)?;
                        if b.bit()? == 0 {
                            return Err("missing concealment marker".into());
                        }
                    } else {
                        m = Motion::default()
                    }
                    [0; 384]
                } else {
                    dc = base;
                    if m.dirs == 0 {
                        m = Motion::zero(p)
                    } else {
                        for d in 0..2 {
                            if m.dirs & (FORWARD << d) != 0 {
                                m.read(&mut b, p, d)?
                            }
                        }
                    }
                    self.predict(addr, &m)?
                };
                let pattern = if intra {
                    63
                } else if flags & PATTERN != 0 {
                    let cbp = read_cbp(&mut b)?;
                    // Table B.9 permits zero only with additional chroma blocks.
                    if cbp == 0 {
                        return Err("zero coded block pattern in 4:2:0 picture".into());
                    }
                    cbp
                } else {
                    0
                };
                let mut histogram = coding.as_deref_mut().map(|stats| {
                    *stats.scales.entry(q as u8).or_default() += 1;
                    stats.intra += u64::from(intra);
                    stats.residual += u64::from(pattern & 60 != 0);
                    stats.ac.entry((q as u8, intra)).or_insert([0; 64])
                });
                for k in 0..6 {
                    if pattern & (32 >> k) == 0 {
                        continue;
                    }
                    let plane = if k < 4 { 0 } else { k - 3 };
                    let matrix = &self.seq.matrices[usize::from(!intra)];
                    let block = read_block(
                        &mut b,
                        intra,
                        k < 4,
                        &mut dc[plane],
                        p.dc,
                        matrix,
                        q,
                        p.alternate,
                        p.table,
                        if k < 4 { histogram.as_deref_mut() } else { None },
                    )?;
                    let (offset, stride) = if k >= 4 {
                        (256 + 64 * (k - 4), 8)
                    } else if field_dct {
                        (8 * (k % 2) + 16 * (k / 2), 32)
                    } else {
                        (8 * (k % 2) + 128 * (k / 2), 16)
                    };
                    for (y, line) in block.chunks_exact(8).enumerate() {
                        for (x, &v) in line.iter().enumerate() {
                            let pixel = &mut pixels[offset + stride * y + x];
                            *pixel = (*pixel as i16 + v).clamp(0, 255) as u8
                        }
                    }
                }
                Ok(pixels)
            })();
            let pixels = decode.map_err(|error| {
                slice_context(error, data, b.pos, addr % self.cols + 1, row + 1)
            })?;
            blocks.push(pixels);
            motions.push(if flags & INTRA != 0 { None } else { mb_motion(&m) });
            previous_coded = Some((addr, current_address_pos, type_pos));
            if addr + 1 == limit {
                break;
            }
            while data.len() * 8 - b.pos >= 11 && b.peek(11)? == 15 {
                b.skip(11)?; // macroblock_stuffing may precede the slice tail
            }
            let left = data.len() * 8 - b.pos;
            // Main Profile slices stay within a macroblock row. Once the last
            // column is complete, any remaining stuffing belongs to the slice
            // tail, not to another address increment. Before that column, 23
            // zero bits are the start-code prefix guard, even if subsequent
            // bytes in this packet contain nonzero data.
            if b.peek(left.min(23) as u8)? == 0 {
                break;
            }
            let address_pos = b.pos;
            current_address_pos = address_pos;
            let inc = read_address_increment(&mut b).map_err(|e| {
                slice_context(e.into(), data, address_pos, addr % self.cols + 2, row + 1)
            })?;
            if addr + inc >= limit {
                return Err(slice_context(
                    "invalid macroblock address".into(),
                    data,
                    address_pos,
                    addr % self.cols + 2,
                    row + 1,
                ));
            }
            if inc > 1 {
                if let Some(stats) = coding.as_deref_mut() {
                    stats.skipped += (inc - 1) as u64;
                }
                // P skips reset to zero displacement. B skips retain the last
                // directions and predictors, with frame or same-parity sampling.
                dc = base;
                if p.kind == 2 {
                    m = Motion::zero(p)
                } else if p.kind == 1 || m.dirs == 0 {
                    return Err(slice_context(
                        "invalid skipped macroblock".into(),
                        data,
                        b.pos,
                        addr % self.cols + 2,
                        row + 1,
                    ));
                }
                let mut skipped = m;
                if p.kind == 3 {
                    // Skipped B macroblocks use frame prediction in a frame
                    // picture, or same-parity prediction in a field picture.
                    // The next coded macroblock still inherits the coded
                    // predictors and field selectors from the previous one.
                    skipped.mode = if p.field() { 1 } else { 2 };
                    skipped.select = [[p.parity(); 2]; 2];
                }
                for i in 1..inc {
                    blocks.push(self.predict(addr + i, &skipped).map_err(|e| {
                        slice_context(e, data, b.pos, (addr + i) % self.cols + 1, row + 1)
                    })?);
                    motions.push(mb_motion(&skipped));
                }
            }
        }
        Ok((start, blocks, motions))
    }

    fn put_mb(&self, out: &mut DecodedFrame, addr: usize, mb: &Pixels) {
        let step = 1 + usize::from(self.pic.field());
        for (plane, (side, offset)) in [&mut out.y, &mut out.cb, &mut out.cr]
            .into_iter()
            .zip([(16, 0), (8, 256), (8, 320)])
        {
            let width = self.cols * side;
            let base = (addr / self.cols * side * step + self.pic.parity()) * width
                + addr % self.cols * side;
            for y in 0..side {
                plane[base + y * step * width..][..side]
                    .copy_from_slice(&mb[offset + y * side..][..side]);
            }
        }
    }

    /// Error-resilient reconstruction for damaged discs.
    ///
    /// Every slice that decodes cleanly is kept. A slice that fails its syntax
    /// check is discarded whole (the bits before the detected error may already
    /// be desynchronised), and every macroblock left uncovered, whether from a
    /// failed slice or from slices lost with unreadable sectors, is concealed:
    /// temporally from the reference picture along the motion of the nearest
    /// decoded neighbours, or, when no reference exists, by vertical
    /// interpolation between the nearest intact macroblocks. Returns the number
    /// of concealed macroblocks.
    fn render_resilient(
        &self,
        slices: &[(usize, &[u8])],
        out: &mut DecodedFrame,
    ) -> SliceResult<usize> {
        type Decoded = SliceResult<(usize, Vec<Pixels>, Vec<MbMotion>)>;
        let total = self.cols * self.rows;
        let results: Vec<Decoded> = if slices.is_empty() {
            Vec::new()
        } else {
            let workers = std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(8)
                .min(slices.len());
            std::thread::scope(|scope| {
                let handles: Vec<_> = slices
                    .chunks(slices.len().div_ceil(workers))
                    .map(|chunk| {
                        let worker = std::thread::Builder::new().spawn_scoped(scope, move || {
                            chunk.iter().map(|&(r, d)| self.slice(r, d)).collect::<Vec<_>>()
                        });
                        (chunk, worker)
                    })
                    .collect();
                let mut all = Vec::with_capacity(slices.len());
                for (chunk, worker) in handles {
                    match worker {
                        Ok(handle) => match handle.join() {
                            Ok(list) => all.extend(list),
                            Err(_) => all.push(Err("slice worker failed".into())),
                        },
                        Err(_) => all.extend(chunk.iter().map(|&(r, d)| self.slice(r, d))),
                    }
                }
                all
            })
        };
        // A missing reference is a stream-position question (leading B or a
        // random-access P), never damage. Keep the established handling.
        if let Some(Err(SliceError::MissingReference(message))) = results
            .iter()
            .find(|r| matches!(r, Err(SliceError::MissingReference(_))))
        {
            return Err(SliceError::MissingReference(message.clone()));
        }
        let mut decoded = vec![false; total];
        let mut motion: Vec<MbMotion> = vec![None; total];
        for (start, blocks, motions) in results.into_iter().flatten() {
            let end = start + blocks.len();
            if blocks.is_empty()
                || end > total
                || motions.len() != blocks.len()
                || decoded[start..end].iter().any(|&d| d)
            {
                continue;
            }
            for (i, mb) in blocks.iter().enumerate() {
                self.put_mb(out, start + i, mb);
            }
            decoded[start..end].fill(true);
            motion[start..end].copy_from_slice(&motions);
        }
        let mut known = decoded.clone();
        let mut spatial = Vec::new();
        let mut concealed = 0;
        for addr in 0..total {
            if decoded[addr] {
                continue;
            }
            concealed += 1;
            match self.conceal_temporal(addr, &decoded, &motion) {
                Some(mb) => {
                    self.put_mb(out, addr, &mb);
                    known[addr] = true;
                }
                None => spatial.push(addr),
            }
        }
        for addr in spatial {
            self.conceal_spatial(out, addr, &known);
        }
        Ok(concealed)
    }

    /// Predict a lost macroblock from the reference along the median motion of
    /// the nearest decoded neighbours in its column and row.
    fn conceal_temporal(&self, addr: usize, decoded: &[bool], motion: &[MbMotion]) -> Option<Pixels> {
        let (col, row) = (addr % self.cols, addr / self.cols);
        let up = (0..row).rev().map(|r| r * self.cols + col).find(|&a| decoded[a]);
        let down = (row + 1..self.rows).map(|r| r * self.cols + col).find(|&a| decoded[a]);
        let left = (col > 0).then(|| addr - 1).filter(|&a| decoded[a]);
        let right = (col + 1 < self.cols).then(|| addr + 1).filter(|&a| decoded[a]);
        let found: Vec<(usize, Vector)> = [up, down, left, right]
            .into_iter()
            .flatten()
            .filter_map(|a| motion[a])
            .filter(|&(d, _)| self.refs[d].is_some())
            .collect();
        let forward = found.iter().filter(|f| f.0 == 0).count();
        let dir = if found.is_empty() {
            if self.refs[0].is_some() {
                0
            } else if self.refs[1].is_some() {
                1
            } else {
                return None;
            }
        } else if forward * 2 >= found.len() {
            0
        } else {
            1
        };
        let vectors: Vec<Vector> = found.iter().filter(|f| f.0 == dir).map(|f| f.1).collect();
        let median = |axis: usize| -> i32 {
            let mut v: Vec<i32> = vectors.iter().map(|m| m[axis]).collect();
            v.sort_unstable();
            match v.len() {
                0 => 0,
                n if n % 2 == 1 => v[n / 2],
                n => (v[n / 2 - 1] + v[n / 2]) / 2,
            }
        };
        let v = [median(0), median(1)];
        let mut m = Motion {
            dirs: FORWARD << dir,
            mode: if self.pic.field() { 1 } else { 2 },
            select: [[self.pic.parity(); 2]; 2],
            ..Motion::default()
        };
        m.vectors[dir] = [v, v];
        self.predict(addr, &m).ok()
    }

    /// Fill a lost macroblock with no usable reference by interpolating each
    /// column between the nearest intact lines above and below it.
    fn conceal_spatial(&self, out: &mut DecodedFrame, addr: usize, known: &[bool]) {
        let step = 1 + usize::from(self.pic.field());
        let parity = self.pic.parity();
        let (col, row) = (addr % self.cols, addr / self.cols);
        let above = (0..row).rev().find(|&r| known[r * self.cols + col]);
        let below = (row + 1..self.rows).find(|&r| known[r * self.cols + col]);
        for (plane, side) in [(&mut out.y, 16usize), (&mut out.cb, 8), (&mut out.cr, 8)] {
            let width = self.cols * side;
            let at = |line: usize, x: usize| (line * step + parity) * width + col * side + x;
            let top = above.map(|r| (r + 1) * side - 1);
            let bottom = below.map(|r| r * side);
            for x in 0..side {
                let a = top.map(|l| i32::from(plane[at(l, x)]));
                let b = bottom.map(|l| i32::from(plane[at(l, x)]));
                for y in 0..side {
                    let line = row * side + y;
                    let value = match (top.zip(a), bottom.zip(b)) {
                        (Some((ta, a)), Some((tb, b))) => {
                            let span = (tb - ta) as i32;
                            let t = (line - ta) as i32;
                            (a * (span - t) + b * t + span / 2) / span
                        }
                        (Some((_, a)), None) => a,
                        (None, Some((_, b))) => b,
                        (None, None) => 128,
                    };
                    plane[at(line, x)] = value.clamp(0, 255) as u8;
                }
            }
        }
    }

    fn render(
        &self,
        slices: &[(usize, &[u8])],
        out: &mut DecodedFrame,
        mut coding: Option<&mut CodingQueue>,
    ) -> SliceResult<()> {
        let total = self.cols * self.rows;
        if slices.is_empty() || slices.len() > total {
            return Err("invalid number of picture slices".into());
        }
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        let measure = coding.is_some();
        let workers = coding.as_ref().map_or(cpus.min(8), |q| q.workers).min(slices.len());
        let mut next = 0;
        let mut publish = |(start, blocks, stats): (usize, Vec<Pixels>, Option<MpegCodingStats>)| -> SliceResult<()> {
            if start != next {
                return Err(format!("slice discontinuity at {start}, expected {next}").into());
            }
            if let (Some(queue), Some(stats)) = (coding.as_deref_mut(), stats) {
                queue.field.add_slice(stats);
            }
            for mb in blocks {
                let step = 1 + usize::from(self.pic.field());
                for (plane, (side, offset)) in [&mut out.y, &mut out.cb, &mut out.cr]
                    .into_iter()
                    .zip([(16, 0), (8, 256), (8, 320)])
                {
                    let width = self.cols * side;
                    let base = (next / self.cols * side * step + self.pic.parity()) * width
                        + next % self.cols * side;
                    for y in 0..side {
                        plane[base + y * step * width..][..side]
                            .copy_from_slice(&mb[offset + y * side..][..side]);
                    }
                }
                next += 1;
            }
            Ok(())
        };
        std::thread::scope(|scope| -> SliceResult<()> {
            let decode = |&(r, data): &(usize, &[u8])| {
                let mut stats = measure.then(MpegCodingStats::default);
                self.slice_with_coding(r, data, stats.as_mut()).map(|(start, blocks, _)| {
                    if let Some(stats) = &mut stats {
                        stats.slice_bytes = data.len() as u64;
                    }
                    (start, blocks, stats)
                }).map_err(|e| match e {
                    SliceError::Syntax(msg) => {
                        SliceError::Syntax(format!("slice {}: {msg}", r + 1))
                    }
                    SliceError::MissingReference(msg) => {
                        SliceError::MissingReference(format!("slice {}: {msg}", r + 1))
                    }
                })
            };
            let mut chunks = slices.chunks(slices.len().div_ceil(workers));
            let local = chunks.next().unwrap();
            let handles: Vec<_> = chunks
                .map(|chunk| {
                    std::thread::Builder::new().spawn_scoped(scope, move || {
                        let mut expected = None;
                        chunk
                            .iter()
                            .map(|s| {
                                let (start, blocks, stats) = decode(s)?;
                                if expected.is_some_and(|i| i != start) {
                                    return Err("overlapping or missing slice".into());
                                }
                                expected = Some(start + blocks.len());
                                Ok((start, blocks, stats))
                            })
                            .collect::<SliceResult<Vec<_>>>()
                    })
                })
                .collect();
            for s in local {
                publish(decode(s)?)?
            }
            for (handle, chunk) in handles
                .into_iter()
                .zip(slices[local.len()..].chunks(local.len()))
            {
                if let Ok(h) = handle {
                    for mb in h.join().map_err(|_| "slice worker failed")?? {
                        publish(mb)?
                    }
                } else {
                    for s in chunk {
                        publish(decode(s)?)?
                    }
                }
            }
            Ok(())
        })?;
        if next != total {
            return Err(format!("incomplete picture, {next} of {total} macroblocks").into());
        }
        Ok(())
    }
}

fn picture_plane(len: usize, source: Option<&[u8]>) -> VideoResult<Vec<u8>> {
    let mut plane = Vec::new();
    plane.try_reserve_exact(len).map_err(|_| "Cannot allocate MPEG picture plane")?;
    if let Some(bytes) = source {
        plane.extend_from_slice(bytes);
    } else {
        plane.resize(len, 0);
    }
    Ok(plane)
}

fn picture_copy(frame: &DecodedFrame) -> VideoResult<DecodedFrame> {
    Ok(DecodedFrame {
        y: picture_plane(frame.y.len(), Some(&frame.y))?,
        cb: picture_plane(frame.cb.len(), Some(&frame.cb))?,
        cr: picture_plane(frame.cr.len(), Some(&frame.cr))?,
        ..*frame
    })
}

fn visible(frame: &DecodedFrame, info: SequenceInfo) -> VideoResult<DecodedFrame> {
    let mut out = picture_copy(frame)?;
    for (plane, scale) in [(&mut out.y, 1), (&mut out.cb, 2), (&mut out.cr, 2)] {
        let w = info.width.div_ceil(scale);
        let h = info.height.div_ceil(scale);
        let stride = frame.width / scale;
        if stride != w {
            for y in 1..h {
                plane.copy_within(y * stride..y * stride + w, y * w)
            }
        }
        plane.truncate(w * h);
    }
    out.width = info.width;
    out.height = info.height;
    Ok(out)
}

/// What error concealment repaired while decoding a damaged stream.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Mpeg2Damage {
    /// Macroblocks reconstructed from the bitstream.
    pub decoded_macroblocks: u64,
    /// Macroblocks rebuilt by concealment instead.
    pub concealed_macroblocks: u64,
    /// Pictures that needed any concealment.
    pub damaged_pictures: u64,
    /// Lost pictures replaced by repeating the last shown picture, so the
    /// picture count (and therefore A/V sync) is preserved.
    pub inserted_pictures: u64,
    /// Picture packets whose headers were too damaged to decode at all.
    pub skipped_packets: u64,
    /// Program stream packets skipped while resynchronising on a pack header.
    pub resynced_packets: u64,
}
impl Mpeg2Damage {
    pub fn any(&self) -> bool {
        self.concealed_macroblocks + self.inserted_pictures + self.skipped_packets + self.resynced_packets > 0
    }
}
static PUBLISHED_DAMAGE: std::sync::Mutex<Mpeg2Damage> = std::sync::Mutex::new(Mpeg2Damage {
    decoded_macroblocks: 0,
    concealed_macroblocks: 0,
    damaged_pictures: 0,
    inserted_pictures: 0,
    skipped_packets: 0,
    resynced_packets: 0,
});
/// Record what a finished delivery decode concealed, for the caller that
/// verifies the delivered picture count against the source.
pub fn publish_damage(damage: Mpeg2Damage) {
    if let Ok(mut slot) = PUBLISHED_DAMAGE.lock() {
        *slot = damage;
    }
}
/// Take (and clear) the report of the last finished delivery decode.
pub fn take_published_damage() -> Mpeg2Damage {
    PUBLISHED_DAMAGE.lock().map(|mut slot| std::mem::take(&mut *slot)).unwrap_or_default()
}
impl std::fmt::Display for Mpeg2Damage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "MPEG-2 error concealment: {} of {} macroblocks concealed in {} damaged pictures, {} lost pictures filled, {} unreadable picture packets, {} program stream resyncs",
            self.concealed_macroblocks,
            self.decoded_macroblocks + self.concealed_macroblocks,
            self.damaged_pictures,
            self.inserted_pictures,
            self.skipped_packets,
            self.resynced_packets
        )
    }
}
/// The longest run of lost pictures filled within one group of pictures.
const MAX_FILLED_GAP: u32 = 6;
/// Consecutive pictures more than half concealed before the source is
/// declared too damaged to deliver (three seconds of film).
const MAX_HEAVY_RUN: u32 = 90;
/// Picture packets that may be skipped before the source is declared damaged.
const MAX_SKIPPED_PACKETS: u64 = 240;

/// Macroblock quantizers and payload sizes, paired with the displayed picture
/// across B-picture reordering and across the two fields of a frame.
#[derive(Default)]
pub struct MpegCodingStats {
    pub scales: std::collections::BTreeMap<u8, u64>,
    pub ac: std::collections::BTreeMap<(u8, bool), [u64; 64]>,
    pub intra: u64,
    pub skipped: u64,
    pub residual: u64,
    pub slice_bytes: u64,
    pub frame_rate: (u32, u32),
    pub display_fields: u8,
}

impl MpegCodingStats {
    fn add_slice(&mut self, slice: Self) {
        self.slice_bytes += slice.slice_bytes;
        self.intra += slice.intra;
        self.skipped += slice.skipped;
        self.residual += slice.residual;
        for (scale, count) in slice.scales {
            *self.scales.entry(scale).or_default() += count;
        }
        for (key, hist) in slice.ac {
            let total = self.ac.entry(key).or_insert([0; 64]);
            for (bin, count) in total.iter_mut().zip(hist) {
                *bin += count;
            }
        }
    }
}

#[derive(Default)]
struct CodingQueue {
    workers: usize,
    field: MpegCodingStats,
    anchor: Option<MpegCodingStats>,
    displayed: Vec<MpegCodingStats>,
}

#[derive(Default)]
struct Decoder {
    coding: Option<Box<CodingQueue>>,
    anchor: u32,
    picture_index: usize,
    seq: Option<Sequence>,
    previous: Option<DecodedFrame>,
    latest: Option<DecodedFrame>,
    pending: Option<(Picture, DecodedFrame)>,
    dropped_field: Option<(u32, usize)>,
    geometry: Option<SequenceInfo>,
    resilient: bool,
    damage: Mpeg2Damage,
    gop: u64,
    latest_meta: (u64, u32),
    previous_meta: (u64, u32),
    last_emitted: Option<((u64, u32), DecodedFrame)>,
    heavy_run: u32,
}
impl Decoder {
    /// Hand a picture to the caller in display order. In resilient mode a
    /// temporal-reference gap inside one group of pictures means pictures were
    /// lost with unreadable data (ISO/IEC 13818-2 increments temporal_reference
    /// by one per frame); repeat the last shown picture for each so the picture
    /// count, and therefore audio/video sync, is preserved.
    fn emit(&mut self, out: &mut Vec<DecodedFrame>, frame: DecodedFrame, meta: (u64, u32)) {
        if self.resilient {
            if let Some((last, shown)) = &self.last_emitted {
                if last.0 == meta.0
                    && meta.1 > last.1 + 1
                    && meta.1 - last.1 - 1 <= MAX_FILLED_GAP
                {
                    let gap = meta.1 - last.1 - 1;
                    eprintln!("Warning: refilled {gap} MPEG-2 picture(s) lost before picture {}", self.picture_index);
                    for _ in 0..gap {
                        out.push(shown.clone());
                    }
                    self.damage.inserted_pictures += u64::from(gap);
                }
            }
            self.last_emitted = Some((meta, frame.clone()));
        }
        out.push(frame);
    }
    /// Drop a picture packet whose headers cannot be decoded (resilient mode).
    fn skip_damaged_packet(&mut self, error: &str) -> VideoResult<()> {
        self.pending = None;
        self.dropped_field = None;
        self.damage.skipped_packets += 1;
        if self.damage.skipped_packets > MAX_SKIPPED_PACKETS {
            return Err(format!(
                "Damaged DVD picture or sound. {} MPEG-2 picture packets were unreadable; last near picture {}: {error}",
                self.damage.skipped_packets, self.picture_index
            ));
        }
        if self.damage.skipped_packets <= 20 {
            eprintln!("Warning: concealed an unreadable MPEG-2 picture packet near picture {} ({error})", self.picture_index);
        }
        Ok(())
    }
    /// Account one concealed picture and refuse a source too damaged to deliver.
    fn record_concealment(&mut self, concealed: usize, total: usize, kind: u8) -> VideoResult<()> {
        self.damage.decoded_macroblocks += (total - concealed) as u64;
        self.damage.concealed_macroblocks += concealed as u64;
        if concealed == 0 {
            self.heavy_run = 0;
            return Ok(());
        }
        self.damage.damaged_pictures += 1;
        if self.damage.damaged_pictures <= 20 {
            let label = match kind {
                1 => "I",
                2 => "P",
                _ => "B",
            };
            eprintln!(
                "Warning: concealed {concealed} of {total} damaged macroblocks in picture {} ({label})",
                self.picture_index
            );
        }
        self.heavy_run = if concealed * 2 > total { self.heavy_run + 1 } else { 0 };
        let seen = self.damage.decoded_macroblocks + self.damage.concealed_macroblocks;
        if self.heavy_run > MAX_HEAVY_RUN
            || (self.damage.damaged_pictures >= 60
                && seen >= total as u64 * 1800
                && self.damage.concealed_macroblocks * 50 > seen)
        {
            return Err(format!(
                "Damaged DVD picture or sound. Too much of the MPEG-2 picture is unreadable to conceal near picture {} ({}).",
                self.picture_index, self.damage
            ));
        }
        Ok(())
    }
    fn flush(&mut self, out: &mut Vec<DecodedFrame>) -> VideoResult<()> {
        self.dropped_field = None;
        if self.pending.is_some() {
            if !self.resilient {
                return Err("missing second field".into());
            }
            // A lone first field whose partner was lost with damaged data.
            self.pending = None;
            self.damage.skipped_packets += 1;
        }
        if let (Some(frame), Some(info)) = (self.latest.take(), self.geometry.take()) {
            let shown = visible(&frame, info)?;
            if let Some(q) = &mut self.coding {
                if let Some(stats) = q.anchor.take() {
                    q.displayed.push(stats);
                }
            }
            let meta = self.latest_meta;
            self.emit(out, shown, meta);
        }
        self.previous = None;
        Ok(())
    }
    fn packet(
        &mut self,
        bytes: &[u8],
        out: &mut Vec<DecodedFrame>,
        admit: &mut dyn FnMut(usize, Option<SequenceInfo>) -> VideoResult<()>,
    ) -> VideoResult<()> {
        let mut pic = None;
        let mut slices = Vec::new();
        let mut offset = 0;
        let mut extended = false;
        while offset < bytes.len() {
            let unit = bytes.get(offset + 4..).ok_or("truncated start code")?;
            let code = bytes[offset + 3];
            let len = prefix(unit).unwrap_or(unit.len());
            let data = &unit[..len];
            offset += 4 + len;
            match code {
                0xb8 if self.seq.is_some() => {
                    self.gop += 1;
                    let mut b = BitReader::new(data);
                    b.skip(24)?;
                    b.skip(2)?;
                    if b.bit()? != 0 {
                        self.flush(out)?
                    }
                }
                0xb3 => self.seq = Some(Sequence::parse(data)?),
                0xb7 => {
                    self.flush(out)?;
                    self.seq = None
                }
                0 if self.seq.is_some() => {
                    pic = Some(
                        Picture::parse(data)
                            .map_err(|e| format!("picture {}: {e}", self.picture_index + 1))?,
                    )
                }
                0xb5 if self.seq.is_some() => {
                    let mut b = BitReader::new(data);
                    let seq = self.seq.as_mut().unwrap();
                    match b.bits(4)? {
                        1 if !extended => {
                            seq.extension(&mut b)?;
                            extended = true
                        }
                        2 => {
                            let _ = seq.display_extension(&mut b);
                        }
                        3 => {
                            // Table 7-5 assigns both 4:2:0 components the luma
                            // matrices. Consume the two chroma-only syntax slots.
                            for weights in &mut seq.matrices {
                                matrix(&mut b, weights)?
                            }
                            for _ in 0..2 {
                                matrix(&mut b, &mut [0; 64])?
                            }
                        }
                        8 => pic
                            .as_mut()
                            .ok_or("picture extension without picture")?
                            .extension(&mut b)?,
                        7 => pic
                            .as_ref()
                            .ok_or("picture display extension without picture")?
                            .display_extension(&mut b, seq.progressive)?,
                        5 | 9 | 10 => return Err("scalable video outside Main Profile".into()),
                        _ => {}
                    }
                }
                1..=0xaf if pic.is_some() => {
                    if code > 0x80 && self.seq.as_ref().is_some_and(|s| s.info.height > 2800) {
                        return Err("invalid slice vertical position".into());
                    }
                    let extension = if self.seq.as_ref().is_some_and(|s| s.info.height > 2800) {
                        let mut b = BitReader::new(data);
                        b.bits(3)? as usize
                    } else {
                        0
                    };
                    if slices.len() == slices.capacity() {
                        let next = slices.capacity().max(4).checked_mul(2)
                            .ok_or("MPEG slice table overflow")?;
                        admit(next.checked_mul(std::mem::size_of::<(usize, &[u8])>())
                            .ok_or("MPEG slice table overflow")?, None)?;
                        slices.try_reserve_exact(next - slices.len())
                            .map_err(|_| "Cannot allocate MPEG slice index")?;
                    }
                    slices.push(((extension << 7) + code as usize - 1, data));
                }
                _ => {}
            }
        }
        let Some(p) = pic else { return Ok(()) };
        self.picture_index += 1;
        let seq = self.seq.as_ref().unwrap();
        let (w, h) = seq.size()?;
        // Use the coded, padded dimensions after the sequence extension. The
        // container's display rectangle is not an upper bound for this work.
        let coded = w.checked_mul(h).ok_or("MPEG coded picture size overflow")?;
        let index_bytes = slices.capacity() * std::mem::size_of::<(usize, &[u8])>();
        // Two anchors, fields, reconstruction and output copies, plus at
        // most eight independently reconstructed slice groups and RGB.
        let workspace = coded.checked_mul(40).and_then(|n| n.checked_add(index_bytes))
            .ok_or("MPEG picture workspace overflow")?;
        admit(workspace, Some(seq.info))?;
        if p.structure == 0 || seq.progressive && p.field() {
            return Err("invalid or missing picture coding extension".into());
        }
        if self
            .geometry
            .is_some_and(|info| (info.width, info.height) != (seq.info.width, seq.info.height))
            || self
                .latest
                .as_ref()
                .is_some_and(|f| (f.width, f.height) != (w, h))
        {
            self.flush(out)?;
        }
        if let Some((time, structure)) = self.dropped_field.take() {
            if p.kind == 2 && p.field() && p.time == time && p.structure != structure {
                return Ok(());
            }
        }
        if let Some((a, old)) = &self.pending {
            if (old.width, old.height) != (w, h) {
                return Err("inconsistent field dimensions".into());
            }
            if !p.field()
                || a.structure == p.structure
                || a.time != p.time
                || (p.kind == 3) != (a.kind == 3)
                || (a.kind == 2 && p.kind == 1)
            {
                if !self.resilient {
                    return Err("unpaired MPEG-2 fields".into());
                }
                // The partner field was lost with damaged data. Drop the lone
                // field and decode this picture on its own.
                self.pending = None;
                self.damage.skipped_packets += 1;
            }
        }
        let seq = self.seq.as_ref().unwrap();
        if self.pending.is_none() && self.latest.is_none() && p.kind == 3 {
            return Ok(());
        }
        // A random-access P may contain only intra macroblocks (§6.1.1.6).
        // Defer the reference decision until reconstruction actually asks for one.
        let unanchored_p = p.kind == 2
            && self.latest.is_none()
            && self
                .pending
                .as_ref()
                .is_none_or(|(first, _)| first.kind == 2);
        let first = self.pending.as_ref().map(|(_, f)| f);
        let mut frame = if let Some(field) = first { picture_copy(field)? } else { DecodedFrame {
            coding_type: p.kind,
            width: w,
            height: h,
            y: picture_plane(coded, None)?,
            cb: picture_plane(coded / 4, None)?,
            cr: picture_plane(coded / 4, None)?,
            top_field_first: if p.field() { p.parity() == 0 } else { p.top },
            repeat_first_field: p.repeat,
            progressive_frame: p.progressive_frame,
        }};
        let refs = if p.kind == 3 {
            [self.previous.as_ref(), self.latest.as_ref()]
        } else {
            [self.latest.as_ref(), None]
        };
        let recon = Reconstruction {
            seq,
            pic: &p,
            refs,
            first,
            cols: w / 16,
            rows: h / if p.field() { 32 } else { 16 },
        };
        let total = recon.cols * recon.rows;
        let info = seq.info;
        let progressive = seq.progressive;
        let result = if self.resilient {
            recon.render_resilient(&slices, &mut frame)
        } else {
            recon.render(&slices, &mut frame, self.coding.as_deref_mut()).map(|()| 0)
        };
        match result {
            Ok(concealed) => {
                if self.resilient {
                    self.record_concealment(concealed, total, p.kind)?;
                }
            }
            Err(SliceError::MissingReference(_))
                if p.kind == 3 && self.previous.is_none() && p.time < self.anchor =>
            {
                self.pending = None;
                return Ok(());
            }
            Err(SliceError::MissingReference(_)) if unanchored_p => {
                let was_first_field = first.is_none();
                self.pending = None;
                if p.field() && was_first_field {
                    self.dropped_field = Some((p.time, p.structure));
                }
                return Ok(());
            }
            Err(SliceError::Syntax(msg) | SliceError::MissingReference(msg)) => {
                let kind = match p.kind {
                    1 => "I",
                    2 => "P",
                    3 => "B",
                    _ => "?",
                };
                return Err(format!("picture {} ({kind}): {msg}", self.picture_index));
            }
        }
        if let Some(q) = &mut self.coding {
            q.field.frame_rate = (info.frame_rate_num, info.frame_rate_den);
            q.field.display_fields += p.display_offsets(progressive) * if progressive { 2 } else { 1 };
            if !p.field() || self.pending.is_some() {
                let stats = std::mem::take(&mut q.field);
                if p.kind == 3 {
                    q.displayed.push(stats);
                } else if let Some(prev) = q.anchor.replace(stats) {
                    q.displayed.push(prev);
                }
            }
        }
        if p.field() && self.pending.is_none() {
            self.pending = Some((p, frame));
            return Ok(());
        }
        self.pending = None;
        if p.kind == 3 {
            let shown = visible(&frame, info)?;
            let meta = (self.gop, p.time);
            self.emit(out, shown, meta);
        } else {
            self.anchor = p.time;
            // An anchor is displayed once all B pictures that precede it
            // have arrived. Both padded anchors remain available for prediction.
            self.previous = self.latest.replace(frame);
            self.previous_meta = std::mem::replace(&mut self.latest_meta, (self.gop, p.time));
            if let Some(prev) = &self.previous {
                let shown = visible(prev, info)?;
                let meta = self.previous_meta;
                self.emit(out, shown, meta);
            }
            self.geometry = Some(info);
        }
        Ok(())
    }
}

#[derive(Default)]
enum StreamInput {
    #[default]
    Unknown,
    Elementary,
    Program {
        packets: Vec<u8>,
        video_id: Option<u8>,
    },
}

/// Append complete video PES payloads only. Packet boundaries can fall inside
/// any video syntax element, including the three bytes of a start code.
///
/// With `resync`, a damaged packet (unreadable sectors are often returned
/// zero-filled or as garbage) is skipped by searching forward for the next
/// MPEG-2 pack header instead of failing the whole stream; each skip is
/// counted. A scrambled payload is never skipped: it is protection, not damage.
fn video_payloads(
    packets: &mut Vec<u8>,
    video_id: &mut Option<u8>,
    es: &mut Vec<u8>,
    eof: bool,
    admit: &mut dyn FnMut(usize, Option<SequenceInfo>) -> VideoResult<()>,
    mut resync: Option<&mut u64>,
) -> VideoResult<()> {
    let mut pos = 0;
    while let Some(header) = packets.get(pos..pos + 4) {
        let rest = &packets[pos..];
        let mut admit_error: Option<String> = None;
        let step: Result<Option<usize>, &'static str> = (|| {
            if header[..3] != [0, 0, 1] {
                return Err("invalid program stream packet prefix");
            }
            let id = header[3];
            let size = match id {
                0xb9 => 4,
                0xba => {
                    if rest.len() < 14 {
                        return Ok(None);
                    }
                    if rest[4] >> 6 != 1 {
                        return Err("expected MPEG-2 pack header");
                    }
                    14 + usize::from(rest[13] & 7)
                }
                0xbb..=0xff => {
                    if rest.len() < 6 {
                        return Ok(None);
                    }
                    // Includes system headers, maps, padding and both private streams.
                    // Never search their contents for a packet or picture prefix.
                    6 + usize::from(u16::from_be_bytes([rest[4], rest[5]]))
                }
                _ => return Err("unexpected elementary start code between packets"),
            };
            let Some(packet) = rest.get(..size) else {
                return Ok(None);
            };
            if (0xe0..=0xef).contains(&id) && *video_id.get_or_insert(id) == id {
                if packet.len() < 9 || packet[6] >> 6 != 2 {
                    return Err("invalid MPEG-2 video PES header");
                }
                if packet[6] & 0x30 != 0 {
                    return Err("scrambled video PES payload");
                }
                // PES_header_data_length covers timestamps, extensions and stuffing.
                let payload = packet
                    .get(9 + usize::from(packet[8])..)
                    .ok_or("video PES header exceeds packet length")?;
                let total = match es.len().checked_add(payload.len()) {
                    Some(v) => v,
                    None => {
                        admit_error = Some("MPEG packet size overflow".into());
                        return Ok(None);
                    }
                };
                if total > es.capacity() {
                    let needed = match total.checked_add(packets.capacity()) {
                        Some(v) => v,
                        None => {
                            admit_error = Some("MPEG input size overflow".into());
                            return Ok(None);
                        }
                    };
                    if let Err(err) = admit(needed, None) {
                        admit_error = Some(err);
                        return Ok(None);
                    }
                    if es.try_reserve_exact(payload.len()).is_err() {
                        admit_error = Some("Cannot allocate MPEG payload".into());
                        return Ok(None);
                    }
                }
                es.extend_from_slice(payload);
            }
            Ok(Some(size))
        })();
        if let Some(err) = admit_error {
            return Err(err);
        }
        match step {
            Ok(Some(size)) => pos += size,
            Ok(None) => break,
            Err(error) => {
                let Some(count) = resync.as_deref_mut().filter(|_| error != "scrambled video PES payload")
                else {
                    return Err(error.into());
                };
                *count += 1;
                match packets[pos + 1..].windows(4).position(|w| w == [0, 0, 1, 0xba]) {
                    Some(i) => pos += 1 + i,
                    None => {
                        pos = packets.len().saturating_sub(3).max(pos);
                        break;
                    }
                }
            }
        }
    }
    packets.drain(..pos);
    if eof && !packets.is_empty() {
        if let Some(count) = resync {
            *count += 1;
            packets.clear();
        } else {
            return Err("truncated MPEG-2 program stream packet".into());
        }
    }
    Ok(())
}

/// Stateful elementary or DVD program stream decoder. Reference frames stay padded internally.
#[derive(Default)]
pub struct Mpeg2Reader {
    input: StreamInput,
    buffer: Vec<u8>,
    decoder: Decoder,
    eof: bool,
    scan: usize,
    decoded_any: bool,
}
impl Mpeg2Reader {
    pub fn with_coding_stats(workers: usize) -> Self {
        let mut reader = Self::new();
        let workers = if workers == 0 {
            std::thread::available_parallelism().map_or(1, usize::from)
        } else {
            workers
        };
        reader.decoder.coding = Some(Box::new(CodingQueue { workers, ..CodingQueue::default() }));
        reader
    }

    pub fn take_coding_stats(&mut self) -> Vec<MpegCodingStats> {
        self.decoder.coding.as_mut().map(|q| std::mem::take(&mut q.displayed)).unwrap_or_default()
    }

    pub fn new() -> Self {
        Self::default()
    }
    /// A decoder for delivery encodes from optical discs: damaged slices and
    /// unreadable sectors are concealed (and counted) instead of aborting the
    /// whole movie, while lost pictures are refilled so the picture count and
    /// audio sync are preserved. A source too damaged to conceal still fails
    /// with a "Damaged DVD picture or sound" error so the salvage path runs.
    pub fn resilient() -> Self {
        let mut reader = Self::default();
        reader.decoder.resilient = true;
        reader
    }
    /// What concealment has repaired so far (all zero for a clean source).
    pub fn damage(&self) -> Mpeg2Damage {
        self.decoder.damage
    }
    pub fn push(&mut self, bytes: &[u8]) {
        match &mut self.input {
            StreamInput::Program { packets, .. } => packets.extend_from_slice(bytes),
            _ => self.buffer.extend_from_slice(bytes),
        }
    }

    /// Admit a new packet against both compressed buffers before either can
    /// grow. A packet can be split at any byte, even inside a start code.
    pub fn try_push(&mut self, bytes: &[u8], admit: impl FnOnce(usize) -> VideoResult<()>) -> VideoResult<()> {
        let (target, other) = match &mut self.input {
            StreamInput::Program { packets, .. } => (packets, self.buffer.capacity()),
            _ => (&mut self.buffer, 0),
        };
        let next = target.len().checked_add(bytes.len()).ok_or("MPEG input size overflow")?;
        admit(next.max(target.capacity()).checked_add(other).ok_or("MPEG input size overflow")?)?;
        target.try_reserve_exact(bytes.len()).map_err(|_| "Cannot allocate MPEG input packet")?;
        target.extend_from_slice(bytes);
        Ok(())
    }

    pub fn input_bytes(&self) -> usize {
        self.buffer.capacity() + match &self.input {
            StreamInput::Program { packets, .. } => packets.capacity(),
            _ => 0,
        }
    }
    pub fn finish(&mut self) {
        self.eof = true
    }
    pub fn next_pictures(&mut self) -> VideoResult<Vec<DecodedFrame>> {
        self.next_pictures_eof_tolerant(false)
    }

    /// Like [`Self::next_pictures`], but when `allow_eof_truncation` is true and
    /// [`Self::finish`] has been called, a truncated trailing packet right at EOF
    /// (common when a damaged DVD section stops at a physical disc scratch) flushes
    /// any buffered complete reference frame and finishes cleanly instead of failing.
    pub fn next_pictures_eof_tolerant(
        &mut self,
        allow_eof_truncation: bool,
    ) -> VideoResult<Vec<DecodedFrame>> {
        self.next_pictures_inner(allow_eof_truncation, 16, &mut |_, _| Ok(()))
    }

    /// Deliver one display step, checking packet and coded-picture allocations
    /// with the caller. A paired-field or end-of-stream flush may return two.
    pub fn next_pictures_admitted(
        &mut self,
        mut admit: impl FnMut(usize, Option<SequenceInfo>) -> VideoResult<()>,
    ) -> VideoResult<Vec<DecodedFrame>> {
        self.next_pictures_inner(false, 1, &mut admit)
    }

    fn next_pictures_inner(
        &mut self,
        allow_eof_truncation: bool,
        limit: usize,
        admit: &mut dyn FnMut(usize, Option<SequenceInfo>) -> VideoResult<()>,
    ) -> VideoResult<Vec<DecodedFrame>> {
        // Decide once, before scanning pictures. Already demultiplexed video
        // must never be reclassified at an arbitrary input chunk boundary.
        if matches!(self.input, StreamInput::Unknown) {
            if let Some(start) = prefix(&self.buffer).filter(|&i| i + 3 < self.buffer.len()) {
                self.input = if self.buffer[start + 3] >= 0xba {
                    self.buffer.drain(..start);
                    StreamInput::Program {
                        packets: std::mem::take(&mut self.buffer),
                        video_id: None,
                    }
                } else {
                    StreamInput::Elementary
                };
            }
        }
        if let StreamInput::Program { packets, video_id } = &mut self.input {
            let resync = if self.decoder.resilient {
                Some(&mut self.decoder.damage.resynced_packets)
            } else {
                None
            };
            if let Err(error) = video_payloads(packets, video_id, &mut self.buffer, self.eof, admit, resync) {
                if allow_eof_truncation && self.eof && self.decoded_any {
                    packets.clear();
                } else {
                    // Do not replay a partially appended packet batch on the next call.
                    *self = Self::default();
                    return Err(error);
                }
            }
        }
        let mut out = Vec::new();
        let mut consumed = 0;
        let input = self.input_bytes();
        while consumed < self.buffer.len() && out.len() < limit {
            let buf = &self.buffer[consumed..];
            if buf.len() < 4 || buf[..3] != [0, 0, 1] {
                let skip = prefix(buf).unwrap_or_else(|| buf.len().saturating_sub(2));
                if skip == 0 {
                    if self.eof {
                        if buf == [0, 0, 1] {
                            if allow_eof_truncation && (self.decoded_any || !out.is_empty()) {
                                consumed = self.buffer.len();
                                break;
                            }
                            return Err("truncated start code".into());
                        }
                        consumed = self.buffer.len()
                    }
                    break;
                }
                consumed += skip;
                continue;
            }
            let mut pos = self.scan.max(4);
            let end = if buf[3] == 0xb7 {
                4
            } else {
                loop {
                    let Some(i) = prefix(&buf[pos..]) else {
                        break buf.len();
                    };
                    pos += i;
                    match buf.get(pos + 3) {
                        None => break buf.len(),
                        Some(0 | 0xb3 | 0xb7 | 0xb8) => break pos,
                        _ => pos += 4,
                    }
                }
            };
            if end == buf.len() && !self.eof && buf[3] != 0xb7 {
                self.scan = buf.len().saturating_sub(3).max(4);
                break;
            }
            self.scan = 0;
            if let Err(e) = self.decoder.packet(&buf[..end], &mut out, &mut |size, info| {
                admit(input.checked_add(size).ok_or("MPEG decode size overflow")?, info)
            }) {
                let is_eof_tail = allow_eof_truncation
                    && self.eof
                    && (self.decoded_any || !out.is_empty())
                    && consumed + end >= self.buffer.len();
                let is_truncation = e.contains("unexpected end of MPEG-2 stream")
                    || e.contains("next bits unavailable at EOF")
                    || e.contains("truncated");
                if is_eof_tail && is_truncation {
                    eprintln!("Warning: ignoring truncated trailing MPEG-2 picture at EOF ({e})");
                    consumed = self.buffer.len();
                    break;
                }
                if self.decoder.resilient && !e.starts_with("Damaged DVD picture") {
                    // A picture whose headers are unreadable: keep the stream
                    // state and continue with the next picture.
                    if let Err(fatal) = self.decoder.skip_damaged_packet(&e) {
                        self.buffer.drain(..consumed + end);
                        return Err(fatal);
                    }
                    consumed += end;
                    continue;
                }
                self.buffer.drain(..consumed + end);
                self.decoder = Decoder::default();
                return Err(e);
            }
            consumed += end;
        }
        self.buffer.drain(..consumed);
        if self.eof && self.buffer.is_empty() {
            if allow_eof_truncation && (self.decoded_any || !out.is_empty()) {
                let _ = self.decoder.flush(&mut out);
            } else {
                self.decoder.flush(&mut out)?;
            }
        }
        if !out.is_empty() {
            self.decoded_any = true;
        }
        Ok(out)
    }
}

pub fn decode_mpeg2(es: &[u8]) -> VideoResult<Vec<DecodedFrame>> {
    let mut reader = Mpeg2Reader::new();
    reader.push(es);
    reader.finish();
    let mut out = Vec::new();
    loop {
        let batch = reader.next_pictures()?;
        if batch.is_empty() {
            break;
        }
        out.extend(batch)
    }
    if out.is_empty() {
        return Err("no decodable MPEG-2 pictures".into());
    }
    Ok(out)
}

pub fn find_sequence_header(es: &[u8]) -> Option<SequenceInfo> {
    let start = es.windows(4).position(|v| v == [0, 0, 1, 0xb3])?;
    let data = &es[start + 4..];
    let mut seq = Sequence::parse(data).ok()?;
    let mut pos = 0usize;
    while let Some(rel) = prefix(&data[pos..]) {
        let i = pos + rel;
        if data.get(i + 3) != Some(&0xb5) {
            break;
        }
        let mut b = BitReader::new(&data[i + 4..]);
        if let Ok(ext_id) = b.bits(4) {
            match ext_id {
                1 => seq.extension(&mut b).ok()?,
                2 => {
                    let _ = seq.display_extension(&mut b);
                }
                _ => {}
            }
        }
        pos = i + 4;
    }
    seq.size().ok()?;
    Some(seq.info)
}
/// Read the frame rate of an MPEG-2 elementary stream from its sequence header.
pub fn frame_rate(es: &[u8]) -> Option<(u32, u32)> {
    let info = find_sequence_header(es)?;
    Some((info.frame_rate_num, info.frame_rate_den))
}

/// The byte offset and coding type of every picture in an elementary stream.
///
/// MPEG-2 escapes `00 00 01` inside payload bytes, so a picture start code
/// found by scanning cannot be a false positive.
pub fn picture_starts(es: &[u8]) -> Vec<(usize, u8)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 5 < es.len() {
        if es[i] == 0 && es[i + 1] == 0 && es[i + 2] == 1 && es[i + 3] == 0x00 {
            let coding_type = (es[i + 5] >> 3) & 0x07;
            out.push((i, coding_type));
            i += 6;
            continue;
        }
        i += 1;
    }
    out
}
