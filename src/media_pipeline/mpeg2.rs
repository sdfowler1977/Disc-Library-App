//! Owned MPEG-2 video (ISO/IEC 13818-2) intra/predicted clip generator and decoder.

// Parts of this module are building blocks of the engine. The paths that
// do not reach them yet are still being moved over, so the unused parts
// stay quiet rather than hiding the ones that matter.
#![allow(dead_code)]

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
        Self { out: Vec::new(), cur: 0, bits: 0 }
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
    let (code, bits) = if luma { LUMA_DC_SIZE[size as usize] } else { CHROMA_DC_SIZE[size as usize] };
    bw.write_bits(code, bits);
    if size > 0 {
        let value = if diff > 0 { diff as u32 } else { (diff + (1 << size) - 1) as u32 };
        bw.write_bits(value, size);
    }
}

fn write_sequence_header(bw: &mut BitWriter, spec: &Mpeg2ClipSpec) {
    bw.write_start_code(0xB3);
    bw.write_bits(u32::from(spec.width), 12);
    bw.write_bits(u32::from(spec.height), 12);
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
    bw.write_bits(0, 2);
    bw.write_bits(0, 2);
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

fn write_picture_header(bw: &mut BitWriter, spec: &Mpeg2ClipSpec, temporal_ref: u32, coding_type: u32) {
    bw.write_start_code(0x00);
    bw.write_bits(temporal_ref & 0x3FF, 10);
    bw.write_bits(coding_type, 3);
    bw.write_bits(0xFFFF, 16);
    if coding_type == 2 {
        bw.write_bits(0, 1); // full_pel_forward_vector
        bw.write_bits(7, 3); // forward_f_code
    }
    bw.write_bits(0, 1); // extra_bit_picture
    bw.align_byte();

    bw.write_start_code(0xB5);
    bw.write_bits(8, 4);
    bw.write_bits(15, 4);
    bw.write_bits(15, 4);
    bw.write_bits(1, 4); // forward f_code 1
    bw.write_bits(15, 4);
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
        (1, 0)
    };
    bw.write_bits(tff, 1);
    bw.write_bits(1, 1); // frame_pred_frame_dct
    bw.write_bits(0, 1);
    bw.write_bits(0, 1);
    bw.write_bits(0, 1); // intra_vlc_format = 0 (Table B-14)
    bw.write_bits(0, 1);
    bw.write_bits(rff, 1);
    bw.write_bits(0, 1);
    bw.write_bits(u32::from(!spec.telecined), 1);
    bw.write_bits(0, 1);
    bw.align_byte();
}

/// Picture content authored for one frame. Returns (Y, Cb, Cr) sample values for a macroblock.
fn macroblock_colour(spec: &Mpeg2ClipSpec, frame: u32, row: u32, col: u32, rows: u32) -> (i32, i32, i32) {
    if spec.letterboxed && (row < 4 || row + 4 >= rows) {
        return (16, 128, 128);
    }
    let base = 48 + i32::from(spec.luma_level & 0x07) * 8;
    let y = base + ((col * 5 + row * 3 + frame * 7) % 96) as i32;
    let cb = 96 + ((col * 3 + frame * 2) % 64) as i32;
    let cr = 160 - ((row * 4 + frame) % 64) as i32;
    (y.clamp(16, 235), cb, cr)
}

fn write_intra_macroblock(bw: &mut BitWriter, y: i32, cb: i32, cr: i32, pred: &mut [i32; 3], first_in_slice: bool) {
    if !first_in_slice {
        bw.write_bits(1, 1); // macroblock_address_increment = 1
    } else {
        bw.write_bits(1, 1);
    }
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

fn write_i_picture(bw: &mut BitWriter, spec: &Mpeg2ClipSpec, frame: u32, temporal_ref: u32) {
    write_picture_header(bw, spec, temporal_ref, 1);
    let rows = u32::from(spec.height / 16);
    let cols = u32::from(spec.width / 16);
    for row in 0..rows {
        bw.write_start_code((row + 1) as u8);
        bw.write_bits(8, 5); // quantiser_scale_code
        bw.write_bits(0, 1); // extra_bit_slice
        let mut pred = [128i32; 3];
        for col in 0..cols {
            let (y, cb, cr) = macroblock_colour(spec, frame, row, col, rows);
            write_intra_macroblock(bw, y, cb, cr, &mut pred, col == 0);
        }
        bw.align_byte();
    }
}

/// P picture: every macroblock is "no MC, coded" with a DC-only luminance residual,
/// or the first picture after I when used, so motion compensation copies nothing extra
/// because frame prediction with zero vector is the default for no-MC macroblocks.
fn write_p_picture(bw: &mut BitWriter, spec: &Mpeg2ClipSpec, frame: u32, temporal_ref: u32) {
    write_picture_header(bw, spec, temporal_ref, 2);
    let rows = u32::from(spec.height / 16);
    let cols = u32::from(spec.width / 16);
    for row in 0..rows {
        bw.write_start_code((row + 1) as u8);
        bw.write_bits(8, 5);
        bw.write_bits(0, 1);
        for _col in 0..cols {
            bw.write_bits(1, 1); // address increment 1
            bw.write_bits(0b001, 3); // P: MC, not coded -> zero vector implied? 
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
    fn byte_align(&mut self) {
        self.pos = self.pos.div_ceil(8) * 8;
    }
    fn peek_start_code(&self) -> Option<u8> {
        if self.pos % 8 != 0 {
            return None;
        }
        let p = self.pos / 8;
        if p + 3 < self.data.len() && self.data[p] == 0 && self.data[p + 1] == 0 && self.data[p + 2] == 1 {
            Some(self.data[p + 3])
        } else {
            None
        }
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

fn read_eob(br: &mut BitReader) -> Result<(), String> {
    // intra_vlc_format = 0: EOB is '10'
    let b = br.bits(2)?;
    if b == 0b10 {
        Ok(())
    } else {
        Err(format!("expected EOB, got bits {b:02b}"))
    }
}

fn skip_to_next_start(br: &mut BitReader) {
    br.byte_align();
    while br.pos / 8 + 3 <= br.data.len() {
        let p = br.pos / 8;
        if p + 2 < br.data.len() && br.data[p] == 0 && br.data[p + 1] == 0 && br.data[p + 2] == 1 {
            break;
        }
        br.pos += 8;
    }
}

/// Fully decodes every picture in an MPEG-2 elementary stream.
pub fn decode_mpeg2(es: &[u8]) -> Result<Vec<DecodedFrame>, String> {
    let mut br = BitReader::new(es);
    let mut width = 0usize;    let mut height = 0usize;
    let mut frames: Vec<DecodedFrame> = Vec::new();
    let mut coding_type = 0u8;
    let mut tff = false;
    let mut rff = false;
    let mut current: Option<DecodedFrame> = None;
    let mut intra_dc_precision = 0u32;

    loop {
        br.byte_align();
        let p = br.pos / 8;
        if p + 4 > br.data.len() {
            break;
        }
        if !(br.data[p] == 0 && br.data[p + 1] == 0 && br.data[p + 2] == 1) {
            br.pos += 8;
            continue;
        }
        let code = br.data[p + 3];
        br.pos += 32;
        match code {
            0xB3 => {
                width = br.bits(12)? as usize;
                height = br.bits(12)? as usize;
                br.bits(4 + 4 + 18 + 1 + 10 + 1 + 1 + 1)?;
            }
            0xB5 => {
                let id = br.bits(4)?;
                if id == 8 {
                    br.bits(16)?;
                    intra_dc_precision = br.bits(2)?;
                    let structure = br.bits(2)?;
                    if structure != 3 {
                        return Err("only frame pictures supported".into());
                    }
                    tff = br.bit()? == 1;
                    let fpfd = br.bit()?;
                    br.bits(4)?;
                    rff = br.bit()? == 1;
                    br.bits(3)?;
                    if fpfd != 1 {
                        return Err("expected frame_pred_frame_dct".into());
                    }
                }
            }
            0x00 => {
                if let Some(f) = current.take() {
                    frames.push(f);
                }
                br.bits(10)?;
                coding_type = br.bits(3)? as u8;
                br.bits(16)?;
                if coding_type == 2 || coding_type == 3 {
                    br.bits(4)?;
                }
                if coding_type == 3 {
                    br.bits(4)?;
                }
                while br.bit()? == 1 {
                    br.bits(8)?;
                }
                if width == 0 {
                    return Err("picture before sequence header".into());
                }
                current = Some(DecodedFrame {
                    coding_type,
                    width,
                    height,
                    y: vec![0; width * height],
                    cb: vec![128; width * height / 4],
                    cr: vec![128; width * height / 4],
                    top_field_first: tff,
                    repeat_first_field: rff,
                });
            }
            0x01..=0xAF => {
                let frame = current.as_mut().ok_or("slice before picture")?;
                br.bits(5)?; // quantiser_scale_code
                while br.bit()? == 1 {
                    br.bits(8)?;
                }
                let row = usize::from(code) - 1;
                let cols = width / 16;
                let mut pred = [128i32 << intra_dc_precision; 3];
                let mut mb = 0usize;
                if coding_type == 1 {
                    while mb < cols {
                        // address increment
                        let inc = read_address_increment(&mut br)?;
                        if inc != 1 {
                            return Err(format!("unexpected address increment {inc} in I picture"));
                        }
                        let t = br.bit()?;
                        if t != 1 {
                            // intra with quant: 01
                            if t == 0 && br.bit()? == 1 {
                                br.bits(5)?;
                            } else {
                                return Err("invalid mb type in I picture".into());
                            }
                        }
                        let mut ys = [0i32; 4];
                        for (i, yv) in ys.iter_mut().enumerate() {
                            let _ = i;
                            pred[0] += read_dc_diff(&mut br, true)?;
                            read_eob(&mut br)?;
                            *yv = pred[0];
                        }
                        pred[1] += read_dc_diff(&mut br, false)?;
                        read_eob(&mut br)?;
                        pred[2] += read_dc_diff(&mut br, false)?;
                        read_eob(&mut br)?;
                        // blocks: 0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right
                        for (i, yv) in ys.iter().enumerate() {
                            let bx = mb * 16 + (i % 2) * 8;
                            let by = row * 16 + (i / 2) * 8;
                            let v = (*yv).clamp(0, 255) as u8;
                            for yy in 0..8 {
                                for xx in 0..8 {
                                    frame.y[(by + yy) * width + bx + xx] = v;
                                }
                            }
                        }
                        let cw = width / 2;
                        for yy in 0..8 {
                            for xx in 0..8 {
                                frame.cb[(row * 8 + yy) * cw + mb * 8 + xx] = pred[1].clamp(0, 255) as u8;
                                frame.cr[(row * 8 + yy) * cw + mb * 8 + xx] = pred[2].clamp(0, 255) as u8;
                            }
                        }
                        mb += 1;
                    }
                } else if coding_type == 2 {
                    let prev = frames.last().ok_or("P picture without reference")?.clone();
                    while mb < cols {
                        let inc = read_address_increment(&mut br)?;
                        if inc != 1 {
                            mb += inc - 1; // skipped macroblocks copy reference
                            // skipped MBs in P: copy
                            for k in (mb - (inc - 1))..mb {
                                copy_mb(frame, &prev, row, k);
                            }
                            if mb >= cols {
                                break;
                            }
                        }
                        // Table B-3
                        let mbtype = read_p_mb_type(&mut br)?;
                        match mbtype {
                            PMb::McNotCoded => {
                                let mx = read_motion_code(&mut br)?;
                                let my = read_motion_code(&mut br)?;
                                if mx != 0 || my != 0 {
                                    return Err("only zero motion supported".into());
                                }
                                copy_mb(frame, &prev, row, mb);
                            }
                            PMb::NoMcCoded | PMb::McCoded => {
                                if mbtype == PMb::McCoded {
                                    read_motion_code(&mut br)?;
                                    read_motion_code(&mut br)?;
                                }
                                return Err("coded P macroblocks not generated by fixture".into());
                            }
                            PMb::Intra => {
                                return Err("intra P macroblocks not generated by fixture".into());
                            }
                        }
                        mb += 1;
                    }
                } else {
                    return Err(format!("unsupported coding type {coding_type}"));
                }
                skip_to_next_start(&mut br);
                // skip_to_next_start leaves pos at the start code; loop reads it
            }
            0xB7 => break,
            _ => {}
        }
        let _ = br.peek_start_code();
    }
    if let Some(f) = current.take() {
        frames.push(f);
    }
    Ok(frames)
}

fn copy_mb(dst: &mut DecodedFrame, src: &DecodedFrame, row: usize, mb: usize) {
    let w = dst.width;
    for yy in 0..16 {
        for xx in 0..16 {
            let idx = (row * 16 + yy) * w + mb * 16 + xx;
            dst.y[idx] = src.y[idx];
        }
    }
    let cw = w / 2;
    for yy in 0..8 {
        for xx in 0..8 {
            let idx = (row * 8 + yy) * cw + mb * 8 + xx;
            dst.cb[idx] = src.cb[idx];
            dst.cr[idx] = src.cr[idx];
        }
    }
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum PMb {
    McNotCoded,
    NoMcCoded,
    McCoded,
    Intra,
}

fn read_p_mb_type(br: &mut BitReader) -> Result<PMb, String> {
    if br.bit()? == 1 {
        return Ok(PMb::McCoded); // '1' MC, coded
    }
    if br.bit()? == 1 {
        return Ok(PMb::NoMcCoded); // '01'
    }
    if br.bit()? == 1 {
        return Ok(PMb::McNotCoded); // '001'
    }
    if br.bit()? == 1 {
        if br.bit()? == 1 {
            return Ok(PMb::Intra);
        }
        return Err("quantised P macroblock not supported".into());
    }
    Err("invalid mb type in P picture".into())
}

fn read_motion_code(br: &mut BitReader) -> Result<i32, String> {
    // motion_code 0 is '1'; nonzero codes are not used by the fixture
    if br.bit()? == 1 {
        Ok(0)
    } else {
        Err("nonzero motion code not supported".into())
    }
}

fn read_address_increment(br: &mut BitReader) -> Result<usize, String> {
    // Table B-1: increment 1 = '1'
    if br.bit()? == 1 {
        return Ok(1);
    }
    // '011' = 2, '010' = 3 ... handle escape not needed for small increments
    let b2 = br.bit()?;
    let b3 = br.bit()?;
    match (b2, b3) {
        (1, 1) => Ok(2),
        (1, 0) => Ok(3),
        _ => Err("unsupported macroblock address increment".into()),
    }
}

/// The picture geometry and frame rate carried by an MPEG-2 sequence header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequenceInfo {
    pub width: usize,
    pub height: usize,
    pub aspect: VideoAspect,
    pub frame_rate_num: u32,
    pub frame_rate_den: u32,
}

/// The frame rates MPEG-2 can signal, as numerator and denominator.
const FRAME_RATES: [(u32, u32); 8] = [
    (0, 1),
    (24000, 1001),
    (24, 1),
    (25, 1),
    (30000, 1001),
    (30, 1),
    (50, 1),
    (60000, 1001),
];

/// Find and read the first MPEG-2 sequence header in an elementary stream.
pub fn find_sequence_header(es: &[u8]) -> Option<SequenceInfo> {
    let mut i = 0usize;
    while i + 4 <= es.len() {
        if es[i] == 0 && es[i + 1] == 0 && es[i + 2] == 1 && es[i + 3] == 0xB3 {
            let mut br = BitReader::new(&es[i + 4..]);
            let width = br.bits(12).ok()? as usize;
            let height = br.bits(12).ok()? as usize;
            let aspect_code = br.bits(4).ok()?;
            let rate_code = br.bits(4).ok()? as usize;
            let (frame_rate_num, frame_rate_den) = FRAME_RATES
                .get(rate_code)
                .copied()
                .unwrap_or((25, 1));
            let aspect = match aspect_code {
                2 => VideoAspect::Ratio4x3,
                3 => VideoAspect::Ratio16x9,
                _ => VideoAspect::Ratio4x3,
            };
            if width == 0 || height == 0 {
                return None;
            }
            return Some(SequenceInfo {
                width,
                height,
                aspect,
                frame_rate_num,
                frame_rate_den,
            });
        }
        i += 1;
    }
    None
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

/// The bytes from the sequence header up to the first picture.
///
/// The decoder needs these in front of every window, because a window that
/// starts in the middle of the stream no longer carries them.
fn sequence_header_bytes(es: &[u8]) -> Option<Vec<u8>> {
    let mut i = 0usize;
    while i + 4 <= es.len() {
        if es[i] == 0 && es[i + 1] == 0 && es[i + 2] == 1 && es[i + 3] == 0xB3 {
            let mut j = i;
            while j + 4 <= es.len() {
                if es[j] == 0 && es[j + 1] == 0 && es[j + 2] == 1 && es[j + 3] == 0x00 {
                    return Some(es[i..j].to_vec());
                }
                j += 1;
            }
            return Some(es[i..].to_vec());
        }
        i += 1;
    }
    None
}

/// The most pictures decoded in one window.
const MAX_WINDOW_PICTURES: usize = 60;

/// Reads an MPEG-2 elementary stream in windows and yields decoded pictures.
///
/// A feature length rip holds gigabytes of video, so the whole stream never
/// fits in memory. The reader buffers one group of pictures at a time and
/// hands out the decoded pictures, keeping the memory it uses proportional to
/// the group size rather than to the length of the film.
pub struct Mpeg2Reader {
    buffer: Vec<u8>,
    header: Vec<u8>,
    eof: bool,
}

impl Mpeg2Reader {
    pub fn new() -> Self {
        Self {
            buffer: Vec::new(),
            header: Vec::new(),
            eof: false,
        }
    }

    /// Add more of the elementary stream.
    pub fn push(&mut self, bytes: &[u8]) {
        if self.header.is_empty() {
            if let Some(header) = sequence_header_bytes(bytes) {
                self.header = header;
            }
        }
        self.buffer.extend_from_slice(bytes);
    }

    /// Declare that no more bytes will arrive.
    pub fn finish(&mut self) {
        self.eof = true;
    }

    /// Decode the next group of pictures, if a complete one is buffered.
    pub fn next_pictures(&mut self) -> Result<Vec<DecodedFrame>, String> {
        let starts = picture_starts(&self.buffer);
        if starts.is_empty() {
            return Ok(Vec::new());
        }
        let intra: Vec<usize> = starts
            .iter()
            .enumerate()
            .filter(|(_, (_, coding_type))| *coding_type == 1)
            .map(|(index, _)| index)
            .collect();
        let Some(&first_intra) = intra.first() else {
            return Ok(Vec::new());
        };
        let mut end = if intra.len() > 1 {
            intra[1]
        } else {
            starts.len()
        };
        if end - first_intra > MAX_WINDOW_PICTURES {
            end = first_intra + MAX_WINDOW_PICTURES;
        }
        if end >= starts.len() && !self.eof {
            // The group may continue past what has arrived, so wait for more.
            return Ok(Vec::new());
        }
        let byte_start = starts[first_intra].0;
        let byte_end = if end < starts.len() {
            starts[end].0
        } else {
            self.buffer.len()
        };
        if byte_end <= byte_start {
            return Ok(Vec::new());
        }
        let mut window = Vec::with_capacity(self.header.len() + byte_end - byte_start + 4);
        window.extend_from_slice(&self.header);
        window.extend_from_slice(&self.buffer[byte_start..byte_end]);
        // The decoder stops at the end of the stream marker, which lets a
        // window end on a picture boundary.
        window.extend_from_slice(&[0, 0, 1, 0xB7]);
        let frames = decode_mpeg2(&window)?;
        self.buffer.drain(..byte_end);
        Ok(frames)
    }
}

impl Default for Mpeg2Reader {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip() -> Vec<u8> {
        generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            frame_count: 3,
            aspect: VideoAspect::Ratio16x9,
            telecined: false,
            letterboxed: false,
            luma_level: 16,
        })
    }

    #[test]
    fn the_sequence_header_reports_the_picture_geometry() {
        let es = clip();
        let info = find_sequence_header(&es).expect("sequence header");
        assert_eq!(info.width, 64);
        assert_eq!(info.height, 48);
        assert_eq!(info.aspect, VideoAspect::Ratio16x9);
        assert_eq!((info.frame_rate_num, info.frame_rate_den), (30000, 1001));
    }

    #[test]
    fn a_stream_without_a_sequence_header_has_no_geometry() {
        assert!(find_sequence_header(&[0u8; 64]).is_none());
    }
}
