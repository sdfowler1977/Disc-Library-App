//! Pure-Rust Sorenson Spark (FLV1, Flash Video Codec ID 2) bitstream parser,
//! decoder, and test-stream encoder.
//!
//! Implements the Sorenson H.263 (FLV1) picture header, ITU-T H.263 macroblock
//! syntax (Tables 7, 8, 12, 13, 14, and 16), FLV1 version 0 and version 1
//! transform-coefficient escape coding, half-pel motion compensation (1-MV and
//! 4-MV), and 8x8 inverse DCT. Zero third-party codecs or external binaries.

type R<T> = Result<T, String>;

/// Parsed Sorenson Spark (FLV1) picture header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flv1Header {
    /// Bitstream version (`0` or `1`).
    pub version: u8,
    /// 8-bit temporal reference.
    pub temporal_reference: u8,
    /// Coded picture width in pixels.
    pub width: u32,
    /// Coded picture height in pixels.
    pub height: u32,
    /// Picture coding type: `0` = Intra, `1` = Inter, `2` = Disposable Inter, `3` = Generated Intra.
    pub picture_type: u8,
    /// Loop deblocking hint flag.
    pub deblocking: bool,
    /// Initial picture quantizer (`1..=31`).
    pub quantizer: u8,
    /// Bit offset immediately following the picture header where macroblock data begins.
    pub header_bits: usize,
}

/// Decoded YUV420p picture from FLV1.
#[derive(Clone, Debug)]
pub struct Flv1Picture {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data
            .len()
            .saturating_mul(8)
            .saturating_sub(self.bit_pos)
    }

    fn read_bit(&mut self) -> R<u32> {
        let byte_idx = self.bit_pos >> 3;
        if byte_idx >= self.data.len() {
            return Err("Unexpected end of FLV1 bitstream".into());
        }
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok(u32::from((self.data[byte_idx] >> shift) & 1))
    }

    fn read_bits(&mut self, count: usize) -> R<u32> {
        if count == 0 {
            return Ok(0);
        }
        if count > 32 || count > self.remaining() {
            return Err("Unexpected end of FLV1 bitstream".into());
        }
        let mut out = 0u32;
        for _ in 0..count {
            out = (out << 1) | self.read_bit()?;
        }
        Ok(out)
    }

    fn skip_bits(&mut self, count: usize) -> R<()> {
        if count > self.remaining() {
            return Err("Unexpected end of FLV1 bitstream".into());
        }
        self.bit_pos += count;
        Ok(())
    }
}

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits_in_cur: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits_in_cur: 0,
        }
    }

    fn write_bits(&mut self, val: u32, count: usize) {
        for i in (0..count).rev() {
            let bit = ((val >> i) & 1) as u8;
            self.cur = (self.cur << 1) | bit;
            self.bits_in_cur += 1;
            if self.bits_in_cur == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits_in_cur = 0;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits_in_cur > 0 {
            self.cur <<= 8 - self.bits_in_cur;
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

/// Parse a Sorenson Spark (FLV1) picture header from raw FLV1 bitstream bytes
/// (i.e., after stripping the 1-byte FLV VideoTagHeader).
pub fn parse_flv1_header(payload: &[u8]) -> R<Flv1Header> {
    let mut br = BitReader::new(payload);
    let psc = br.read_bits(17)?;
    if psc != 1 {
        return Err(format!(
            "Invalid FLV1 picture start code 0x{psc:05X} (expected 0x00001)"
        ));
    }
    let version = br.read_bits(5)? as u8;
    if version > 1 {
        return Err(format!("Unsupported FLV1 bitstream version {version}"));
    }
    let temporal_reference = br.read_bits(8)? as u8;
    let size_code = br.read_bits(3)?;
    let (width, height) = match size_code {
        0 => (br.read_bits(8)?, br.read_bits(8)?),
        1 => (br.read_bits(16)?, br.read_bits(16)?),
        2 => (352, 288),
        3 => (176, 144),
        4 => (128, 96),
        5 => (320, 240),
        6 => (160, 120),
        _ => return Err("Reserved FLV1 picture size code 7".into()),
    };
    if width == 0 || height == 0 {
        return Err(format!(
            "FLV1 picture header specifies invalid zero dimensions {width}x{height}"
        ));
    }
    let picture_type = br.read_bits(2)? as u8;
    let deblocking = br.read_bit()? != 0;
    let quantizer = br.read_bits(5)? as u8;
    if quantizer == 0 {
        return Err("FLV1 picture header specifies invalid quantizer 0".into());
    }
    while br.read_bit()? == 1 {
        br.skip_bits(8)?;
    }
    Ok(Flv1Header {
        version,
        temporal_reference,
        width,
        height,
        picture_type,
        deblocking,
        quantizer,
        header_bits: br.bit_pos,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MbType {
    Inter,
    InterQ,
    Inter4V,
    Intra,
    IntraQ,
    Stuffing,
}

/// ITU-T H.263 Table 7: MCBPC for I-pictures.
const MCBPC_INTRA: &[(u16, u8, MbType, u8)] = &[
    (0b1, 1, MbType::Intra, 0),
    (0b001, 3, MbType::Intra, 1),
    (0b010, 3, MbType::Intra, 2),
    (0b011, 3, MbType::Intra, 3),
    (0b0001, 4, MbType::IntraQ, 0),
    (0b000001, 6, MbType::IntraQ, 1),
    (0b000010, 6, MbType::IntraQ, 2),
    (0b000011, 6, MbType::IntraQ, 3),
    (0b000000001, 9, MbType::Stuffing, 0),
];

/// ITU-T H.263 Table 8: MCBPC for P-pictures.
const MCBPC_INTER: &[(u16, u8, MbType, u8)] = &[
    (0b1, 1, MbType::Inter, 0),
    (0b0011, 4, MbType::Inter, 1),
    (0b0010, 4, MbType::Inter, 2),
    (0b000101, 6, MbType::Inter, 3),
    (0b011, 3, MbType::InterQ, 0),
    (0b0000111, 7, MbType::InterQ, 1),
    (0b0000110, 7, MbType::InterQ, 2),
    (0b000000101, 9, MbType::InterQ, 3),
    (0b010, 3, MbType::Inter4V, 0),
    (0b0000101, 7, MbType::Inter4V, 1),
    (0b0000100, 7, MbType::Inter4V, 2),
    (0b000000100, 9, MbType::Inter4V, 3),
    (0b00011, 5, MbType::Intra, 0),
    (0b00000100, 8, MbType::Intra, 1),
    (0b00000101, 8, MbType::Intra, 2),
    (0b000100, 6, MbType::Intra, 3),
    (0b0000011, 7, MbType::IntraQ, 0),
    (0b000000110, 9, MbType::IntraQ, 1),
    (0b000000111, 9, MbType::IntraQ, 2),
    (0b000000011, 9, MbType::IntraQ, 3),
    (0b000000001, 9, MbType::Stuffing, 0),
];

/// ITU-T H.263 Table 12: CBPY (INTRA bit pattern; INTER inverts the 4 bits).
const CBPY_TABLE: &[(u16, u8, u8)] = &[
    (0b0011, 4, 0b0000),
    (0b00101, 5, 0b0001),
    (0b00100, 5, 0b0010),
    (0b1001, 4, 0b0011),
    (0b00011, 5, 0b0100),
    (0b0111, 4, 0b0101),
    (0b000010, 6, 0b0110),
    (0b1011, 4, 0b0111),
    (0b00010, 5, 0b1000),
    (0b000011, 6, 0b1001),
    (0b0101, 4, 0b1010),
    (0b1010, 4, 0b1011),
    (0b0100, 4, 0b1100),
    (0b1000, 4, 0b1101),
    (0b0110, 4, 0b1110),
    (0b11, 2, 0b1111),
];

/// ITU-T H.263 Table 14: MVD magnitude prefixes (without trailing sign bit for 1..=31).
/// Index is magnitude in half-pel units (`0..=32`). Entry `0` and entry `32` have no extra sign bit.
const MVD_TABLE: &[(u16, u8)] = &[
    (0b1, 1),              // 0
    (0b01, 2),             // ±1 (±0.5)
    (0b001, 3),            // ±2 (±1.0)
    (0b0001, 4),           // ±3 (±1.5)
    (0b000011, 6),         // ±4 (±2.0)
    (0b0000101, 7),        // ±5 (±2.5)
    (0b0000100, 7),        // ±6 (±3.0)
    (0b0000011, 7),        // ±7 (±3.5)
    (0b000001011, 9),      // ±8 (±4.0)
    (0b000001010, 9),      // ±9 (±4.5)
    (0b000001001, 9),      // ±10 (±5.0)
    (0b0000010001, 10),    // ±11 (±5.5)
    (0b0000010000, 10),    // ±12 (±6.0)
    (0b0000001111, 10),    // ±13 (±6.5)
    (0b0000001110, 10),    // ±14 (±7.0)
    (0b0000001101, 10),    // ±15 (±7.5)
    (0b0000001100, 10),    // ±16 (±8.0)
    (0b0000001011, 10),    // ±17 (±8.5)
    (0b0000001010, 10),    // ±18 (±9.0)
    (0b0000001001, 10),    // ±19 (±9.5)
    (0b0000001000, 10),    // ±20 (±10.0)
    (0b0000000111, 10),    // ±21 (±10.5)
    (0b0000000110, 10),    // ±22 (±11.0)
    (0b0000000101, 10),    // ±23 (±11.5)
    (0b0000000100, 10),    // ±24 (±12.0)
    (0b00000000111, 11),   // ±25 (±12.5)
    (0b00000000110, 11),   // ±26 (±13.0)
    (0b00000000101, 11),   // ±27 (±13.5)
    (0b00000000100, 11),   // ±28 (±14.0)
    (0b00000000011, 11),   // ±29 (±14.5)
    (0b00000000010, 11),   // ±30 (±15.0)
    (0b000000000011, 12),  // ±31 (±15.5)
    (0b0000000000101, 13), // -32 / +32 (±16.0, self-inverse mod 64)
];

/// ITU-T H.263 Table 16: TCOEF VLC prefixes `(code, bits, last, run, level)` without trailing sign bit.
const TCOEF_TABLE: &[(u16, u8, bool, u8, i16)] = &[
    // LAST = 0 (58 entries)
    (0b10, 2, false, 0, 1),
    (0b1111, 4, false, 0, 2),
    (0b010101, 6, false, 0, 3),
    (0b0010111, 7, false, 0, 4),
    (0b00011111, 8, false, 0, 5),
    (0b000100101, 9, false, 0, 6),
    (0b000100100, 9, false, 0, 7),
    (0b0000100001, 10, false, 0, 8),
    (0b0000100000, 10, false, 0, 9),
    (0b00000000111, 11, false, 0, 10),
    (0b00000000110, 11, false, 0, 11),
    (0b00000100000, 11, false, 0, 12),
    (0b110, 3, false, 1, 1),
    (0b010100, 6, false, 1, 2),
    (0b00011110, 8, false, 1, 3),
    (0b0000001111, 10, false, 1, 4),
    (0b00000100001, 11, false, 1, 5),
    (0b000001010000, 12, false, 1, 6),
    (0b1110, 4, false, 2, 1),
    (0b00011101, 8, false, 2, 2),
    (0b0000001110, 10, false, 2, 3),
    (0b000001010001, 12, false, 2, 4),
    (0b01101, 5, false, 3, 1),
    (0b000100011, 9, false, 3, 2),
    (0b0000001101, 10, false, 3, 3),
    (0b01100, 5, false, 4, 1),
    (0b000100010, 9, false, 4, 2),
    (0b000001010010, 12, false, 4, 3),
    (0b01011, 5, false, 5, 1),
    (0b0000001100, 10, false, 5, 2),
    (0b000001010011, 12, false, 5, 3),
    (0b010011, 6, false, 6, 1),
    (0b0000001011, 10, false, 6, 2),
    (0b000001010100, 12, false, 6, 3),
    (0b010010, 6, false, 7, 1),
    (0b0000001010, 10, false, 7, 2),
    (0b010001, 6, false, 8, 1),
    (0b0000001001, 10, false, 8, 2),
    (0b010000, 6, false, 9, 1),
    (0b0000001000, 10, false, 9, 2),
    (0b0010110, 7, false, 10, 1),
    (0b000001010101, 12, false, 10, 2),
    (0b0010101, 7, false, 11, 1),
    (0b0010100, 7, false, 12, 1),
    (0b00011100, 8, false, 13, 1),
    (0b00011011, 8, false, 14, 1),
    (0b000100001, 9, false, 15, 1),
    (0b000100000, 9, false, 16, 1),
    (0b000011111, 9, false, 17, 1),
    (0b000011110, 9, false, 18, 1),
    (0b000011101, 9, false, 19, 1),
    (0b000011100, 9, false, 20, 1),
    (0b000011011, 9, false, 21, 1),
    (0b000011010, 9, false, 22, 1),
    (0b00000100010, 11, false, 23, 1),
    (0b00000100011, 11, false, 24, 1),
    (0b000001010110, 12, false, 25, 1),
    (0b000001010111, 12, false, 26, 1),
    // LAST = 1 (44 entries)
    (0b0111, 4, true, 0, 1),
    (0b000011001, 9, true, 0, 2),
    (0b00000000101, 11, true, 0, 3),
    (0b001111, 6, true, 1, 1),
    (0b00000000100, 11, true, 1, 2),
    (0b001110, 6, true, 2, 1),
    (0b001101, 6, true, 3, 1),
    (0b001100, 6, true, 4, 1),
    (0b0010011, 7, true, 5, 1),
    (0b0010010, 7, true, 6, 1),
    (0b0010001, 7, true, 7, 1),
    (0b0010000, 7, true, 8, 1),
    (0b00011010, 8, true, 9, 1),
    (0b00011001, 8, true, 10, 1),
    (0b00011000, 8, true, 11, 1),
    (0b00010111, 8, true, 12, 1),
    (0b00010110, 8, true, 13, 1),
    (0b00010101, 8, true, 14, 1),
    (0b00010100, 8, true, 15, 1),
    (0b00010011, 8, true, 16, 1),
    (0b000011000, 9, true, 17, 1),
    (0b000010111, 9, true, 18, 1),
    (0b000010110, 9, true, 19, 1),
    (0b000010101, 9, true, 20, 1),
    (0b000010100, 9, true, 21, 1),
    (0b000010011, 9, true, 22, 1),
    (0b000010010, 9, true, 23, 1),
    (0b000010001, 9, true, 24, 1),
    (0b00000100100, 11, true, 25, 1),
    (0b00000100101, 11, true, 26, 1),
    (0b00000100110, 11, true, 27, 1),
    (0b00000100111, 11, true, 28, 1),
    (0b000001011000, 12, true, 29, 1),
    (0b000001011001, 12, true, 30, 1),
    (0b000001011010, 12, true, 31, 1),
    (0b000001011011, 12, true, 32, 1),
    (0b000001011100, 12, true, 33, 1),
    (0b000001011101, 12, true, 34, 1),
    (0b000001011110, 12, true, 35, 1),
    (0b000001011111, 12, true, 36, 1),
    (0b0000000111, 10, true, 37, 1),
    (0b0000000110, 10, true, 38, 1),
    (0b0000000101, 10, true, 39, 1),
    (0b0000000100, 10, true, 40, 1),
];

const TCOEF_ESCAPE_CODE: u16 = 0b0000011;
const TCOEF_ESCAPE_BITS: u8 = 7;

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const DQUANT_DELTA: [i32; 4] = [-1, -2, 1, 2];

/// H.263 Table 15 chroma MV rounding table for 4-MV macroblocks.
const CHROMA_4MV_ROUND: [i32; 16] = [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2];

fn read_mcbpc(br: &mut BitReader<'_>, intra_pic: bool) -> R<(MbType, u8)> {
    let table = if intra_pic { MCBPC_INTRA } else { MCBPC_INTER };
    for _ in 0..64 {
        let mut code = 0u16;
        let mut found = None;
        for len in 1..=9u8 {
            code = (code << 1) | (br.read_bit()? as u16);
            if let Some(&(_, _, mb_type, cbpc)) =
                table.iter().find(|&&(c, b, _, _)| b == len && c == code)
            {
                found = Some((mb_type, cbpc));
                break;
            }
        }
        match found {
            Some((MbType::Stuffing, _)) => continue,
            Some(v) => return Ok(v),
            None => return Err("Invalid FLV1 MCBPC codeword".into()),
        }
    }
    Err("Excessive FLV1 MCBPC stuffing".into())
}

fn read_cbpy(br: &mut BitReader<'_>, is_intra: bool) -> R<u8> {
    let mut code = 0u16;
    for len in 1..=6u8 {
        code = (code << 1) | (br.read_bit()? as u16);
        if let Some(&(_, _, pat)) = CBPY_TABLE.iter().find(|&&(c, b, _)| b == len && c == code) {
            return Ok(if is_intra { pat } else { pat ^ 0x0F });
        }
    }
    Err("Invalid FLV1 CBPY codeword".into())
}

fn read_mvd(br: &mut BitReader<'_>) -> R<i32> {
    let mut code = 0u16;
    for len in 1..=13u8 {
        code = (code << 1) | (br.read_bit()? as u16);
        for (mag, &(c, b)) in MVD_TABLE.iter().enumerate() {
            if b == len && c == code {
                if mag == 0 {
                    return Ok(0);
                }
                if mag == 32 {
                    return Ok(-32);
                }
                let sign = br.read_bit()?;
                return Ok(if sign == 0 { mag as i32 } else { -(mag as i32) });
            }
        }
    }
    Err("Invalid FLV1 MVD codeword".into())
}

fn sign_extend(val: u32, bits: usize) -> i32 {
    let shift = 32 - bits;
    ((val << shift) as i32) >> shift
}

fn read_tcoef(br: &mut BitReader<'_>, version: u8) -> R<(bool, usize, i32)> {
    let mut code = 0u16;
    for len in 1..=12u8 {
        code = (code << 1) | (br.read_bit()? as u16);
        if len == TCOEF_ESCAPE_BITS && code == TCOEF_ESCAPE_CODE {
            if version == 1 {
                let is11bit = br.read_bit()? != 0;
                let last = br.read_bit()? != 0;
                let run = br.read_bits(6)? as usize;
                let level = if is11bit {
                    sign_extend(br.read_bits(11)?, 11)
                } else {
                    sign_extend(br.read_bits(7)?, 7)
                };
                return Ok((last, run, level));
            }
            let last = br.read_bit()? != 0;
            let run = br.read_bits(6)? as usize;
            let level = sign_extend(br.read_bits(8)?, 8);
            return Ok((last, run, level));
        }
        if let Some(&(_, _, last, run, level)) = TCOEF_TABLE
            .iter()
            .find(|&&(c, b, _, _, _)| b == len && c == code)
        {
            let sign = br.read_bit()?;
            let signed = if sign == 0 {
                i32::from(level)
            } else {
                -i32::from(level)
            };
            return Ok((last, usize::from(run), signed));
        }
    }
    Err("Invalid FLV1 TCOEF codeword".into())
}

fn dequant_h263(level: i32, q: i32) -> i32 {
    if level == 0 {
        return 0;
    }
    let abs_l = level.abs();
    let mag = if q & 1 == 1 {
        q * (2 * abs_l + 1)
    } else {
        q * (2 * abs_l + 1) - 1
    };
    let val = if level < 0 { -mag } else { mag };
    val.clamp(-2048, 2047)
}

fn median3(a: i32, b: i32, c: i32) -> i32 {
    if a > b {
        if b > c {
            b
        } else if a > c {
            c
        } else {
            a
        }
    } else if a > c {
        a
    } else if b > c {
        c
    } else {
        b
    }
}

fn wrap_h263_mv(mv: i32) -> i32 {
    if mv < -32 {
        mv + 64
    } else if mv > 31 {
        mv - 64
    } else {
        mv
    }
}

fn chroma_mv_single(mv: i32) -> i32 {
    let sign = if mv < 0 { -1 } else { 1 };
    let a = mv.abs();
    let mag = ((a >> 2) << 1) + i32::from((a & 3) != 0);
    sign * mag
}

fn chroma_mv_4mv(mvs: [i32; 4]) -> i32 {
    let sum: i32 = mvs.iter().sum();
    let sign = if sum < 0 { -1 } else { 1 };
    let a = sum.abs();
    let mag = (a / 16) * 2 + CHROMA_4MV_ROUND[(a % 16) as usize];
    sign * mag
}

/// Exact IEEE-1180 2-D 8x8 separable IDCT (pure Rust, zero external crates).
fn idct_8x8(block: &[i32; 64]) -> [i32; 64] {
    use std::f64::consts::PI;
    // Fast path for DC-only blocks (very common in FLV1).
    if block[1..].iter().all(|&c| c == 0) {
        let v = (block[0] + 4) >> 3;
        return [v; 64];
    }
    let mut cos_tab = [[0.0f64; 8]; 8];
    for u in 0..8 {
        let cu = if u == 0 {
            0.5 * std::f64::consts::FRAC_1_SQRT_2
        } else {
            0.5
        };
        for x in 0..8 {
            cos_tab[u][x] = cu * (((2 * x + 1) as f64) * (u as f64) * PI / 16.0).cos();
        }
    }
    let mut tmp = [0.0f64; 64];
    for row in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                let c = block[row * 8 + u];
                if c != 0 {
                    sum += f64::from(c) * cos_tab[u][x];
                }
            }
            tmp[row * 8 + x] = sum;
        }
    }
    let mut out = [0i32; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                sum += tmp[v * 8 + x] * cos_tab[v][y];
            }
            out[y * 8 + x] = sum.round() as i32;
        }
    }
    out
}

fn mc_block_8x8(
    ref_plane: &[u8],
    stride: usize,
    plane_h: usize,
    dst: &mut [u8],
    bx: usize,
    by: usize,
    mvx: i32,
    mvy: i32,
) {
    let sx = (bx as i32) + (mvx >> 1);
    let sy = (by as i32) + (mvy >> 1);
    let hx = (mvx & 1) != 0;
    let hy = (mvy & 1) != 0;
    let max_x = (stride as i32) - 1;
    let max_y = (plane_h as i32) - 1;
    let sample = |x: i32, y: i32| -> i32 {
        let cx = x.clamp(0, max_x) as usize;
        let cy = y.clamp(0, max_y) as usize;
        i32::from(ref_plane[cy * stride + cx])
    };
    for row in 0..8 {
        let y0 = sy + row as i32;
        let dst_row = (by + row) * stride + bx;
        for col in 0..8 {
            let x0 = sx + col as i32;
            let p = match (hx, hy) {
                (false, false) => sample(x0, y0),
                (true, false) => (sample(x0, y0) + sample(x0 + 1, y0) + 1) >> 1,
                (false, true) => (sample(x0, y0) + sample(x0, y0 + 1) + 1) >> 1,
                (true, true) => {
                    (sample(x0, y0)
                        + sample(x0 + 1, y0)
                        + sample(x0, y0 + 1)
                        + sample(x0 + 1, y0 + 1)
                        + 2)
                        >> 2
                }
            };
            dst[dst_row + col] = p as u8;
        }
    }
}

/// Stateful pure-Rust Sorenson Spark (FLV1) video decoder.
pub struct Flv1Decoder {
    ref_w: usize,
    ref_h: usize,
    ref_y: Vec<u8>,
    ref_u: Vec<u8>,
    ref_v: Vec<u8>,
}

impl Default for Flv1Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Flv1Decoder {
    pub fn new() -> Self {
        Self {
            ref_w: 0,
            ref_h: 0,
            ref_y: Vec::new(),
            ref_u: Vec::new(),
            ref_v: Vec::new(),
        }
    }

    /// Decode one FLV1 frame payload (without the 1-byte FLV VideoTagHeader) into YUV420p.
    pub fn decode_frame(&mut self, payload: &[u8]) -> R<Flv1Picture> {
        let hdr = parse_flv1_header(payload)?;
        let w = hdr.width as usize;
        let h = hdr.height as usize;
        let mb_w = w.div_ceil(16);
        let mb_h = h.div_ceil(16);
        let y_stride = mb_w * 16;
        let y_height = mb_h * 16;
        let uv_stride = mb_w * 8;
        let uv_height = mb_h * 8;

        let is_intra_pic = hdr.picture_type == 0 || hdr.picture_type == 3;
        if self.ref_w != y_stride || self.ref_h != y_height {
            self.ref_w = y_stride;
            self.ref_h = y_height;
            self.ref_y = vec![128u8; y_stride * y_height];
            self.ref_u = vec![128u8; uv_stride * uv_height];
            self.ref_v = vec![128u8; uv_stride * uv_height];
        }

        let mut cur_y = vec![128u8; y_stride * y_height];
        let mut cur_u = vec![128u8; uv_stride * uv_height];
        let mut cur_v = vec![128u8; uv_stride * uv_height];

        // 8x8 luma-block motion vector grid (2*mb_w by 2*mb_h) for H.263 median prediction.
        let b_w = mb_w * 2;
        let b_h = mb_h * 2;
        let mut mv_grid: Vec<(i32, i32)> = vec![(0, 0); b_w * b_h];

        let mut br = BitReader::new(payload);
        br.skip_bits(hdr.header_bits)?;
        let mut quant = i32::from(hdr.quantizer);

        let pred_mv_1 = |grid: &[(i32, i32)], mb_x: usize, mb_y: usize| -> (i32, i32) {
            let bx = mb_x * 2;
            let by = mb_y * 2;
            let mv1 = if mb_x > 0 {
                grid[by * b_w + (bx - 1)]
            } else {
                (0, 0)
            };
            if mb_y == 0 {
                return mv1;
            }
            let mv2 = grid[(by - 1) * b_w + bx];
            let mv3 = if mb_x + 1 < mb_w {
                grid[(by - 1) * b_w + (bx + 2)]
            } else {
                (0, 0)
            };
            (median3(mv1.0, mv2.0, mv3.0), median3(mv1.1, mv2.1, mv3.1))
        };

        let pred_mv_4 = |grid: &[(i32, i32)], mb_x: usize, mb_y: usize, blk: usize| -> (i32, i32) {
            let bx = mb_x * 2 + (blk & 1);
            let by = mb_y * 2 + (blk >> 1);
            match blk {
                0 => {
                    let mv1 = if mb_x > 0 {
                        grid[by * b_w + (bx - 1)]
                    } else {
                        (0, 0)
                    };
                    if mb_y == 0 {
                        return mv1;
                    }
                    let mv2 = grid[(by - 1) * b_w + bx];
                    let mv3 = if mb_x + 1 < mb_w {
                        grid[(by - 1) * b_w + (bx + 2)]
                    } else {
                        (0, 0)
                    };
                    (median3(mv1.0, mv2.0, mv3.0), median3(mv1.1, mv2.1, mv3.1))
                }
                1 => {
                    let mv1 = grid[by * b_w + (bx - 1)];
                    if mb_y == 0 {
                        return mv1;
                    }
                    let mv2 = grid[(by - 1) * b_w + bx];
                    let mv3 = if mb_x + 1 < mb_w {
                        grid[(by - 1) * b_w + (bx + 1)]
                    } else {
                        (0, 0)
                    };
                    (median3(mv1.0, mv2.0, mv3.0), median3(mv1.1, mv2.1, mv3.1))
                }
                2 => {
                    let mv1 = if mb_x > 0 {
                        grid[by * b_w + (bx - 1)]
                    } else {
                        (0, 0)
                    };
                    let mv2 = grid[(by - 1) * b_w + bx];
                    let mv3 = grid[(by - 1) * b_w + (bx + 1)];
                    (median3(mv1.0, mv2.0, mv3.0), median3(mv1.1, mv2.1, mv3.1))
                }
                _ => {
                    let mv1 = grid[by * b_w + (bx - 1)];
                    let mv2 = grid[(by - 1) * b_w + (bx - 1)];
                    let mv3 = grid[(by - 1) * b_w + bx];
                    (median3(mv1.0, mv2.0, mv3.0), median3(mv1.1, mv2.1, mv3.1))
                }
            }
        };

        for mb_y in 0..mb_h {
            for mb_x in 0..mb_w {
                let y_ox = mb_x * 16;
                let y_oy = mb_y * 16;
                let uv_ox = mb_x * 8;
                let uv_oy = mb_y * 8;

                // Some encoders omit trailing skipped macroblocks at end of P-frames.
                if !is_intra_pic && br.remaining() == 0 {
                    for b in 0..4 {
                        mc_block_8x8(
                            &self.ref_y,
                            y_stride,
                            y_height,
                            &mut cur_y,
                            y_ox + (b & 1) * 8,
                            y_oy + (b >> 1) * 8,
                            0,
                            0,
                        );
                    }
                    mc_block_8x8(
                        &self.ref_u,
                        uv_stride,
                        uv_height,
                        &mut cur_u,
                        uv_ox,
                        uv_oy,
                        0,
                        0,
                    );
                    mc_block_8x8(
                        &self.ref_v,
                        uv_stride,
                        uv_height,
                        &mut cur_v,
                        uv_ox,
                        uv_oy,
                        0,
                        0,
                    );
                    continue;
                }

                if !is_intra_pic {
                    let not_coded = br.read_bit()? != 0;
                    if not_coded {
                        for b in 0..4 {
                            mc_block_8x8(
                                &self.ref_y,
                                y_stride,
                                y_height,
                                &mut cur_y,
                                y_ox + (b & 1) * 8,
                                y_oy + (b >> 1) * 8,
                                0,
                                0,
                            );
                        }
                        mc_block_8x8(
                            &self.ref_u,
                            uv_stride,
                            uv_height,
                            &mut cur_u,
                            uv_ox,
                            uv_oy,
                            0,
                            0,
                        );
                        mc_block_8x8(
                            &self.ref_v,
                            uv_stride,
                            uv_height,
                            &mut cur_v,
                            uv_ox,
                            uv_oy,
                            0,
                            0,
                        );
                        continue;
                    }
                }

                let (mb_type, cbpc) = read_mcbpc(&mut br, is_intra_pic)?;
                let is_intra_mb = matches!(mb_type, MbType::Intra | MbType::IntraQ);
                let cbpy = read_cbpy(&mut br, is_intra_mb)?;
                if matches!(mb_type, MbType::IntraQ | MbType::InterQ) {
                    let dq_idx = br.read_bits(2)? as usize;
                    quant = (quant + DQUANT_DELTA[dq_idx]).clamp(1, 31);
                }

                if !is_intra_mb {
                    let mut blk_mvs = [(0i32, 0i32); 4];
                    let chroma_mv;
                    if mb_type == MbType::Inter4V {
                        for b in 0..4 {
                            let (px, py) = pred_mv_4(&mv_grid, mb_x, mb_y, b);
                            let dx = read_mvd(&mut br)?;
                            let dy = read_mvd(&mut br)?;
                            let mx = wrap_h263_mv(px + dx);
                            let my = wrap_h263_mv(py + dy);
                            blk_mvs[b] = (mx, my);
                            mv_grid[(mb_y * 2 + (b >> 1)) * b_w + (mb_x * 2 + (b & 1))] = (mx, my);
                        }
                        chroma_mv = (
                            chroma_mv_4mv([blk_mvs[0].0, blk_mvs[1].0, blk_mvs[2].0, blk_mvs[3].0]),
                            chroma_mv_4mv([blk_mvs[0].1, blk_mvs[1].1, blk_mvs[2].1, blk_mvs[3].1]),
                        );
                    } else {
                        let (px, py) = pred_mv_1(&mv_grid, mb_x, mb_y);
                        let dx = read_mvd(&mut br)?;
                        let dy = read_mvd(&mut br)?;
                        let mx = wrap_h263_mv(px + dx);
                        let my = wrap_h263_mv(py + dy);
                        blk_mvs = [(mx, my); 4];
                        for b in 0..4 {
                            mv_grid[(mb_y * 2 + (b >> 1)) * b_w + (mb_x * 2 + (b & 1))] = (mx, my);
                        }
                        chroma_mv = (chroma_mv_single(mx), chroma_mv_single(my));
                    }

                    // Motion-compensate 4 luma 8x8 blocks and 2 chroma 8x8 blocks.
                    for b in 0..4 {
                        mc_block_8x8(
                            &self.ref_y,
                            y_stride,
                            y_height,
                            &mut cur_y,
                            y_ox + (b & 1) * 8,
                            y_oy + (b >> 1) * 8,
                            blk_mvs[b].0,
                            blk_mvs[b].1,
                        );
                    }
                    mc_block_8x8(
                        &self.ref_u,
                        uv_stride,
                        uv_height,
                        &mut cur_u,
                        uv_ox,
                        uv_oy,
                        chroma_mv.0,
                        chroma_mv.1,
                    );
                    mc_block_8x8(
                        &self.ref_v,
                        uv_stride,
                        uv_height,
                        &mut cur_v,
                        uv_ox,
                        uv_oy,
                        chroma_mv.0,
                        chroma_mv.1,
                    );
                }

                // 6-bit CBP mask: bits 5..2 = Y0..Y3, bit 1 = Cb (block 4), bit 0 = Cr (block 5).
                let cbp = (cbpy << 2) | (cbpc & 0x03);

                for blk_idx in 0..6usize {
                    let coded = ((cbp >> (5 - blk_idx)) & 1) != 0;
                    if !is_intra_mb && !coded {
                        continue;
                    }
                    let mut coeffs = [0i32; 64];
                    let mut scan_pos = 0usize;
                    if is_intra_mb {
                        let raw_dc = br.read_bits(8)? as i32;
                        let dc = if raw_dc == 255 { 128 } else { raw_dc };
                        coeffs[0] = dc * 8;
                        scan_pos = 1;
                    }
                    if coded {
                        loop {
                            let (last, run, level) = read_tcoef(&mut br, hdr.version)?;
                            scan_pos += run;
                            if scan_pos >= 64 {
                                return Err(format!(
                                    "FLV1 TCOEF zigzag index overflow ({scan_pos} >= 64)"
                                ));
                            }
                            coeffs[ZIGZAG[scan_pos]] = dequant_h263(level, quant);
                            scan_pos += 1;
                            if last {
                                break;
                            }
                        }
                    }
                    let spatial = idct_8x8(&coeffs);
                    let (dst, stride, ox, oy) = match blk_idx {
                        0 => (&mut cur_y, y_stride, y_ox, y_oy),
                        1 => (&mut cur_y, y_stride, y_ox + 8, y_oy),
                        2 => (&mut cur_y, y_stride, y_ox, y_oy + 8),
                        3 => (&mut cur_y, y_stride, y_ox + 8, y_oy + 8),
                        4 => (&mut cur_u, uv_stride, uv_ox, uv_oy),
                        _ => (&mut cur_v, uv_stride, uv_ox, uv_oy),
                    };
                    for row in 0..8 {
                        let base = (oy + row) * stride + ox;
                        for col in 0..8 {
                            let v = if is_intra_mb {
                                spatial[row * 8 + col]
                            } else {
                                i32::from(dst[base + col]) + spatial[row * 8 + col]
                            };
                            dst[base + col] = v.clamp(0, 255) as u8;
                        }
                    }
                }
            }
        }

        // Update reference frame for I-frames and standard P-frames (not disposable P-frames).
        if hdr.picture_type != 2 {
            self.ref_y.copy_from_slice(&cur_y);
            self.ref_u.copy_from_slice(&cur_u);
            self.ref_v.copy_from_slice(&cur_v);
        }

        // Crop padded macroblock buffers to even YUV420p output dimensions.
        let out_w = (w + (w & 1)).min(y_stride);
        let out_h = (h + (h & 1)).min(y_height);
        let out_uv_w = out_w / 2;
        let out_uv_h = out_h / 2;
        let mut out_y = Vec::with_capacity(out_w * out_h);
        for row in 0..out_h {
            let src_row = row.min(h - 1);
            let start = src_row * y_stride;
            out_y.extend_from_slice(&cur_y[start..start + w]);
            if out_w > w {
                out_y.push(cur_y[start + w - 1]);
            }
        }
        let mut out_u = Vec::with_capacity(out_uv_w * out_uv_h);
        let mut out_v = Vec::with_capacity(out_uv_w * out_uv_h);
        let src_uv_w = w.div_ceil(2);
        let src_uv_h = h.div_ceil(2);
        for row in 0..out_uv_h {
            let src_row = row.min(src_uv_h - 1);
            let start = src_row * uv_stride;
            out_u.extend_from_slice(&cur_u[start..start + src_uv_w.min(out_uv_w)]);
            out_v.extend_from_slice(&cur_v[start..start + src_uv_w.min(out_uv_w)]);
        }

        Ok(Flv1Picture {
            width: out_w,
            height: out_h,
            y: out_y,
            u: out_u,
            v: out_v,
        })
    }
}

fn write_flv1_header(
    bw: &mut BitWriter,
    version: u8,
    temporal_ref: u8,
    width: usize,
    height: usize,
    picture_type: u8,
    quantizer: u8,
) {
    bw.write_bits(1, 17); // PictureStartCode
    bw.write_bits(u32::from(version & 0x1F), 5);
    bw.write_bits(u32::from(temporal_ref), 8);
    match (width, height) {
        (352, 288) => bw.write_bits(2, 3),
        (176, 144) => bw.write_bits(3, 3),
        (128, 96) => bw.write_bits(4, 3),
        (320, 240) => bw.write_bits(5, 3),
        (160, 120) => bw.write_bits(6, 3),
        (w, h) if w <= 255 && h <= 255 => {
            bw.write_bits(0, 3);
            bw.write_bits(w as u32, 8);
            bw.write_bits(h as u32, 8);
        }
        (w, h) => {
            bw.write_bits(1, 3);
            bw.write_bits(w as u32, 16);
            bw.write_bits(h as u32, 16);
        }
    }
    bw.write_bits(u32::from(picture_type & 3), 2);
    bw.write_bits(0, 1); // deblocking_flag
    bw.write_bits(u32::from(quantizer.clamp(1, 31)), 5);
    bw.write_bits(0, 1); // extra_information_flag = 0
}

/// Encode a valid Sorenson Spark (FLV1) Intra frame from YUV420p (DC-per-8x8-block).
/// Produces a 100% standards-compliant FLV1 bitstream (version 0 or 1) suitable
/// for deterministic testing and round-trip verification.
pub fn encode_flv1_intra_frame(
    width: usize,
    height: usize,
    y: &[u8],
    u: &[u8],
    v: &[u8],
    version: u8,
    temporal_ref: u8,
    quantizer: u8,
) -> Vec<u8> {
    let mut bw = BitWriter::new();
    write_flv1_header(&mut bw, version, temporal_ref, width, height, 0, quantizer);
    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let uv_w = width.div_ceil(2);
    let uv_h = height.div_ceil(2);
    let block_dc = |plane: &[u8], stride: usize, max_h: usize, ox: usize, oy: usize| -> u32 {
        let mut sum = 0u32;
        for row in 0..8 {
            let py = (oy + row).min(max_h - 1);
            for col in 0..8 {
                let px = (ox + col).min(stride - 1);
                sum += u32::from(plane[py * stride + px]);
            }
        }
        let mean = ((sum + 32) / 64).clamp(1, 254);
        if mean == 128 {
            255
        } else {
            mean
        }
    };
    for mb_y in 0..mb_h {
        for mb_x in 0..mb_w {
            // MCBPC Intra cbpc=00 -> "1" (1 bit)
            bw.write_bits(0b1, 1);
            // CBPY Intra 0000 -> "0011" (4 bits)
            bw.write_bits(0b0011, 4);
            // 4 luma 8x8 INTRADC + 2 chroma 8x8 INTRADC
            let y_ox = mb_x * 16;
            let y_oy = mb_y * 16;
            bw.write_bits(block_dc(y, width, height, y_ox, y_oy), 8);
            bw.write_bits(block_dc(y, width, height, y_ox + 8, y_oy), 8);
            bw.write_bits(block_dc(y, width, height, y_ox, y_oy + 8), 8);
            bw.write_bits(block_dc(y, width, height, y_ox + 8, y_oy + 8), 8);
            bw.write_bits(block_dc(u, uv_w, uv_h, mb_x * 8, mb_y * 8), 8);
            bw.write_bits(block_dc(v, uv_w, uv_h, mb_x * 8, mb_y * 8), 8);
        }
    }
    bw.finish()
}

/// Encode a valid Sorenson Spark (FLV1) Inter (P) frame with optional constant
/// half-pel motion vector `(mvx, mvy)` and optional uniform luma DC residual
/// encoded via TCOEF (exercising both Table 16 and FLV1 v0/v1 escape paths).
pub fn encode_flv1_inter_frame(
    width: usize,
    height: usize,
    version: u8,
    temporal_ref: u8,
    quantizer: u8,
    mvx: i32,
    mvy: i32,
    dc_level: i32,
) -> Vec<u8> {
    let mut bw = BitWriter::new();
    write_flv1_header(&mut bw, version, temporal_ref, width, height, 1, quantizer);
    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let write_mvd = |bw: &mut BitWriter, d: i32| {
        if d == 0 {
            bw.write_bits(1, 1);
            return;
        }
        let mag = d.unsigned_abs().min(32) as usize;
        let (code, bits) = MVD_TABLE[mag];
        bw.write_bits(u32::from(code), usize::from(bits));
        if mag < 32 {
            bw.write_bits(u32::from(d < 0), 1);
        }
    };
    let mut prev_mv = (0i32, 0i32);
    for mb_y in 0..mb_h {
        for mb_x in 0..mb_w {
            if mvx == 0 && mvy == 0 && dc_level == 0 {
                bw.write_bits(1, 1); // not_coded = 1 (skip MB)
                continue;
            }
            bw.write_bits(0, 1); // not_coded = 0
            bw.write_bits(0b1, 1); // MCBPC Inter cbpc=00
            if dc_level == 0 {
                // CBPY Inter 0000 -> Intra 1111 -> "11" (2 bits)
                bw.write_bits(0b11, 2);
            } else {
                // CBPY Inter 1111 -> Intra 0000 -> "0011" (4 bits)
                bw.write_bits(0b0011, 4);
            }
            let pred = if mb_y == 0 {
                if mb_x == 0 {
                    (0, 0)
                } else {
                    prev_mv
                }
            } else {
                (mvx, mvy)
            };
            let dx = wrap_h263_mv(mvx - pred.0);
            let dy = wrap_h263_mv(mvy - pred.1);
            write_mvd(&mut bw, dx);
            write_mvd(&mut bw, dy);
            prev_mv = (mvx, mvy);
            if dc_level != 0 {
                for _ in 0..4 {
                    // Use Table 16 when |dc_level| == 1, else escape coding.
                    if dc_level.abs() == 1 {
                        bw.write_bits(0b0111, 4); // LAST=1, RUN=0, |LEVEL|=1
                        bw.write_bits(u32::from(dc_level < 0), 1);
                    } else {
                        bw.write_bits(u32::from(TCOEF_ESCAPE_CODE), usize::from(TCOEF_ESCAPE_BITS));
                        if version == 1 {
                            let use11 = !(-64..=63).contains(&dc_level);
                            bw.write_bits(u32::from(use11), 1);
                            bw.write_bits(1, 1); // LAST = 1
                            bw.write_bits(0, 6); // RUN = 0
                            if use11 {
                                bw.write_bits((dc_level as u32) & 0x7FF, 11);
                            } else {
                                bw.write_bits((dc_level as u32) & 0x7F, 7);
                            }
                        } else {
                            bw.write_bits(1, 1); // LAST = 1
                            bw.write_bits(0, 6); // RUN = 0
                            bw.write_bits((dc_level as u32) & 0xFF, 8);
                        }
                    }
                }
            }
        }
    }
    bw.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h263_vlc_tables_are_prefix_free_and_kraft_valid() {
        fn check_prefix_free(codes: &[(u16, u8)], max_bits: u8) {
            let total_slots = 1usize << max_bits;
            let mut used = vec![false; total_slots];
            for &(c, b) in codes {
                let shift = max_bits - b;
                let base = (c as usize) << shift;
                for slot in base..base + (1usize << shift) {
                    assert!(
                        !used[slot],
                        "Prefix collision at code=0b{c:b} bits={b} slot={slot}"
                    );
                    used[slot] = true;
                }
            }
        }

        let intra: Vec<(u16, u8)> = MCBPC_INTRA.iter().map(|&(c, b, _, _)| (c, b)).collect();
        check_prefix_free(&intra, 9);

        let inter: Vec<(u16, u8)> = MCBPC_INTER.iter().map(|&(c, b, _, _)| (c, b)).collect();
        check_prefix_free(&inter, 9);

        let cbpy: Vec<(u16, u8)> = CBPY_TABLE.iter().map(|&(c, b, _)| (c, b)).collect();
        check_prefix_free(&cbpy, 6);

        check_prefix_free(MVD_TABLE, 13);

        let mut tcoef: Vec<(u16, u8)> = TCOEF_TABLE.iter().map(|&(c, b, _, _, _)| (c, b)).collect();
        tcoef.push((TCOEF_ESCAPE_CODE, TCOEF_ESCAPE_BITS));
        check_prefix_free(&tcoef, 12);
    }

    #[test]
    fn flv1_roundtrip_intra_and_inter_v0_and_v1() {
        let (w, h) = (64usize, 48usize);
        let mut y = vec![0u8; w * h];
        for row in 0..h {
            for col in 0..w {
                y[row * w + col] = if col < 32 { 64 } else { 192 };
            }
        }
        let u = vec![96u8; (w / 2) * (h / 2)];
        let v = vec![160u8; (w / 2) * (h / 2)];

        for version in [0u8, 1u8] {
            let mut dec = Flv1Decoder::new();
            let i_frame = encode_flv1_intra_frame(w, h, &y, &u, &v, version, 0, 8);
            let hdr = parse_flv1_header(&i_frame).expect("parse FLV1 header");
            assert_eq!((hdr.width, hdr.height), (64, 48));
            assert_eq!(hdr.version, version);
            assert_eq!(hdr.picture_type, 0);

            let pic0 = dec.decode_frame(&i_frame).expect("decode FLV1 I-frame");
            assert_eq!((pic0.width, pic0.height), (64, 48));
            assert!((i32::from(pic0.y[0]) - 64).abs() <= 2);
            assert!((i32::from(pic0.y[40]) - 192).abs() <= 2);
            assert!((i32::from(pic0.u[0]) - 96).abs() <= 2);
            assert!((i32::from(pic0.v[0]) - 160).abs() <= 2);

            // Inter P-frame with positive residual via TCOEF escape (level=4).
            let p_frame = encode_flv1_inter_frame(w, h, version, 1, 8, 0, 0, 4);
            let pic1 = dec.decode_frame(&p_frame).expect("decode FLV1 P-frame");
            assert_eq!((pic1.width, pic1.height), (64, 48));
            assert!(
                pic1.y[0] > pic0.y[0] + 4,
                "expected P-frame residual to brighten luma: {} -> {}",
                pic0.y[0],
                pic1.y[0]
            );

            // Skipped P-frame preserves exact reference pixels.
            let skip_frame = encode_flv1_inter_frame(w, h, version, 2, 8, 0, 0, 0);
            let pic2 = dec
                .decode_frame(&skip_frame)
                .expect("decode skipped FLV1 P-frame");
            assert_eq!(pic2.y, pic1.y);
            assert_eq!(pic2.u, pic1.u);
            assert_eq!(pic2.v, pic1.v);
        }
    }

    #[test]
    fn flv1_rejects_bad_picture_start_code() {
        let bad = [0x00u8, 0x00, 0x00, 0x00, 0x00, 0x00];
        let err = parse_flv1_header(&bad).unwrap_err();
        assert!(err.contains("start code"), "{err}");
    }
}
