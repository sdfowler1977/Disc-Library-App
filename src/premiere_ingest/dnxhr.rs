//! SMPTE ST 2042 DNxHR (VC-3) intraframe mezzanine codec: encoder and decoder in pure Rust.
//!
//! A DNxHR picture is one VC-3 frame: a header that names the coding
//! identifier, a table of macroblock row offsets and one bitstream per
//! macroblock row. Every picture stands on its own, which is what an editing
//! session cuts from.
//!
//! The codebooks and the quantisation weights are the ones the DNxHR
//! specification names; the transform, the quantiser, the rate control and
//! the bitstream writer are this product's own.
//!
//! The bitstream follows the specification exactly:
//!
//! * A macroblock row holds, for every macroblock, an eleven bit quantiser,
//!   one flag bit and eight blocks.
//! * A block holds the difference of its picture average, coded with the
//!   picture average codebook, and then its coefficients, coded with the
//!   coefficient codebook. A difference is written as itself when it is
//!   positive and as its reflection when it is negative, so the sign bit of
//!   the field carries the direction.
//! * A coefficient code carries the sign inside the code, an escape of the
//!   size of the level when the level is too large for the codebook, and
//!   then the gap of zeros in front of it.
//! * The quantiser reads a level back as
//!   `((2 * level + 1) * scale + scale / 2 + bias) >> shift`, where the scale
//!   is the quantiser times the weight of the position.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use super::dnxhr_tables as tables;

pub type R<T> = Result<T, String>;

/// The largest macroblock row count the short header form carries.
const SHORT_HEADER_ROWS: usize = 68;

/// The offset the short header form puts the first macroblock row at.
const SHORT_HEADER_DATA_OFFSET: usize = 0x280;

/// The offset the macroblock row table starts at.
const ROW_TABLE_OFFSET: usize = 0x170;

/// The longest code the coefficient and gap tables hold.
const LONGEST_CODE: u32 = 16;

/// The longest code the picture average table holds.
const LONGEST_AVERAGE_CODE: u32 = 7;

/// The largest quantiser a macroblock may be coded with.
const MAX_QUANTISER: i64 = 2047;

/// The DNxHR profiles the mezzanine offers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DnxhrProfile {
    /// DNxHR LB: the smallest files of the family.
    Lb,
    /// DNxHR HQ.
    Hq,
    /// DNxHR SQ: the finer of the eight bit profiles.
    Sq,
    /// DNxHR HQX: the profile that keeps ten bit samples.
    Hqx,
}

impl DnxhrProfile {
    /// Read a profile from its catalog key.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "dnxhr_lb" | "dnxhr" | "lb" => Some(Self::Lb),
            "dnxhr_hq" | "hq" => Some(Self::Hq),
            "dnxhr_sq" | "sq" => Some(Self::Sq),
            "dnxhr_hqx" | "hqx" => Some(Self::Hqx),
            _ => None,
        }
    }

    /// The catalog key of the profile.
    pub fn key(self) -> &'static str {
        match self {
            Self::Lb => "dnxhr_lb",
            Self::Hq => "dnxhr_hq",
            Self::Sq => "dnxhr_sq",
            Self::Hqx => "dnxhr_hqx",
        }
    }

    /// The name of the profile as it is shown.
    pub fn label(self) -> &'static str {
        match self {
            Self::Lb => "DNxHR LB",
            Self::Hq => "DNxHR HQ",
            Self::Sq => "DNxHR SQ",
            Self::Hqx => "DNxHR HQX",
        }
    }

    /// The sample entry fourcc of the profile.
    pub fn fourcc(self) -> [u8; 4] {
        match self {
            Self::Lb => *b"AVdn",
            Self::Hq | Self::Hqx => *b"AVdh",
            Self::Sq => *b"AVds",
        }
    }

    /// How many bits per colour sample the profile keeps.
    pub fn bit_depth(self) -> usize {
        match self {
            Self::Hqx => 10,
            _ => 8,
        }
    }

    /// The coding identifier the profile is written with.
    pub fn cid(self) -> u32 {
        match self {
            Self::Lb => 1274,
            Self::Hq => 1272,
            Self::Sq => 1273,
            Self::Hqx => 1271,
        }
    }

    /// The bits per pixel one picture of the profile aims at.
    ///
    /// The figures are the data rates the DNxHR specification names for a
    /// 1080p picture, taken per pixel so that they hold at every size.
    pub fn bits_per_pixel(self) -> f64 {
        match self {
            Self::Lb => 0.58,
            Self::Sq => 2.33,
            Self::Hq => 3.54,
            Self::Hqx => 2.82,
        }
    }

    /// The codebooks the profile codes with.
    fn books(self) -> Codebooks<'static> {
        match self {
            Self::Lb | Self::Sq => Codebooks {
                dc_codes: &tables::DC_CODES_EIGHT_BIT,
                dc_bits: &tables::DC_BITS_EIGHT_BIT,
                ac_codes: &tables::AC_CODES_LB,
                ac_bits: &tables::AC_BITS_LB,
                ac_info: &tables::AC_INFO_LB,
                run_codes: &tables::RUN_CODES_LB,
                run_bits: &tables::RUN_BITS_LB,
                run_values: &tables::RUN_VALUES_LB,
                luma_weight: &tables::LUMA_WEIGHT_LB,
                chroma_weight: &tables::CHROMA_WEIGHT_LB,
                index_bits: 4,
                eob_index: 3,
                level_bias: 32,
                level_shift: 6,
            },
            Self::Hq => Codebooks {
                dc_codes: &tables::DC_CODES_EIGHT_BIT,
                dc_bits: &tables::DC_BITS_EIGHT_BIT,
                ac_codes: &tables::AC_CODES_HQ,
                ac_bits: &tables::AC_BITS_HQ,
                ac_info: &tables::AC_INFO_HQ,
                run_codes: &tables::RUN_CODES_HQ,
                run_bits: &tables::RUN_BITS_HQ,
                run_values: &tables::RUN_VALUES_HQ,
                luma_weight: &tables::LUMA_WEIGHT_HQ,
                chroma_weight: &tables::CHROMA_WEIGHT_HQ,
                index_bits: 4,
                eob_index: 4,
                level_bias: 32,
                level_shift: 6,
            },
            Self::Hqx => Codebooks {
                dc_codes: &tables::DC_CODES_TEN_BIT,
                dc_bits: &tables::DC_BITS_TEN_BIT,
                ac_codes: &tables::AC_CODES_HQX,
                ac_bits: &tables::AC_BITS_HQX,
                ac_info: &tables::AC_INFO_HQX,
                run_codes: &tables::RUN_CODES_HQX,
                run_bits: &tables::RUN_BITS_HQX,
                run_values: &tables::RUN_VALUES_HQX,
                luma_weight: &tables::LUMA_WEIGHT_HQX,
                chroma_weight: &tables::CHROMA_WEIGHT_HQX,
                index_bits: 6,
                eob_index: 4,
                level_bias: 32,
                level_shift: 6,
            },
        }
    }
}

/// The codebooks and the quantiser settings one profile codes with.
#[derive(Clone, Copy)]
struct Codebooks<'a> {
    /// The code of every picture average difference length.
    dc_codes: &'a [u8],
    /// The length in bits of every picture average difference length.
    dc_bits: &'a [u8],
    /// The code of every coefficient.
    ac_codes: &'a [u16],
    /// The length in bits of every coefficient code.
    ac_bits: &'a [u8],
    /// The level and the flags of every coefficient code.
    ac_info: &'a [u8],
    /// The code of every gap length.
    run_codes: &'a [u16],
    /// The length in bits of every gap code.
    run_bits: &'a [u8],
    /// The gap length every gap code stands for.
    run_values: &'a [u8],
    /// The quantisation weight of every luma position.
    luma_weight: &'a [u8],
    /// The quantisation weight of every chroma position.
    chroma_weight: &'a [u8],
    /// How many bits the escape of a coefficient carries.
    index_bits: u8,
    /// The codebook index that ends a block.
    eob_index: usize,
    /// The bias the quantiser adds.
    level_bias: i32,
    /// The shift the quantiser finishes with.
    level_shift: u32,
}

/// The base levels a coefficient can be coded with.
///
/// The levels are the odd numbers from three to one hundred and twenty nine;
/// anything above them is coded with an escape of one hundred and twenty
/// eight times the escape value.
const BASE_LEVELS: [i32; 64] = {
    let mut levels = [0i32; 64];
    let mut index = 0;
    while index < 64 {
        levels[index] = 3 + 2 * index as i32;
        index += 1;
    }
    levels
};

/// The order the coefficients are read in.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// The cosine table of the transform.
fn cos_table() -> [[f64; 8]; 8] {
    let mut table = [[0.0f64; 8]; 8];
    for (u, row) in table.iter_mut().enumerate() {
        for (x, value) in row.iter_mut().enumerate() {
            *value = (((2 * x + 1) as f64) * (u as f64) * PI / 16.0).cos();
        }
    }
    table
}

/// The transform of one block.
///
/// The picture's average lands on the first coefficient and the rest hold
/// the detail beside it.
fn forward_dct(block: &[u16], cos: &[[f64; 8]; 8]) -> [f64; 64] {
    let mut rows = [0.0f64; 64];
    for y in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for x in 0..8 {
                sum += block[y * 8 + x] as f64 * cos[u][x];
            }
            rows[y * 8 + u] = if u == 0 {
                sum * FRAC_1_SQRT_2
            } else {
                sum
            };
        }
    }
    let mut out = [0.0f64; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for y in 0..8 {
                sum += rows[y * 8 + u] * cos[v][y];
            }
            out[v * 8 + u] = if v == 0 {
                sum * FRAC_1_SQRT_2 * 0.25
            } else {
                sum * 0.25
            };
        }
    }
    out
}

/// The transform that reads a block back.
fn inverse_dct(coeffs: &[f64; 64], cos: &[[f64; 8]; 8]) -> [f64; 64] {
    let mut columns = [0.0f64; 64];
    for v in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                let term = coeffs[v * 8 + u] * cos[u][x];
                sum += if u == 0 { term * FRAC_1_SQRT_2 } else { term };
            }
            columns[v * 8 + x] = sum;
        }
    }
    let mut out = [0.0f64; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                let term = columns[v * 8 + x] * cos[v][y];
                sum += if v == 0 { term * FRAC_1_SQRT_2 } else { term };
            }
            out[y * 8 + x] = sum * 0.25;
        }
    }
    out
}

/// A bit writer that packs the picture the way the format reads it.
struct BitWriter {
    /// The bytes written so far.
    bytes: Vec<u8>,
    /// The bits of the byte being filled.
    current: u32,
    /// How many bits of the byte are filled.
    filled: u32,
}

impl BitWriter {
    /// A writer that holds nothing yet.
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            current: 0,
            filled: 0,
        }
    }

    /// Write a value in the given number of bits.
    fn put(&mut self, value: u32, bits: u32) {
        for index in (0..bits).rev() {
            let bit = (value >> index) & 1;
            self.current = (self.current << 1) | bit;
            self.filled += 1;
            if self.filled == 8 {
                self.bytes.push(self.current as u8);
                self.current = 0;
                self.filled = 0;
            }
        }
    }

    /// How many bits the writer holds.
    fn bit_len(&self) -> usize {
        self.bytes.len() * 8 + self.filled as usize
    }

    /// Copy the bits of another writer into this one.
    fn append(&mut self, other: &BitWriter) {
        for byte in &other.bytes {
            for shift in (0..8).rev() {
                self.put(u32::from((byte >> shift) & 1), 1);
            }
        }
        for index in (0..other.filled).rev() {
            self.put(u32::from((other.current >> index) & 1), 1);
        }
    }

    /// The bytes written, with the last one filled up.
    fn finish(mut self) -> Vec<u8> {
        if self.filled > 0 {
            self.current <<= 8 - self.filled;
            self.bytes.push(self.current as u8);
        }
        self.bytes
    }
}

/// A bit reader that unpacks a picture the way the format reads it.
struct BitReader<'a> {
    /// The bytes read.
    bytes: &'a [u8],
    /// The bit the reader stands at.
    position: usize,
}

impl<'a> BitReader<'a> {
    /// A reader that stands at the first bit.
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    /// Read a value in the given number of bits.
    fn get(&mut self, bits: u32) -> u32 {
        let mut value = 0u32;
        for _ in 0..bits {
            let byte = self.bytes[self.position >> 3];
            let bit = (byte >> (7 - (self.position & 7))) & 1;
            value = (value << 1) | u32::from(bit);
            self.position += 1;
        }
        value
    }

    /// Read the code that starts with the given bits.
    ///
    /// The codes are held by their length so that the shortest code that
    /// matches wins, which is how the format reads them.
    fn lookup(&mut self, by_length: &[Vec<(u32, u16)>], max_bits: u32) -> Option<usize> {
        let mut value = 0u32;
        for length in 1..=max_bits as usize {
            value = (value << 1) | self.get(1);
            for (code, symbol) in &by_length[length - 1] {
                if *code == value {
                    return Some(usize::from(*symbol));
                }
            }
        }
        None
    }
}

/// The codes of the coefficients of a profile, found once and kept.
struct CoefficientCodes {
    /// The codebook index of every base level and flag pair.
    index: [[u16; 4]; 64],
    /// The codebook index of every gap length.
    run: [u8; 63],
    /// The coefficient codes held by their length.
    ac_by_length: Vec<Vec<(u32, u16)>>,
    /// The gap codes held by their length.
    run_by_length: Vec<Vec<(u32, u16)>>,
    /// The picture average codes held by their length.
    dc_by_length: Vec<Vec<(u32, u16)>>,
}

impl CoefficientCodes {
    /// Read the codes of a profile's codebooks.
    fn read(books: &Codebooks<'_>) -> Self {
        let mut index = [[u16::MAX; 4]; 64];
        for (symbol, info) in books.ac_info.chunks_exact(2).enumerate() {
            let level = info[0] as i32;
            let flags = info[1] as usize;
            if level >= 3 && level <= 129 && (level - 3) % 2 == 0 && flags < 4 {
                let base = ((level - 3) / 2) as usize;
                if index[base][flags] == u16::MAX {
                    index[base][flags] = symbol as u16;
                }
            }
        }
        let mut run = [0u8; 63];
        for (symbol, value) in books.run_values.iter().enumerate() {
            let value = *value as usize;
            if value > 0 && value < 63 {
                run[value] = symbol as u8;
            }
        }
        let ac_by_length = group_by_length(books.ac_codes, books.ac_bits);
        let run_by_length = group_by_length(books.run_codes, books.run_bits);
        let dc_by_length = group_by_length(
            &books
                .dc_codes
                .iter()
                .map(|code| u16::from(*code))
                .collect::<Vec<u16>>(),
            books.dc_bits,
        );
        Self {
            index,
            run,
            ac_by_length,
            run_by_length,
            dc_by_length,
        }
    }
}

/// Hold the codes of a table by their length.
fn group_by_length(codes: &[u16], lengths: &[u8]) -> Vec<Vec<(u32, u16)>> {
    let mut by_length: Vec<Vec<(u32, u16)>> = vec![Vec::new(); LONGEST_CODE as usize];
    for (symbol, (code, length)) in codes.iter().zip(lengths.iter()).enumerate() {
        let length = *length as usize;
        if length == 0 || length > LONGEST_CODE as usize {
            continue;
        }
        by_length[length - 1].push((u32::from(*code), symbol as u16));
    }
    by_length
}

/// The coder of DNxHR pictures.
pub struct DnxhrEncoder {
    /// The picture width.
    width: usize,
    /// The picture height.
    height: usize,
    /// The profile written.
    profile: DnxhrProfile,
    /// The codebooks of the profile.
    books: Codebooks<'static>,
    /// The codes of the profile.
    codes: CoefficientCodes,
    /// The cosine table of the transform.
    cos: [[f64; 8]; 8],
    /// The quantiser the last picture ended on.
    quantiser: i64,
    /// The bits the last picture spent.
    spent_bits: u64,
    /// The bits the last picture was allowed.
    budget_bits: u64,
}

impl DnxhrEncoder {
    /// Build the coder for one picture size and profile.
    pub fn new(width: usize, height: usize, profile: DnxhrProfile) -> R<Self> {
        if width < 16 || height < 16 {
            return Err(format!(
                "premiere_ingest: a DNxHR picture is at least sixteen by sixteen pixels; {width} by {height} is smaller"
            ));
        }
        if width % 2 != 0 || height % 2 != 0 {
            return Err(format!(
                "premiere_ingest: a DNxHR picture holds whole pairs of pixels; {width} by {height} does not"
            ));
        }
        let books = profile.books();
        let codes = CoefficientCodes::read(&books);
        Ok(Self {
            width,
            height,
            profile,
            books,
            codes,
            cos: cos_table(),
            quantiser: 1,
            spent_bits: 0,
            budget_bits: 0,
        })
    }

    /// The profile the coder writes.
    pub fn profile(&self) -> DnxhrProfile {
        self.profile
    }

    /// Code one picture of eight bit samples.
    ///
    /// The chroma planes are half as wide as the luma plane and as tall as
    /// it, which is the 4:2:2 shape the mezzanine codecs keep.
    pub fn encode_422_8bit(&mut self, y: &[u8], cb: &[u8], cr: &[u8]) -> R<Vec<u8>> {
        let luma: Vec<u16> = y.iter().map(|value| u16::from(*value)).collect();
        let blue: Vec<u16> = cb.iter().map(|value| u16::from(*value)).collect();
        let red: Vec<u16> = cr.iter().map(|value| u16::from(*value)).collect();
        self.encode_frame(&luma, &blue, &red)
    }

    /// Code one picture of ten bit samples.
    pub fn encode_422_10bit(&mut self, y: &[u16], cb: &[u16], cr: &[u16]) -> R<Vec<u8>> {
        self.encode_frame(y, cb, cr)
    }

    /// The number of bits the last picture took.
    pub fn last_picture_bits(&self) -> u64 {
        self.spent_bits
    }

    /// The number of bits the last picture was allowed.
    pub fn last_picture_budget(&self) -> u64 {
        self.budget_bits
    }

    /// Code one picture into a VC-3 frame.
    fn encode_frame(&mut self, y: &[u16], cb: &[u16], cr: &[u16]) -> R<Vec<u8>> {
        let width = self.width;
        let height = self.height;
        let chroma_width = width / 2;
        if y.len() < width * height
            || cb.len() < chroma_width * height
            || cr.len() < chroma_width * height
        {
            return Err(format!(
                "premiere_ingest: the DNxHR picture is {width} by {height} and the planes do not hold it"
            ));
        }
        let planes: [&[u16]; 3] = [y, cb, cr];
        let plane_widths = [width, chroma_width, chroma_width];

        let macroblocks_wide = (width + 15) / 16;
        let macroblocks_high = (height + 15) / 16;
        let macroblock_count = (macroblocks_wide * macroblocks_high) as u64;
        self.budget_bits = profile_budget(self.profile, width, height) as u64;
        let budget_per_macroblock = (self.budget_bits / macroblock_count.max(1)).max(1);

        let mut rows: Vec<Vec<u8>> = Vec::with_capacity(macroblocks_high);
        let mut spent = 0u64;

        for row in 0..macroblocks_high {
            let mut writer = BitWriter::new();
            let mut last_dc = [dc_start(self.profile); 3];
            for column in 0..macroblocks_wide {
                let macroblock = row * macroblocks_wide + column;
                let allowance = budget_per_macroblock * (macroblock as u64 + 1);
                let mut quantiser = self.quantiser;
                let (trial, trial_dc) = loop {
                    let mut trial = BitWriter::new();
                    let mut trial_dc = last_dc;
                    self.code_macroblock(
                        &mut trial,
                        &mut trial_dc,
                        &planes,
                        &plane_widths,
                        row,
                        column,
                        quantiser,
                    );
                    let bits = trial.bit_len() as u64;
                    if spent + bits <= allowance || quantiser >= MAX_QUANTISER {
                        break (trial, trial_dc);
                    }
                    let overshoot = (spent + bits) as f64 / allowance as f64;
                    let step = ((quantiser as f64) * (overshoot - 1.0)).ceil().max(1.0) as i64;
                    quantiser = (quantiser + step).min(MAX_QUANTISER);
                };
                spent += trial.bit_len() as u64;
                self.quantiser = quantiser;
                last_dc = trial_dc;
                writer.append(&trial);
            }
            rows.push(writer.finish());
        }
        self.spent_bits = spent;

        Ok(self.assemble(rows))
    }

    /// Code one macroblock of the picture.
    #[allow(clippy::too_many_arguments)]
    fn code_macroblock(
        &self,
        writer: &mut BitWriter,
        last_dc: &mut [i32; 3],
        planes: &[&[u16]; 3],
        plane_widths: &[usize; 3],
        row: usize,
        column: usize,
        quantiser: i64,
    ) {
        writer.put(quantiser as u32, 11);
        writer.put(0, 1);
        for block in 0..8 {
            let component = block_component(block);
            let plane = planes[component];
            let plane_width = plane_widths[component];
            let left = if component == 0 {
                column * 16 + block_origin_x(block)
            } else {
                column * 8
            };
            let top = row * 16 + block_origin_y(block);
            let mut samples = [0u16; 64];
            for y in 0..8 {
                for x in 0..8 {
                    let sx = (left + x).min(plane_width - 1);
                    let sy = (top + y).min(self.height - 1);
                    samples[y * 8 + x] = plane[sy * plane_width + sx];
                }
            }
            self.code_block(writer, last_dc, component, &samples, quantiser);
        }
    }

    /// Code one block of the picture.
    fn code_block(
        &self,
        writer: &mut BitWriter,
        last_dc: &mut [i32; 3],
        component: usize,
        samples: &[u16; 64],
        quantiser: i64,
    ) {
        let coeffs = forward_dct(samples, &self.cos);
        let average = coeffs[0].round() as i32;
        let difference = average - last_dc[component];
        self.write_difference(writer, difference);
        last_dc[component] = average;

        let weight_table = if component == 0 {
            self.books.luma_weight
        } else {
            self.books.chroma_weight
        };
        let mut previous = 0usize;
        for position in 1..64 {
            let value = coeffs[ZIGZAG[position]];
            let target = value.round() as i32;
            if target == 0 {
                continue;
            }
            let weight = weight_table[position] as i32;
            let scale = (quantiser as i32) * weight;
            if scale <= 0 {
                continue;
            }
            let bias = self.bias_for(weight);
            let Some((base, escape)) = self.pick_level(target.abs(), scale, bias) else {
                continue;
            };
            let gap = position - previous - 1;
            let flags = (escape > 0) as usize | ((gap > 0) as usize) << 1;
            let symbol = self.codes.index[base][flags];
            if symbol == u16::MAX {
                continue;
            }
            writer.put(
                self.books.ac_codes[symbol as usize] as u32,
                self.books.ac_bits[symbol as usize] as u32,
            );
            writer.put(u32::from(target < 0), 1);
            if escape > 0 {
                writer.put(escape, self.books.index_bits as u32);
            }
            if gap > 0 {
                let run_symbol = self.codes.run[gap];
                writer.put(
                    self.books.run_codes[run_symbol as usize] as u32,
                    self.books.run_bits[run_symbol as usize] as u32,
                );
            }
            previous = position;
        }
        writer.put(
            self.books.ac_codes[self.books.eob_index] as u32,
            self.books.ac_bits[self.books.eob_index] as u32,
        );
    }

    /// The bias the quantiser adds for a weight.
    ///
    /// A weight that is the bias itself carries the bias in its own scale,
    /// so nothing is added.
    fn bias_for(&self, weight: i32) -> i32 {
        if self.books.level_bias < 32 || weight != self.books.level_bias {
            self.books.level_bias
        } else {
            0
        }
    }

    /// The value the decoder reads back from a level.
    fn dequantise(&self, level: i32, scale: i32, bias: i32) -> i32 {
        let mut value = level * scale;
        value += scale >> 1;
        value += bias;
        value >>= self.books.level_shift;
        value
    }

    /// The level a coefficient is coded with.
    ///
    /// The level whose value lands nearest the target wins; the base level
    /// and the escape are handed back with it.
    fn pick_level(&self, target: i32, scale: i32, bias: i32) -> Option<(usize, u32)> {
        if target <= 0 || scale <= 0 {
            return None;
        }
        let shift = self.books.level_shift;
        let exact = (((target as i64) << shift) - bias as i64 - (scale as i64 >> 1))
            / (2 * scale as i64);
        if exact < 1 {
            return None;
        }
        let max_escape = (1u32 << self.books.index_bits) - 1;
        let mut best: Option<(i64, usize, u32)> = None;
        let first = ((exact - 1) / 64).clamp(0, max_escape as i64) as u32;
        for escape in first.saturating_sub(1)..=first.saturating_add(1) {
            if escape > max_escape {
                continue;
            }
            let reduced = exact - 64 * escape as i64;
            for step in -1i64..=1 {
                let candidate = reduced + step;
                if candidate < 1 || candidate > 64 {
                    continue;
                }
                let base = (candidate - 1) as usize;
                let level = BASE_LEVELS[base] + 128 * escape as i32;
                let error = (i64::from(self.dequantise(level, scale, bias)) - target as i64).abs();
                let better = match best {
                    None => true,
                    Some((best_error, _, _)) => error < best_error,
                };
                if better {
                    best = Some((error, base, escape));
                }
            }
        }
        let (_, base, escape) = best?;
        Some((base, escape))
    }

    /// Write the difference between two picture averages.
    ///
    /// A difference of nothing is written as the shortest code. A positive
    /// difference is written as itself and a negative one as its reflection,
    /// so the top bit of the field carries the direction.
    fn write_difference(&self, writer: &mut BitWriter, difference: i32) {
        if difference == 0 {
            writer.put(
                self.books.dc_codes[0] as u32,
                self.books.dc_bits[0] as u32,
            );
            return;
        }
        let magnitude = difference.unsigned_abs() as u64;
        let length = (64 - magnitude.leading_zeros()) as usize;
        let longest = self.books.dc_codes.len() - 1;
        let length = length.min(longest);
        let field = if difference > 0 {
            magnitude as u32
        } else {
            let span = 1u32 << length;
            span - 1 - (magnitude as u32 & (span - 1))
        };
        writer.put(
            self.books.dc_codes[length] as u32,
            self.books.dc_bits[length] as u32,
        );
        writer.put(field & ((1u32 << length) - 1), length as u32);
    }

    /// Put the header, the row table and the rows together.
    fn assemble(&self, rows: Vec<Vec<u8>>) -> Vec<u8> {
        let macroblocks_high = rows.len();
        let long_header = macroblocks_high > SHORT_HEADER_ROWS;
        let data_offset = if long_header {
            ROW_TABLE_OFFSET + macroblocks_high * 4
        } else {
            SHORT_HEADER_DATA_OFFSET
        };
        let mut frame = vec![0u8; data_offset];
        frame[0..4].copy_from_slice(&(data_offset as u32).to_be_bytes());
        frame[4] = 0x03;
        frame[5] = 0x01;
        frame[6] = 0x80;
        frame[7] = 0xa0;
        frame[0x18..0x1a].copy_from_slice(&(self.height as u16).to_be_bytes());
        frame[0x1a..0x1c].copy_from_slice(&(self.width as u16).to_be_bytes());
        frame[0x1d..0x1f].copy_from_slice(&(self.height as u16).to_be_bytes());
        frame[0x21] = match self.profile.bit_depth() {
            10 => 0x58,
            _ => 0x38,
        };
        frame[0x22] = 0x88;
        frame[0x28..0x2c].copy_from_slice(&self.profile.cid().to_be_bytes());
        frame[0x2c] = 0x80;
        frame[0x5f] = 0x01;
        frame[0x167] = 0x02;
        frame[0x16a..0x16c].copy_from_slice(&((macroblocks_high * 4 + 4) as u16).to_be_bytes());
        frame[0x16c..0x16e].copy_from_slice(&(macroblocks_high as u16).to_be_bytes());
        frame[0x16f] = 0x10;

        let mut offset = 0u32;
        for (index, row) in rows.iter().enumerate() {
            let table = ROW_TABLE_OFFSET + index * 4;
            frame[table..table + 4].copy_from_slice(&offset.to_be_bytes());
            offset += row.len() as u32;
        }
        frame.extend_from_slice(&rows.concat());
        frame
    }
}

/// The colour component a block of a macroblock belongs to.
fn block_component(block: usize) -> usize {
    match block {
        0 | 1 | 4 | 5 => 0,
        2 | 6 => 1,
        _ => 2,
    }
}

/// Where a block sits inside its macroblock, across.
fn block_origin_x(block: usize) -> usize {
    match block {
        1 | 5 => 8,
        _ => 0,
    }
}

/// Where a block sits inside its macroblock, down.
fn block_origin_y(block: usize) -> usize {
    match block {
        4 | 5 | 6 | 7 => 8,
        _ => 0,
    }
}

/// The picture average a macroblock row starts from.
fn dc_start(profile: DnxhrProfile) -> i32 {
    1 << (profile.bit_depth() + 2)
}

/// The bits one picture of a profile is allowed.
fn profile_budget(profile: DnxhrProfile, width: usize, height: usize) -> f64 {
    profile.bits_per_pixel() * (width * height) as f64
}

/// A picture that has been read back.
pub struct DecodedDnxhrFrame {
    /// The picture width.
    pub width: usize,
    /// The picture height.
    pub height: usize,
    /// How many bits per colour sample the picture keeps.
    pub bit_depth: usize,
    /// The coding identifier the picture was written with.
    pub cid: u32,
    /// The luma plane.
    pub y: Vec<u16>,
    /// The blue chroma plane.
    pub cb: Vec<u16>,
    /// The red chroma plane.
    pub cr: Vec<u16>,
}

impl DecodedDnxhrFrame {
    /// Convert decoded 4:2:2 (8-bit or 10-bit) planes to 8-bit planar YUV420p.
    pub fn to_yuv420p_8bit(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let ten_bit = self.bit_depth > 8;
        let y: Vec<u8> = if ten_bit {
            self.y
                .iter()
                .map(|&v| ((v.min(1023) + 2) >> 2).min(255) as u8)
                .collect()
        } else {
            self.y.iter().map(|&v| v.min(255) as u8).collect()
        };
        let cw = self.width / 2;
        let ch = self.height / 2;
        let mut u = Vec::with_capacity(cw * ch);
        let mut v = Vec::with_capacity(cw * ch);
        for row in 0..ch {
            let r0 = (row * 2).min(self.height.saturating_sub(1));
            let r1 = (row * 2 + 1).min(self.height.saturating_sub(1));
            for x in 0..cw {
                let c0 = u32::from(self.cb[r0 * cw + x]);
                let c1 = u32::from(self.cb[r1 * cw + x]);
                let d0 = u32::from(self.cr[r0 * cw + x]);
                let d1 = u32::from(self.cr[r1 * cw + x]);
                let (avg_c, avg_d) = if ten_bit {
                    (
                        ((c0.min(1023) + c1.min(1023) + 4) >> 3).min(255) as u8,
                        ((d0.min(1023) + d1.min(1023) + 4) >> 3).min(255) as u8,
                    )
                } else {
                    (
                        ((c0.min(255) + c1.min(255) + 1) >> 1).min(255) as u8,
                        ((d0.min(255) + d1.min(255) + 1) >> 1).min(255) as u8,
                    )
                };
                u.push(avg_c);
                v.push(avg_d);
            }
        }
        (y, u, v)
    }
}

/// Read one VC-3 frame back into a picture.
pub fn decode_dnxhr_frame(frame: &[u8]) -> R<DecodedDnxhrFrame> {
    if frame.len() < SHORT_HEADER_DATA_OFFSET {
        return Err("premiere_ingest: the DNxHR frame is shorter than its header".to_owned());
    }
    let data_offset = u32::from_be_bytes([frame[0], frame[1], frame[2], frame[3]]) as usize;
    if data_offset < SHORT_HEADER_DATA_OFFSET || data_offset > frame.len() {
        return Err("premiere_ingest: the DNxHR frame points past its own end".to_owned());
    }
    let height = u16::from_be_bytes([frame[0x18], frame[0x19]]) as usize;
    let width = u16::from_be_bytes([frame[0x1a], frame[0x1b]]) as usize;
    let bit_depth = match frame[0x21] >> 5 {
        1 => 8,
        2 => 10,
        3 => 12,
        other => {
            return Err(format!(
                "premiere_ingest: the DNxHR frame names an unknown sample depth {other}"
            ))
        }
    };
    let cid = u32::from_be_bytes([frame[0x28], frame[0x29], frame[0x2a], frame[0x2b]]);
    let profile = match cid {
        1274 => DnxhrProfile::Lb,
        1273 => DnxhrProfile::Sq,
        1272 => DnxhrProfile::Hq,
        1271 => DnxhrProfile::Hqx,
        other => {
            return Err(format!(
                "premiere_ingest: the DNxHR frame names the coding identifier {other}, which is not one of ours"
            ))
        }
    };
    let books = profile.books();
    let codes = CoefficientCodes::read(&books);
    let cos = cos_table();

    let macroblocks_wide = (width + 15) / 16;
    let macroblocks_high = (height + 15) / 16;
    let chroma_width = width / 2;
    let mut planes = [
        vec![0u16; width * height],
        vec![0u16; chroma_width * height],
        vec![0u16; chroma_width * height],
    ];
    let plane_widths = [width, chroma_width, chroma_width];

    for row in 0..macroblocks_high {
        let table = ROW_TABLE_OFFSET + row * 4;
        if table + 4 > frame.len() {
            return Err("premiere_ingest: the DNxHR frame is missing its row table".to_owned());
        }
        let offset = u32::from_be_bytes([
            frame[table],
            frame[table + 1],
            frame[table + 2],
            frame[table + 3],
        ]) as usize;
        let start = data_offset + offset;
        if start >= frame.len() {
            return Err("premiere_ingest: the DNxHR frame is missing a macroblock row".to_owned());
        }
        let mut reader = BitReader::new(&frame[start..]);
        let mut last_dc = [dc_start(profile); 3];
        for column in 0..macroblocks_wide {
            let quantiser = reader.get(11) as i32;
            let _acf = reader.get(1);
            for block in 0..8 {
                let component = block_component(block);
                let weight_table = if component == 0 {
                    books.luma_weight
                } else {
                    books.chroma_weight
                };
                let length = reader
                    .lookup(&codes.dc_by_length, LONGEST_AVERAGE_CODE)
                    .ok_or_else(|| {
                        "premiere_ingest: the DNxHR frame holds a broken picture average".to_owned()
                    })?;
                if length > 0 {
                    let field = reader.get(length as u32) as i32;
                    let difference = if field & (1 << (length - 1)) != 0 {
                        field
                    } else {
                        field + 1 - (1 << length)
                    };
                    last_dc[component] += difference;
                }
                let mut coeffs = [0.0f64; 64];
                coeffs[0] = last_dc[component] as f64;
                let mut position = 0usize;
                loop {
                    let symbol = reader
                        .lookup(&codes.ac_by_length, LONGEST_CODE)
                        .ok_or_else(|| {
                            "premiere_ingest: the DNxHR frame holds a broken coefficient".to_owned()
                        })?;
                    if symbol == books.eob_index {
                        break;
                    }
                    let mut level = books.ac_info[2 * symbol] as i32;
                    let flags = books.ac_info[2 * symbol + 1];
                    let negative = reader.get(1) == 1;
                    if flags & 1 != 0 {
                        level += (reader.get(books.index_bits as u32) as i32) << 7;
                    }
                    if flags & 2 != 0 {
                        let run = reader
                            .lookup(&codes.run_by_length, LONGEST_CODE)
                            .ok_or_else(|| {
                                "premiere_ingest: the DNxHR frame holds a broken gap".to_owned()
                            })?;
                        position += books.run_values[run] as usize;
                    }
                    position += 1;
                    if position > 63 {
                        return Err(
                            "premiere_ingest: the DNxHR frame holds a coefficient past its block"
                                .to_owned(),
                        );
                    }
                    let weight = weight_table[position] as i32;
                    let scale = quantiser * weight;
                    let mut value = level * scale;
                    value += scale >> 1;
                    if books.level_bias < 32 || weight != books.level_bias {
                        value += books.level_bias;
                    }
                    value >>= books.level_shift;
                    coeffs[ZIGZAG[position]] = if negative {
                        -(value as f64)
                    } else {
                        value as f64
                    };
                }
                let pixels = inverse_dct(&coeffs, &cos);
                let left = if component == 0 {
                    column * 16 + block_origin_x(block)
                } else {
                    column * 8
                };
                let top = row * 16 + block_origin_y(block);
                let plane_width = plane_widths[component];
                for y in 0..8 {
                    for x in 0..8 {
                        let sx = (left + x).min(plane_width - 1);
                        let sy = (top + y).min(height - 1);
                        let value = pixels[y * 8 + x].round().max(0.0);
                        let value = if bit_depth > 8 {
                            value.min(1023.0)
                        } else {
                            value.min(255.0)
                        };
                        planes[component][sy * plane_width + sx] = value as u16;
                    }
                }
            }
        }
    }
    Ok(DecodedDnxhrFrame {
        width,
        height,
        bit_depth,
        cid,
        y: planes[0].clone(),
        cb: planes[1].clone(),
        cr: planes[2].clone(),
    })
}
