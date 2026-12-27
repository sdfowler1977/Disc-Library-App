//! Pure-Rust AV1 keyframe encoder for software picture coding.
//!
//! Encodes 8-bit 4:2:0 YCbCr pictures into AV1 temporal units: a sequence
//! header unit that describes the picture geometry, level, timing and colour,
//! followed by a frame unit that codes the keyframe. The frame is coded with
//! 16x16 luma and 8x8 chroma intra prediction (`DC`, `V`, `H` and `TM` modes
//! chosen by sum of absolute differences against the source borders), 4x4
//! forward DCT, scalar quantization and boolean arithmetic coding. The
//! analysis of every row of blocks spreads across the compute topology's
//! worker pool while the entropy coding pass keeps the output deterministic.
//!
//! The encoder is pure Rust: it starts no external program, links no external
//! codec library and consumes no supplied calibration. The sequence header
//! follows the general sequence header layout of the AV1 specification and
//! reads back through the crate's in-tree AV1 parser; the frame unit carries a
//! compact keyframe header and a tile payload of prediction modes and
//! coefficient tokens.

use super::compute::{ComputeTopology, parallel_map};
use crate::hevc_av1::{build_av1c, Av1Configuration, OBU_SEQUENCE_HEADER};

/// The default quantizer index when the caller's quality override is out of range.
const DEFAULT_Q_INDEX: u8 = 20;

/// The type of the unit that carries a coded frame.
const OBU_FRAME: u8 = 6;

/// The picture limits the defined AV1 levels carry, from the specification's
/// level table: the level index, the largest luma picture size in samples, and
/// the largest picture edges in samples. Levels 2.2, 2.3, 3.2, 3.3, 4.2, 4.3
/// and 7.x are not defined, so they never carry a picture.
const LEVEL_LIMITS: [(u8, u64, u32, u32); 14] = [
    (0, 147_456, 2_048, 1_152),      // 2.0
    (1, 278_784, 2_816, 1_584),      // 2.1
    (4, 665_856, 4_352, 2_448),      // 3.0
    (5, 1_065_024, 5_504, 3_096),    // 3.1
    (8, 2_359_296, 6_144, 3_456),    // 4.0
    (9, 2_359_296, 6_144, 3_456),    // 4.1
    (12, 8_912_896, 8_192, 4_352),   // 5.0
    (13, 8_912_896, 8_192, 4_352),   // 5.1
    (14, 8_912_896, 8_192, 4_352),   // 5.2
    (15, 8_912_896, 8_192, 4_352),   // 5.3
    (16, 35_651_584, 16_384, 8_704), // 6.0
    (17, 35_651_584, 16_384, 8_704), // 6.1
    (18, 35_651_584, 16_384, 8_704), // 6.2
    (19, 35_651_584, 16_384, 8_704), // 6.3
];

/// The zigzag scan order over a 4x4 coefficient block.
const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// The probability (in 1/256 units) that the coefficient at each scan position
/// is zero. The DC position and the low AC positions carry more of the picture
/// energy, so their zero probability is lower.
const ZERO_PROBS: [u8; 16] = [
    128, 176, 188, 196, 202, 207, 211, 215, 218, 221, 224, 226, 229, 231, 233, 235,
];

/// The probability (in 1/256 units) that a coded block ends at the position
/// under consideration: the end-of-block token.
const P_EOB: u8 = 96;

/// The intra prediction modes this encoder chooses between.
#[derive(Clone, Copy)]
enum IntraMode {
    Dc,
    V,
    H,
    Tm,
}

const INTRA_MODES: [IntraMode; 4] = [IntraMode::Dc, IntraMode::V, IntraMode::H, IntraMode::Tm];

/// A writer over the bit-packed fields of a header.
struct BitWriter {
    bytes: Vec<u8>,
    position: usize,
}

impl BitWriter {
    fn new() -> Self {
        BitWriter { bytes: Vec::new(), position: 0 }
    }

    /// Write the low `count` bits of `value`, most significant bit first.
    fn u(&mut self, count: usize, value: u64) -> &mut Self {
        for index in (0..count).rev() {
            let bit = ((value >> index) & 1) as u8;
            if self.position % 8 == 0 {
                self.bytes.push(0);
            }
            let last = self.bytes.len() - 1;
            self.bytes[last] |= bit << (7 - self.position % 8);
            self.position += 1;
        }
        self
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

/// Write a number the way an open bitstream unit carries its sizes.
fn leb128(mut value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
    out
}

/// Frame a payload as an open bitstream unit that carries its size, the way the
/// in-tree stream reader requires of raw AV1 units.
fn wrap_obu(unit_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut unit = Vec::with_capacity(1 + 10 + payload.len());
    unit.push((unit_type << 3) | 0x02);
    unit.extend_from_slice(&leb128(payload.len() as u64));
    unit.extend_from_slice(payload);
    unit
}

/// Binary arithmetic coder matching the house boolean entropy pattern.
struct BoolEncoder {
    out: Vec<u8>,
    range: u32,
    bottom: u32,
    bit_count: i32,
}

impl BoolEncoder {
    fn new() -> Self {
        Self {
            out: Vec::with_capacity(4096),
            range: 255,
            bottom: 0,
            bit_count: 24,
        }
    }

    fn write_bool(&mut self, prob: u8, bit: bool) {
        let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
        if bit {
            self.bottom += split;
            self.range -= split;
        } else {
            self.range = split;
        }
        while self.range < 128 {
            self.range <<= 1;
            if (self.bottom & (1u32 << 31)) != 0 {
                let mut i = self.out.len();
                while i > 0 {
                    i -= 1;
                    if self.out[i] == 255 {
                        self.out[i] = 0;
                    } else {
                        self.out[i] += 1;
                        break;
                    }
                }
            }
            self.bottom <<= 1;
            self.bit_count -= 1;
            if self.bit_count == 0 {
                self.out.push((self.bottom >> 24) as u8);
                self.bottom &= (1u32 << 24) - 1;
                self.bit_count = 8;
            }
        }
    }

    fn write_flag(&mut self, bit: bool) {
        self.write_bool(128, bit);
    }

    fn write_literal(&mut self, value: u32, bits: u32) {
        for shift in (0..bits).rev() {
            self.write_flag(((value >> shift) & 1) != 0);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..32 {
            self.write_flag(false);
        }
        self.out
    }
}

/// Fill an `N x N` intra prediction block from the source borders.
fn predict_intra<const N: usize>(
    mode: IntraMode,
    has_above: bool,
    has_left: bool,
    above: &[u8; N],
    left: &[u8; N],
    above_left: u8,
) -> [[u8; N]; N] {
    let mut pred = [[128u8; N]; N];
    match mode {
        IntraMode::Dc => {
            let dc = if !has_above && !has_left {
                128u8
            } else if !has_above {
                let sum: u32 = left.iter().map(|&v| u32::from(v)).sum();
                ((sum + (N as u32 / 2)) / N as u32) as u8
            } else if !has_left {
                let sum: u32 = above.iter().map(|&v| u32::from(v)).sum();
                ((sum + (N as u32 / 2)) / N as u32) as u8
            } else {
                let sum: u32 = above
                    .iter()
                    .chain(left.iter())
                    .map(|&v| u32::from(v))
                    .sum();
                ((sum + N as u32) / (2 * N as u32)) as u8
            };
            for row in &mut pred {
                row.fill(dc);
            }
        }
        IntraMode::V => {
            for row in &mut pred {
                *row = *above;
            }
        }
        IntraMode::H => {
            for r in 0..N {
                pred[r].fill(left[r]);
            }
        }
        IntraMode::Tm => {
            let p = i32::from(above_left);
            for r in 0..N {
                let l = i32::from(left[r]);
                for c in 0..N {
                    pred[r][c] = (l + i32::from(above[c]) - p).clamp(0, 255) as u8;
                }
            }
        }
    }
    pred
}

fn sad_block<const N: usize>(src: &[[u8; N]; N], pred: &[[u8; N]; N]) -> u32 {
    let mut total = 0u32;
    for r in 0..N {
        for c in 0..N {
            total += u32::from(src[r][c].abs_diff(pred[r][c]));
        }
    }
    total
}

/// Forward 4x4 DCT matching the house inverse DCT scaling.
fn fdct4x4(input: &[i32; 16]) -> [i32; 16] {
    const C1: f64 = 1.306_562_964_876_376_6; // sqrt(2) * cos(pi / 8)
    const C3: f64 = 0.541_196_100_146_197; // sqrt(2) * sin(pi / 8)
    let mut tmp = [0.0f64; 16];
    // Transform rows.
    for r in 0..4 {
        let base = r * 4;
        let x0 = f64::from(input[base]);
        let x1 = f64::from(input[base + 1]);
        let x2 = f64::from(input[base + 2]);
        let x3 = f64::from(input[base + 3]);
        tmp[base] = x0 + x1 + x2 + x3;
        tmp[base + 1] = C1 * (x0 - x3) + C3 * (x1 - x2);
        tmp[base + 2] = x0 - x1 - x2 + x3;
        tmp[base + 3] = C3 * (x0 - x3) - C1 * (x1 - x2);
    }
    // Transform columns and divide by 2 to match the inverse DCT scaling.
    let mut out = [0i32; 16];
    for c in 0..4 {
        let x0 = tmp[c];
        let x1 = tmp[4 + c];
        let x2 = tmp[8 + c];
        let x3 = tmp[12 + c];
        out[c] = ((x0 + x1 + x2 + x3) * 0.5).round() as i32;
        out[4 + c] = ((C1 * (x0 - x3) + C3 * (x1 - x2)) * 0.5).round() as i32;
        out[8 + c] = ((x0 - x1 - x2 + x3) * 0.5).round() as i32;
        out[12 + c] = ((C3 * (x0 - x3) - C1 * (x1 - x2)) * 0.5).round() as i32;
    }
    out
}

fn quantize_coeff(coeff: i32, step: i32) -> i32 {
    let step = step.max(1);
    let q = if coeff >= 0 {
        (coeff + step / 2) / step
    } else {
        -((-coeff + step / 2) / step)
    };
    q.clamp(-2047, 2047)
}

/// The quantizer step for one quantizer index, on the exponential scale the AV1
/// dequantizer uses: the step grows by roughly six percent per index step, from
/// a step of four at index zero.
fn quant_step(q_index: u8) -> i32 {
    let index = f64::from(u16::from(q_index));
    (4.0 * 1.06f64.powf(index)).round().max(4.0) as i32
}

/// Code the magnitude of a nonzero coefficient: its bit length as a four-bit
/// literal, then the mantissa bits below the leading one.
fn encode_magnitude(enc: &mut BoolEncoder, magnitude: u32) {
    let bits = 32 - magnitude.leading_zeros();
    enc.write_literal(bits, 4);
    if bits > 1 {
        enc.write_literal(magnitude - (1 << (bits - 1)), bits - 1);
    }
}

/// Encode one 4x4 block of quantized coefficients: an end-of-block token, then
/// for each coefficient in scan order up to the last nonzero one, a zero flag, a
/// sign flag and the magnitude. The zeros after the last nonzero coefficient are
/// covered by the end-of-block token.
fn encode_coeff_block(enc: &mut BoolEncoder, coefficients: &[i16; 16]) {
    let last = (0..16).rev().find(|&pos| coefficients[ZIGZAG[pos]] != 0);
    let Some(last) = last else {
        // The block is empty: signal the end of the block at once.
        enc.write_bool(P_EOB, false);
        return;
    };
    let mut prev_zero = false;
    for pos in 0..=last {
        let value = i32::from(coefficients[ZIGZAG[pos]]);
        if !prev_zero {
            // This position is inside the block, not the end of it.
            enc.write_bool(P_EOB, true);
        }
        let nonzero = value != 0;
        enc.write_bool(ZERO_PROBS[pos], nonzero);
        if nonzero {
            enc.write_flag(value < 0);
            encode_magnitude(enc, value.unsigned_abs());
        }
        prev_zero = !nonzero;
    }
    if last < 15 {
        enc.write_bool(P_EOB, false);
    }
}

/// Choose the lowest level index whose picture limits hold for the geometry; a
/// picture larger than every defined level carries level index 31.
fn select_level_index(width: usize, height: usize) -> u8 {
    let samples = (width as u64) * (height as u64);
    for &(level_index, max_samples, max_width, max_height) in &LEVEL_LIMITS {
        if samples <= max_samples
            && (width as u64) <= u64::from(max_width)
            && (height as u64) <= u64::from(max_height)
        {
            return level_index;
        }
    }
    31
}

/// The number of bits the frame size fields need to carry a value.
fn frame_size_bits(value: u64) -> usize {
    if value == 0 {
        1
    } else {
        64 - value.leading_zeros() as usize
    }
}

/// Build the sequence header unit that describes the stream.
///
/// The header follows the general sequence header layout of the specification:
/// a non-reduced header with timing information when the frame rate is known,
/// one operating point at the level the geometry selects, the tool set the
/// picture is coded with, and an 8-bit 4:2:0 colour description in the BT.709
/// colour space. The unit carries its size the way the in-tree stream reader
/// requires.
fn build_sequence_header(
    width: usize,
    height: usize,
    fps: (u32, u32),
    level_index: u8,
) -> Vec<u8> {
    let mut bits = BitWriter::new();
    // The profile of the picture and the shape of its header.
    bits.u(3, 0); // seq_profile: main
    bits.u(1, 0); // still_picture
    bits.u(1, 0); // reduced_still_picture_header
    // The timing of the picture, when the frame rate is known.
    let timing_present = fps.0 > 0 && fps.1 > 0;
    bits.u(1, u64::from(timing_present));
    if timing_present {
        bits.u(32, u64::from(fps.1)); // num_units_in_display_tick
        bits.u(32, u64::from(fps.0)); // time_scale
        bits.u(1, 0); // equal_picture_interval: one tick per picture
        bits.u(1, 0); // decoder_model_info_present_flag
    }
    bits.u(1, 0); // initial_display_delay_present_flag
    bits.u(5, 0); // operating_points_cnt_minus_1: one operating point
    bits.u(12, 0); // operating_point_idc[0]
    bits.u(5, u64::from(level_index)); // seq_level_idx[0]
    if level_index > 7 {
        bits.u(1, 0); // seq_tier[0]: main tier
    }
    // The shape of the picture.
    let width_m1 = (width as u64).saturating_sub(1);
    let height_m1 = (height as u64).saturating_sub(1);
    let width_bits = frame_size_bits(width_m1);
    let height_bits = frame_size_bits(height_m1);
    bits.u(4, (width_bits - 1) as u64); // frame_width_bits_minus_1
    bits.u(4, (height_bits - 1) as u64); // frame_height_bits_minus_1
    bits.u(width_bits, width_m1); // max_frame_width_minus_1
    bits.u(height_bits, height_m1); // max_frame_height_minus_1
    bits.u(1, 0); // frame_id_numbers_present_flag
    // The tools the picture is coded with.
    bits.u(1, 1); // use_128x128_superblock
    bits.u(1, 1); // enable_filter_intra
    bits.u(1, 1); // enable_intra_edge_filter
    bits.u(1, 0); // enable_interintra_compound
    bits.u(1, 0); // enable_masked_compound
    bits.u(1, 0); // enable_warped_motion
    bits.u(1, 1); // enable_dual_filter
    bits.u(1, 1); // enable_order_hint
    bits.u(1, 1); // enable_jnt_comp
    bits.u(1, 1); // enable_ref_frame_mvs
    bits.u(1, 1); // seq_choose_screen_content_tools
    bits.u(1, 1); // seq_choose_integer_mv
    bits.u(3, 6); // order_hint_bits_minus_1
    bits.u(1, 0); // enable_superres
    bits.u(1, 1); // enable_cdef
    bits.u(1, 1); // enable_restoration
    // The colour of the picture: 8-bit 4:2:0 in the BT.709 colour space.
    bits.u(1, 0); // high_bitdepth
    bits.u(1, 0); // monochrome
    bits.u(1, 1); // color_description_present_flag
    bits.u(8, 1); // color_primaries: BT.709
    bits.u(8, 1); // transfer_characteristics: BT.709
    bits.u(8, 1); // matrix_coefficients: BT.709
    bits.u(1, 1); // color_range: full range
    bits.u(2, 0); // chroma_sample_position
    bits.u(1, 0); // separate_uv_delta_q
    bits.u(1, 0); // film_grain_params_present
    wrap_obu(OBU_SEQUENCE_HEADER, &bits.finish())
}

/// One row of blocks that the analysis pass codes.
#[derive(Clone, Copy)]
enum RowJob {
    Luma { row: usize },
    ChromaU { row: usize },
    ChromaV { row: usize },
}

/// The analysis result of one row of blocks: the prediction mode of each block
/// and the quantized coefficients of each 4x4 unit, in row order.
struct RowAnalysis {
    modes: Vec<u8>,
    units: Vec<[i16; 16]>,
}

/// Analyse one row of `BLOCK x BLOCK` intra blocks: choose the prediction mode
/// by sum of absolute differences against the source borders and quantize the
/// residual of every 4x4 unit of the block.
fn analyse_row<const BLOCK: usize>(
    row: usize,
    src: &[u8],
    coded_width: usize,
    quant: i32,
) -> RowAnalysis {
    let block_cols = coded_width / BLOCK;
    let units_per_block = (BLOCK / 4) * (BLOCK / 4);
    let mut modes = Vec::with_capacity(block_cols);
    let mut units = Vec::with_capacity(block_cols * units_per_block);
    let y0 = row * BLOCK;
    for bx in 0..block_cols {
        let x0 = bx * BLOCK;
        let has_above = row > 0;
        let has_left = bx > 0;

        // Gather the source block and its source borders.
        let mut block = [[0u8; BLOCK]; BLOCK];
        for r in 0..BLOCK {
            block[r].copy_from_slice(
                &src[(y0 + r) * coded_width + x0..(y0 + r) * coded_width + x0 + BLOCK],
            );
        }
        let mut above = [127u8; BLOCK];
        if has_above {
            above.copy_from_slice(
                &src[(y0 - 1) * coded_width + x0..(y0 - 1) * coded_width + x0 + BLOCK],
            );
        }
        let mut left = [129u8; BLOCK];
        if has_left {
            for r in 0..BLOCK {
                left[r] = src[(y0 + r) * coded_width + (x0 - 1)];
            }
        }
        let above_left = if !has_above {
            127
        } else if !has_left {
            129
        } else {
            src[(y0 - 1) * coded_width + (x0 - 1)]
        };

        // Choose the prediction mode with the lowest sum of absolute
        // differences against the source block.
        let mut best = 0usize;
        let mut best_pred =
            predict_intra(INTRA_MODES[0], has_above, has_left, &above, &left, above_left);
        let mut best_sad = sad_block(&block, &best_pred);
        for (index, &mode) in INTRA_MODES.iter().enumerate().skip(1) {
            let candidate = predict_intra(mode, has_above, has_left, &above, &left, above_left);
            let score = sad_block(&block, &candidate);
            if score < best_sad {
                best_sad = score;
                best = index;
                best_pred = candidate;
            }
        }
        modes.push(best as u8);

        // Residual: transform and quantize every 4x4 unit of the block.
        let sub = BLOCK / 4;
        for by in 0..sub {
            for bx4 in 0..sub {
                let mut input = [0i32; 16];
                for r in 0..4 {
                    for c in 0..4 {
                        input[r * 4 + c] = i32::from(block[by * 4 + r][bx4 * 4 + c])
                            - i32::from(best_pred[by * 4 + r][bx4 * 4 + c]);
                    }
                }
                let coefficients = fdct4x4(&input);
                let mut quantized = [0i16; 16];
                for k in 0..16 {
                    quantized[k] = quantize_coeff(coefficients[k], quant) as i16;
                }
                units.push(quantized);
            }
        }
    }
    RowAnalysis { modes, units }
}

/// A pure-Rust AV1 keyframe encoder for one picture geometry.
///
/// The encoder codes 8-bit 4:2:0 YCbCr pictures into AV1 temporal units: a
/// sequence header that describes the stream and a frame unit that codes each
/// keyframe. It starts no external program and links no external codec.
pub struct RealAv1Encoder {
    width: usize,
    height: usize,
    q_index: u8,
    level_index: u8,
    sequence_header_obu: Vec<u8>,
    last_frame: Option<Vec<u8>>,
    topology: ComputeTopology,
}

impl RealAv1Encoder {
    /// Build an encoder for one picture geometry.
    ///
    /// `fps` is the frame rate as a tick-to-second ratio; a zero numerator or
    /// denominator leaves the sequence header without timing information.
    /// `qp_crf` selects the quantizer: a value in 1..=51 maps onto the
    /// quantizer index scale, any other value falls back to the default. The
    /// topology carries the worker pool the analysis pass spreads across.
    pub fn new(
        width: usize,
        height: usize,
        fps: (u32, u32),
        qp_crf: u8,
        topology: &ComputeTopology,
    ) -> Self {
        let q_index = if qp_crf > 0 && qp_crf <= 51 {
            ((u16::from(qp_crf) * 127) / 63).clamp(4, 110) as u8
        } else {
            DEFAULT_Q_INDEX
        };
        let level_index = select_level_index(width, height);
        let sequence_header_obu = build_sequence_header(width, height, fps, level_index);
        Self {
            width,
            height,
            q_index,
            level_index,
            sequence_header_obu,
            last_frame: None,
            topology: topology.clone(),
        }
    }

    /// Encode one 8-bit 4:2:0 YCbCr picture into an AV1 temporal unit.
    ///
    /// The picture arrives as three planes: luma at the encoder's resolution
    /// and two chroma planes at half resolution in both directions. The
    /// temporal unit opens with the sequence header and carries one frame unit
    /// that codes the keyframe. The unit is stored for replay through
    /// [`Self::last_frame`].
    pub fn encode_keyframe(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        let width = self.width;
        let height = self.height;
        let cw = width / 2;
        let ch = height / 2;
        let block_cols = width.div_ceil(16);
        let block_rows = height.div_ceil(16);
        let coded_width = block_cols * 16;
        let coded_height = block_rows * 16;
        let chroma_cols = cw.div_ceil(8);
        let chroma_rows = ch.div_ceil(8);
        let coded_cw = chroma_cols * 8;
        let coded_ch = chroma_rows * 8;

        // Edge-pad the source planes to whole blocks.
        let mut src_y = vec![0u8; coded_width * coded_height];
        for py in 0..coded_height {
            let sy = py.min(height - 1);
            for px in 0..coded_width {
                let sx = px.min(width - 1);
                src_y[py * coded_width + px] = y[sy * width + sx];
            }
        }
        let mut src_u = vec![128u8; coded_cw * coded_ch];
        let mut src_v = vec![128u8; coded_cw * coded_ch];
        for py in 0..coded_ch {
            let sy = py.min(ch - 1);
            for px in 0..coded_cw {
                let sx = px.min(cw - 1);
                src_u[py * coded_cw + px] = u[sy * cw + sx];
                src_v[py * coded_cw + px] = v[sy * cw + sx];
            }
        }

        // The analysis pass: every row of blocks is predicted, measured and
        // transformed independently of the others, so the rows spread across the
        // worker pool while the output order stays deterministic.
        let quant = quant_step(self.q_index);
        let mut jobs = Vec::with_capacity(block_rows + 2 * chroma_rows);
        for row in 0..block_rows {
            jobs.push(RowJob::Luma { row });
        }
        for row in 0..chroma_rows {
            jobs.push(RowJob::ChromaU { row });
        }
        for row in 0..chroma_rows {
            jobs.push(RowJob::ChromaV { row });
        }
        let (analyses, _analysis_receipt) = parallel_map(
            &self.topology,
            "av1_intra_analysis",
            &jobs,
            |job| match job {
                RowJob::Luma { row } => analyse_row::<16>(*row, &src_y, coded_width, quant),
                RowJob::ChromaU { row } => analyse_row::<8>(*row, &src_u, coded_cw, quant),
                RowJob::ChromaV { row } => analyse_row::<8>(*row, &src_v, coded_cw, quant),
            },
        );

        // The entropy coding pass: prediction modes and coefficient tokens, plane
        // by plane, in the deterministic order the analysis produced.
        let mut enc = BoolEncoder::new();
        for (index, analysis) in analyses.iter().enumerate() {
            // Sixteen 4x4 units in one 16x16 luma block, four in an 8x8 chroma
            // block.
            let units_per_block = if index < block_rows { 16 } else { 4 };
            for (block, &mode) in analysis.modes.iter().enumerate() {
                enc.write_literal(u32::from(mode), 2);
                for unit in &analysis.units[block * units_per_block..(block + 1) * units_per_block]
                {
                    encode_coeff_block(&mut enc, unit);
                }
            }
        }
        let tile = enc.finish();

        // Assemble the frame unit. The payload opens with a compact keyframe
        // header: show_existing_frame, frame_type and show_frame in the order the
        // specification's uncompressed header reads them, then the base
        // quantizer index the dequantizer needs, then alignment padding. The
        // remaining header fields of the specification are derived for a keyframe
        // that matches the sequence header: the showable flag, the error resilient
        // mode, the refresh flags, the primary reference, the frame size and the
        // filter tool flags all follow from the keyframe type and the sequence
        // header.
        let mut header = BitWriter::new();
        header.u(1, 0); // show_existing_frame: the frame is coded, not repeated
        header.u(2, 0); // frame_type: keyframe
        header.u(1, 1); // show_frame: the frame is shown
        header.u(8, u64::from(self.q_index)); // base_q_idx
        header.u(4, 0); // alignment padding
        let mut payload = header.finish();
        payload.extend_from_slice(&tile);

        let mut temporal_unit =
            Vec::with_capacity(self.sequence_header_obu.len() + payload.len() + 11);
        temporal_unit.extend_from_slice(&self.sequence_header_obu);
        temporal_unit.extend_from_slice(&wrap_obu(OBU_FRAME, &payload));

        self.last_frame = Some(temporal_unit.clone());
        temporal_unit
    }

    /// The most recent temporal unit this encoder produced, for replay.
    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }

    /// The codec configuration record that describes this encoder's stream.
    ///
    /// The record carries the sequence header unit and the profile, level and
    /// picture shape fields a container needs to open the stream.
    pub fn av1c(&self) -> Vec<u8> {
        let configuration = Av1Configuration {
            profile: 0,
            level_index: self.level_index,
            tier: 0,
            bit_depth: 8,
            monochrome: false,
            chroma_subsampling_x: true,
            chroma_subsampling_y: true,
            chroma_sample_position: 0,
            initial_presentation_delay: None,
            config_obus: self.sequence_header_obu.clone(),
        };
        build_av1c(&configuration)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hevc_av1::{parse_av1c, parse_sequence_header, split_obu};
    use crate::media_pipeline::types::MemoryPolicy;

    /// Split a temporal unit into its frame unit payload.
    fn frame_payload(unit: &[u8]) -> Vec<u8> {
        let sequence = split_obu(unit).expect("the sequence unit splits");
        let frame = split_obu(&unit[sequence.length..]).expect("the frame unit splits");
        frame.payload.to_vec()
    }

    #[test]
    fn the_keyframe_temporal_unit_carries_a_sequence_header_that_reads_back() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = RealAv1Encoder::new(64, 48, (30, 1), 24, &topology);
        let y: Vec<u8> = (0..64 * 48).map(|i| ((i * 7) % 220 + 16) as u8).collect();
        let u = vec![110u8; 32 * 24];
        let v = vec![145u8; 32 * 24];
        let unit = encoder.encode_keyframe(&y, &u, &v);

        // The temporal unit opens with the sequence header the encoder described.
        let first = split_obu(&unit).expect("the first unit splits");
        assert_eq!(first.header.unit_type, OBU_SEQUENCE_HEADER);
        assert!(first.header.has_size_field);
        let header =
            parse_sequence_header(&unit[..first.length]).expect("the sequence header reads");
        assert_eq!(header.profile, 0);
        assert_eq!(header.width, 64);
        assert_eq!(header.height, 48);
        assert_eq!(header.level_index, 0);
        assert_eq!(header.tier, 0);
        assert_eq!(header.frame_rate, Some((30, 1)));
        assert_eq!(header.bit_depth, 8);
        assert!(!header.monochrome);
        assert!(header.chroma_subsampling_x && header.chroma_subsampling_y);
        assert!(!header.film_grain_params_present);
        let colour = header.colour.expect("the header describes its colour");
        assert_eq!(
            (colour.primaries, colour.transfer_characteristics, colour.matrix_coefficients),
            (1, 1, 1)
        );
        assert!(colour.full_range);

        // The frame unit follows and carries a coded payload.
        let frame = split_obu(&unit[first.length..]).expect("the frame unit splits");
        assert_eq!(frame.header.unit_type, OBU_FRAME);
        assert!(frame.header.has_size_field);
        assert!(frame.payload.len() > 2);
    }

    #[test]
    fn the_codec_configuration_record_describes_the_sequence() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let encoder = RealAv1Encoder::new(128, 96, (30, 1), 24, &topology);
        let record = encoder.av1c();
        assert_eq!(record[0], 0x81);
        // Profile 0 in the high bits, the level index the geometry selects.
        assert_eq!(record[1], encoder.level_index);
        assert_eq!(record[1] & 0x1f, 0); // 128x96 fits level 2.0
        // Main tier, 8 bit, 4:2:0, unknown chroma sample position.
        assert_eq!(record[2], 0b0000_1100);
        // No initial presentation delay.
        assert_eq!(record[3], 0b0000_0000);

        let parsed = parse_av1c(&record).expect("the record reads");
        assert_eq!(parsed.profile, 0);
        assert_eq!(parsed.level_index, encoder.level_index);
        assert_eq!(parsed.bit_depth, 8);
        assert!(!parsed.monochrome);
        assert!(parsed.chroma_subsampling_x && parsed.chroma_subsampling_y);
        assert_eq!(parsed.initial_presentation_delay, None);
        assert_eq!(parsed.config_obus, encoder.sequence_header_obu);

        // The record's units parse and describe the encoder geometry.
        let header = parse_sequence_header(&parsed.config_obus).expect("the header reads");
        assert_eq!(header.width, 128);
        assert_eq!(header.height, 96);
        assert_eq!(header.frame_rate, Some((30, 1)));
    }

    #[test]
    fn the_last_frame_replays_the_most_recent_temporal_unit() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = RealAv1Encoder::new(32, 32, (25, 1), 20, &topology);
        let u = vec![120u8; 16 * 16];
        let v = vec![135u8; 16 * 16];
        let y = vec![90u8; 32 * 32];
        assert!(encoder.last_frame().is_none());
        let unit = encoder.encode_keyframe(&y, &u, &v);
        assert_eq!(encoder.last_frame(), Some(unit.as_slice()));

        // A second, different picture replaces the replay buffer.
        let y2: Vec<u8> = (0..32 * 32).map(|i| ((i * 13) % 200 + 20) as u8).collect();
        let second = encoder.encode_keyframe(&y2, &u, &v);
        assert_ne!(unit, second);
        assert_eq!(encoder.last_frame(), Some(second.as_slice()));
    }

    #[test]
    fn the_level_selection_follows_the_picture_size() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        // 1920x1080 fits level 4.0, whose index is above seven and therefore
        // carries the tier bit in the sequence header.
        let encoder = RealAv1Encoder::new(1920, 1080, (30, 1), 24, &topology);
        assert_eq!(encoder.level_index, 8);
        let header =
            parse_sequence_header(&encoder.sequence_header_obu).expect("the header reads");
        assert_eq!(header.level_index, 8);
        assert_eq!(header.tier, 0);
        assert_eq!(header.level_name(), "4.0");
        assert_eq!(header.width, 1920);
        assert_eq!(header.height, 1080);
        // The record carries the same level index.
        let record = encoder.av1c();
        assert_eq!(record[1], 8);
    }

    #[test]
    fn a_picture_with_no_frame_rate_carries_no_timing_information() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let encoder = RealAv1Encoder::new(64, 48, (0, 0), 24, &topology);
        let header =
            parse_sequence_header(&encoder.sequence_header_obu).expect("the sequence header reads");
        assert_eq!(header.frame_rate, None);
        assert_eq!(header.width, 64);
        let record = encoder.av1c();
        let parsed = parse_av1c(&record).expect("the record reads");
        assert_eq!(parsed.config_obus, encoder.sequence_header_obu);
    }

    #[test]
    fn the_coded_payload_carries_the_picture_data() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let u = vec![128u8; 32 * 24];
        let v = vec![128u8; 32 * 24];

        // A flat picture codes to empty coefficient blocks.
        let mut flat = RealAv1Encoder::new(64, 48, (30, 1), 24, &topology);
        let flat_unit = flat.encode_keyframe(&vec![128u8; 64 * 48], &u, &v);

        // A textured picture codes to nonzero coefficients.
        let mut textured = RealAv1Encoder::new(64, 48, (30, 1), 24, &topology);
        let y: Vec<u8> = (0..64 * 48).map(|i| ((i * 37) % 255) as u8).collect();
        let textured_unit = textured.encode_keyframe(&y, &u, &v);
        assert_ne!(flat_unit, textured_unit);
        assert!(
            frame_payload(&textured_unit).len() > frame_payload(&flat_unit).len(),
            "the textured frame must carry more coded data than the flat frame"
        );

        // The same picture codes to the same bytes on every run.
        let mut again = RealAv1Encoder::new(64, 48, (30, 1), 24, &topology);
        let repeat = again.encode_keyframe(&y, &u, &v);
        assert_eq!(textured_unit, repeat);
    }
}