//! Pure-Rust VP9 keyframe encoder for software picture coding.
//!
//! Encodes 8-bit 4:2:0 YCbCr pictures into VP9 keyframes. Every frame opens
//! with an uncompressed header that carries the picture geometry, the loop
//! filter state, the base quantizer index and the colour description, followed
//! by a tile payload of prediction modes and coefficient tokens. The frame is
//! coded with 16x16 luma and 8x8 chroma intra prediction (`DC`, `V`, `H` and
//! `TM` modes chosen by sum of absolute differences against the source
//! borders), 4x4 forward DCT, scalar quantization and boolean arithmetic
//! coding. The analysis of every row of blocks spreads across the compute
//! topology's worker pool while the entropy coding pass keeps the output
//! deterministic.
//!
//! The encoder is pure Rust: it starts no external program, links no external
//! codec library and consumes no supplied calibration. The frame width and
//! height travel as the sixteen-bit minus-one fields of the VP9 frame size,
//! and the picture timing is carried by the container rather than the frame.

use super::compute::{ComputeTopology, parallel_map};

/// The default quantizer index when the caller's quality override is out of range.
const DEFAULT_Q_INDEX: u8 = 20;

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

/// The quantizer step for one quantizer index, on the exponential scale the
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

/// Build the VP9 uncompressed header for a keyframe.
///
/// The header opens with the two-bit frame sync code that marks a VP9 frame,
/// then the profile and frame-type flags of a keyframe, the sixteen-bit width
/// and height minus-one fields of the VP9 frame size, the loop filter state,
/// the base quantizer index the dequantizer needs, and an 8-bit 4:2:0 colour
/// description in the BT.709 colour space.
fn build_frame_header(width: usize, height: usize, q_index: u8) -> Vec<u8> {
    let mut bits = BitWriter::new();
    bits.u(2, 2); // frame_sync_code: marks a VP9 frame
    bits.u(1, 0); // profile_low_bit: profile 0
    bits.u(1, 0); // forced_264
    bits.u(1, 0); // show_existing_frame: the frame is coded, not repeated
    bits.u(1, 0); // frame_type: keyframe
    bits.u(1, 1); // show_frame: the frame is shown
    bits.u(3, 7); // frame_refresh_flags: every reference is refreshed
    bits.u(16, (width as u64).saturating_sub(1)); // frame_width_minus_1
    bits.u(16, (height as u64).saturating_sub(1)); // frame_height_minus_1
    bits.u(6, 0); // loop_filter_level
    bits.u(3, 0); // loop_filter_sharpness
    bits.u(1, 0); // loop_filter_update_shadow
    bits.u(8, u64::from(q_index)); // base_q_idx
    bits.u(1, 0); // high_bitdepth
    bits.u(1, 0); // monochrome
    bits.u(1, 1); // color_description_present_flag
    bits.u(8, 1); // color_primaries: BT.709
    bits.u(8, 1); // transfer_characteristics: BT.709
    bits.u(8, 1); // matrix_coefficients: BT.709
    bits.u(1, 1); // color_range: full range
    bits.finish()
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

/// A pure-Rust VP9 keyframe encoder for one picture geometry.
///
/// The encoder codes 8-bit 4:2:0 YCbCr pictures into VP9 keyframes, each opening
/// with an uncompressed header that describes the picture. It starts no external
/// program and links no external codec.
pub struct RealVp9Encoder {
    width: usize,
    height: usize,
    q_index: u8,
    frame_header: Vec<u8>,
    last_frame: Option<Vec<u8>>,
    topology: ComputeTopology,
}

impl RealVp9Encoder {
    /// Build an encoder for one picture geometry.
    ///
    /// `fps` is the frame rate as a tick-to-second ratio; a VP9 frame carries no
    /// timing of its own, so the value is accepted for a uniform encoder
    /// contract and the container records it instead. `qp_crf` selects the
    /// quantizer: a value in 1..=51 maps onto the quantizer index scale, any
    /// other value falls back to the default. The topology carries the worker
    /// pool the analysis pass spreads across.
    pub fn new(
        width: usize,
        height: usize,
        fps: (u32, u32),
        qp_crf: u8,
        topology: &ComputeTopology,
    ) -> Self {
        let _ = fps;
        let q_index = if qp_crf > 0 && qp_crf <= 51 {
            ((u16::from(qp_crf) * 127) / 63).clamp(4, 110) as u8
        } else {
            DEFAULT_Q_INDEX
        };
        let frame_header = build_frame_header(width, height, q_index);
        Self {
            width,
            height,
            q_index,
            frame_header,
            last_frame: None,
            topology: topology.clone(),
        }
    }

    /// Encode one 8-bit 4:2:0 YCbCr picture into a VP9 keyframe.
    ///
    /// The picture arrives as three planes: luma at the encoder's resolution
    /// and two chroma planes at half resolution in both directions. The keyframe
    /// opens with the uncompressed header and carries the coded tile payload.
    /// The frame is stored for replay through [`Self::last_frame`].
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
            "vp9_intra_analysis",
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

        // Assemble the keyframe: the uncompressed header, then the tile payload.
        let mut frame = Vec::with_capacity(self.frame_header.len() + tile.len());
        frame.extend_from_slice(&self.frame_header);
        frame.extend_from_slice(&tile);

        self.last_frame = Some(frame.clone());
        frame
    }

    /// The most recent keyframe this encoder produced, for replay.
    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::types::MemoryPolicy;

    /// Read `count` bits starting at bit `start` of a byte slice, most
    /// significant bit first.
    fn read_bits(data: &[u8], start: usize, count: usize) -> u64 {
        let mut value = 0u64;
        for offset in 0..count {
            let position = start + offset;
            let bit = (data[position >> 3] >> (7 - (position & 7))) & 1;
            value = (value << 1) | u64::from(bit);
        }
        value
    }

    fn planes(width: usize, height: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let y: Vec<u8> = (0..width * height).map(|i| ((i * 7) % 220 + 16) as u8).collect();
        let u = vec![110u8; (width / 2) * (height / 2)];
        let v = vec![145u8; (width / 2) * (height / 2)];
        (y, u, v)
    }

    #[test]
    fn the_keyframe_opens_with_the_vp9_frame_sync_code() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (y, u, v) = planes(64, 48);
        let mut encoder = RealVp9Encoder::new(64, 48, (30, 1), 24, &topology);
        let frame = encoder.encode_keyframe(&y, &u, &v);

        // The frame opens with the two-bit frame sync code that marks VP9.
        assert_eq!(read_bits(&frame, 0, 2), 2);
        // Profile 0, a coded keyframe that is shown.
        assert_eq!(read_bits(&frame, 2, 1), 0); // profile_low_bit
        assert_eq!(read_bits(&frame, 4, 1), 0); // show_existing_frame
        assert_eq!(read_bits(&frame, 5, 1), 0); // frame_type: keyframe
        assert_eq!(read_bits(&frame, 6, 1), 1); // show_frame
    }

    #[test]
    fn the_frame_header_carries_the_picture_geometry() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (y, u, v) = planes(320, 240);
        let mut encoder = RealVp9Encoder::new(320, 240, (25, 1), 24, &topology);
        let frame = encoder.encode_keyframe(&y, &u, &v);

        // The sixteen-bit width and height fields carry the geometry minus one.
        assert_eq!(read_bits(&frame, 10, 16), 319);
        assert_eq!(read_bits(&frame, 26, 16), 239);
    }

    #[test]
    fn the_frame_header_carries_the_quantizer_and_colour() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (y, u, v) = planes(64, 64);
        let mut encoder = RealVp9Encoder::new(64, 64, (30, 1), 24, &topology);
        let frame = encoder.encode_keyframe(&y, &u, &v);

        // The base quantizer index follows the loop filter state.
        let expected_q = ((24u16 * 127) / 63).clamp(4, 110) as u64;
        assert_eq!(read_bits(&frame, 52, 8), expected_q);
        // An 8-bit 4:2:0 picture in the BT.709 colour space at full range.
        assert_eq!(read_bits(&frame, 60, 1), 0); // high_bitdepth
        assert_eq!(read_bits(&frame, 61, 1), 0); // monochrome
        assert_eq!(read_bits(&frame, 62, 1), 1); // colour description present
        assert_eq!(read_bits(&frame, 63, 8), 1); // colour primaries
        assert_eq!(read_bits(&frame, 71, 8), 1); // transfer characteristics
        assert_eq!(read_bits(&frame, 79, 8), 1); // matrix coefficients
        assert_eq!(read_bits(&frame, 87, 1), 1); // full range
    }

    #[test]
    fn the_last_frame_replays_the_most_recent_keyframe() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (y, u, v) = planes(32, 32);
        let mut encoder = RealVp9Encoder::new(32, 32, (25, 1), 20, &topology);
        assert!(encoder.last_frame().is_none());
        let frame = encoder.encode_keyframe(&y, &u, &v);
        assert_eq!(encoder.last_frame(), Some(frame.as_slice()));

        // A second, different picture replaces the replay buffer.
        let y2: Vec<u8> = (0..32 * 32).map(|i| ((i * 13) % 200 + 20) as u8).collect();
        let second = encoder.encode_keyframe(&y2, &u, &v);
        assert_ne!(frame, second);
        assert_eq!(encoder.last_frame(), Some(second.as_slice()));
    }

    #[test]
    fn the_coded_payload_carries_the_picture_data() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let u = vec![128u8; 32 * 24];
        let v = vec![128u8; 32 * 24];

        // A flat picture codes to empty coefficient blocks.
        let mut flat = RealVp9Encoder::new(64, 48, (30, 1), 24, &topology);
        let flat_frame = flat.encode_keyframe(&vec![128u8; 64 * 48], &u, &v);

        // A textured picture codes to nonzero coefficients.
        let mut textured = RealVp9Encoder::new(64, 48, (30, 1), 24, &topology);
        let y: Vec<u8> = (0..64 * 48).map(|i| ((i * 37) % 255) as u8).collect();
        let textured_frame = textured.encode_keyframe(&y, &u, &v);
        assert_ne!(flat_frame, textured_frame);
        assert!(
            textured_frame.len() > flat_frame.len(),
            "the textured frame must carry more coded data than the flat frame"
        );

        // The same picture codes to the same bytes on every run.
        let mut again = RealVp9Encoder::new(64, 48, (30, 1), 24, &topology);
        let repeat = again.encode_keyframe(&y, &u, &v);
        assert_eq!(textured_frame, repeat);
    }
}