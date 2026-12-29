//! The tier-1 coder of a JPEG 2000 code-block (ITU-T T.800 Annex D).
//!
//! A code-block is coded bit-plane by bit-plane in 4-row vertical stripes.
//! Every bit-plane runs three passes (except the most-significant bit-plane,
//! which runs only the cleanup pass):
//! 1. Significance propagation pass: codes insignificant coefficients that
//!    have at least one significant 8-connected neighbour.
//! 2. Magnitude refinement pass: codes one more magnitude bit of coefficients
//!    that were already significant in an earlier bit-plane.
//! 3. Cleanup pass: codes all remaining insignificant coefficients, grouping
//!    a full 4-sample column into a run when no 8-neighbour of the column is
//!    significant and none of its samples were coded in the current bit-plane.

use super::arithmetic::{Decoder, Encoder, CTXNO_AGG, CTXNO_MAG, CTXNO_SC, CTXNO_UNI, CTXNO_ZC};

/// Selective arithmetic coding bypass (LAZY).
pub const CBLKSTY_LAZY: u32 = 0x01;
/// Reset context probabilities on coding pass boundaries.
pub const CBLKSTY_RESET: u32 = 0x02;
/// Termination on each coding pass (TERMALL).
pub const CBLKSTY_TERMALL: u32 = 0x04;
/// Vertically stripe causal context formation (VSC).
pub const CBLKSTY_VSC: u32 = 0x08;
/// Predictable termination (PTERM).
pub const CBLKSTY_PTERM: u32 = 0x10;
/// Segmentation symbols after each cleanup pass (SEGSYM).
pub const CBLKSTY_SEGSYM: u32 = 0x20;

/// Subband orientation indices matching ITU-T T.800 Table D.1.
pub const ORIENT_LL: usize = 0;
pub const ORIENT_HL: usize = 1;
pub const ORIENT_LH: usize = 2;
pub const ORIENT_HH: usize = 3;

/// The significance context of a coefficient, indexed by the subband
/// orientation (0=LL, 1=HL, 2=LH, 3=HH), horizontal significant neighbours
/// (0..=2), vertical significant neighbours (0..=2), and diagonal significant
/// neighbours (0..=4). Matches ITU-T T.800 Table D.1.
#[rustfmt::skip]
const ZC: [[[[u8; 5]; 3]; 3]; 4] = [
    // LL band (and LH band)
    [
        [[0, 1, 2, 2, 2], [3, 3, 3, 3, 3], [4, 4, 4, 4, 4]],
        [[5, 6, 6, 6, 6], [7, 7, 7, 7, 7], [7, 7, 7, 7, 7]],
        [[8, 8, 8, 8, 8], [8, 8, 8, 8, 8], [8, 8, 8, 8, 8]],
    ],
    // HL band (horizontal and vertical roles swapped)
    [
        [[0, 1, 2, 2, 2], [5, 6, 6, 6, 6], [8, 8, 8, 8, 8]],
        [[3, 3, 3, 3, 3], [7, 7, 7, 7, 7], [8, 8, 8, 8, 8]],
        [[4, 4, 4, 4, 4], [7, 7, 7, 7, 7], [8, 8, 8, 8, 8]],
    ],
    // LH band
    [
        [[0, 1, 2, 2, 2], [3, 3, 3, 3, 3], [4, 4, 4, 4, 4]],
        [[5, 6, 6, 6, 6], [7, 7, 7, 7, 7], [7, 7, 7, 7, 7]],
        [[8, 8, 8, 8, 8], [8, 8, 8, 8, 8], [8, 8, 8, 8, 8]],
    ],
    // HH band
    [
        [[0, 3, 6, 8, 8], [1, 4, 7, 8, 8], [2, 5, 7, 8, 8]],
        [[1, 4, 7, 8, 8], [2, 5, 7, 8, 8], [2, 5, 7, 8, 8]],
        [[2, 5, 7, 8, 8], [2, 5, 7, 8, 8], [2, 5, 7, 8, 8]],
    ],
];

/// The sign context of a coefficient, indexed by (horizontal + 2) and
/// (vertical + 2) where negative significant neighbours add +1 and positive
/// significant neighbours add -1. Matches ITU-T T.800 Table D.3.
#[rustfmt::skip]
const SC: [[u8; 5]; 5] = [
    [13, 13, 12, 11, 11],
    [13, 13, 12, 11, 11],
    [10, 10,  9, 10, 10],
    [11, 11, 12, 13, 13],
    [11, 11, 12, 13, 13],
];

/// The state of one coefficient of a code-block.
#[derive(Clone, Copy, Default)]
struct Cell {
    significant: bool,
    negative: bool,
    refined: bool,
    coded: bool,
}

/// One contribution (codeword segment) of a code-block: the bytes and the
/// number of coding passes it carries.
#[derive(Clone, Copy, Debug)]
pub struct Segment<'a> {
    pub data: &'a [u8],
    pub passes: usize,
}

/// A code-block and its decoded coefficients.
pub struct Block {
    /// Width of the code-block in coefficients.
    pub w: usize,
    /// Height of the code-block in coefficients.
    pub h: usize,
    /// Reconstructed signed magnitudes shifted left by 1 bit (`2 * q + r`),
    /// where integer coefficients are `v / 2` and midpoint float coefficients
    /// are `(v as f64) * 0.5`.
    pub data: Vec<i64>,
    cells: Vec<Cell>,
}

/// Per-pass rate-distortion snapshot recorded during encoding.
#[derive(Clone, Debug)]
pub struct PassRateDistortion {
    /// 1-based pass count included up to this point.
    pub passes: usize,
    /// Exact flushed byte stream if truncated after this pass (for continuous MQ),
    /// or the individual terminated segment bytes for this pass (when `CBLKSTY_TERMALL` is set).
    pub bytes: Vec<u8>,
    /// Cumulative squared-error distortion reduction (in coefficient units^2).
    pub distortion_reduction: f64,
}

/// Full encoded output for a code-block, including optional per-pass truncation points.
#[derive(Clone, Debug)]
pub struct EncodedBlock {
    /// Complete flushed bitstream for all passes.
    pub data: Vec<u8>,
    /// Number of significant bit-planes (`0` means all-zero block).
    pub numbps: usize,
    /// Total number of coding passes (`0` if `numbps == 0`, else `3 * numbps - 2`).
    pub total_passes: usize,
    /// Optional per-pass truncation points (populated when rate control or multi-layer is requested).
    pub pass_snapshots: Vec<PassRateDistortion>,
}

impl Block {
    /// Creates an empty code-block of the given size.
    pub fn new(w: usize, h: usize) -> Self {
        Block {
            w,
            h,
            data: vec![0i64; w * h],
            cells: vec![Cell::default(); w * h],
        }
    }

    #[inline]
    fn cell(&self, x: isize, y: isize) -> Option<&Cell> {
        if x < 0 || y < 0 || x >= self.w as isize || y >= self.h as isize {
            return None;
        }
        Some(&self.cells[y as usize * self.w + x as usize])
    }

    #[inline]
    fn significant(&self, x: isize, y: isize) -> bool {
        self.cell(x, y).map(|c| c.significant).unwrap_or(false)
    }

    #[inline]
    fn negative(&self, x: isize, y: isize) -> bool {
        self.cell(x, y).map(|c| c.negative).unwrap_or(false)
    }

    #[inline]
    fn has_significant_neighbour(&self, x: usize, y: usize, south_blocked: bool) -> bool {
        let (px, py) = (x as isize, y as isize);
        let top = self.significant(px - 1, py - 1)
            || self.significant(px, py - 1)
            || self.significant(px + 1, py - 1);
        let mid = self.significant(px - 1, py) || self.significant(px + 1, py);
        if top || mid {
            return true;
        }
        if south_blocked {
            return false;
        }
        self.significant(px - 1, py + 1)
            || self.significant(px, py + 1)
            || self.significant(px + 1, py + 1)
    }

    /// The significance context of a coefficient (T.800 Table D.1).
    #[inline]
    fn significance_context(
        &self,
        orient: usize,
        x: usize,
        y: usize,
        south_blocked: bool,
    ) -> usize {
        let (px, py) = (x as isize, y as isize);
        let south = |dx: isize| -> bool {
            if south_blocked {
                false
            } else {
                self.significant(px + dx, py + 1)
            }
        };
        let horizontal =
            self.significant(px - 1, py) as usize + self.significant(px + 1, py) as usize;
        let vertical = self.significant(px, py - 1) as usize + south(0) as usize;
        let diagonal = self.significant(px - 1, py - 1) as usize
            + self.significant(px + 1, py - 1) as usize
            + south(-1) as usize
            + south(1) as usize;
        CTXNO_ZC + ZC[orient][horizontal][vertical][diagonal] as usize
    }

    /// The sign context and sign prediction `chi_hat` (true = negative) per T.800 Table D.3.
    #[inline]
    fn sign_context(&self, x: usize, y: usize, south_blocked: bool) -> (usize, bool) {
        let (px, py) = (x as isize, y as isize);
        let mut horizontal: i32 = 0;
        let mut vertical: i32 = 0;
        if self.significant(px - 1, py) {
            horizontal += if self.negative(px - 1, py) { 1 } else { -1 };
        }
        if self.significant(px + 1, py) {
            horizontal += if self.negative(px + 1, py) { 1 } else { -1 };
        }
        if self.significant(px, py - 1) {
            vertical += if self.negative(px, py - 1) { 1 } else { -1 };
        }
        if !south_blocked && self.significant(px, py + 1) {
            vertical += if self.negative(px, py + 1) { 1 } else { -1 };
        }
        let context = SC[(horizontal + 2) as usize][(vertical + 2) as usize] as usize;
        debug_assert!((CTXNO_SC..CTXNO_SC + 5).contains(&context));
        let prediction = horizontal > 0 || (horizontal == 0 && vertical > 0);
        (context, prediction)
    }

    /// The magnitude refinement context of a coefficient (T.800 Table D.4).
    #[inline]
    fn magnitude_context(&self, x: usize, y: usize, south_blocked: bool) -> usize {
        let cell = &self.cells[y * self.w + x];
        if cell.refined {
            return CTXNO_MAG + 2;
        }
        if self.has_significant_neighbour(x, y, south_blocked) {
            CTXNO_MAG + 1
        } else {
            CTXNO_MAG
        }
    }

    /// Whether a 4-sample column in a cleanup stripe qualifies for run-length
    /// (aggregation) coding per T.800 D.3.3.
    #[inline]
    fn column_runs(&self, x: usize, stripe: usize, vsc: bool) -> bool {
        if stripe + 4 > self.h {
            return false;
        }
        let (px, py) = (x as isize, stripe as isize);
        let bottom = if vsc { py + 3 } else { py + 4 };
        for y in (py - 1)..=bottom {
            for dx in -1..=1 {
                if self.significant(px + dx, y) {
                    return false;
                }
            }
        }
        for ci in 0..4 {
            if self.cells[(stripe + ci) * self.w + x].coded {
                return false;
            }
        }
        true
    }
}

/// The number of coding passes a code-block of the given bit-plane count carries.
pub fn pass_count(numbps: usize) -> usize {
    if numbps == 0 {
        0
    } else {
        3 * numbps - 2
    }
}

/// The number of significant bit-planes a set of integer coefficients needs.
pub fn bit_planes(data: &[i64]) -> usize {
    let mut max: u64 = 0;
    for &value in data {
        let magnitude = value.unsigned_abs();
        if magnitude > max {
            max = magnitude;
        }
    }
    if max == 0 {
        0
    } else {
        64 - max.leading_zeros() as usize
    }
}

/// Whether the given pass uses raw bypass coding under `cblksty`.
/// `pass_index` is 0-based across the code-block (0 = MSB cleanup).
#[inline]
pub fn is_raw_pass(pass_index: usize, cblksty: u32) -> bool {
    if (cblksty & CBLKSTY_LAZY) == 0 {
        return false;
    }
    // First 4 bit-planes (10 passes: 0..=9) are MQ-coded.
    // From pass 10 onward, sig (pass_index % 3 == 1) and ref (pass_index % 3 == 2) are raw;
    // cleanup (pass_index % 3 == 0) is MQ-coded.
    pass_index >= 10 && (pass_index % 3) != 0
}

/// Whether a coding pass terminates its codeword segment under `cblksty`.
#[inline]
pub fn pass_terminates(pass_index: usize, total_passes: usize, cblksty: u32) -> bool {
    if pass_index + 1 >= total_passes {
        return true;
    }
    if (cblksty & CBLKSTY_TERMALL) != 0 {
        return true;
    }
    if (cblksty & CBLKSTY_LAZY) != 0 {
        let cur_raw = is_raw_pass(pass_index, cblksty);
        let next_raw = is_raw_pass(pass_index + 1, cblksty);
        if cur_raw != next_raw {
            return true;
        }
    }
    false
}

/// Decodes a code-block from its codeword segments.
///
/// `numbps` is the number of bit-planes from the MSB (`numbps = Mb - zero_bitplanes`),
/// so pass 0 decodes bit-plane `plane = numbps`, down to `plane = 1`.
pub fn decode(
    orient: usize,
    w: usize,
    h: usize,
    numbps: usize,
    segments: &[Segment<'_>],
    cblksty: u32,
) -> Block {
    let mut block = Block::new(w, h);
    if numbps == 0 || segments.is_empty() || w == 0 || h == 0 {
        return block;
    }
    let mut decoder = Decoder::new(&[]);
    let mut plane = numbps as i32;
    let mut pass = 2u8; // 0=sig, 1=ref, 2=cleanup; first pass is MSB cleanup
    let mut pass_index = 0usize;

    for segment in segments {
        if segment.passes == 0 {
            continue;
        }
        let seg_raw = is_raw_pass(pass_index, cblksty);
        if seg_raw {
            decoder.start_raw(segment.data);
        } else {
            decoder.start_chunk(segment.data);
        }
        for _ in 0..segment.passes {
            if plane < 1 {
                break;
            }
            let raw = is_raw_pass(pass_index, cblksty);
            match pass {
                0 => significance_pass(&mut block, &mut decoder, orient, plane, cblksty, raw),
                1 => refinement_pass(&mut block, &mut decoder, plane, cblksty, raw),
                _ => {
                    cleanup_pass(&mut block, &mut decoder, orient, plane, cblksty, raw);
                    if (cblksty & CBLKSTY_SEGSYM) != 0 {
                        for _ in 0..4 {
                            let _ = decoder.decode(CTXNO_UNI);
                        }
                    }
                }
            }
            if (cblksty & CBLKSTY_RESET) != 0 && !raw {
                decoder.reset_contexts();
            }
            pass_index += 1;
            pass += 1;
            if pass == 3 {
                pass = 0;
                plane -= 1;
            }
        }
    }
    block
}

/// The significance propagation pass of one bit-plane (T.800 D.3.1).
fn significance_pass(
    block: &mut Block,
    decoder: &mut Decoder<'_>,
    orient: usize,
    plane: i32,
    cblksty: u32,
    raw: bool,
) {
    let one = 1i64 << plane;
    let oneplushalf = one | (one >> 1);
    let vsc = (cblksty & CBLKSTY_VSC) != 0;
    let mut stripe = 0usize;
    while stripe < block.h {
        let max_ci = (block.h - stripe).min(4);
        for x in 0..block.w {
            for ci in 0..max_ci {
                let y = stripe + ci;
                let index = y * block.w + x;
                let cell = block.cells[index];
                if cell.significant || cell.coded {
                    continue;
                }
                let south_blocked = vsc && ci == 3;
                if !block.has_significant_neighbour(x, y, south_blocked) {
                    continue;
                }
                let context = block.significance_context(orient, x, y, south_blocked);
                let bit = if raw {
                    decoder.raw_decode()
                } else {
                    decoder.decode(context)
                };
                if bit == 1 {
                    let (sign_context, prediction) = block.sign_context(x, y, south_blocked);
                    let sign = if raw {
                        decoder.raw_decode()
                    } else {
                        decoder.decode(sign_context)
                    } ^ (prediction as u32);
                    block.data[index] = if sign == 1 { -oneplushalf } else { oneplushalf };
                    block.cells[index].significant = true;
                    block.cells[index].negative = sign == 1;
                }
                block.cells[index].coded = true;
            }
        }
        stripe += 4;
    }
}

/// The magnitude refinement pass of one bit-plane in 4-row stripe order (T.800 D.3.2).
fn refinement_pass(
    block: &mut Block,
    decoder: &mut Decoder<'_>,
    plane: i32,
    cblksty: u32,
    raw: bool,
) {
    let poshalf = 1i64 << (plane - 1);
    let vsc = (cblksty & CBLKSTY_VSC) != 0;
    let mut stripe = 0usize;
    while stripe < block.h {
        let max_ci = (block.h - stripe).min(4);
        for x in 0..block.w {
            for ci in 0..max_ci {
                let y = stripe + ci;
                let index = y * block.w + x;
                let cell = block.cells[index];
                if !cell.significant || cell.coded {
                    continue;
                }
                let south_blocked = vsc && ci == 3;
                let context = block.magnitude_context(x, y, south_blocked);
                let bit = if raw {
                    decoder.raw_decode()
                } else {
                    decoder.decode(context)
                };
                let negative = block.data[index] < 0;
                let grow = (bit ^ (negative as u32)) != 0;
                block.data[index] += if grow { poshalf } else { -poshalf };
                block.cells[index].refined = true;
            }
        }
        stripe += 4;
    }
}

/// The cleanup pass of one bit-plane (T.800 D.3.3).
fn cleanup_pass(
    block: &mut Block,
    decoder: &mut Decoder<'_>,
    orient: usize,
    plane: i32,
    cblksty: u32,
    raw: bool,
) {
    let one = 1i64 << plane;
    let oneplushalf = one | (one >> 1);
    let vsc = (cblksty & CBLKSTY_VSC) != 0;
    let mut stripe = 0usize;
    while stripe < block.h {
        let max_ci = (block.h - stripe).min(4);
        for x in 0..block.w {
            let mut run_row: Option<usize> = None;
            let mut aggregated = false;
            if block.column_runs(x, stripe, vsc) {
                aggregated = true;
                let aggregate = if raw {
                    decoder.raw_decode()
                } else {
                    decoder.decode(CTXNO_AGG)
                };
                if aggregate == 1 {
                    let high = if raw {
                        decoder.raw_decode()
                    } else {
                        decoder.decode(CTXNO_UNI)
                    };
                    let low = if raw {
                        decoder.raw_decode()
                    } else {
                        decoder.decode(CTXNO_UNI)
                    };
                    run_row = Some(stripe + (((high << 1) | low) as usize));
                }
            }
            for ci in 0..max_ci {
                let y = stripe + ci;
                let index = y * block.w + x;
                let south_blocked = vsc && ci == 3;
                if aggregated {
                    let run = match run_row {
                        Some(run) => run,
                        None => {
                            block.cells[index].coded = false;
                            continue;
                        }
                    };
                    if y < run {
                        block.cells[index].coded = false;
                        continue;
                    }
                    if y == run {
                        let (sign_context, prediction) = block.sign_context(x, y, south_blocked);
                        let sign = if raw {
                            decoder.raw_decode()
                        } else {
                            decoder.decode(sign_context)
                        } ^ (prediction as u32);
                        block.data[index] = if sign == 1 { -oneplushalf } else { oneplushalf };
                        block.cells[index].significant = true;
                        block.cells[index].negative = sign == 1;
                        block.cells[index].coded = false;
                        continue;
                    }
                }
                let cell = block.cells[index];
                if cell.significant || cell.coded {
                    block.cells[index].coded = false;
                    continue;
                }
                let context = block.significance_context(orient, x, y, south_blocked);
                let bit = if raw {
                    decoder.raw_decode()
                } else {
                    decoder.decode(context)
                };
                if bit == 0 {
                    block.cells[index].coded = false;
                    continue;
                }
                let (sign_context, prediction) = block.sign_context(x, y, south_blocked);
                let sign = if raw {
                    decoder.raw_decode()
                } else {
                    decoder.decode(sign_context)
                } ^ (prediction as u32);
                block.data[index] = if sign == 1 { -oneplushalf } else { oneplushalf };
                block.cells[index].significant = true;
                block.cells[index].negative = sign == 1;
                block.cells[index].coded = false;
            }
        }
        stripe += 4;
    }
}

/// Codes a code-block into one contiguous contribution, optionally collecting
/// per-pass rate-distortion snapshots for multi-layer or rate-controlled lossy coding.
pub fn encode_detailed(
    orient: usize,
    w: usize,
    h: usize,
    data: &[i64],
    cblksty: u32,
    record_passes: bool,
) -> EncodedBlock {
    let numbps = bit_planes(data);
    if numbps == 0 || w == 0 || h == 0 {
        return EncodedBlock {
            data: Vec::new(),
            numbps: 0,
            total_passes: 0,
            pass_snapshots: Vec::new(),
        };
    }
    let total_passes = pass_count(numbps);
    let mut block = Block::new(w, h);
    block.data.copy_from_slice(data);
    let mut recon = if record_passes {
        vec![0.0f64; w * h]
    } else {
        Vec::new()
    };
    let mut cum_dist_red = 0.0f64;
    let mut pass_snapshots = if record_passes {
        Vec::with_capacity(total_passes)
    } else {
        Vec::new()
    };

    let termall = (cblksty & CBLKSTY_TERMALL) != 0;
    let mut encoder = Encoder::new();
    let mut plane = numbps as i32;
    let mut pass = 2u8;
    let mut pass_index = 0usize;

    while plane >= 1 {
        let seg_start = encoder.bytes().len();
        let delta_d = match pass {
            0 => encode_significance_pass(
                &mut block,
                &mut encoder,
                orient,
                plane,
                cblksty,
                if record_passes {
                    Some(&mut recon)
                } else {
                    None
                },
            ),
            1 => encode_refinement_pass(
                &mut block,
                &mut encoder,
                plane,
                cblksty,
                if record_passes {
                    Some(&mut recon)
                } else {
                    None
                },
            ),
            _ => {
                let d = encode_cleanup_pass(
                    &mut block,
                    &mut encoder,
                    orient,
                    plane,
                    cblksty,
                    if record_passes {
                        Some(&mut recon)
                    } else {
                        None
                    },
                );
                if (cblksty & CBLKSTY_SEGSYM) != 0 {
                    for bit in [1u32, 0, 1, 0] {
                        encoder.encode(CTXNO_UNI, bit);
                    }
                }
                d
            }
        };
        cum_dist_red += delta_d;
        if (cblksty & CBLKSTY_RESET) != 0 {
            encoder.reset_contexts();
        }
        pass_index += 1;
        if termall {
            encoder.flush();
            if record_passes {
                pass_snapshots.push(PassRateDistortion {
                    passes: pass_index,
                    bytes: encoder.bytes()[seg_start..].to_vec(),
                    distortion_reduction: cum_dist_red,
                });
            }
            encoder.restart_mq();
        } else if record_passes {
            pass_snapshots.push(PassRateDistortion {
                passes: pass_index,
                bytes: encoder.snapshot_flushed(),
                distortion_reduction: cum_dist_red,
            });
        }
        pass += 1;
        if pass == 3 {
            pass = 0;
            plane -= 1;
        }
    }
    if !termall {
        encoder.flush();
    }
    EncodedBlock {
        data: encoder.into_bytes(),
        numbps,
        total_passes,
        pass_snapshots,
    }
}

/// Codes a code-block into one contribution.
pub fn encode(orient: usize, w: usize, h: usize, data: &[i64], cblksty: u32) -> Vec<u8> {
    encode_detailed(orient, w, h, data, cblksty, false).data
}

#[inline]
fn update_distortion(orig: i64, recon_slot: &mut f64, new_recon: f64) -> f64 {
    let orig_f = orig as f64;
    let old_err = orig_f - *recon_slot;
    let new_err = orig_f - new_recon;
    *recon_slot = new_recon;
    old_err * old_err - new_err * new_err
}

/// The significance propagation pass of one bit-plane.
fn encode_significance_pass(
    block: &mut Block,
    encoder: &mut Encoder,
    orient: usize,
    plane: i32,
    cblksty: u32,
    mut recon: Option<&mut [f64]>,
) -> f64 {
    let one = 1i64 << (plane - 1);
    let mid_mag = (one as f64) * 1.5;
    let vsc = (cblksty & CBLKSTY_VSC) != 0;
    let mut dist_red = 0.0f64;
    let mut stripe = 0usize;
    while stripe < block.h {
        let max_ci = (block.h - stripe).min(4);
        for x in 0..block.w {
            for ci in 0..max_ci {
                let y = stripe + ci;
                let index = y * block.w + x;
                let cell = block.cells[index];
                if cell.significant || cell.coded {
                    continue;
                }
                let south_blocked = vsc && ci == 3;
                if !block.has_significant_neighbour(x, y, south_blocked) {
                    continue;
                }
                let magnitude = block.data[index].unsigned_abs() as i64;
                let bit = ((magnitude & one) != 0) as u32;
                let context = block.significance_context(orient, x, y, south_blocked);
                encoder.encode(context, bit);
                if bit == 1 {
                    let (sign_context, prediction) = block.sign_context(x, y, south_blocked);
                    let sign = (block.data[index] < 0) as u32;
                    encoder.encode(sign_context, sign ^ (prediction as u32));
                    block.cells[index].significant = true;
                    block.cells[index].negative = sign == 1;
                    if let Some(ref mut rec) = recon {
                        let new_r = if sign == 1 { -mid_mag } else { mid_mag };
                        dist_red += update_distortion(block.data[index], &mut rec[index], new_r);
                    }
                }
                block.cells[index].coded = true;
            }
        }
        stripe += 4;
    }
    dist_red
}

/// The magnitude refinement pass of one bit-plane in 4-row stripe order.
fn encode_refinement_pass(
    block: &mut Block,
    encoder: &mut Encoder,
    plane: i32,
    cblksty: u32,
    mut recon: Option<&mut [f64]>,
) -> f64 {
    let one = 1i64 << (plane - 1);
    let half_step = (one as f64) * 0.5;
    let vsc = (cblksty & CBLKSTY_VSC) != 0;
    let mut dist_red = 0.0f64;
    let mut stripe = 0usize;
    while stripe < block.h {
        let max_ci = (block.h - stripe).min(4);
        for x in 0..block.w {
            for ci in 0..max_ci {
                let y = stripe + ci;
                let index = y * block.w + x;
                let cell = block.cells[index];
                if !cell.significant || cell.coded {
                    continue;
                }
                let south_blocked = vsc && ci == 3;
                let magnitude = block.data[index].unsigned_abs() as i64;
                let bit = ((magnitude & one) != 0) as u32;
                let context = block.magnitude_context(x, y, south_blocked);
                encoder.encode(context, bit);
                block.cells[index].refined = true;
                if let Some(ref mut rec) = recon {
                    let neg = block.data[index] < 0;
                    let grow = (bit ^ (neg as u32)) != 0;
                    let new_r = rec[index] + if grow { half_step } else { -half_step };
                    dist_red += update_distortion(block.data[index], &mut rec[index], new_r);
                }
            }
        }
        stripe += 4;
    }
    dist_red
}

/// The cleanup pass of one bit-plane.
fn encode_cleanup_pass(
    block: &mut Block,
    encoder: &mut Encoder,
    orient: usize,
    plane: i32,
    cblksty: u32,
    mut recon: Option<&mut [f64]>,
) -> f64 {
    let one = 1i64 << (plane - 1);
    let mid_mag = (one as f64) * 1.5;
    let vsc = (cblksty & CBLKSTY_VSC) != 0;
    let mut dist_red = 0.0f64;
    let mut stripe = 0usize;
    while stripe < block.h {
        let max_ci = (block.h - stripe).min(4);
        for x in 0..block.w {
            let mut run_row: Option<usize> = None;
            let mut aggregated = false;
            if block.column_runs(x, stripe, vsc) {
                aggregated = true;
                let mut run = 0usize;
                let mut found = false;
                for ci in 0..4 {
                    let y = stripe + ci;
                    let magnitude = block.data[y * block.w + x].unsigned_abs() as i64;
                    if (magnitude & one) != 0 {
                        run = ci;
                        found = true;
                        break;
                    }
                }
                if !found {
                    encoder.encode(CTXNO_AGG, 0);
                    for ci in 0..4 {
                        block.cells[(stripe + ci) * block.w + x].coded = false;
                    }
                    continue;
                }
                encoder.encode(CTXNO_AGG, 1);
                encoder.encode(CTXNO_UNI, (run >> 1) as u32);
                encoder.encode(CTXNO_UNI, (run & 1) as u32);
                run_row = Some(stripe + run);
            }
            for ci in 0..max_ci {
                let y = stripe + ci;
                let index = y * block.w + x;
                let south_blocked = vsc && ci == 3;
                if aggregated {
                    let run = match run_row {
                        Some(run) => run,
                        None => {
                            block.cells[index].coded = false;
                            continue;
                        }
                    };
                    if y < run {
                        block.cells[index].coded = false;
                        continue;
                    }
                    if y == run {
                        let (sign_context, prediction) = block.sign_context(x, y, south_blocked);
                        let sign = (block.data[index] < 0) as u32;
                        encoder.encode(sign_context, sign ^ (prediction as u32));
                        block.cells[index].significant = true;
                        block.cells[index].negative = sign == 1;
                        block.cells[index].coded = false;
                        if let Some(ref mut rec) = recon {
                            let new_r = if sign == 1 { -mid_mag } else { mid_mag };
                            dist_red +=
                                update_distortion(block.data[index], &mut rec[index], new_r);
                        }
                        continue;
                    }
                }
                let cell = block.cells[index];
                if cell.significant || cell.coded {
                    block.cells[index].coded = false;
                    continue;
                }
                let magnitude = block.data[index].unsigned_abs() as i64;
                let bit = ((magnitude & one) != 0) as u32;
                let context = block.significance_context(orient, x, y, south_blocked);
                encoder.encode(context, bit);
                if bit == 0 {
                    block.cells[index].coded = false;
                    continue;
                }
                let (sign_context, prediction) = block.sign_context(x, y, south_blocked);
                let sign = (block.data[index] < 0) as u32;
                encoder.encode(sign_context, sign ^ (prediction as u32));
                block.cells[index].significant = true;
                block.cells[index].negative = sign == 1;
                block.cells[index].coded = false;
                if let Some(ref mut rec) = recon {
                    let new_r = if sign == 1 { -mid_mag } else { mid_mag };
                    dist_red += update_distortion(block.data[index], &mut rec[index], new_r);
                }
            }
        }
        stripe += 4;
    }
    dist_red
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip(data: &[i64], w: usize, h: usize, orient: usize, cblksty: u32) {
        let nbps = bit_planes(data);
        let coded = encode(orient, w, h, data, cblksty);
        let segments = [Segment {
            data: &coded,
            passes: pass_count(nbps),
        }];
        let block = decode(orient, w, h, nbps, &segments, cblksty);
        for (index, value) in data.iter().enumerate() {
            let decoded = block.data[index] / 2;
            assert_eq!(
                decoded, *value,
                "coefficient {index} of {w}x{h} orient={orient} style={cblksty}"
            );
        }
    }

    #[test]
    fn round_trips_a_flat_block() {
        let data = vec![0i64; 16 * 16];
        round_trip(&data, 16, 16, 0, 0);
    }

    #[test]
    fn round_trips_a_ramp() {
        let mut data = vec![0i64; 16 * 16];
        for y in 0..16 {
            for x in 0..16 {
                data[y * 16 + x] = (x as i64) * 3 - (y as i64) * 5;
            }
        }
        round_trip(&data, 16, 16, 0, 0);
    }

    #[test]
    fn round_trips_odd_height_and_all_styles() {
        let mut seed: u32 = 12345;
        let mut data = vec![0i64; 13 * 11];
        for value in data.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *value = ((seed >> 16) & 0xfff) as i64 - 2048;
        }
        for orient in 0..4 {
            for style in [
                0,
                CBLKSTY_RESET,
                CBLKSTY_VSC,
                CBLKSTY_SEGSYM,
                CBLKSTY_RESET | CBLKSTY_VSC | CBLKSTY_SEGSYM,
            ] {
                round_trip(&data, 13, 11, orient, style);
            }
        }
    }

    #[test]
    fn round_trips_16bit_magnitudes() {
        let mut seed: u32 = 0x9E37_79B9;
        let mut data = vec![0i64; 32 * 32];
        for value in data.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *value = ((seed >> 15) as i64) - 65536;
        }
        round_trip(&data, 32, 32, ORIENT_HH, 0);
    }
}
