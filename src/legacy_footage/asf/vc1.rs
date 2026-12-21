//! Simple and Main profile progressive intra pictures in ASF.
use super::{
    intra::{self, Planes},
    vc1_motion, vc1_tables, vlc, Bits,
};

fn storage<T: Clone>(count: usize, value: T) -> Result<Vec<T>, String> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| "VC-1 picture allocation failed")?;
    values.resize(count, value);
    Ok(values)
}

pub(super) fn inter_residual(
    bits: &mut Bits<'_>,
    table: &[(u32, u8, bool, u8, u8)],
    q: i32,
    half: i32,
    uniform: bool,
    escape: &mut Option<(usize, usize)>,
    shape: u8,
) -> Result<[i32; 64], String> {
    const INTER_SCAN: [usize; 64] = [
        0, 8, 1, 2, 9, 16, 24, 17, 10, 3, 4, 11, 18, 25, 32, 40, 48, 56, 41, 33, 26, 19, 12, 5, 6,
        13, 20, 27, 34, 49, 57, 58, 50, 42, 35, 28, 21, 14, 7, 15, 22, 29, 36, 43, 51, 59, 60, 52,
        44, 37, 30, 23, 31, 38, 45, 53, 61, 62, 54, 46, 39, 47, 55, 63,
    ];
    const SCAN4: [usize; 16] = [0, 4, 8, 1, 5, 12, 9, 2, 6, 10, 13, 3, 7, 14, 11, 15];
    const SCAN8X4: [usize; 32] = [
        0, 1, 2, 8, 3, 9, 10, 16, 4, 11, 17, 24, 18, 12, 5, 19, 25, 13, 20, 26, 27, 6, 21, 28, 14,
        22, 29, 7, 30, 15, 23, 31,
    ];
    const SCAN4X8: [usize; 32] = [
        0, 8, 1, 16, 9, 24, 17, 2, 32, 10, 25, 40, 18, 48, 33, 26, 56, 41, 34, 3, 49, 57, 11, 42,
        19, 50, 27, 58, 35, 43, 51, 59,
    ];
    let mut coeff = [0i32; 64];
    let mut pos = 0usize;
    loop {
        let (mut last, mut run, mut level) = intra::ac_symbol(bits, table)?;
        let negative;
        if level == 0 {
            if bits.read(1)? != 0 {
                (last, run, level) = intra::ac_symbol(bits, table)?;
                if level == 0 {
                    return Err("Nested VC-1 AC escape".into());
                }
                level += table
                    .iter()
                    .filter(|v| v.2 == last && v.3 as usize == run)
                    .map(|v| v.4 as i32)
                    .max()
                    .unwrap_or(0);
                negative = bits.read(1)? != 0;
            } else if bits.read(1)? != 0 {
                (last, run, level) = intra::ac_symbol(bits, table)?;
                if level == 0 {
                    return Err("Nested VC-1 AC escape".into());
                }
                run += 1 + table
                    .iter()
                    .filter(|v| v.2 == last && v.4 as i32 == level)
                    .map(|v| v.3 as usize)
                    .max()
                    .unwrap_or(0);
                negative = bits.read(1)? != 0;
            } else {
                last = bits.read(1)? != 0;
                let (ll, rl) = match *escape {
                    Some(v) => v,
                    None => {
                        let ll = if q < 8 {
                            let v = bits.read(3)? as usize;
                            if v == 0 {
                                bits.read(2)? as usize + 8
                            } else {
                                v
                            }
                        } else {
                            let mut v = 2;
                            while v < 8 && bits.read(1)? == 0 {
                                v += 1;
                            }
                            v
                        };
                        let rl = bits.read(2)? as usize + 3;
                        *escape = Some((ll, rl));
                        (ll, rl)
                    }
                };
                run = bits.read(rl)? as usize;
                negative = bits.read(1)? != 0;
                level = bits.read(ll)? as i32;
            }
        } else {
            negative = bits.read(1)? != 0;
        }
        pos = pos.checked_add(run).ok_or("VC-1 AC run overflow")?;
        if pos
            >= match shape {
                0 => 64,
                1 | 2 => 32,
                3 => 16,
                _ => return Err("Invalid VC-1 transform shape".into()),
            }
        {
            return Err("VC-1 AC run exceeds block".into());
        }
        coeff[match shape {
            0 => INTER_SCAN[pos],
            1 => SCAN8X4[pos],
            2 => SCAN4X8[pos],
            _ => (SCAN4[pos] / 4) * 8 + SCAN4[pos] % 4,
        }] = if negative { -level } else { level };
        pos += 1;
        if last {
            break;
        }
    }
    let step = 2 * q + half;
    let bias = if uniform { 0 } else { q };
    for value in &mut coeff {
        if *value != 0 {
            *value = value
                .checked_mul(step)
                .and_then(|v| v.checked_add(value.signum() * bias))
                .ok_or("VC-1 inter coefficient overflow")?;
            if !(-2048..=2047).contains(value) {
                return Err("VC-1 inter coefficient exceeds transform range".into());
            }
        }
    }
    if shape != 0 {
        let (w, h) = match shape {
            1 => (8, 4),
            2 => (4, 8),
            3 => (4, 4),
            _ => unreachable!(),
        };
        const T8: [[i32; 8]; 8] = [
            [12, 12, 12, 12, 12, 12, 12, 12],
            [16, 15, 9, 4, -4, -9, -15, -16],
            [16, 6, -6, -16, -16, -6, 6, 16],
            [15, -4, -16, -9, 9, 16, 4, -15],
            [12, -12, -12, 12, 12, -12, -12, 12],
            [9, -16, 4, 15, -15, -4, 16, -9],
            [6, -16, 16, -6, -6, 16, -16, 6],
            [4, -9, 15, -16, 16, -15, 9, -4],
        ];
        const T4: [[i32; 4]; 4] = [
            [17, 17, 17, 17],
            [22, 10, -10, -22],
            [17, -17, -17, 17],
            [10, -22, 22, -10],
        ];
        let mut tmp = [0i32; 64];
        let mut out = [0i32; 64];
        for y in 0..h {
            for x in 0..w {
                tmp[y * 8 + x] = ((0..w)
                    .map(|i| (if w == 8 { T8[i][x] } else { T4[i][x] }) * coeff[y * 8 + i])
                    .sum::<i32>()
                    + 4)
                    >> 3;
            }
        }
        for y in 0..h {
            for x in 0..w {
                out[y * 8 + x] = ((0..h)
                    .map(|i| (if h == 8 { T8[i][y] } else { T4[i][y] }) * tmp[i * 8 + x])
                    .sum::<i32>()
                    + 64
                    + i32::from(h == 8 && y >= 4))
                    >> 7;
            }
        }
        Ok(out)
    } else {
        Ok(inverse(&coeff))
    }
}

#[derive(Clone, Copy, Default)]
struct BlockMeta {
    shape: u8,
    pattern: u8,
}

impl BlockMeta {
    fn has_coeff(self, x: usize, y: usize) -> bool {
        match self.shape {
            0 => self.pattern != 0,
            1 => self.pattern & (2 >> y) != 0,
            2 => self.pattern & (2 >> x) != 0,
            _ => self.pattern & (8 >> (y * 2 + x)) != 0,
        }
    }
}

fn filter_segment(samples: &mut [u8], at: usize, across: usize, step: usize, q: i32) {
    fn pair(samples: &mut [u8], at: usize, stride: usize, q: i32) -> bool {
        let p = |i: usize| i32::from(samples[at + i * stride]);
        let strength = |i: usize| (2 * (p(i) - p(i + 3)) - 5 * (p(i + 1) - p(i + 2)) + 4) >> 3;
        let base = strength(2);
        if base.abs() >= q {
            return false;
        }
        let neighbor = strength(0).abs().min(strength(4).abs());
        let limit = (p(3) - p(4)) / 2;
        if neighbor >= base.abs() || limit == 0 {
            return false;
        }
        let delta = (5 * (base.signum() * neighbor - base) / 8).clamp(limit.min(0), limit.max(0));
        let left = (p(3) - delta).clamp(0, 255) as u8;
        let right = (p(4) + delta).clamp(0, 255) as u8;
        samples[at + 3 * stride] = left;
        samples[at + 4 * stride] = right;
        true
    }
    if pair(samples, at + 2 * step, across, q) {
        for i in [0, 1, 3] {
            pair(samples, at + i * step, across, q);
        }
    }
}

fn deblock_predicted(
    picture: &mut Planes,
    vectors: &[vc1_motion::MotionVector],
    meta: &[Vec<BlockMeta>; 3],
    mw: usize,
    mh: usize,
    q: i32,
) -> Result<(), String> {
    for plane in 0..3 {
        let (bw, bh, stride) = if plane == 0 {
            (mw * 2, mh * 2, picture.stride)
        } else {
            (mw, mh, picture.stride / 2)
        };
        let width = bw * 8;
        let height = bh * 8;
        if picture.data[plane].len()
            < stride
                .checked_mul(height)
                .ok_or("VC-1 filter geometry overflow")?
        {
            return Err("VC-1 filter plane is truncated".into());
        }
        let cell_w = bw * 2;
        let cell_h = bh * 2;
        let block = |cx: usize, cy: usize| -> (usize, BlockMeta, bool) {
            let bx = cx / 2;
            let by = cy / 2;
            let item = meta[plane][by * bw + bx];
            let mb = if plane == 0 {
                (by / 2) * mw + bx / 2
            } else {
                by * mw + bx
            };
            (mb, item, item.has_coeff(cx % 2, cy % 2))
        };
        for horizontal in [true, false] {
            let edge_extent = if horizontal { cell_h } else { cell_w };
            let along_extent = if horizontal { cell_w } else { cell_h };
            for parity in [0, 1] {
                for edge in 1..edge_extent {
                    if edge % 2 != parity || edge * 4 + 4 > if horizontal { height } else { width }
                    {
                        continue;
                    }
                    for along in 0..along_extent {
                        let (ax, ay, bx, by) = if horizontal {
                            (along, edge - 1, along, edge)
                        } else {
                            (edge - 1, along, edge, along)
                        };
                        let (a_mb, a_meta, a_coeff) = block(ax, ay);
                        let (b_mb, _, b_coeff) = block(bx, by);
                        let a_block = (ax / 2, ay / 2);
                        let b_block = (bx / 2, by / 2);
                        let transform_boundary = if a_block != b_block {
                            true
                        } else if horizontal {
                            matches!(a_meta.shape, 1 | 3)
                        } else {
                            matches!(a_meta.shape, 2 | 3)
                        };
                        if !transform_boundary {
                            continue;
                        }
                        if !a_coeff && !b_coeff && vectors[a_mb] == vectors[b_mb] {
                            continue;
                        }
                        let at = if horizontal {
                            (edge * 4 - 4) * stride + along * 4
                        } else {
                            along * 4 * stride + edge * 4 - 4
                        };
                        filter_segment(
                            &mut picture.data[plane],
                            at,
                            if horizontal { stride } else { 1 },
                            if horizontal { 1 } else { stride },
                            q,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

pub(super) struct MotionDelta {
    pub(super) x: i32,
    pub(super) y: i32,
    pub(super) coefficients: bool,
    pub(super) intra: bool,
}

#[derive(Clone, Copy)]
struct Transform {
    shape: u8, // 0: 8x8, 1: 8x4, 2: 4x8, 3: 4x4
    pattern: u8,
    macro_level: bool,
}

fn mb_transform(symbol: usize) -> Result<Transform, String> {
    const SHAPES: [u8; 16] = [0, 1, 1, 1, 2, 2, 2, 3, 0, 1, 1, 1, 2, 2, 2, 3];
    const PATTERNS: [u8; 16] = [1, 1, 2, 3, 1, 2, 3, 0, 1, 1, 2, 3, 1, 2, 3, 0];
    Ok(Transform {
        shape: *SHAPES
            .get(symbol)
            .ok_or("Invalid VC-1 macroblock transform")?,
        pattern: PATTERNS[symbol],
        macro_level: symbol >= 8,
    })
}

fn block_transform(symbol: usize, rate: usize) -> Result<Transform, String> {
    const SHAPES: [[u8; 8]; 3] = [
        [1, 2, 0, 3, 1, 1, 2, 2],
        [0, 2, 2, 3, 1, 2, 1, 1],
        [0, 2, 3, 1, 2, 2, 1, 1],
    ];
    const PATTERNS: [[u8; 8]; 3] = [
        [3, 3, 1, 0, 2, 1, 1, 2],
        [1, 1, 2, 0, 3, 3, 1, 2],
        [1, 3, 0, 1, 1, 2, 3, 2],
    ];
    let shape = *SHAPES
        .get(rate)
        .and_then(|row| row.get(symbol))
        .ok_or("Invalid VC-1 block transform")?;
    Ok(Transform {
        shape,
        pattern: PATTERNS[rate][symbol],
        macro_level: false,
    })
}

// SMPTE 421M, progressive MVDATA decoding (Figure 50). Components are
// returned in the precision signaled by the picture motion mode.
pub(super) fn motion_delta(
    bits: &mut Bits<'_>,
    table: usize,
    range: usize,
    half_pel: bool,
) -> Result<MotionDelta, String> {
    let codes = vc1_tables::MV_DATA
        .get(table)
        .ok_or("Invalid VC-1 motion table")?;
    let mut index = vc1_tables::read_vlc(bits, codes)? + 1;
    let coefficients = index >= 37;
    if coefficients {
        index -= 37;
    }
    let (kx, ky) = [(9, 8), (10, 9), (12, 10), (13, 11)]
        .get(range)
        .copied()
        .ok_or("Invalid VC-1 motion range")?;
    let read_component = |bits: &mut Bits<'_>, class: usize| -> Result<i32, String> {
        const SIZE: [usize; 6] = [0, 2, 3, 4, 5, 8];
        const OFFSET: [i32; 6] = [0, 1, 3, 7, 15, 31];
        let reduced = usize::from(half_pel && class == 5);
        let value = bits.read(SIZE[class] - reduced)? as i32;
        let sign = -(value & 1);
        Ok((sign ^ ((value >> 1) + OFFSET[class])) - sign)
    };
    let (x, y, intra) = match index {
        0 => (0, 0, false),
        35 => (
            bits.read(kx - usize::from(half_pel))? as i32,
            bits.read(ky - usize::from(half_pel))? as i32,
            false,
        ),
        36 => (0, 0, true),
        1..=34 => (
            read_component(bits, index % 6)?,
            read_component(bits, index / 6)?,
            false,
        ),
        _ => return Err("Invalid VC-1 motion symbol".into()),
    };
    Ok(MotionDelta {
        x,
        y,
        coefficients,
        intra,
    })
}

fn predict_four_motion(
    bits: &mut Bits<'_>,
    field: &[vc1_motion::MotionVector],
    bx: usize,
    by: usize,
    block: usize,
    mw: usize,
    mh: usize,
    delta: MotionDelta,
    range: usize,
    half_pel: bool,
) -> Result<vc1_motion::MotionVector, String> {
    let stride = mw * 2;
    let at = by * stride + bx;
    let left = (bx > 0).then(|| field[at - 1]);
    let top = (by > 0).then(|| field[at - stride]);
    let top_right = if by == 0 {
        None
    } else if block == 0 || block == 3 {
        (bx > 0).then(|| field[at - stride - 1])
    } else {
        (bx + 1 < stride).then(|| field[at - stride + 1])
    };
    let mut predictor = vc1_motion::predict_mv(left, top, top_right);
    let x = (bx as i64) * 32;
    let y = (by as i64) * 32;
    predictor.x = (predictor.x as i64).clamp(-28 - x, (mw as i64) * 64 - 4 - x) as i32;
    predictor.y = (predictor.y as i64).clamp(-28 - y, (mh as i64) * 64 - 4 - y) as i32;
    if let (Some(a), Some(c)) = (top, left) {
        let distance =
            |v: vc1_motion::MotionVector| (predictor.x - v.x).abs() + (predictor.y - v.y).abs();
        if distance(a) > 32 || distance(c) > 32 {
            predictor = if bits.read(1)? != 0 { a } else { c };
        }
    }
    let scale = if half_pel { 2 } else { 1 };
    let radius_x = [256, 512, 2048, 4096][range];
    let radius_y = [128, 256, 512, 1024][range];
    Ok(vc1_motion::MotionVector {
        x: (predictor.x + delta.x * scale + radius_x).rem_euclid(2 * radius_x) - radius_x,
        y: (predictor.y + delta.y * scale + radius_y).rem_euclid(2 * radius_y) - radius_y,
    })
}

fn decode_coded_inter_block(
    bits: &mut Bits<'_>,
    table: &[(u32, u8, bool, u8, u8)],
    q: i32,
    half: i32,
    uniform: bool,
    rate: usize,
    per_mb_transform: bool,
    mb_kind: Transform,
    first: &mut bool,
    escape: &mut Option<(usize, usize)>,
) -> Result<([i32; 64], BlockMeta), String> {
    let first_block = *first;
    let kind = if !per_mb_transform || mb_kind.macro_level || first_block {
        mb_kind
    } else {
        let symbol = vc1_tables::read_vlc(bits, vc1_tables::TRANSFORM_BLOCK[rate])?;
        block_transform(symbol, rate)?
    };
    *first = false;
    let mut pattern = 1u8;
    let pixels = if kind.shape == 0 {
        inter_residual(bits, table, q, half, uniform, escape, 0)?
    } else {
        pattern = if kind.shape == 3 {
            (vc1_tables::read_vlc(bits, vc1_tables::SUBBLOCK_PATTERN[rate])? + 1) as u8
        } else if !per_mb_transform || (mb_kind.macro_level && !first_block) {
            if bits.read(1)? == 0 {
                3
            } else if bits.read(1)? == 0 {
                1
            } else {
                2
            }
        } else {
            kind.pattern
        };
        let parts = if kind.shape == 3 { 4 } else { 2 };
        let mut combined = [0i32; 64];
        for sub in 0..parts {
            if (pattern >> (parts - 1 - sub)) & 1 == 0 {
                continue;
            }
            let values = inter_residual(bits, table, q, half, uniform, escape, kind.shape)?;
            let sw = if kind.shape == 1 { 8 } else { 4 };
            let sh = if kind.shape == 2 { 8 } else { 4 };
            let sx = if kind.shape == 1 { 0 } else { sub % 2 * 4 };
            let sy = if kind.shape == 2 {
                0
            } else {
                sub / (8 / sw) * 4
            };
            for y in 0..sh {
                for x in 0..sw {
                    combined[(sy + y) * 8 + sx + x] = values[y * 8 + x];
                }
            }
        }
        combined
    };
    Ok((
        pixels,
        BlockMeta {
            shape: kind.shape,
            pattern,
        },
    ))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PictureKind {
    Intra,
    Predicted,
    Bidirectional,
    Skipped,
}

// The ASF sequence extension stores the Simple/Main STRUCT_C fields. Only
// fields needed to locate PTYPE are read here; picture() parses the rest.
pub(super) fn picture_kind(sample: &[u8], private: &[u8]) -> Result<PictureKind, String> {
    let mut sequence = Bits::new(private);
    if !matches!(sequence.read(4)?, 0 | 4) {
        return Err("Unsupported VC-1 sequence profile".into());
    }
    sequence.read(8)?;
    sequence.read(1)?; // loop filter
    if sequence.read(1)? != 0 {
        return Err("Invalid VC-1 sequence flags".into());
    }
    sequence.read(1)?; // multiresolution
    if sequence.read(1)? != 1 {
        return Err("Unsupported VC-1 transform".into());
    }
    sequence.read(1)?; // fast chroma motion compensation
    sequence.read(1)?; // extended motion vectors
    sequence.read(3)?; // differential quantization and transform flag
    if sequence.read(1)? != 0 {
        return Err("Invalid VC-1 sequence marker".into());
    }
    sequence.read(1)?; // overlap smoothing
    if sequence.read(1)? != 0 {
        return Err("VC-1 resynchronization markers are unsupported".into());
    }
    let range = sequence.read(1)? != 0;
    let b_frames = sequence.read(3)?;
    sequence.read(2)?; // quantizer mode
    let interpolation = sequence.read(1)? != 0;
    if sequence.read(1)? != 1 {
        return Err("Invalid VC-1 sequence terminator".into());
    }
    if sample.len() <= 1 {
        return Ok(PictureKind::Skipped);
    }
    let mut bits = Bits::new(sample);
    if interpolation {
        bits.read(1)?;
    }
    bits.read(2)?; // frame count
    if range {
        bits.read(1)?;
    }
    if b_frames == 0 {
        return Ok(if bits.read(1)? == 0 {
            PictureKind::Intra
        } else {
            PictureKind::Predicted
        });
    }
    Ok(if bits.read(1)? != 0 {
        PictureKind::Predicted
    } else if bits.read(1)? != 0 {
        PictureKind::Intra
    } else {
        PictureKind::Bidirectional
    })
}

// Reconstruct progressive 1-MV P pictures and retain motion metadata for
// direct bidirectional prediction. Unsupported forms fail before publication.
pub(super) fn decode_predicted_with_motion(
    sample: &[u8],
    private: &[u8],
    reference: &Planes,
    rnd: u8,
) -> Result<(Planes, Vec<vc1_motion::MotionVector>), String> {
    if rnd > 1 {
        return Err("Invalid VC-1 P rounding control".into());
    }
    if picture_kind(sample, private)? != PictureKind::Predicted {
        return Err("VC-1 prediction requires a P picture".into());
    }
    let width = reference.width;
    let height = reference.height;
    if width == 0
        || height == 0
        || reference.stride < width
        || reference.data[0].len() < reference.stride.saturating_mul(height)
    {
        return Err("VC-1 reference geometry mismatch".into());
    }
    let mw = width.div_ceil(16);
    let mh = height.div_ceil(16);
    let count = mw
        .checked_mul(mh)
        .ok_or("VC-1 macroblock geometry overflow")?;
    if count
        .checked_mul(256)
        .is_none_or(|bytes| bytes > reference.data[0].len())
    {
        return Err("VC-1 reference luma plane is truncated".into());
    }
    let mut seq = Bits::new(private);
    seq.read(4)?;
    seq.read(8)?;
    let loop_filter = seq.read(1)? != 0;
    if seq.read(1)? != 0 {
        return Err("Invalid VC-1 sequence flags".into());
    }
    let multires = seq.read(1)? != 0;
    if seq.read(1)? != 1 {
        return Err("Unsupported VC-1 transform".into());
    }
    let fast_uv = seq.read(1)? != 0;
    let extended = seq.read(1)? != 0;
    let dquant = seq.read(2)?;
    let variable_transform = seq.read(1)? != 0;
    seq.read(1)?;
    seq.read(1)?;
    seq.read(1)?;
    let range_reduced = seq.read(1)? != 0;
    let _b_frames = seq.read(3)?;
    let quantizer = seq.read(2)?;
    let interpolation = seq.read(1)? != 0;
    if seq.read(1)? != 1 {
        return Err("Invalid VC-1 sequence terminator".into());
    }
    let mut bits = Bits::new(sample);
    if interpolation {
        bits.read(1)?;
    }
    bits.read(2)?;
    if range_reduced && bits.read(1)? != 0 {
        return Err("VC-1 P range reduction requires planar reconstruction".into());
    }
    if bits.read(1)? == 0 {
        return Err("VC-1 picture is not P-coded".into());
    }
    let index = bits.read(5)? as i32;
    if index == 0 {
        return Err("Invalid VC-1 P quantizer".into());
    }
    let half = if index <= 8 { bits.read(1)? as i32 } else { 0 };
    let uniform = match quantizer {
        0 => index <= 8,
        1 => bits.read(1)? != 0,
        2 => false,
        _ => true,
    };
    let q = if quantizer == 0 {
        match index {
            9..=28 => index - 3,
            29..=31 => index * 2 - 31,
            _ => index,
        }
    } else {
        index
    };
    let mut mv_range = 0;
    if extended {
        for _ in 0..3 {
            if bits.read(1)? == 0 {
                break;
            }
            mv_range += 1;
        }
    }
    if multires && bits.read(2)? != 0 {
        return Err("VC-1 reduced resolution P picture is unsupported".into());
    }
    // MVMODE codewords are 1, 01, 001, 0000, 0001. The last
    // signifies intensity compensation, which changes the reference pixels.
    let mode = if bits.read(1)? != 0 {
        0
    } else if bits.read(1)? != 0 {
        1
    } else if bits.read(1)? != 0 {
        2
    } else if bits.read(1)? != 0 {
        3
    } else {
        4
    };
    let mixed = if q > 12 { mode == 3 } else { mode == 1 };
    let half_pel = if q > 12 {
        mode == 0 || mode == 2
    } else {
        mode == 2 || mode == 3
    };
    let bilinear = if q > 12 { mode == 0 } else { mode == 3 };
    if mode == 4 {
        return Err("VC-1 P motion mode needs macroblock motion reconstruction".into());
    }
    let (four_plane, four_raw) = if mixed {
        bitplane(&mut bits, mw, mh)?
    } else {
        (storage(count, false)?, false)
    };
    let (skip, raw_skip) = bitplane(&mut bits, mw, mh)?;
    let motion_table = bits.read(2)? as usize;
    let cbp_table = bits.read(2)? as usize;
    if dquant == 2 {
        return Err("VC-1 P edge quantization requires full decoding".into());
    }
    if dquant == 1 && bits.read(1)? != 0 {
        return Err("VC-1 P differential quantization requires full decoding".into());
    }
    let mut per_mb_transform = false;
    let mut frame_shape = 0u8;
    if variable_transform {
        let frame_transform = bits.read(1)? != 0;
        if !frame_transform {
            per_mb_transform = true;
        } else {
            frame_shape = bits.read(2)? as u8;
        }
    }
    let ac_set = bits.read012()? as usize;
    let dc_set = bits.read(1)? as usize;
    let mut escape = None;
    let intra_picture = Picture {
        q,
        half,
        uniform,
        high_rate: index <= 8,
        loop_filter,
    };
    let mut intra_state = intra::IntraState::new(mw, mh)?;
    let mut intra_macroblocks = storage(count, false)?;
    let mut vectors = storage(count, vc1_motion::MotionVector::default())?;
    let block_count = count.checked_mul(4).ok_or("VC-1 block geometry overflow")?;
    let mut block_vectors = storage(block_count, vc1_motion::MotionVector::default())?;
    let mut four_vectors = storage(count, [vc1_motion::MotionVector::default(); 4])?;
    let mut four_macroblocks = storage(count, false)?;
    let mut block_meta = [
        storage(block_count, BlockMeta::default())?,
        storage(count, BlockMeta::default())?,
        storage(count, BlockMeta::default())?,
    ];
    let mut residuals = Vec::new();
    for my in 0..mh {
        for mx in 0..mw {
            let at = my * mw + mx;
            let fourmv = if four_raw {
                bits.read(1)? != 0
            } else {
                four_plane[at]
            };
            let skipped = if raw_skip {
                bits.read(1)? != 0
            } else {
                skip[at]
            };
            if fourmv {
                four_macroblocks[at] = true;
                let cbp = if skipped {
                    0
                } else {
                    vc1_tables::read_vlc(&mut bits, vc1_tables::CBP[cbp_table])?
                };
                let mut coded = [false; 6];
                let mut mv = [vc1_motion::MotionVector::default(); 4];
                for block in 0..4 {
                    let selected = (cbp >> (5 - block)) & 1 != 0;
                    let delta = if selected {
                        motion_delta(&mut bits, motion_table, mv_range, half_pel)?
                    } else {
                        MotionDelta {
                            x: 0,
                            y: 0,
                            coefficients: false,
                            intra: false,
                        }
                    };
                    if delta.intra {
                        return Err(format!(
                            "VC-1 P four-vector intra block {mx},{my},{block} needs reconstruction"
                        ));
                    }
                    coded[block] = delta.coefficients;
                    let bx = mx * 2 + block % 2;
                    let by = my * 2 + block / 2;
                    let v = predict_four_motion(
                        &mut bits,
                        &block_vectors,
                        bx,
                        by,
                        block,
                        mw,
                        mh,
                        delta,
                        mv_range,
                        half_pel,
                    )?;
                    block_vectors[by * (mw * 2) + bx] = v;
                    mv[block] = v;
                }
                coded[4] = (cbp >> 1) & 1 != 0;
                coded[5] = cbp & 1 != 0;
                four_vectors[at] = mv;
                // Direct B prediction uses one representative vector for a
                // four-vector P macroblock. The middle pair's mean is the
                // component-wise median of four inter vectors.
                let middle = |component: fn(vc1_motion::MotionVector) -> i32| {
                    let mut values = mv.map(component);
                    values.sort_unstable();
                    (values[1] + values[2]) / 2
                };
                vectors[at] = vc1_motion::MotionVector {
                    x: middle(|v| v.x),
                    y: middle(|v| v.y),
                };
                if coded.iter().any(|v| *v) {
                    let rate = if q < 5 {
                        0
                    } else if q < 13 {
                        1
                    } else {
                        2
                    };
                    let mut mb_kind = Transform {
                        shape: frame_shape,
                        pattern: 0,
                        macro_level: true,
                    };
                    if per_mb_transform {
                        mb_kind = mb_transform(vc1_tables::read_vlc(
                            &mut bits,
                            vc1_tables::TRANSFORM_MB[rate],
                        )?)?;
                    }
                    let set = match (index <= 8, ac_set) {
                        (true, 0) => 3,
                        (false, 0) => 1,
                        (_, 1) => 0,
                        _ => 2,
                    };
                    let mut first = true;
                    for block in 0..6 {
                        if !coded[block] {
                            continue;
                        }
                        let (pixels, meta) = decode_coded_inter_block(
                            &mut bits,
                            vlc::AC[set][1],
                            q,
                            half,
                            uniform,
                            rate,
                            per_mb_transform,
                            mb_kind,
                            &mut first,
                            &mut escape,
                        )
                        .map_err(|error| {
                            format!("VC-1 P four-vector block {mx},{my},{block}: {error}")
                        })?;
                        let plane = if block < 4 { 0 } else { block - 3 };
                        let block_at = if plane == 0 {
                            (my * 2 + block / 2) * (mw * 2) + mx * 2 + block % 2
                        } else {
                            at
                        };
                        block_meta[plane][block_at] = meta;
                        residuals
                            .try_reserve(1)
                            .map_err(|_| "VC-1 residual allocation failed")?;
                        residuals.push((at, block, pixels));
                    }
                }
                intra_state.mark_inter(mx, my, q)?;
                continue;
            }
            let left = if mx > 0 { Some(vectors[at - 1]) } else { None };
            let top = if my > 0 { Some(vectors[at - mw]) } else { None };
            let top_right = if my > 0 && mx + 1 < mw {
                Some(vectors[at - mw + 1])
            } else if my > 0 && mx > 0 {
                Some(vectors[at - mw - 1])
            } else {
                None
            };
            let preliminary = vc1_motion::predict_mv(left, top, top_right);
            let preliminary = vc1_motion::pullback(preliminary, mx, my, mw, mh);
            let delta = if skipped {
                MotionDelta {
                    x: 0,
                    y: 0,
                    coefficients: false,
                    intra: false,
                }
            } else {
                motion_delta(&mut bits, motion_table, mv_range, half_pel)
                    .map_err(|error| format!("VC-1 P macroblock {mx},{my}: {error}"))?
            };
            if delta.intra {
                let ac_prediction = bits.read(1)? != 0;
                let cbp = if delta.coefficients {
                    vc1_tables::read_vlc(&mut bits, vc1_tables::CBP[cbp_table])?
                } else {
                    0
                };
                intra_state.decode_vc1_mb(
                    &mut bits, mx, my, &intra_picture, ac_set, ac_set, dc_set,
                    cbp, ac_prediction, &mut escape,
                ).map_err(|error| format!("VC-1 P intra macroblock {mx},{my}: {error}"))?;
                intra_macroblocks[at] = true;
                continue;
            }
            let mut predictor = preliminary;
            if let (Some(a), Some(c)) = (top, left) {
                let distance = |v: vc1_motion::MotionVector| {
                    (preliminary.x - v.x).abs() + (preliminary.y - v.y).abs()
                };
                if distance(a) > 32 || distance(c) > 32 {
                    predictor = if bits.read(1)? != 0 { a } else { c };
                }
            }
            let scale = if half_pel { 2 } else { 1 };
            let wrap = |v: i32, radius: i32| (v + radius).rem_euclid(2 * radius) - radius;
            let radius_x = [256, 512, 2048, 4096][mv_range];
            let radius_y = [128, 256, 512, 1024][mv_range];
            vectors[at] = vc1_motion::MotionVector {
                x: wrap(predictor.x + delta.x * scale, radius_x),
                y: wrap(predictor.y + delta.y * scale, radius_y),
            };
            for block in 0..4 {
                let bx = mx * 2 + block % 2;
                let by = my * 2 + block / 2;
                block_vectors[by * (mw * 2) + bx] = vectors[at];
            }
            if delta.coefficients {
                let cbp = vc1_tables::read_vlc(&mut bits, vc1_tables::CBP[cbp_table])?;
                let rate = if q < 5 {
                    0
                } else if q < 13 {
                    1
                } else {
                    2
                };
                let mut mb_kind = Transform {
                    shape: frame_shape,
                    pattern: 0,
                    macro_level: true,
                };
                if cbp != 0 && per_mb_transform {
                    let symbol = vc1_tables::read_vlc(&mut bits, vc1_tables::TRANSFORM_MB[rate])?;
                    mb_kind = mb_transform(symbol)?;
                }
                let set = match (index <= 8, ac_set) {
                    (true, 0) => 3,
                    (false, 0) => 1,
                    (_, 1) => 0,
                    _ => 2,
                };
                let mut first = true;
                for block in 0..6 {
                    if (cbp >> (5 - block)) & 1 != 0 {
                        let table = vlc::AC[set][1];
                        let first_block = first;
                        let kind = if !per_mb_transform || mb_kind.macro_level || first_block {
                            mb_kind
                        } else {
                            let symbol =
                                vc1_tables::read_vlc(&mut bits, vc1_tables::TRANSFORM_BLOCK[rate])?;
                            block_transform(symbol, rate)?
                        };
                        first = false;
                        let mut pattern = 1u8;
                        let pixels = if kind.shape != 0 {
                            pattern = if kind.shape == 3 {
                                (vc1_tables::read_vlc(
                                    &mut bits,
                                    vc1_tables::SUBBLOCK_PATTERN[rate],
                                )? + 1) as u8
                            } else if !per_mb_transform || (mb_kind.macro_level && !first_block) {
                                if bits.read(1)? == 0 {
                                    3
                                } else if bits.read(1)? == 0 {
                                    1
                                } else {
                                    2
                                }
                            } else {
                                kind.pattern
                            };
                            let mut combined = [0i32; 64];
                            let parts = if kind.shape == 3 { 4 } else { 2 };
                            for sub in 0..parts {
                                if (pattern >> (parts - 1 - sub)) & 1 != 0 {
                                    let values = inter_residual(&mut bits, table, q, half, uniform, &mut escape, kind.shape)
                                        .map_err(|error| format!("VC-1 P macroblock {mx},{my} block {block} subblock {sub}: {error}"))?;
                                    let sw = if kind.shape == 1 { 8 } else { 4 };
                                    let sh = if kind.shape == 2 { 8 } else { 4 };
                                    let sx = if kind.shape == 1 { 0 } else { sub % 2 * 4 };
                                    let sy = if kind.shape == 2 {
                                        0
                                    } else {
                                        sub / (8 / sw) * 4
                                    };
                                    for y in 0..sh {
                                        for x in 0..sw {
                                            combined[(sy + y) * 8 + sx + x] = values[y * 8 + x];
                                        }
                                    }
                                }
                            }
                            combined
                        } else {
                            inter_residual(&mut bits, table, q, half, uniform, &mut escape, 0)
                                .map_err(|error| {
                                    format!("VC-1 P macroblock {mx},{my} block {block}: {error}")
                                })?
                        };
                        let plane = if block < 4 { 0 } else { block - 3 };
                        let block_at = if plane == 0 {
                            (my * 2 + block / 2) * (mw * 2) + mx * 2 + block % 2
                        } else {
                            at
                        };
                        block_meta[plane][block_at] = BlockMeta {
                            shape: kind.shape,
                            pattern,
                        };
                        residuals
                            .try_reserve(1)
                            .map_err(|_| "VC-1 residual allocation failed")?;
                        residuals.push((at, block, pixels));
                    }
                }
            }
            intra_state.mark_inter(mx, my, q)?;
        }
    }
    let mut picture = vc1_motion::compensate_with(
        reference,
        &vectors,
        if bilinear {
            vc1_motion::Interpolation::HalfPelBilinear
        } else {
            vc1_motion::Interpolation::Bicubic
        },
        rnd,
        fast_uv,
    )?;
    for at in 0..count {
        if four_macroblocks[at] {
            vc1_motion::compensate_four_into(
                reference,
                &mut picture,
                at % mw,
                at / mw,
                four_vectors[at],
                [true; 4],
                rnd,
                fast_uv,
            )?;
        }
        if intra_macroblocks[at] {
            intra_state.copy_mb_into(&mut picture, at % mw, at / mw)?;
        }
    }
    for (at, block, pixels) in residuals {
        let mx = at % mw;
        let my = at / mw;
        let plane = if block < 4 { 0 } else { block - 3 };
        let stride = if plane == 0 {
            picture.stride
        } else {
            picture.stride / 2
        };
        let bx = if plane == 0 { mx * 2 + block % 2 } else { mx };
        let by = if plane == 0 { my * 2 + block / 2 } else { my };
        for y in 0..8 {
            for x in 0..8 {
                let slot = picture.data[plane]
                    .get_mut((by * 8 + y) * stride + bx * 8 + x)
                    .ok_or("VC-1 P residual block exceeds picture")?;
                *slot = (i32::from(*slot) + pixels[y * 8 + x]).clamp(0, 255) as u8;
            }
        }
    }
    if loop_filter {
        deblock_predicted(&mut picture, &vectors, &block_meta, mw, mh, q)?;
    }
    Ok((picture, vectors))
}

/// Decode the six inter blocks of one coded macroblock in bitstream order.
/// The caller owns motion prediction and applies the returned spatial residuals.
pub(super) fn decode_inter_residual(
    bits: &mut Bits<'_>,
    cbp_table: usize,
    q: i32,
    halfqp: i32,
    uniform: bool,
    ac_set: usize,
    quant_index: i32,
    per_mb_transform: bool,
    frame_shape: u8,
    escape: &mut Option<(usize, usize)>,
) -> Result<Vec<(usize, [i32; 64])>, String> {
    let codes = *vc1_tables::CBP
        .get(cbp_table)
        .ok_or("Invalid VC-1 coded block table")?;
    let cbp = vc1_tables::read_vlc(bits, codes)?;
    let rate = if q < 5 {
        0
    } else if q < 13 {
        1
    } else {
        2
    };
    let mut mb_kind = Transform {
        shape: frame_shape,
        pattern: 0,
        macro_level: true,
    };
    if cbp != 0 && per_mb_transform {
        mb_kind = mb_transform(vc1_tables::read_vlc(bits, vc1_tables::TRANSFORM_MB[rate])?)?;
    }
    let set = match (quant_index <= 8, ac_set) {
        (true, 0) => 3,
        (false, 0) => 1,
        (_, 1) => 0,
        _ => 2,
    };
    let mut first = true;
    let mut blocks = Vec::new();
    blocks
        .try_reserve_exact(6)
        .map_err(|_| "VC-1 block allocation failed")?;
    for block in 0..6 {
        if (cbp >> (5 - block)) & 1 == 0 {
            continue;
        }
        let first_block = first;
        let kind = if !per_mb_transform || mb_kind.macro_level || first_block {
            mb_kind
        } else {
            block_transform(
                vc1_tables::read_vlc(bits, vc1_tables::TRANSFORM_BLOCK[rate])?,
                rate,
            )?
        };
        first = false;
        let table = vlc::AC[set][1];
        let pixels = if kind.shape == 0 {
            inter_residual(bits, table, q, halfqp, uniform, escape, 0)?
        } else {
            let pattern = if kind.shape == 3 {
                (vc1_tables::read_vlc(bits, vc1_tables::SUBBLOCK_PATTERN[rate])? + 1) as u8
            } else if !per_mb_transform || (mb_kind.macro_level && !first_block) {
                if bits.read(1)? == 0 {
                    3
                } else if bits.read(1)? == 0 {
                    1
                } else {
                    2
                }
            } else {
                kind.pattern
            };
            let parts = if kind.shape == 3 { 4 } else { 2 };
            let mut combined = [0i32; 64];
            for sub in 0..parts {
                if (pattern >> (parts - 1 - sub)) & 1 == 0 {
                    continue;
                }
                let values = inter_residual(bits, table, q, halfqp, uniform, escape, kind.shape)?;
                let sw = if kind.shape == 1 { 8 } else { 4 };
                let sh = if kind.shape == 2 { 8 } else { 4 };
                let sx = if kind.shape == 1 { 0 } else { sub % 2 * 4 };
                let sy = if kind.shape == 2 {
                    0
                } else {
                    sub / (8 / sw) * 4
                };
                for y in 0..sh {
                    for x in 0..sw {
                        combined[(sy + y) * 8 + sx + x] = values[y * 8 + x];
                    }
                }
            }
            combined
        };
        blocks.push((block, pixels));
    }
    Ok(blocks)
}

fn norm6_tile(bits: &mut Bits<'_>) -> Result<u8, String> {
    const PAIRS: [u8; 15] = [3, 5, 6, 9, 10, 12, 17, 18, 20, 24, 33, 34, 36, 40, 48];
    fn sparse(bits: &mut Bits<'_>, first: u32) -> Result<u8, String> {
        if first == 1 {
            return Ok(0);
        }
        let prefix = (first << 3) | bits.read(3)?;
        if (2..=7).contains(&prefix) {
            return Ok(1 << (prefix - 2));
        }
        if prefix == 0 {
            return PAIRS
                .get(bits.read(4)? as usize)
                .copied()
                .ok_or_else(|| "Invalid VC-1 Norm-6 tile code".into());
        }
        Err("Invalid VC-1 Norm-6 tile code".into())
    }
    let first = bits.read(1)?;
    if first == 1 {
        return Ok(0);
    }
    let prefix = bits.read(3)?;
    if (2..=7).contains(&prefix) {
        return Ok(1 << (prefix - 2));
    }
    if prefix == 0 {
        return PAIRS
            .get(bits.read(4)? as usize)
            .copied()
            .ok_or_else(|| "Invalid VC-1 Norm-6 tile code".into());
    }
    // 00010 carries three set bits directly; 00011 carries the complement
    // of a sparse tile using the same sparse codebook.
    if bits.read(1)? == 0 {
        let low = bits.read(5)? as u8;
        if !matches!(low.count_ones(), 2 | 3) {
            return Err("Invalid VC-1 Norm-6 three-bit tile".into());
        }
        return Ok(low | if low.count_ones() == 2 { 32 } else { 0 });
    }
    let next = bits.read(1)?;
    Ok(!sparse(bits, next)? & 63)
}

pub(super) fn bitplane(
    bits: &mut Bits<'_>,
    mw: usize,
    mh: usize,
) -> Result<(Vec<bool>, bool), String> {
    let count = mw
        .checked_mul(mh)
        .ok_or("VC-1 bitplane geometry overflow")?;
    let invert = bits.read(1)? != 0;
    // Table 69: Norm-2, Norm-6, row/column skip, Diff-2, Diff-6, Raw.
    let skip_mode = if bits.read(1)? != 0 {
        if bits.read(1)? != 0 {
            4
        } else {
            0
        }
    } else if bits.read(1)? != 0 {
        if bits.read(1)? == 0 {
            1
        } else {
            2
        }
    } else if bits.read(1)? != 0 {
        3
    } else {
        if bits.read(1)? == 0 {
            return Ok((storage(count, false)?, true));
        }
        5
    };
    let mut skip = storage(count, false)?;
    if skip_mode == 0 || skip_mode == 3 {
        let mut at = 0;
        if count % 2 != 0 {
            skip[0] = bits.read(1)? != 0;
            at = 1;
        }
        while at < count {
            let (a, b) = if bits.read(1)? == 0 {
                (false, false)
            } else if bits.read(1)? != 0 {
                (true, true)
            } else if bits.read(1)? != 0 {
                (false, true)
            } else {
                (true, false)
            };
            skip[at] = a;
            skip[at + 1] = b;
            at += 2;
        }
    } else if skip_mode == 4 || skip_mode == 5 {
        if mh % 3 == 0 && mw % 3 != 0 {
            for row in (0..mh).step_by(3) {
                for col in (mw % 2..mw).step_by(2) {
                    let tile = norm6_tile(bits)?;
                    for dy in 0..3 {
                        for dx in 0..2 {
                            skip[(row + dy) * mw + col + dx] = (tile >> (dy * 2 + dx)) & 1 != 0;
                        }
                    }
                }
            }
            if mw % 2 != 0 {
                let coded = bits.read(1)? != 0;
                if coded {
                    for row in 0..mh {
                        skip[row * mw] = bits.read(1)? != 0;
                    }
                }
            }
        } else {
            for row in (mh % 2..mh).step_by(2) {
                for col in (mw % 3..mw).step_by(3) {
                    let tile = norm6_tile(bits)?;
                    for dy in 0..2 {
                        for dx in 0..3 {
                            skip[(row + dy) * mw + col + dx] = (tile >> (dy * 3 + dx)) & 1 != 0;
                        }
                    }
                }
            }
            for col in 0..mw % 3 {
                let coded = bits.read(1)? != 0;
                if coded {
                    for row in 0..mh {
                        skip[row * mw + col] = bits.read(1)? != 0;
                    }
                }
            }
            if mh % 2 != 0 {
                let coded = bits.read(1)? != 0;
                if coded {
                    for col in mw % 3..mw {
                        skip[col] = bits.read(1)? != 0;
                    }
                }
            }
        }
    } else if skip_mode == 1 {
        for row in 0..mh {
            let coded = bits.read(1)? != 0;
            for col in 0..mw {
                skip[row * mw + col] = if coded { bits.read(1)? != 0 } else { false };
            }
        }
    } else {
        for col in 0..mw {
            let coded = bits.read(1)? != 0;
            for row in 0..mh {
                skip[row * mw + col] = if coded { bits.read(1)? != 0 } else { false };
            }
        }
    }
    if skip_mode == 3 || skip_mode == 5 {
        for row in 0..mh {
            for col in 0..mw {
                let at = row * mw + col;
                let predictor = if row == 0 && col == 0
                    || (row > 0 && col > 0 && skip[at - 1] != skip[at - mw])
                {
                    invert
                } else if row == 0 {
                    skip[at - 1]
                } else {
                    skip[at - mw]
                };
                skip[at] ^= predictor;
            }
        }
    } else if invert {
        for value in &mut skip {
            *value = !*value;
        }
    }
    Ok((skip, false))
}

pub(super) struct Picture {
    pub(super) q: i32,
    pub(super) half: i32,
    pub(super) uniform: bool,
    pub(super) high_rate: bool,
    pub(super) loop_filter: bool,
}

pub(super) fn picture(bits: &mut Bits<'_>, private: &[u8]) -> Result<Picture, String> {
    let mut sequence = Bits::new(private);
    if !matches!(sequence.read(4)?, 0 | 4) {
        return Err("Unsupported VC-1 sequence profile".into());
    }
    sequence.read(8)?;
    let loop_filter = sequence.read(1)? != 0;
    if sequence.read(1)? != 0 {
        return Err("Invalid VC-1 sequence flags".into());
    }
    let multires = sequence.read(1)? != 0;
    if sequence.read(1)? != 1 {
        return Err("Unsupported VC-1 transform".into());
    }
    sequence.read(1)?;
    let extended = sequence.read(1)? != 0;
    sequence.read(3)?;
    if sequence.read(1)? != 0 {
        return Err("Invalid VC-1 sequence marker".into());
    }
    let overlap = sequence.read(1)? != 0;
    if sequence.read(1)? != 0 {
        return Err("VC-1 resynchronization markers are unsupported".into());
    }
    let range = sequence.read(1)? != 0;
    let b_frames = sequence.read(3)?;
    let quantizer = sequence.read(2)?;
    if sequence.read(1)? != 0 {
        bits.read(1)?;
    }
    if sequence.read(1)? != 1 {
        return Err("Invalid VC-1 sequence terminator".into());
    }
    bits.read(2)?;
    if range && bits.read(1)? != 0 {
        return Err("Unsupported VC-1 range reduction".into());
    }
    if bits.read(1)? != 0 || (b_frames > 0 && bits.read(1)? == 0) {
        return Err("Unsupported VC-1 predicted picture".into());
    }
    bits.read(7)?;
    let index = bits.read(5)? as i32;
    if index == 0 {
        return Err("Invalid VC-1 picture quantizer".into());
    }
    let high_rate = index <= 8;
    let half = if high_rate { bits.read(1)? as i32 } else { 0 };
    let uniform = match quantizer {
        0 => high_rate,
        1 => bits.read(1)? != 0,
        2 => false,
        _ => true,
    };
    let q = match (quantizer, index) {
        (0, 9..=28) => index - 3,
        (0, 29..=31) => index * 2 - 31,
        _ => index,
    };
    if extended {
        for _ in 0..3 {
            if bits.read(1)? == 0 {
                break;
            }
        }
    }
    if multires && bits.read(2)? != 0 {
        return Err("Unsupported VC-1 reduced resolution picture".into());
    }
    if overlap && q >= 9 {
        return Err("Unsupported VC-1 overlap smoothing".into());
    }
    Ok(Picture {
        q,
        half,
        uniform,
        high_rate,
        loop_filter,
    })
}
pub(super) fn inverse(coeff: &[i32; 64]) -> [i32; 64] {
    const T: [[i32; 8]; 8] = [
        [12, 12, 12, 12, 12, 12, 12, 12],
        [16, 15, 9, 4, -4, -9, -15, -16],
        [16, 6, -6, -16, -16, -6, 6, 16],
        [15, -4, -16, -9, 9, 16, 4, -15],
        [12, -12, -12, 12, 12, -12, -12, 12],
        [9, -16, 4, 15, -15, -4, 16, -9],
        [6, -16, 16, -6, -6, 16, -16, 6],
        [4, -9, 15, -16, 16, -15, 9, -4],
    ];
    let mut tmp = [0; 64];
    let mut out = [0; 64];
    for y in 0..8 {
        for x in 0..8 {
            tmp[y * 8 + x] = ((0..8).map(|i| T[i][x] * coeff[y * 8 + i]).sum::<i32>() + 4) >> 3;
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            out[y * 8 + x] =
                ((0..8).map(|i| T[i][y] * tmp[i * 8 + x]).sum::<i32>() + 64 + i32::from(y >= 4))
                    >> 7;
        }
    }
    out
}
// Filter horizontal edges before vertical edges. Each four-sample segment
// takes its boundary decision from the third pair.
pub(super) fn deblock(samples: &mut [u8], width: usize, q: i32) {
    fn pair(samples: &mut [u8], at: usize, stride: usize, q: i32) -> bool {
        let p = |i: usize| i32::from(samples[at + i * stride]);
        let strength = |i: usize| (2 * (p(i) - p(i + 3)) - 5 * (p(i + 1) - p(i + 2)) + 4) >> 3;
        let base = strength(2);
        if base.abs() >= q {
            return false;
        }
        let neighbor = strength(0).abs().min(strength(4).abs());
        let limit = (p(3) - p(4)) / 2;
        if neighbor >= base.abs() || limit == 0 {
            return false;
        }
        let delta = (5 * (base.signum() * neighbor - base) / 8).clamp(limit.min(0), limit.max(0));
        let a = (p(3) - delta) as u8;
        let b = (p(4) + delta) as u8;
        samples[at + 3 * stride] = a;
        samples[at + 4 * stride] = b;
        true
    }
    let height = samples.len() / width;
    for (extent, along, across, step) in [(height, width, width, 1), (width, height, 1, width)] {
        for edge in (8..extent).step_by(8) {
            for start in (0..along).step_by(4) {
                let at = (edge - 4) * across + start * step;
                if pair(samples, at + 2 * step, across, q) {
                    for i in [0, 1, 3] {
                        pair(samples, at + i * step, across, q);
                    }
                }
            }
        }
    }
}
