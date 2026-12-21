//! Progressive Main profile bidirectional prediction for inter macroblocks.
use super::{
    intra::{self, Planes},
    vc1,
    vc1_motion::{self, Interpolation, MotionVector},
    Bits, VideoFormat,
};

fn bi_header(sample: &[u8], private: &[u8]) -> Result<Option<usize>, String> {
    if vc1::picture_kind(sample, private)? != vc1::PictureKind::Bidirectional {
        return Ok(None);
    }
    let mut sequence = Bits::new(private);
    if sequence.read(4)? != 4 {
        return Err("VC-1 BI requires Main profile".into());
    }
    sequence.read(8)?;
    sequence.read(1)?;
    sequence.read(1)?;
    let multires = sequence.read(1)? != 0;
    sequence.read(1)?;
    sequence.read(1)?;
    sequence.read(1)?;
    sequence.read(3)?;
    sequence.read(1)?;
    sequence.read(1)?;
    sequence.read(1)?;
    let range_reduced = sequence.read(1)? != 0;
    sequence.read(3)?;
    sequence.read(2)?;
    let interpolation = sequence.read(1)? != 0;
    sequence.read(1)?;
    let mut bits = Bits::new(sample);
    if interpolation {
        bits.read(1)?;
    }
    bits.read(2)?;
    if range_reduced {
        bits.read(1)?;
    }
    let ptype = bits.position;
    if bits.read(2)? != 0 {
        return Ok(None);
    }
    let bi = bits.read(7)? == 127;
    if bi && multires {
        return Err("VC-1 BI resolution requires an explicit intra resolution path".into());
    }
    Ok(bi.then_some(ptype))
}

pub(super) fn is_bi(sample: &[u8], private: &[u8]) -> Result<bool, String> {
    Ok(bi_header(sample, private)?.is_some())
}

/// BI uses the I macroblock syntax. Remove its BI-only BFRACTION and change
/// PTYPE to I before calling the shared intra reconstruction.
pub(super) fn decode_bi(format: &VideoFormat, sample: &[u8]) -> Result<Planes, String> {
    let ptype = bi_header(sample, &format.private)?.ok_or("VC-1 sample is not BI")?;
    let total = sample
        .len()
        .checked_mul(8)
        .ok_or("VC-1 BI bitstream length overflow")?;
    let bits = total
        .checked_sub(7)
        .ok_or("VC-1 BI bitstream is truncated")?;
    let mut normalized = Vec::new();
    normalized
        .try_reserve_exact(bits.div_ceil(8))
        .map_err(|_| "VC-1 BI buffer allocation failed")?;
    normalized.resize(bits.div_ceil(8), 0u8);
    for at in 0..bits {
        let value = if at == ptype + 1 {
            1
        } else {
            let source = if at <= ptype + 1 { at } else { at + 7 };
            (sample[source / 8] >> (7 - source % 8)) & 1
        };
        normalized[at / 8] |= value << (7 - at % 8);
    }
    intra::decode(format, &normalized)
}

fn fraction(bits: &mut Bits<'_>) -> Result<(u32, u32), String> {
    let code = bits.read(3)?;
    if code < 7 {
        return Ok([(1, 2), (1, 3), (2, 3), (1, 4), (3, 4), (1, 5), (2, 5)][code as usize]);
    }
    let tail = bits.read(4)? as usize;
    const REST: [(u32, u32); 14] = [
        (3, 5),
        (4, 5),
        (1, 6),
        (5, 6),
        (1, 7),
        (2, 7),
        (3, 7),
        (4, 7),
        (5, 7),
        (6, 7),
        (1, 8),
        (3, 8),
        (5, 8),
        (7, 8),
    ];
    REST.get(tail)
        .copied()
        .ok_or_else(|| "VC-1 B fraction is reserved or denotes BI picture".into())
}

fn prediction_type(bits: &mut Bits<'_>, num: u32, den: u32) -> Result<u8, String> {
    let short = bits.read(1)? == 0;
    let class = if short {
        0
    } else if bits.read(1)? == 0 {
        1
    } else {
        2
    };
    Ok(match (num * 2 >= den, class) {
        (_, 2) => 2,
        (true, 0) | (false, 1) => 1, // backward
        _ => 0,                      // forward
    })
}

fn direct_vectors(
    co: MotionVector,
    num: u32,
    den: u32,
    half: bool,
    mx: usize,
    my: usize,
    mw: usize,
    mh: usize,
) -> Result<(MotionVector, MotionVector), String> {
    let reciprocal = [256, 128, 85, 64, 51, 43, 37, 32]
        .get((den - 1) as usize)
        .ok_or("VC-1 B fraction denominator is invalid")?;
    let factor = (num as i32) * reciprocal;
    let scaled = |v: i32, scale: i32| {
        if half {
            2 * ((v * scale + 255) >> 9)
        } else {
            (v * scale + 128) >> 8
        }
    };
    let forward = vc1_motion::pullback(
        MotionVector {
            x: scaled(co.x, factor),
            y: scaled(co.y, factor),
        },
        mx,
        my,
        mw,
        mh,
    );
    let backward = vc1_motion::pullback(
        MotionVector {
            x: scaled(co.x, factor - 256),
            y: scaled(co.y, factor - 256),
        },
        mx,
        my,
        mw,
        mh,
    );
    Ok((forward, backward))
}

fn motion(
    bits: &mut Bits<'_>,
    table: usize,
    range: usize,
    half: bool,
    vectors: &[MotionVector],
    at: usize,
    mx: usize,
    my: usize,
    mw: usize,
    mh: usize,
    skipped: bool,
) -> Result<(MotionVector, bool, bool), String> {
    let top = (my > 0).then(|| vectors[at - mw]);
    let left = (mx > 0).then(|| vectors[at - 1]);
    let right = if my == 0 {
        None
    } else if mx + 1 < mw {
        Some(vectors[at - mw + 1])
    } else if mx > 0 {
        Some(vectors[at - mw - 1])
    } else {
        None
    };
    let pred = vc1_motion::pullback(vc1_motion::predict_mv(left, top, right), mx, my, mw, mh);
    if skipped {
        return Ok((pred, false, false));
    }
    let delta = vc1::motion_delta(bits, table, range, half)?;
    if delta.intra {
        return Ok((pred, delta.coefficients, true));
    }
    let scale = if half { 2 } else { 1 };
    let rx = [256, 512, 2048, 4096][range];
    let ry = [128, 256, 512, 1024][range];
    Ok((
        MotionVector {
            x: (pred.x + delta.x * scale + rx).rem_euclid(2 * rx) - rx,
            y: (pred.y + delta.y * scale + ry).rem_euclid(2 * ry) - ry,
        },
        delta.coefficients,
        false,
    ))
}

/// Decode a B picture between its temporal anchors and future anchor motion.
pub(super) fn decode_with_motion(
    sample: &[u8],
    private: &[u8],
    past: &Planes,
    future: &Planes,
    future_vectors: &[MotionVector],
    rnd: u8,
) -> Result<Planes, String> {
    if rnd > 1
        || past.width != future.width
        || past.height != future.height
        || past.stride != future.stride
    {
        return Err("VC-1 B reference geometry or rounding mismatch".into());
    }
    if vc1::picture_kind(sample, private)? != vc1::PictureKind::Bidirectional {
        return Err("VC-1 B decoder received a non-B picture".into());
    }
    let mut seq = Bits::new(private);
    let profile = seq.read(4)?;
    if profile != 4 {
        return Err("VC-1 B pictures require Main profile".into());
    }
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
    if seq.read(3)? == 0 {
        return Err("VC-1 sequence does not permit B pictures".into());
    }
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
        return Err("VC-1 B range reduction is unsupported".into());
    }
    if bits.read(1)? != 0 || bits.read(1)? != 0 {
        return Err("VC-1 picture is not B-coded".into());
    }
    let (num, den) = fraction(&mut bits)?;
    let index = bits.read(5)? as i32;
    if index == 0 {
        return Err("Invalid VC-1 B quantizer".into());
    }
    let half_qp = if index <= 8 { bits.read(1)? as i32 } else { 0 };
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
        return Err("VC-1 B reference resolution mismatch".into());
    }
    let half = bits.read(1)? == 0;
    let mw = past.width.div_ceil(16);
    let mh = past.height.div_ceil(16);
    let count = mw.checked_mul(mh).ok_or("VC-1 B geometry overflow")?;
    let (direct, direct_raw) = vc1::bitplane(&mut bits, mw, mh)?;
    let (skip, skip_raw) = vc1::bitplane(&mut bits, mw, mh)?;
    let table = bits.read(2)? as usize;
    let cbp_table = bits.read(2)? as usize;
    if dquant == 2 {
        return Err("VC-1 B edge quantization requires per-macroblock scale".into());
    }
    if dquant == 1 && bits.read(1)? != 0 {
        return Err("VC-1 B varying macroblock quantization is unsupported".into());
    }
    let mut per_mb_transform = false;
    let mut frame_shape = 0u8;
    if variable_transform {
        if bits.read(1)? != 0 {
            frame_shape = bits.read(2)? as u8;
        } else {
            per_mb_transform = true;
        }
    }
    let ac_set = bits.read012()? as usize;
    bits.read(1)?; // TRANSDCTAB
    let mut forward = Vec::new();
    let mut backward = Vec::new();
    forward
        .try_reserve_exact(count)
        .map_err(|_| "VC-1 B vector allocation failed")?;
    backward
        .try_reserve_exact(count)
        .map_err(|_| "VC-1 B vector allocation failed")?;
    forward.resize(count, MotionVector::default());
    backward.resize(count, MotionVector::default());
    let mut modes = Vec::new();
    let mut residuals: Vec<(usize, usize, [i32; 64])> = Vec::new();
    let mut escape = None;
    modes
        .try_reserve_exact(count)
        .map_err(|_| "VC-1 B mode allocation failed")?;
    for my in 0..mh {
        for mx in 0..mw {
            let at = my * mw + mx;
            let is_direct = if direct_raw {
                bits.read(1)? != 0
            } else {
                direct[at]
            };
            let is_skip = if skip_raw {
                bits.read(1)? != 0
            } else {
                skip[at]
            };
            let co = *future_vectors
                .get(at)
                .ok_or("VC-1 B picture needs future anchor motion metadata")?;
            let (direct_forward, direct_backward) =
                direct_vectors(co, num, den, half, mx, my, mw, mh)?;
            if is_direct {
                forward[at] = direct_forward;
                backward[at] = direct_backward;
                if !is_skip {
                    for (block, pixels) in vc1::decode_inter_residual(
                        &mut bits,
                        cbp_table,
                        q,
                        half_qp,
                        uniform,
                        ac_set,
                        index,
                        per_mb_transform,
                        frame_shape,
                        &mut escape,
                    )? {
                        residuals
                            .try_reserve(1)
                            .map_err(|_| "VC-1 B residual allocation failed")?;
                        residuals.push((at, block, pixels));
                    }
                }
                modes.push(2);
                continue;
            }
            let (first, mut coeff, intra) = motion(
                &mut bits, table, mv_range, half, &backward, at, mx, my, mw, mh, is_skip,
            )?;
            if intra {
                return Err("VC-1 B intra macroblock needs intra reconstruction".into());
            }
            let mode = prediction_type(&mut bits, num, den)?;
            if is_skip {
                if mode != 1 {
                    forward[at] = motion(
                        &mut bits, table, mv_range, half, &forward, at, mx, my, mw, mh, true,
                    )?
                    .0;
                }
                if mode != 0 {
                    backward[at] = first;
                }
                if mode == 0 {
                    backward[at] = direct_backward;
                }
                if mode == 1 {
                    forward[at] = direct_forward;
                }
                modes.push(mode);
                continue;
            }
            if !coeff {
                match mode {
                    0 => {
                        let old = motion(
                            &mut bits, table, mv_range, half, &backward, at, mx, my, mw, mh, true,
                        )?
                        .0;
                        let new = motion(
                            &mut bits, table, mv_range, half, &forward, at, mx, my, mw, mh, true,
                        )?
                        .0;
                        let rx = [256, 512, 2048, 4096][mv_range];
                        let ry = [128, 256, 512, 1024][mv_range];
                        forward[at] = MotionVector {
                            x: (first.x - old.x + new.x + rx).rem_euclid(2 * rx) - rx,
                            y: (first.y - old.y + new.y + ry).rem_euclid(2 * ry) - ry,
                        };
                        backward[at] = direct_backward;
                    }
                    1 => {
                        backward[at] = first;
                        forward[at] = direct_forward;
                    }
                    _ => {
                        backward[at] = first;
                        forward[at] = motion(
                            &mut bits, table, mv_range, half, &forward, at, mx, my, mw, mh, true,
                        )?
                        .0;
                    }
                }
                modes.push(mode);
                continue;
            }
            match mode {
                0 => {
                    let old = motion(
                        &mut bits, table, mv_range, half, &backward, at, mx, my, mw, mh, true,
                    )?
                    .0;
                    let new = motion(
                        &mut bits, table, mv_range, half, &forward, at, mx, my, mw, mh, true,
                    )?
                    .0;
                    let rx = [256, 512, 2048, 4096][mv_range];
                    let ry = [128, 256, 512, 1024][mv_range];
                    forward[at] = MotionVector {
                        x: (first.x - old.x + new.x + rx).rem_euclid(2 * rx) - rx,
                        y: (first.y - old.y + new.y + ry).rem_euclid(2 * ry) - ry,
                    };
                    backward[at] = direct_backward;
                }
                1 => {
                    backward[at] = first;
                    forward[at] = direct_forward;
                }
                _ => {
                    backward[at] = first;
                    let (second, more, intra) = motion(
                        &mut bits, table, mv_range, half, &forward, at, mx, my, mw, mh, false,
                    )?;
                    if intra {
                        return Err("VC-1 B second motion cannot be intra".into());
                    }
                    coeff = more;
                    forward[at] = second;
                }
            }
            if coeff {
                for (block, pixels) in vc1::decode_inter_residual(
                    &mut bits,
                    cbp_table,
                    q,
                    half_qp,
                    uniform,
                    ac_set,
                    index,
                    per_mb_transform,
                    frame_shape,
                    &mut escape,
                )? {
                    residuals
                        .try_reserve(1)
                        .map_err(|_| "VC-1 B residual allocation failed")?;
                    residuals.push((at, block, pixels));
                }
            }
            modes.push(mode);
        }
    }
    let interp = if half {
        Interpolation::HalfPelBilinear
    } else {
        Interpolation::Bicubic
    };
    let a = vc1_motion::compensate_with(past, &forward, interp, rnd, fast_uv)?;
    let b = vc1_motion::compensate_with(future, &backward, interp, rnd, fast_uv)?;
    let mut out = a.clone();
    for plane in 0..3 {
        let stride = if plane == 0 {
            out.stride
        } else {
            out.stride / 2
        };
        let span = if plane == 0 { 16 } else { 8 };
        for my in 0..mh {
            for mx in 0..mw {
                let mode = modes[my * mw + mx];
                for y in 0..span {
                    for x in 0..span {
                        let at = (my * span + y) * stride + mx * span + x;
                        let lhs = *a.data[plane]
                            .get(at)
                            .ok_or("VC-1 B prediction exceeds plane")?;
                        let rhs = *b.data[plane]
                            .get(at)
                            .ok_or("VC-1 B prediction exceeds plane")?;
                        *out.data[plane]
                            .get_mut(at)
                            .ok_or("VC-1 B output exceeds plane")? = match mode {
                            0 => lhs,
                            1 => rhs,
                            _ => ((u16::from(lhs) + u16::from(rhs) + 1) >> 1) as u8,
                        };
                    }
                }
            }
        }
    }
    for (at, block, pixels) in residuals {
        let mx = at % mw;
        let my = at / mw;
        let plane = if block < 4 { 0 } else { block - 3 };
        let stride = if plane == 0 {
            out.stride
        } else {
            out.stride / 2
        };
        let bx = if plane == 0 { mx * 2 + block % 2 } else { mx };
        let by = if plane == 0 { my * 2 + block / 2 } else { my };
        for y in 0..8 {
            for x in 0..8 {
                let slot = out.data[plane]
                    .get_mut((by * 8 + y) * stride + bx * 8 + x)
                    .ok_or("VC-1 B residual exceeds picture")?;
                *slot = (i32::from(*slot) + pixels[y * 8 + x]).clamp(0, 255) as u8;
            }
        }
    }
    if loop_filter && q > 0 {
        vc1::deblock(&mut out.data[0], out.stride, q);
    }
    Ok(out)
}
