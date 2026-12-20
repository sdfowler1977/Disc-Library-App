//! Motion difference decoding and half-sample reconstruction for MPEG-4 video.

pub(super) trait MotionReader {
    fn bits(&mut self, count: u8) -> Result<u32, String>;
}

// Magnitude codewords from the H.263 motion-difference code tree used by
// MPEG-4 Part 2. Nonzero magnitudes are followed by a sign bit.
const DIFFERENCE: [(u16, u8); 33] = [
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
    (11, 10),
    (10, 10),
    (9, 10),
    (8, 10),
    (7, 10),
    (6, 10),
    (5, 10),
    (4, 10),
    (7, 11),
    (6, 11),
    (5, 11),
    (4, 11),
    (3, 11),
    (2, 11),
    (3, 12),
    (2, 12),
];

fn component(reader: &mut impl MotionReader, fcode: u8, predictor: i16) -> Result<i16, String> {
    if !(1..=7).contains(&fcode) {
        return Err("Invalid MPEG-4 motion range".into());
    }
    let mut word = 0_u16;
    let mut magnitude = None;
    for length in 1..=12 {
        word = (word << 1) | reader.bits(1)? as u16;
        if let Some(index) = DIFFERENCE
            .iter()
            .position(|&(code, bits)| code == word && bits == length)
        {
            magnitude = Some(index as i32);
            break;
        }
    }
    let magnitude = magnitude.ok_or("Invalid MPEG-4 motion codeword")?;
    let scale = 1_i32 << (fcode - 1);
    let difference = if magnitude == 0 {
        0
    } else {
        let negative = reader.bits(1)? != 0;
        let residual = if fcode == 1 {
            0
        } else {
            reader.bits(fcode - 1)? as i32
        };
        let value = (magnitude - 1) * scale + residual + 1;
        if negative {
            -value
        } else {
            value
        }
    };
    let bound = 32 * scale;
    let mut value = i32::from(predictor) + difference;
    if value < -bound {
        value += bound * 2;
    }
    if value >= bound {
        value -= bound * 2;
    }
    i16::try_from(value).map_err(|_| "MPEG-4 motion vector exceeds range".into())
}

pub(super) fn decode_vector(
    reader: &mut impl MotionReader,
    fcode: u8,
    predictor: (i16, i16),
) -> Result<(i16, i16), String> {
    Ok((
        component(reader, fcode, predictor.0)?,
        component(reader, fcode, predictor.1)?,
    ))
}

pub(super) fn median_predictor(
    left: (i16, i16),
    top: (i16, i16),
    top_right: (i16, i16),
) -> (i16, i16) {
    fn median(a: i16, b: i16, c: i16) -> i16 {
        a.min(b).max(a.max(b).min(c)).min(b.max(c))
    }
    (
        median(left.0, top.0, top_right.0),
        median(left.1, top.1, top_right.1),
    )
}

pub(super) fn compensate_plane(
    reference: &[u8],
    width: usize,
    height: usize,
    block_x: usize,
    block_y: usize,
    block_w: usize,
    block_h: usize,
    mv: (i16, i16),
    rounding: bool,
) -> Result<Vec<u8>, String> {
    let pixels = width
        .checked_mul(height)
        .ok_or("MPEG-4 plane dimensions overflow")?;
    if width == 0
        || height == 0
        || reference.len() < pixels
        || block_x.checked_add(block_w).is_none()
        || block_y.checked_add(block_h).is_none()
    {
        return Err("Invalid MPEG-4 motion plane or block".into());
    }
    let count = block_w
        .checked_mul(block_h)
        .ok_or("MPEG-4 motion block overflow")?;
    let mut output = Vec::with_capacity(count);
    let sample = |x: i64, y: i64| -> u32 {
        let x = x.clamp(0, (width - 1) as i64) as usize;
        let y = y.clamp(0, (height - 1) as i64) as usize;
        u32::from(reference[y * width + x])
    };
    for row in 0..block_h {
        for column in 0..block_w {
            let x2 = ((block_x + column) as i64) * 2 + i64::from(mv.0);
            let y2 = ((block_y + row) as i64) * 2 + i64::from(mv.1);
            let x = x2.div_euclid(2);
            let y = y2.div_euclid(2);
            let fx = x2.rem_euclid(2) != 0;
            let fy = y2.rem_euclid(2) != 0;
            let value = match (fx, fy) {
                (false, false) => sample(x, y),
                (true, false) => (sample(x, y) + sample(x + 1, y) + u32::from(!rounding)) / 2,
                (false, true) => (sample(x, y) + sample(x, y + 1) + u32::from(!rounding)) / 2,
                (true, true) => {
                    (sample(x, y)
                        + sample(x + 1, y)
                        + sample(x, y + 1)
                        + sample(x + 1, y + 1)
                        + if rounding { 1 } else { 2 })
                        / 4
                }
            };
            output.push(value as u8);
        }
    }
    Ok(output)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BidirectionalMode {
    Direct,
    Interpolated,
    Backward,
    Forward,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BidirectionalHeader {
    pub mode: BidirectionalMode,
    pub coded_blocks: u8,
    pub skipped: bool,
}

// The first MODB bit denotes a skipped direct macroblock. Otherwise its
// second bit controls CBPB presence, followed by unary MBTYPE.
pub(super) fn decode_bidirectional_header(
    reader: &mut impl MotionReader,
) -> Result<BidirectionalHeader, String> {
    if reader.bits(1)? != 0 {
        return Ok(BidirectionalHeader {
            mode: BidirectionalMode::Direct,
            coded_blocks: 0,
            skipped: true,
        });
    }
    let no_blocks = reader.bits(1)? != 0;
    let mode = if reader.bits(1)? != 0 {
        BidirectionalMode::Direct
    } else if reader.bits(1)? != 0 {
        BidirectionalMode::Interpolated
    } else if reader.bits(1)? != 0 {
        BidirectionalMode::Backward
    } else if reader.bits(1)? != 0 {
        BidirectionalMode::Forward
    } else {
        return Err("Invalid MPEG-4 bidirectional macroblock type".into());
    };
    let coded_blocks = if no_blocks { 0 } else { reader.bits(6)? as u8 };
    Ok(BidirectionalHeader {
        mode,
        coded_blocks,
        skipped: false,
    })
}

// TRB and TRD are positive display-time distances in the same time base.
// The colocated vector belongs to the future anchor and points to the past.
pub(super) fn direct_vectors(
    colocated: (i16, i16),
    delta: (i16, i16),
    trb: u64,
    trd: u64,
) -> Result<((i16, i16), (i16, i16)), String> {
    if trd == 0 || trb > trd {
        return Err("Invalid MPEG-4 bidirectional timing".into());
    }
    fn components(value: i16, delta: i16, trb: u64, trd: u64) -> Result<(i16, i16), String> {
        let (trb, trd) = (i128::from(trb), i128::from(trd));
        let forward = i128::from(value) * trb / trd + i128::from(delta);
        // Without a coded delta each temporal displacement is truncated
        // independently. Otherwise preserve the exact anchor displacement.
        let backward = if delta != 0 {
            forward - i128::from(value)
        } else {
            i128::from(value) * (trb - trd) / trd + i128::from(delta)
        };
        Ok((
            i16::try_from(forward).map_err(|_| "MPEG-4 direct vector exceeds range")?,
            i16::try_from(backward).map_err(|_| "MPEG-4 direct vector exceeds range")?,
        ))
    }
    let x = components(colocated.0, delta.0, trb, trd)?;
    let y = components(colocated.1, delta.1, trb, trd)?;
    Ok(((x.0, y.0), (x.1, y.1)))
}

pub(super) fn blend_predictions(past: &[u8], future: &[u8]) -> Result<Vec<u8>, String> {
    if past.len() != future.len() {
        return Err("MPEG-4 prediction block sizes differ".into());
    }
    Ok(past
        .iter()
        .zip(future)
        .map(|(&a, &b)| ((u16::from(a) + u16::from(b) + 1) / 2) as u8)
        .collect())
}
