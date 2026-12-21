//! Bounded HEVC Main-profile motion interpolation for 8-bit 4:2:0 planes.
//!
//! Coordinates refer to the destination plane. Motion vectors are expressed in
//! quarter luma samples or eighth chroma samples respectively. Replication at
//! picture edges follows the reference picture extension used by HEVC.

const LUMA: [[i32; 8]; 4] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [0, 1, -5, 17, 58, -10, 4, -1],
];

const CHROMA: [[i32; 4]; 8] = [
    [0, 64, 0, 0],
    [-2, 58, 10, -2],
    [-4, 54, 16, -2],
    [-6, 46, 28, -4],
    [-4, 36, 36, -4],
    [-4, 28, 46, -6],
    [-2, 16, 54, -4],
    [-2, 10, 58, -2],
];

fn interpolate<const TAPS: usize, const PHASES: usize>(
    reference: &[u8], stride: usize, width: usize, height: usize,
    x: usize, y: usize, mv_x: i32, mv_y: i32,
    block_width: usize, block_height: usize,
    filters: &[[i32; TAPS]; PHASES],
) -> Result<Vec<i32>, String> {
    if width == 0 || height == 0 || stride < width
        || reference.len() < (height - 1).checked_mul(stride)
            .and_then(|n| n.checked_add(width)).ok_or("HEVC plane size overflow")?
    {
        return Err("Invalid HEVC reference plane".into());
    }
    if block_width == 0 || block_height == 0
        || x.checked_add(block_width).is_none_or(|n| n > width)
        || y.checked_add(block_height).is_none_or(|n| n > height)
    {
        return Err("Invalid HEVC prediction block".into());
    }
    let output_len = block_width.checked_mul(block_height)
        .ok_or("HEVC prediction block size overflow")?;
    let mut output = Vec::new();
    output.try_reserve_exact(output_len)
        .map_err(|_| "HEVC prediction allocation failed".to_string())?;
    let px = i64::try_from(x).map_err(|_| "HEVC coordinate overflow")?
        .checked_mul(PHASES as i64).and_then(|n| n.checked_add(i64::from(mv_x)))
        .ok_or("HEVC motion coordinate overflow")?;
    let py = i64::try_from(y).map_err(|_| "HEVC coordinate overflow")?
        .checked_mul(PHASES as i64).and_then(|n| n.checked_add(i64::from(mv_y)))
        .ok_or("HEVC motion coordinate overflow")?;
    let base_x = px.div_euclid(PHASES as i64);
    let base_y = py.div_euclid(PHASES as i64);
    let fx = &filters[px.rem_euclid(PHASES as i64) as usize];
    let fy = &filters[py.rem_euclid(PHASES as i64) as usize];
    let origin = (TAPS / 2 - 1) as i64;
    let max_x = i64::try_from(width - 1).map_err(|_| "HEVC plane width overflow")?;
    let max_y = i64::try_from(height - 1).map_err(|_| "HEVC plane height overflow")?;
    for row in 0..block_height {
        for column in 0..block_width {
            let sx = base_x.checked_add(column as i64).ok_or("HEVC motion coordinate overflow")?;
            let sy = base_y.checked_add(row as i64).ok_or("HEVC motion coordinate overflow")?;
            // The HEVC 8-bit interpolation output has 14-bit internal
            // precision. The first filter stage is unrounded, and the second
            // shifts by six without rounding (H.265 8.5.3.3.2/3).
            let mut sum = 0i64;
            for (ky, &cy) in fy.iter().enumerate() {
                if cy == 0 { continue; }
                let ry = sy.saturating_add(ky as i64 - origin).clamp(0, max_y) as usize;
                for (kx, &cx) in fx.iter().enumerate() {
                    if cx == 0 { continue; }
                    let rx = sx.saturating_add(kx as i64 - origin).clamp(0, max_x) as usize;
                    sum += i64::from(reference[ry * stride + rx]) * i64::from(cx) * i64::from(cy);
                }
            }
            output.push((sum >> 6) as i32);
        }
    }
    Ok(output)
}

pub(super) fn predict_luma(
    reference: &[u8], stride: usize, width: usize, height: usize,
    x: usize, y: usize, mv_x: i32, mv_y: i32,
    block_width: usize, block_height: usize,
) -> Result<Vec<u8>, String> {
    let internal = predict_luma_internal(reference, stride, width, height, x, y,
        mv_x, mv_y, block_width, block_height)?;
    default_prediction(&internal)
}

pub(super) fn predict_chroma(
    reference: &[u8], stride: usize, width: usize, height: usize,
    x: usize, y: usize, mv_x: i32, mv_y: i32,
    block_width: usize, block_height: usize,
) -> Result<Vec<u8>, String> {
    let internal = predict_chroma_internal(reference, stride, width, height, x, y,
        mv_x, mv_y, block_width, block_height)?;
    default_prediction(&internal)
}

/// Return unclipped, 14-bit internal luma samples for bi-prediction.
pub(super) fn predict_luma_internal(
    reference: &[u8], stride: usize, width: usize, height: usize,
    x: usize, y: usize, mv_x: i32, mv_y: i32,
    block_width: usize, block_height: usize,
) -> Result<Vec<i32>, String> {
    interpolate(reference, stride, width, height, x, y, mv_x, mv_y,
        block_width, block_height, &LUMA)
}

/// Return unclipped, 14-bit internal chroma samples for bi-prediction.
pub(super) fn predict_chroma_internal(
    reference: &[u8], stride: usize, width: usize, height: usize,
    x: usize, y: usize, mv_x: i32, mv_y: i32,
    block_width: usize, block_height: usize,
) -> Result<Vec<i32>, String> {
    interpolate(reference, stride, width, height, x, y, mv_x, mv_y,
        block_width, block_height, &CHROMA)
}

fn output_block(internal: &[i32], mut map: impl FnMut(i32) -> u8) -> Result<Vec<u8>, String> {
    let mut output = Vec::new();
    output.try_reserve_exact(internal.len())
        .map_err(|_| "HEVC prediction allocation failed".to_string())?;
    output.extend(internal.iter().map(|&sample| map(sample)));
    Ok(output)
}

fn default_prediction(internal: &[i32]) -> Result<Vec<u8>, String> {
    output_block(internal, |sample| ((sample + 32) >> 6).clamp(0, 255) as u8)
}

/// Apply HEVC explicit uni-prediction weighting to an *unclipped* 14-bit block.
/// Weight and offset are the parsed, derived component values; for chroma the
/// caller must derive ChromaOffset from the signalled delta offset first.
pub(super) fn weight_prediction(internal: &[i32], weight: i16, offset: i16,
    log2_denom: u8) -> Result<Vec<u8>, String> {
    if log2_denom > 7 {
        return Err("Invalid HEVC weighted prediction denominator".into());
    }
    let shift = u32::from(log2_denom) + 6;
    let round = 1i64 << (shift - 1);
    output_block(internal, |sample| {
        let value = ((i64::from(sample) * i64::from(weight) + round) >> shift)
            + i64::from(offset);
        value.clamp(0, 255) as u8
    })
}

/// HEVC explicit weighted bi-prediction (H.265 8.5.3.3.4.3).
/// Both arrays must contain unclipped internal samples for the same block.
/// The slice has one denominator for both reference lists of a component.
pub(super) fn weighted_bi_prediction(
    left: &[i32], right: &[i32],
    weight0: i16, offset0: i16, weight1: i16, offset1: i16,
    log2_denom: u8,
) -> Result<Vec<u8>, String> {
    if left.len() != right.len() || left.is_empty() {
        return Err("Invalid HEVC bi-prediction block sizes".into());
    }
    if log2_denom > 7 {
        return Err("Invalid HEVC weighted prediction denominator".into());
    }
    let shift = u32::from(log2_denom) + 6;
    let offset = (i64::from(offset0) + i64::from(offset1) + 1) << shift;
    let mut output = Vec::new();
    output.try_reserve_exact(left.len())
        .map_err(|_| "HEVC prediction allocation failed".to_string())?;
    for (&a, &b) in left.iter().zip(right.iter()) {
        let value = (i64::from(a) * i64::from(weight0)
            + i64::from(b) * i64::from(weight1) + offset) >> (shift + 1);
        output.push(value.clamp(0, 255) as u8);
    }
    Ok(output)
}

pub(super) fn predict_luma_weighted(
    reference: &[u8], stride: usize, width: usize, height: usize,
    x: usize, y: usize, mv_x: i32, mv_y: i32,
    block_width: usize, block_height: usize,
    weight: i16, offset: i16, log2_denom: u8,
) -> Result<Vec<u8>, String> {
    let internal = interpolate(reference, stride, width, height, x, y, mv_x, mv_y,
        block_width, block_height, &LUMA)?;
    weight_prediction(&internal, weight, offset, log2_denom)
}

pub(super) fn predict_chroma_weighted(
    reference: &[u8], stride: usize, width: usize, height: usize,
    x: usize, y: usize, mv_x: i32, mv_y: i32,
    block_width: usize, block_height: usize,
    weight: i16, offset: i16, log2_denom: u8,
) -> Result<Vec<u8>, String> {
    let internal = interpolate(reference, stride, width, height, x, y, mv_x, mv_y,
        block_width, block_height, &CHROMA)?;
    weight_prediction(&internal, weight, offset, log2_denom)
}
