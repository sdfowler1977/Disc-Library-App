//! Bounded HEVC Main transform coefficient decoding.

use super::{
    cabac::{Context, Decoder},
    R,
};

#[derive(Clone, Copy)]
pub(super) enum Scan {
    Diagonal,
    Horizontal,
    Vertical,
}

const LAST: [u8; 18] = [
    110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
];
const GROUP: [u8; 4] = [91, 171, 134, 141];
const SIG: [u8; 44] = [
    111, 111, 125, 110, 110, 94, 124, 108, 124, 107, 125, 141, 179, 153, 125, 107, 125, 141, 179,
    153, 125, 107, 125, 141, 179, 153, 125, 140, 139, 182, 182, 152, 136, 152, 136, 153, 136, 139,
    111, 136, 139, 111, 141, 111,
];
const GREATER_ONE: [u8; 24] = [
    140, 92, 137, 138, 140, 152, 138, 139, 153, 74, 149, 92, 139, 107, 122, 152, 140, 179, 166,
    182, 140, 227, 122, 197,
];
const GREATER_TWO: [u8; 6] = [138, 153, 136, 167, 152, 152];
const P_LAST: [u8; 18] = [125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108];
const P_GROUP: [u8; 4] = [121, 140, 61, 154];
const P_SIG: [u8; 44] = [155, 154, 139, 153, 139, 123, 123, 63, 153, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154, 170, 153, 123, 123, 107, 121, 107, 121, 167, 151, 183, 140, 151, 183, 140, 140, 140];
const P_GREATER_ONE: [u8; 24] = [154, 196, 196, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 137, 169, 194, 166, 167, 154, 167, 137, 182];
const P_GREATER_TWO: [u8; 6] = [107, 167, 91, 122, 107, 167];
const B_LAST: [u8; 18] = [125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93];
const B_GROUP: [u8; 4] = [121, 140, 61, 154];
const B_SIG: [u8; 44] = [170, 154, 139, 153, 139, 123, 123, 63, 124, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154, 170, 153, 138, 138, 122, 121, 122, 121, 167, 151, 183, 140, 151, 183, 140, 140, 140];
const B_GREATER_ONE: [u8; 24] = [154, 196, 167, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 122, 169, 208, 166, 167, 154, 152, 167, 182];
const B_GREATER_TWO: [u8; 6] = [107, 167, 91, 107, 107, 167];
const SCALE: [i64; 6] = [40, 45, 51, 57, 64, 72];
const SIG_FOUR: [[usize; 16]; 3] = [
    [0, 2, 1, 6, 3, 4, 7, 6, 4, 5, 7, 8, 5, 8, 8, 8],
    [0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8],
    [0, 2, 6, 7, 1, 3, 6, 7, 4, 4, 8, 8, 5, 5, 8, 8],
];
const SIG_LARGE: [[[usize; 16]; 3]; 3] = [
    [
        [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [2, 1, 2, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 0, 0, 0],
        [2, 2, 1, 2, 1, 0, 2, 1, 0, 0, 1, 0, 0, 0, 0, 0],
    ],
    [
        [1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        [2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0],
    ],
    [
        [1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0],
        [2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    ],
];

#[derive(Clone)]
pub(super) struct Models {
    last_x: [Context; 18],
    last_y: [Context; 18],
    group: [Context; 4],
    sig: [Context; 44],
    one: [Context; 24],
    two: [Context; 6],
}
impl Models {
    pub(super) fn new(qp: i32) -> Self {
        Self::for_slice(qp, 2)
    }

    pub(super) fn for_slice(qp: i32, slice_type: u32) -> Self {
        let (last, group, sig, one, two) = match slice_type {
            0 => (B_LAST, B_GROUP, B_SIG, B_GREATER_ONE, B_GREATER_TWO),
            1 => (P_LAST, P_GROUP, P_SIG, P_GREATER_ONE, P_GREATER_TWO),
            _ => (LAST, GROUP, SIG, GREATER_ONE, GREATER_TWO),
        };
        Self {
            last_x: last.map(|v| Context::new(v, qp)),
            last_y: last.map(|v| Context::new(v, qp)),
            group: group.map(|v| Context::new(v, qp)),
            sig: sig.map(|v| Context::new(v, qp)),
            one: one.map(|v| Context::new(v, qp)),
            two: two.map(|v| Context::new(v, qp)),
        }
    }
}
fn scan(n: usize, mode: Scan) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(n * n);
    match mode {
        Scan::Horizontal => {
            for y in 0..n {
                for x in 0..n {
                    out.push((x, y));
                }
            }
        }
        Scan::Vertical => {
            for x in 0..n {
                for y in 0..n {
                    out.push((x, y));
                }
            }
        }
        Scan::Diagonal => {
            for sum in 0..=2 * (n - 1) {
                for x in 0..=sum.min(n - 1) {
                    let y = sum - x;
                    if y < n {
                        out.push((x, y));
                    }
                }
            }
        }
    }
    out
}
fn prefix(
    dec: &mut Decoder<'_, '_>,
    models: &mut [Context; 18],
    log2: u8,
    chroma: bool,
) -> R<usize> {
    let shift = if chroma {
        usize::from(log2) - 2
    } else {
        (usize::from(log2) + 1) / 4
    };
    let offset = if chroma {
        15
    } else {
        3 * (usize::from(log2) - 2) + (usize::from(log2) - 1) / 4
    };
    let mut p = 0;
    let max = 2 * usize::from(log2) - 1;
    while p < max && dec.bin(&mut models[(offset + (p >> shift)).min(17)])? {
        p += 1;
    }
    Ok(p)
}
fn coordinate(dec: &mut Decoder<'_, '_>, p: usize) -> R<usize> {
    if p <= 3 {
        return Ok(p);
    }
    let bits = (p >> 1) - 1;
    let mut suffix = 0;
    for _ in 0..bits {
        suffix = (suffix << 1) | usize::from(dec.bypass()?);
    }
    Ok((1 << bits) * (2 + (p & 1)) + suffix)
}
fn remaining(dec: &mut Decoder<'_, '_>, rice: usize) -> R<i32> {
    let mut p = 0usize;
    while dec.bypass()? {
        p += 1;
        if p > 20 {
            return Err("HEVC coefficient level exceeds bounded syntax".into());
        }
    }
    let count = if p < 3 { rice } else { p - 3 + rice };
    if count > 22 {
        return Err("HEVC coefficient level exceeds bounded syntax".into());
    }
    let mut suffix = 0usize;
    for _ in 0..count {
        suffix = (suffix << 1) | usize::from(dec.bypass()?);
    }
    let base = if p < 3 {
        p << rice
    } else {
        ((1 << (p - 3)) + 2) << rice
    };
    i32::try_from(base + suffix).map_err(|_| "HEVC coefficient level overflow".into())
}
fn dequant(level: i32, qp: i32, log2: u8) -> R<i16> {
    let qp = qp.clamp(0, 51) as usize;
    let scale = SCALE[qp % 6];
    let value = i64::from(level)
        .checked_mul(scale)
        .and_then(|v| v.checked_mul(16))
        .and_then(|v| v.checked_shl((qp / 6) as u32))
        .ok_or("HEVC inverse quantization overflow")?;
    let shift = 8 + i32::from(log2) - 5;
    let rounded = (value + (1_i64 << (shift - 1))) >> shift;
    i16::try_from(rounded).map_err(|_| {
        format!("HEVC inverse quantized coefficient exceeds transform range: level={level} qp={qp} log2={log2} value={rounded}")
    })
}

/// Decodes and inverse-quantizes a complete 4, 8, 16, or 32 sample transform unit.
pub(super) fn decode(
    dec: &mut Decoder<'_, '_>,
    models: &mut Models,
    log2: u8,
    chroma: bool,
    qp: i32,
    mode: Scan,
    sign_data_hiding: bool,
) -> R<Vec<i16>> {
    if !(2..=5).contains(&log2) {
        return Err("HEVC transform size is unsupported".into());
    }
    let n = 1usize << log2;
    let groups = n / 4;
    let start = dec.bit_position();
    let x_prefix = prefix(dec, &mut models.last_x, log2, chroma)
        .map_err(|e| format!("HEVC coefficient last-x at bit {start}: {e}"))?;
    let after_x = dec.bit_position();
    let y_prefix = prefix(dec, &mut models.last_y, log2, chroma).map_err(|e| {
        format!(
            "HEVC coefficient last-y after x-prefix={x_prefix}, bit {after_x}, failed at bit {}: {e}",
            dec.bit_position()
        )
    })?;
    let mut last_x = coordinate(dec, x_prefix)?;
    let mut last_y = coordinate(dec, y_prefix)?;
    if matches!(mode, Scan::Vertical) {
        std::mem::swap(&mut last_x, &mut last_y);
    }
    if last_x >= n || last_y >= n {
        return Err("HEVC last significant coefficient is outside transform".into());
    }
    let cg_scan = scan(groups, mode);
    let local_scan = scan(4, mode);
    let last_cg = cg_scan
        .iter()
        .position(|&(x, y)| x == last_x / 4 && y == last_y / 4)
        .ok_or("HEVC coefficient group scan invalid")?;
    let last_local = local_scan
        .iter()
        .position(|&(x, y)| x == last_x % 4 && y == last_y % 4)
        .ok_or("HEVC coefficient scan invalid")?;
    let mut occupied = vec![false; groups * groups];
    occupied[(last_y / 4) * groups + last_x / 4] = true;
    occupied[0] = true;
    let mut output = vec![0i16; n * n];
    let mut previous_one = 1usize;
    let scan_index = match mode {
        Scan::Diagonal => 0,
        Scan::Horizontal => 1,
        Scan::Vertical => 2,
    };
    for gi in (0..=last_cg).rev() {
        let (gx, gy) = cg_scan[gi];
        let right = gx + 1 < groups && occupied[gy * groups + gx + 1];
        let below = gy + 1 < groups && occupied[(gy + 1) * groups + gx];
        let adjacent = usize::from(right) + usize::from(below);
        let prev_sig = usize::from(right) + 2 * usize::from(below);
        if gi != last_cg && gi != 0 {
            let idx = adjacent.min(1) + if chroma { 2 } else { 0 };
            occupied[gy * groups + gx] = dec
                .bin(&mut models.group[idx])
                .map_err(|e| format!("HEVC coefficient group {gi}: {e}"))?;
        }
        if !occupied[gy * groups + gx] {
            continue;
        }
        let start = if gi == last_cg { last_local } else { 15 };
        let mut positions = Vec::with_capacity(16);
        if gi == last_cg {
            positions.push(start);
        }
        for pos in (1..=start)
            .rev()
            .filter(|&pos| gi != last_cg || pos != start)
        {
            let ctx = if log2 == 2 {
                SIG_FOUR[scan_index][pos] + if chroma { 27 } else { 0 }
            } else {
                let base = if chroma {
                    27 + if log2 == 3 { 9 } else { 12 }
                } else {
                    (if gx > 0 || gy > 0 { 3 } else { 0 })
                        + (if log2 == 3 {
                            if matches!(mode, Scan::Diagonal) {
                                9
                            } else {
                                15
                            }
                        } else {
                            21
                        })
                };
                base + if prev_sig == 3 {
                    2
                } else {
                    SIG_LARGE[scan_index][prev_sig][pos]
                }
            };
            if dec.bin(&mut models.sig[ctx.min(43)]).map_err(|e| {
                format!("HEVC coefficient significant group {gi} position {pos}: {e}")
            })? {
                positions.push(pos);
            }
        }
        if gi == last_cg && start == 0 {
            // The last coefficient is already the group origin.
        } else if !positions.is_empty() || gi == 0 {
            let ctx = if gi == 0 {
                if chroma {
                    27
                } else {
                    0
                }
            } else if chroma {
                27 + if log2 == 3 { 9 } else { 12 } + 2
            } else {
                3 + if log2 == 3 {
                    if matches!(mode, Scan::Diagonal) {
                        9
                    } else {
                        15
                    }
                } else {
                    21
                } + 2
            };
            if dec
                .bin(&mut models.sig[ctx])
                .map_err(|e| format!("HEVC coefficient origin group {gi}: {e}"))?
            {
                positions.push(0);
            }
        } else {
            positions.push(0);
        }
        let mut levels = vec![1i32; positions.len()];
        let set = (if chroma || gi == 0 { 0 } else { 2 }) + usize::from(previous_one == 0);
        previous_one = 1;
        let mut first_gt = None;
        for i in 0..positions.len().min(8) {
            let ctx = set * 4 + previous_one + if chroma { 16 } else { 0 };
            if dec
                .bin(&mut models.one[ctx])
                .map_err(|e| format!("HEVC coefficient magnitude group {gi} index {i}: {e}"))?
            {
                levels[i] = 2;
                first_gt.get_or_insert(i);
                previous_one = 0;
            } else if previous_one > 0 {
                previous_one = (previous_one + 1).min(3);
            }
        }
        if let Some(i) = first_gt {
            if dec
                .bin(&mut models.two[set + if chroma { 4 } else { 0 }])
                .map_err(|e| format!("HEVC coefficient second magnitude group {gi}: {e}"))?
            {
                levels[i] = 3;
            }
        }
        let hidden = sign_data_hiding
            && positions
                .first()
                .zip(positions.last())
                .is_some_and(|(&first, &last)| first.abs_diff(last) >= 4);
        let mut signs = Vec::with_capacity(positions.len());
        for _ in 0..positions.len() - usize::from(hidden) {
            signs.push(
                dec.bypass()
                    .map_err(|e| format!("HEVC coefficient sign group {gi}: {e}"))?,
            );
        }
        if hidden {
            signs.push(false);
        }
        let mut rice = 0;
        for (i, &position) in positions.iter().enumerate() {
            let threshold = if first_gt == Some(i) {
                3
            } else if i < 8 {
                2
            } else {
                1
            };
            if levels[i] == threshold {
                levels[i] = levels[i]
                    .checked_add(remaining(dec, rice).map_err(|e| {
                        format!("HEVC coefficient remainder group {gi} index {i}: {e}")
                    })?)
                    .ok_or("HEVC coefficient level overflow")?;
            }
            if levels[i] > (3 << rice) {
                rice = (rice + 1).min(4);
            }
            let (lx, ly) = local_scan[position];
            let inferred = hidden
                && i + 1 == positions.len()
                && levels
                    .iter()
                    .try_fold(0i32, |sum, &v| sum.checked_add(v))
                    .ok_or("HEVC coefficient parity overflow")?
                    & 1
                    != 0;
            let signed = if signs[i] || inferred {
                -levels[i]
            } else {
                levels[i]
            };
            output[(gy * 4 + ly) * n + gx * 4 + lx] = dequant(signed, qp, log2).map_err(|e| format!("{e} at bit {} group {gi} coeff {i} position {position}", dec.bit_position()))?;
        }
    }
    Ok(output)
}
