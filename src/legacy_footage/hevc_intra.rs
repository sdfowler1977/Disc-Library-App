//! Integer intra reconstruction for 8-bit luma planes.

const ANGLE: [i32; 33] = [
    32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17, -13, -9,
    -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
];

/// Writes one intra predicted block into a reconstructed, raster-order plane.
/// Neighbor samples must have been reconstructed before this call.
pub(super) fn predict(
    dst: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    size: usize,
    mode: u8,
    luma: bool,
) -> Result<(), String> {
    predict_in_tree(
        dst,
        stride,
        x,
        y,
        size,
        mode,
        luma,
        if luma { 16 } else { 8 },
    )
}

pub(super) fn predict_in_tree(
    dst: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    size: usize,
    mode: u8,
    luma: bool,
    ctu_size: usize,
) -> Result<(), String> {
    predict_core(dst, stride, x, y, size, mode, luma, ctu_size, None)
}

pub(super) fn predict_with_availability(
    dst: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    size: usize,
    mode: u8,
    luma: bool,
    top_reach: usize,
    left_reach: usize,
) -> Result<(), String> {
    predict_core(
        dst,
        stride,
        x,
        y,
        size,
        mode,
        luma,
        size * 2,
        Some((top_reach, left_reach)),
    )
}

fn predict_core(
    dst: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    size: usize,
    mode: u8,
    luma: bool,
    ctu_size: usize,
    availability: Option<(usize, usize)>,
) -> Result<(), String> {
    if !matches!(size, 4 | 8 | 16 | 32)
        || mode > 34
        || stride == 0
        || ctu_size == 0
        || dst.len() % stride != 0
    {
        return Err("invalid HEVC intra plane, block size, or mode".into());
    }
    let height = dst.len() / stride;
    if x.checked_add(size).is_none_or(|end| end > stride)
        || y.checked_add(size).is_none_or(|end| end > height)
    {
        return Err("HEVC intra block exceeds reconstructed plane".into());
    }
    let mut top = [128u8; 65];
    let mut left = [128u8; 65];
    let have_top = y != 0 && availability.is_none_or(|(top, _)| top != 0);
    let have_left = x != 0 && availability.is_none_or(|(_, left)| left != 0);
    if have_top {
        for i in 1..=2 * size {
            let reach =
                if size < (if luma { 16 } else { 8 }) && y % (size * 2) != 0 && x % (size * 2) != 0
                {
                    size
                } else {
                    2 * size
                };
            let reach = if y % ctu_size != 0 {
                reach.min(ctu_size - x % ctu_size)
            } else {
                reach
            };
            let reach = availability.map_or(reach, |(top, _)| top.min(2 * size));
            top[i] = dst[(y - 1) * stride + (x + i.min(reach) - 1).min(stride - 1)];
        }
    }
    if have_left {
        for i in 1..=2 * size {
            let tree = if luma { 16 } else { 8 };
            let reach = if x % tree == 0 && y % tree == 0 && size < tree {
                size * 2
            } else {
                size
            }
            .min(height - y);
            let reach = availability.map_or(reach, |(_, left)| left.min(2 * size));
            left[i] = dst[(y + i.min(reach) - 1) * stride + x - 1];
        }
    }
    let corner = match (have_top, have_left) {
        (true, true) => dst[(y - 1) * stride + x - 1],
        (true, false) => top[1],
        (false, true) => left[1],
        (false, false) => 128,
    };
    top[0] = corner;
    left[0] = corner;
    if !have_top && have_left {
        top.fill(left[1]);
    } else if !have_left && have_top {
        left.fill(top[1]);
    }
    let log_size = size.trailing_zeros();
    let distance = mode.abs_diff(10).min(mode.abs_diff(26));
    let threshold = match size {
        8 => 7,
        16 => 1,
        32 => 0,
        _ => 10,
    };
    if luma && mode != 1 && distance > threshold {
        let corner =
            ((u16::from(left[1]) + 2 * u16::from(top[0]) + u16::from(top[1]) + 2) >> 2) as u8;
        for line in [&mut left, &mut top] {
            let original = *line;
            line[0] = corner;
            for i in 1..2 * size {
                line[i] = ((u16::from(original[i - 1])
                    + 2 * u16::from(original[i])
                    + u16::from(original[i + 1])
                    + 2)
                    >> 2) as u8;
            }
        }
    }
    match mode {
        0 => {
            for row in 0..size {
                for col in 0..size {
                    let value = ((size - 1 - col) as u32 * u32::from(left[row + 1])
                        + (col + 1) as u32 * u32::from(top[size + 1])
                        + (size - 1 - row) as u32 * u32::from(top[col + 1])
                        + (row + 1) as u32 * u32::from(left[size + 1])
                        + size as u32)
                        >> (log_size + 1);
                    dst[(y + row) * stride + x + col] = value as u8;
                }
            }
        }
        1 => {
            let sum: u32 = (1..=size)
                .map(|i| u32::from(top[i]) + u32::from(left[i]))
                .sum();
            let dc = ((sum + size as u32) >> (log_size + 1)) as u8;
            for row in 0..size {
                dst[(y + row) * stride + x..(y + row) * stride + x + size].fill(dc);
            }
            if luma && size < 32 {
                dst[y * stride + x] =
                    ((u32::from(top[1]) + 2 * u32::from(dc) + u32::from(left[1]) + 2) >> 2) as u8;
                for i in 1..size {
                    dst[y * stride + x + i] =
                        ((u16::from(top[i + 1]) + 3 * u16::from(dc) + 2) >> 2) as u8;
                    dst[(y + i) * stride + x] =
                        ((u16::from(left[i + 1]) + 3 * u16::from(dc) + 2) >> 2) as u8;
                }
            }
        }
        _ => {
            let vertical = mode >= 18;
            let angle = ANGLE[usize::from(mode - 2)];
            let (main, side) = if vertical {
                (&top, &left)
            } else {
                (&left, &top)
            };
            let origin = size as isize;
            let mut reference = [128u8; 129];
            for i in 0..=2 * size {
                reference[size + i] = main[i];
            }
            if angle < 0 {
                let inverse = match -angle {
                    2 => 4096,
                    5 => 1638,
                    9 => 910,
                    13 => 630,
                    17 => 482,
                    21 => 390,
                    26 => 315,
                    32 => 256,
                    _ => return Err("invalid HEVC angular direction".into()),
                };
                for distance in 1..=size {
                    let index = ((distance as i32 * inverse + 128) >> 8) as usize;
                    reference[size - distance] = side[index.min(2 * size)];
                }
            }
            for row in 0..size {
                let delta = (row as i32 + 1) * angle;
                let base = delta >> 5;
                let fraction = delta & 31;
                for col in 0..size {
                    let at = (origin + col as isize + base as isize + 1) as usize;
                    let a = i32::from(reference[at]);
                    let value = if fraction == 0 {
                        a
                    } else {
                        let b = i32::from(reference[at + 1]);
                        ((32 - fraction) * a + fraction * b + 16) >> 5
                    };
                    let (px, py) = if vertical {
                        (x + col, y + row)
                    } else {
                        (x + row, y + col)
                    };
                    let adjusted = if luma && size < 32 && angle == 0 && col == 0 {
                        value + ((i32::from(side[row + 1]) - i32::from(side[0])) >> 1)
                    } else {
                        value
                    };
                    dst[py * stride + px] = adjusted.clamp(0, 255) as u8;
                }
            }
        }
    }
    Ok(())
}

const DCT4: [[i32; 4]; 4] = [
    [64, 64, 64, 64],
    [83, 36, -36, -83],
    [64, -64, -64, 64],
    [36, -83, 83, -36],
];
pub(super) fn inverse_transform_dct_4x4(coeff: &[i16; 16]) -> [i16; 16] {
    inverse(coeff, &DCT4)
}

const DST4: [[i32; 4]; 4] = [
    [29, 55, 74, 84],
    [74, 74, 0, -74],
    [84, -29, -74, 55],
    [55, -84, 74, -29],
];

pub(super) fn inverse_transform_dst_4x4(coeff: &[i16; 16]) -> [i16; 16] {
    inverse(coeff, &DST4)
}

const DCT8: [[i32; 8]; 8] = [
    [64, 64, 64, 64, 64, 64, 64, 64],
    [89, 75, 50, 18, -18, -50, -75, -89],
    [83, 36, -36, -83, -83, -36, 36, 83],
    [75, -18, -89, -50, 50, 89, 18, -75],
    [64, -64, -64, 64, 64, -64, -64, 64],
    [50, -89, 18, 75, -75, -18, 89, -50],
    [36, -83, 83, -36, -36, 83, -83, 36],
    [18, -50, 75, -89, 89, -75, 50, -18],
];
const DCT16: [[i32; 16]; 16] = [
    [
        64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
    ],
    [
        90, 87, 80, 70, 57, 43, 25, 9, -9, -25, -43, -57, -70, -80, -87, -90,
    ],
    [
        89, 75, 50, 18, -18, -50, -75, -89, -89, -75, -50, -18, 18, 50, 75, 89,
    ],
    [
        87, 57, 9, -43, -80, -90, -70, -25, 25, 70, 90, 80, 43, -9, -57, -87,
    ],
    [
        83, 36, -36, -83, -83, -36, 36, 83, 83, 36, -36, -83, -83, -36, 36, 83,
    ],
    [
        80, 9, -70, -87, -25, 57, 90, 43, -43, -90, -57, 25, 87, 70, -9, -80,
    ],
    [
        75, -18, -89, -50, 50, 89, 18, -75, -75, 18, 89, 50, -50, -89, -18, 75,
    ],
    [
        70, -43, -87, 9, 90, 25, -80, -57, 57, 80, -25, -90, -9, 87, 43, -70,
    ],
    [
        64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64,
    ],
    [
        57, -80, -25, 90, -9, -87, 43, 70, -70, -43, 87, 9, -90, 25, 80, -57,
    ],
    [
        50, -89, 18, 75, -75, -18, 89, -50, -50, 89, -18, -75, 75, 18, -89, 50,
    ],
    [
        43, -90, 57, 25, -87, 70, 9, -80, 80, -9, -70, 87, -25, -57, 90, -43,
    ],
    [
        36, -83, 83, -36, -36, 83, -83, 36, 36, -83, 83, -36, -36, 83, -83, 36,
    ],
    [
        25, -70, 90, -80, 43, 9, -57, 87, -87, 57, -9, -43, 80, -90, 70, -25,
    ],
    [
        18, -50, 75, -89, 89, -75, 50, -18, -18, 50, -75, 89, -89, 75, -50, 18,
    ],
    [
        9, -25, 43, -57, 70, -80, 87, -90, 90, -87, 80, -70, 57, -43, 25, -9,
    ],
];

// The odd-frequency rows of the normative 32-point integer cosine matrix
// share these magnitudes. Even rows reuse the 16-point matrix exactly.
const DCT32_ODD: [i32; 16] = [
    90, 90, 88, 85, 82, 78, 73, 67, 61, 54, 46, 38, 31, 22, 13, 4,
];

const fn dct32() -> [[i32; 32]; 32] {
    let mut matrix = [[0i32; 32]; 32];
    let mut row = 0;
    while row < 32 {
        let mut column = 0;
        while column < 32 {
            matrix[row][column] = if row % 2 == 0 {
                let value = DCT16[row / 2][column % 16];
                if column >= 16 && (row / 2) % 2 == 1 {
                    -value
                } else {
                    value
                }
            } else {
                let phase = ((2 * column + 1) * row) % 128;
                let phase = if phase > 64 { 128 - phase } else { phase };
                if phase > 32 {
                    -DCT32_ODD[(63 - phase) / 2]
                } else {
                    DCT32_ODD[(phase - 1) / 2]
                }
            };
            column += 1;
        }
        row += 1;
    }
    matrix
}

const DCT32: [[i32; 32]; 32] = dct32();

fn inverse<const N: usize, const COUNT: usize>(
    coeff: &[i16; COUNT],
    matrix: &[[i32; N]; N],
) -> [i16; COUNT] {
    let mut intermediate = [0i64; COUNT];
    let mut result = [0i16; COUNT];
    for row in 0..N {
        for col in 0..N {
            let sum: i64 = (0..N)
                .map(|k| i64::from(matrix[k][row]) * i64::from(coeff[k * N + col]))
                .sum();
            intermediate[row * N + col] = ((sum + 64) >> 7).clamp(i16::MIN as i64, i16::MAX as i64);
        }
    }
    for row in 0..N {
        for col in 0..N {
            let sum: i64 = (0..N)
                .map(|k| i64::from(matrix[k][col]) * intermediate[row * N + k])
                .sum();
            result[row * N + col] =
                ((sum + 2048) >> 12).clamp(i16::MIN as i64, i16::MAX as i64) as i16;
        }
    }
    result
}

/// Inverse 8 by 8 discrete cosine transform for dequantized coefficients.
pub(super) fn inverse_transform_8x8(coeff: &[i16; 64]) -> [i16; 64] {
    inverse(coeff, &DCT8)
}

/// Inverse 16 by 16 discrete cosine transform for dequantized coefficients.
pub(super) fn inverse_transform_16x16(coeff: &[i16; 256]) -> [i16; 256] {
    inverse(coeff, &DCT16)
}

/// Inverse 32 by 32 integer cosine transform for dequantized coefficients.
pub(super) fn inverse_transform_32x32(coeff: &[i16; 1024]) -> [i16; 1024] {
    inverse(coeff, &DCT32)
}
