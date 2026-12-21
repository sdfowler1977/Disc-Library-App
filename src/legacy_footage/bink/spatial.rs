//! Spatial reconstruction for the integer-transform Bink picture format.

#[derive(Clone)]
pub(super) struct Frame {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) planes: [Vec<u8>; 3], // Y, Cb, Cr, with 4:2:0 chroma.
}

impl Frame {
    pub(super) fn new(width: usize, height: usize) -> Result<Self, String> {
        if width == 0 || height == 0 || width & 1 != 0 || height & 1 != 0 {
            return Err("Invalid Bink picture dimensions".into());
        }
        let y = width
            .checked_mul(height)
            .ok_or("Bink picture size overflow")?;
        let c = (width / 2)
            .checked_mul(height / 2)
            .ok_or("Bink chroma size overflow")?;
        let mut planes = [Vec::new(), Vec::new(), Vec::new()];
        for (plane, len) in planes.iter_mut().zip([y, c, c]) {
            plane
                .try_reserve_exact(len)
                .map_err(|_| "Bink picture allocation failed")?;
            plane.resize(len, 0);
        }
        Ok(Self {
            width,
            height,
            planes,
        })
    }

    pub(super) fn rgb24(&self) -> Result<Vec<u8>, String> {
        crate::media_pipeline::color::yuv420p_to_rgb24(
            &self.planes[0],
            &self.planes[1],
            &self.planes[2],
            self.width,
            self.height,
        )
    }
}

fn transform_axis(samples: &mut [i32; 64], origin: usize, stride: usize, shift: u32) {
    let s = core::array::from_fn::<_, 8, _>(|i| samples[origin + i * stride]);
    let pair = s[3] + s[5];
    let diff = s[3] - s[5];
    let even_a = s[2] + (s[2] >> 2) + (s[6] >> 1);
    let even_b = (s[2] >> 1) - s[6] - (s[6] >> 2);
    let common = s[0] + s[4];
    let center = s[0] - s[4];
    let odd_a = s[1] + pair;
    let odd_b = s[1] - pair;
    let odd_c = diff + s[7];
    let odd_d = diff - s[7];
    let c = |v: i32| v - (v >> 2) - (v >> 4);
    let d = |v: i32| v + (v >> 2) - (v >> 4);
    let rotation_a = odd_b + c(odd_d);
    let rotation_b = c(odd_b) - odd_d;
    let rotation_c = d(odd_a) + (odd_c >> 2);
    let rotation_d = (odd_a >> 2) - d(odd_c);
    let values = [
        common + even_a + rotation_c,
        center + even_b + rotation_a,
        center - even_b + rotation_b,
        common - even_a + rotation_d,
        common - even_a - rotation_d,
        center - even_b - rotation_b,
        center + even_b - rotation_a,
        common + even_a - rotation_c,
    ];
    for (i, value) in values.into_iter().enumerate() {
        samples[origin + i * stride] = value >> shift;
    }
}

/// Integer inverse transform. The DC bias belongs to the caller's coefficient preparation.
pub(super) fn idct(coefficients: &[i32; 64]) -> [i32; 64] {
    let mut samples = *coefficients;
    for x in 0..8 {
        transform_axis(&mut samples, x, 8, 0);
    }
    for y in 0..8 {
        transform_axis(&mut samples, y * 8, 1, 6);
    }
    samples
}

pub(super) fn put_block(
    frame: &mut Frame,
    component: usize,
    x: usize,
    y: usize,
    coefficients: &[i32; 64],
    add: bool,
) -> Result<(), String> {
    let (width, height) = if component == 0 {
        (frame.width, frame.height)
    } else if component < 3 {
        (frame.width / 2, frame.height / 2)
    } else {
        return Err("Invalid Bink component".into());
    };
    let block = idct(coefficients);
    let plane = &mut frame.planes[component];
    for row in 0..8 {
        if y + row >= height {
            break;
        }
        for col in 0..8 {
            if x + col >= width {
                break;
            }
            let at = (y + row) * width + x + col;
            let base = if add { i32::from(plane[at]) } else { 0 };
            plane[at] = (base + block[col * 8 + row]).clamp(0, 255) as u8;
        }
    }
    Ok(())
}

fn reference_sample(source: &[u8], width: usize, height: usize, x: i64, y: i64) -> i32 {
    let column = x.clamp(0, width as i64 - 1) as usize;
    let row = y.clamp(0, height as i64 - 1) as usize;
    i32::from(source[row * width + column])
}

fn luma_half(source: &[u8], width: usize, height: usize, x: i64, y: i64, vertical: bool) -> i32 {
    let tap = |offset: i64| {
        let (px, py) = if vertical {
            (x, y + offset)
        } else {
            (x + offset, y)
        };
        reference_sample(source, width, height, px, py)
    };
    (((tap(0) + tap(1)) * 19 >> 1) - (tap(-1) + tap(2)) * 2 + ((tap(-2) + tap(3)) >> 1) + 8) >> 4
}

fn chroma_fraction(a: i32, b: i32, part: i64) -> i32 {
    match part {
        0 => a,
        1 => (6 * a + 2 * b + 4) >> 3,
        2 => (a + b + 1) >> 1,
        _ => (2 * a + 6 * b + 4) >> 3,
    }
}

/// Copies a reference rectangle at half-pixel luma and quarter-pixel chroma
/// precision using the format's separable reconstruction filters.
pub(super) fn motion_copy(
    frame: &mut Frame,
    previous: &Frame,
    component: usize,
    x: usize,
    y: usize,
    side: usize,
    mv_x: i32,
    mv_y: i32,
) -> Result<(), String> {
    if frame.width != previous.width || frame.height != previous.height || component >= 3 {
        return Err("Bink reference geometry differs".into());
    }
    let scale = if component == 0 { 1 } else { 2 };
    let width = frame.width / scale;
    let height = frame.height / scale;
    let plane = &mut frame.planes[component];
    let source = &previous.planes[component];
    for row in 0..side.min(height.saturating_sub(y)) {
        for col in 0..side.min(width.saturating_sub(x)) {
            let fx = (x + col) as i64 * (2 * scale) as i64 + i64::from(mv_x);
            let fy = (y + row) as i64 * (2 * scale) as i64 + i64::from(mv_y);
            let unit = (2 * scale) as i64;
            let ix = fx.div_euclid(unit);
            let iy = fy.div_euclid(unit);
            let value = if component == 0 {
                let half_x = fx.rem_euclid(2) != 0;
                let half_y = fy.rem_euclid(2) != 0;
                if half_x && half_y {
                    let mut intermediate = [0u8; 6];
                    for (tap_index, entry) in intermediate.iter_mut().enumerate() {
                        *entry =
                            luma_half(source, width, height, ix, iy + tap_index as i64 - 2, false)
                                .clamp(0, 255) as u8;
                    }
                    (((i32::from(intermediate[2]) + i32::from(intermediate[3])) * 19 >> 1)
                        - (i32::from(intermediate[1]) + i32::from(intermediate[4])) * 2
                        + ((i32::from(intermediate[0]) + i32::from(intermediate[5])) >> 1)
                        + 8)
                        >> 4
                } else if half_x {
                    luma_half(source, width, height, ix, iy, false)
                } else if half_y {
                    luma_half(source, width, height, ix, iy, true)
                } else {
                    reference_sample(source, width, height, ix, iy)
                }
            } else {
                let horizontal = |source_y: i64| {
                    chroma_fraction(
                        reference_sample(source, width, height, ix, source_y),
                        reference_sample(source, width, height, ix + 1, source_y),
                        fx.rem_euclid(4),
                    )
                };
                chroma_fraction(horizontal(iy), horizontal(iy + 1), fy.rem_euclid(4))
            };
            plane[(y + row) * width + x + col] = value.clamp(0, 255) as u8;
        }
    }
    Ok(())
}

pub(super) fn dequantize(
    levels: &[i32; 64],
    matrix: &[u16; 64],
    quant: u8,
) -> Result<[i32; 64], String> {
    if quant > 63 {
        return Err("Bink quantizer out of range".into());
    }
    let mut output = [0; 64];
    for index in 1..64 {
        let scaled = i64::from(levels[index]) * i64::from(matrix[index]);
        let shifted = scaled
            .checked_mul(1i64 << (quant >> 2))
            .ok_or("Bink dequantization overflow")?;
        output[index] =
            i32::try_from((shifted + 64) >> 7).map_err(|_| "Bink coefficient out of range")?;
    }
    Ok(output)
}

pub(super) fn median_predict(a: i32, b: i32, c: i32) -> i32 {
    a.min(b).max(a.max(b).min(c))
}

pub(super) fn gradient_predict(left: i32, top: i32, top_left: i32) -> i32 {
    let gradient = i64::from(left) + i64::from(top) - i64::from(top_left);
    gradient.clamp(
        i64::from(left.min(top).min(top_left)),
        i64::from(left.max(top).max(top_left)),
    ) as i32
}

/// Alternating diagonal walk of an 8-by-8 coefficient grid.
pub(super) fn coefficient_scan() -> [usize; 64] {
    let mut order = [0; 64];
    let mut next = 0;
    for diagonal in 0..=14usize {
        let low = diagonal.saturating_sub(7);
        let high = diagonal.min(7);
        if diagonal & 1 == 0 {
            for x in (low..=high).rev() {
                order[next] = (diagonal - x) * 8 + x;
                next += 1;
            }
        } else {
            for x in low..=high {
                order[next] = (diagonal - x) * 8 + x;
                next += 1;
            }
        }
    }
    order
}

/// DC quantization grows by one octave per four indices.
pub(super) fn dc_pattern(quant: u8) -> Result<i32, String> {
    if quant > 36 {
        return Err("Bink DC quantizer out of range".into());
    }
    let scaled = 1024.0_f64 * 2.0_f64.powf(f64::from(quant) / 4.0);
    Ok(scaled.round() as i32)
}

/// The wire order groups the 16 luma DCs as four adjacent 2-by-2 squares.
pub(super) fn luma_dc_position(index: usize) -> Result<(usize, usize), String> {
    if index >= 16 {
        return Err("Bink luma DC index out of range".into());
    }
    let group_x = (index / 4) & 1;
    let group_y = (index / 4) >> 1;
    Ok((group_x * 2 + (index & 1), group_y * 2 + ((index >> 1) & 1)))
}

fn pair_predict(a: i32, b: i32) -> i32 {
    (2_i64 * i64::from(a) - i64::from(b)).clamp(i64::from(a.min(b)), i64::from(a.max(b))) as i32
}

/// Reconstruct one macroblock's DC field in its coded 2-by-2-group order.
/// Neighbour fields are from the same component and slice; `None` marks the
/// first row or column. The caller supplies already scaled DC differences.
pub(super) fn predict_dc(
    differences: &[i32; 16],
    top: Option<&[i32; 16]>,
    top_left: Option<&[i32; 16]>,
    left: Option<&[i32; 16]>,
    luma: bool,
    intra: bool,
) -> [i32; 16] {
    let mut dc = [0i32; 16];
    let base = if intra { 1024 } else { 0 };
    let limit = if intra { 0..=2047 } else { -1023..=1023 };
    let count = if luma { 16 } else { 4 };
    for i in 0..count {
        let predictor = if luma {
            match i {
                0 => match (top, left, top_left) {
                    (Some(t), Some(l), Some(tl)) => gradient_predict(l[5], t[10], tl[15]),
                    (Some(t), _, _) => pair_predict(t[10], t[11]),
                    (_, Some(l), _) => pair_predict(l[5], l[7]),
                    _ => base,
                },
                1 if top.is_some() => gradient_predict(dc[0], top.unwrap()[11], top.unwrap()[10]),
                1 => dc[0],
                2 if left.is_some() => gradient_predict(left.unwrap()[7], dc[0], left.unwrap()[5]),
                2 => pair_predict(dc[0], dc[1]),
                3 => gradient_predict(dc[2], dc[1], dc[0]),
                4 if top.is_some() => gradient_predict(dc[1], top.unwrap()[14], top.unwrap()[11]),
                4 => pair_predict(dc[1], dc[3]),
                5 if top.is_some() => gradient_predict(dc[4], top.unwrap()[15], top.unwrap()[14]),
                5 => dc[4],
                6 => gradient_predict(dc[3], dc[4], dc[1]),
                7 => gradient_predict(dc[6], dc[5], dc[4]),
                8 if left.is_some() => gradient_predict(left.unwrap()[13], dc[2], left.unwrap()[7]),
                8 => pair_predict(dc[2], dc[3]),
                9 => gradient_predict(dc[8], dc[3], dc[2]),
                10 if left.is_some() => {
                    gradient_predict(left.unwrap()[15], dc[8], left.unwrap()[13])
                }
                10 => pair_predict(dc[8], dc[9]),
                11 => gradient_predict(dc[10], dc[9], dc[8]),
                12 => gradient_predict(dc[9], dc[6], dc[3]),
                13 => gradient_predict(dc[12], dc[7], dc[6]),
                14 => gradient_predict(dc[11], dc[12], dc[9]),
                _ => gradient_predict(dc[14], dc[13], dc[12]),
            }
        } else {
            match i {
                0 => match (top, left, top_left) {
                    (Some(t), Some(l), Some(tl)) => gradient_predict(l[1], t[2], tl[3]),
                    (Some(t), _, _) => pair_predict(t[2], t[3]),
                    (_, Some(l), _) => pair_predict(l[1], l[3]),
                    _ => base,
                },
                1 if top.is_some() => gradient_predict(dc[0], top.unwrap()[3], top.unwrap()[2]),
                1 => dc[0],
                2 if left.is_some() => gradient_predict(left.unwrap()[3], dc[0], left.unwrap()[1]),
                2 => pair_predict(dc[0], dc[1]),
                _ => gradient_predict(dc[2], dc[1], dc[0]),
            }
        };
        dc[i] = (i64::from(predictor) + i64::from(differences[i]))
            .clamp(i64::from(*limit.start()), i64::from(*limit.end())) as i32;
    }
    dc
}

#[derive(Clone, Copy, Debug)]
pub(super) enum MatrixKind {
    LumaIntra,
    ChromaIntra,
    LumaInter,
    ChromaInter,
}

/// The baseline frequency weights are recorded as a spatial grid. Symmetric
/// planes use only one triangle. The quantizer adds a quarter-octave step.
pub(super) fn quant_matrix(kind: MatrixKind, quant: u8) -> Result<[u16; 64], String> {
    if quant > 36 {
        return Err("Bink AC quantizer out of range".into());
    }
    const LUMA_GRID: [[u16; 8]; 8] = [
        [1024, 1432, 1506, 1181, 1843, 2025, 5271, 8592],
        [1313, 1669, 1630, 1672, 2625, 3442, 8023, 12794],
        [1076, 1755, 1808, 1950, 3980, 4875, 8813, 11909],
        [1350, 1868, 2127, 2016, 4725, 4450, 7712, 9637],
        [2458, 3103, 4303, 4303, 6963, 6835, 11079, 13365],
        [3375, 5704, 5052, 6049, 9198, 7232, 10725, 9834],
        [5486, 7521, 7797, 7091, 11079, 10016, 13559, 12912],
        [7279, 7649, 7020, 6097, 9189, 9047, 12661, 13768],
    ];
    const CHROMA_TRIANGLE: [[u16; 8]; 8] = [
        [1024, 1193, 1434, 2203, 5632, 4641, 5916, 6563],
        [0, 1622, 1811, 3606, 6563, 5408, 6894, 7649],
        [0, 0, 3515, 4875, 5916, 4875, 6215, 6894],
        [0, 0, 0, 3824, 4641, 3824, 4875, 5408],
        [0, 0, 0, 0, 5632, 4641, 5916, 6563],
        [0, 0, 0, 0, 0, 3824, 4875, 5408],
        [0, 0, 0, 0, 0, 0, 6215, 6894],
        [0, 0, 0, 0, 0, 0, 0, 7649],
    ];
    const INTER_TRIANGLE: [[u16; 8]; 8] = [
        [1024, 1193, 1076, 844, 1052, 914, 1225, 1492],
        [0, 1391, 1254, 983, 1227, 1065, 1463, 1816],
        [0, 0, 1161, 936, 1195, 1034, 1444, 1741],
        [0, 0, 0, 811, 1055, 927, 1305, 1584],
        [0, 0, 0, 0, 1451, 1336, 1912, 2354],
        [0, 0, 0, 0, 0, 1313, 1945, 2486],
        [0, 0, 0, 0, 0, 0, 3044, 4039],
        [0, 0, 0, 0, 0, 0, 0, 5679],
    ];
    let mut matrix = [0u16; 64];
    let step = 2.0_f64.powf(f64::from(quant & 3) / 4.0);
    for y in 0..8 {
        for x in 0..8 {
            let base = match kind {
                MatrixKind::LumaIntra => LUMA_GRID[y][x],
                MatrixKind::ChromaIntra => CHROMA_TRIANGLE[y.min(x)][y.max(x)],
                MatrixKind::LumaInter | MatrixKind::ChromaInter => {
                    INTER_TRIANGLE[y.min(x)][y.max(x)]
                }
            };
            let index = y * 8 + x;
            let mut weight = (f64::from(base) * step).round() as i32;
            // The underlying baseline has subinteger precision. Preserve its
            // rounding at the quarter-octave steps with sparse corrections.
            if matches!(kind, MatrixKind::LumaIntra) {
                match quant & 3 {
                    1 => {
                        if matches!(
                            index,
                            3 | 21 | 22 | 24 | 25 | 26 | 27 | 35 | 36 | 38 | 46 | 52 | 54 | 56
                        ) {
                            weight += 1;
                        }
                        if matches!(index, 16 | 47 | 55 | 59 | 60 | 62) {
                            weight -= 1;
                        }
                    }
                    2 => {
                        if matches!(index, 3 | 4 | 12 | 15 | 22 | 27 | 28 | 35 | 46 | 49) {
                            weight += 1;
                        }
                        if matches!(
                            index,
                            8 | 11 | 13 | 16 | 20 | 23 | 41 | 44 | 45 | 50 | 55 | 58 | 63
                        ) {
                            weight -= 1;
                        }
                    }
                    3 => {
                        if matches!(
                            index,
                            3 | 19 | 24 | 26 | 27 | 28 | 35 | 36 | 39 | 40 | 42 | 43 | 46 | 54
                        ) {
                            weight += 1;
                        }
                        if matches!(
                            index,
                            6 | 11 | 13 | 16 | 17 | 20 | 30 | 32 | 33 | 34 | 41 | 45 | 47 | 50
                        ) {
                            weight -= 1;
                        }
                    }
                    _ => {}
                }
            } else if matches!(kind, MatrixKind::ChromaIntra) {
                let cell = y.min(x) * 8 + y.max(x);
                match quant & 3 {
                    1 => {
                        if matches!(cell, 2 | 13 | 14 | 19 | 21 | 23 | 30 | 31 | 46 | 47 | 55) {
                            weight += 1;
                        }
                        if matches!(cell, 10 | 22) {
                            weight -= 1;
                        }
                    }
                    2 => {
                        if matches!(cell, 1 | 6 | 7 | 12 | 13 | 20 | 31 | 38 | 39 | 47) {
                            weight += 1;
                        }
                        if cell == 11 {
                            weight -= 1;
                        }
                    }
                    3 => {
                        if matches!(
                            cell,
                            1 | 3 | 6 | 9 | 13 | 14 | 20 | 23 | 27 | 29 | 31 | 38 | 45 | 47 | 55
                        ) {
                            weight += 1;
                        }
                        if matches!(cell, 10 | 11) {
                            weight -= 1;
                        }
                    }
                    _ => {}
                }
            } else {
                let cell = y.min(x) * 8 + y.max(x);
                match quant & 3 {
                    1 => {
                        if matches!(cell, 4 | 27 | 29 | 45) {
                            weight += 1;
                        }
                        if matches!(cell, 2 | 3 | 14 | 15 | 28 | 36 | 63) {
                            weight -= 1;
                        }
                    }
                    2 => {
                        if matches!(cell, 1 | 11 | 13 | 31 | 54) {
                            weight += 1;
                        }
                        if matches!(cell, 2 | 3 | 14 | 19 | 30 | 39 | 47) {
                            weight -= 1;
                        }
                    }
                    3 => {
                        if matches!(cell, 1 | 4 | 11 | 13 | 45 | 54) {
                            weight += 1;
                        }
                        if matches!(cell, 2 | 10 | 12 | 22 | 39 | 63) {
                            weight -= 1;
                        }
                    }
                    _ => {}
                }
            }
            matrix[index] = weight as u16;
        }
    }
    Ok(matrix)
}

/// Predict the four 16-by-16 luma motion vectors from their causal neighbours.
/// The first row and column of each slice have no corresponding external
/// predictor. `single` indicates the bitstream coded only one shared vector.
pub(super) fn predict_mv(
    differences: [[i32; 2]; 4],
    single: bool,
    top: Option<&[[i32; 2]; 4]>,
    top_left: Option<&[[i32; 2]; 4]>,
    left: Option<&[[i32; 2]; 4]>,
) -> Result<[[i32; 2]; 4], String> {
    let mut vectors = [[0i32; 2]; 4];
    for axis in 0..2 {
        let add = |index: usize, predictor: i32| {
            differences[index][axis]
                .checked_add(predictor)
                .ok_or_else(|| "Bink motion vector overflows".to_string())
        };
        if single {
            let predictor = match (top, left, top_left) {
                (None, None, _) => 0,
                (None, Some(l), _) => median_predict(l[0][axis], l[1][axis], l[3][axis]),
                (Some(t), None, _) => median_predict(t[0][axis], t[2][axis], t[3][axis]),
                (Some(t), Some(l), Some(tl)) => median_predict(tl[3][axis], t[2][axis], l[1][axis]),
                (Some(t), Some(_), None) => median_predict(t[0][axis], t[2][axis], t[3][axis]),
            };
            let value = add(0, predictor)?;
            for vector in &mut vectors {
                vector[axis] = value;
            }
            continue;
        }
        if let Some(t) = top {
            if let Some(l) = left {
                let tl = top_left.ok_or("Bink motion top-left neighbour is absent")?;
                vectors[0][axis] = add(0, median_predict(t[2][axis], tl[3][axis], l[1][axis]))?;
                vectors[1][axis] =
                    add(1, median_predict(t[2][axis], t[3][axis], vectors[0][axis]))?;
                vectors[2][axis] =
                    add(2, median_predict(l[1][axis], l[3][axis], vectors[0][axis]))?;
            } else {
                vectors[0][axis] = add(0, median_predict(t[0][axis], t[2][axis], t[3][axis]))?;
                vectors[1][axis] =
                    add(1, median_predict(t[2][axis], t[3][axis], vectors[0][axis]))?;
                vectors[2][axis] = add(
                    2,
                    median_predict(t[2][axis], vectors[0][axis], vectors[1][axis]),
                )?;
            }
        } else if let Some(l) = left {
            vectors[0][axis] = add(0, median_predict(l[0][axis], l[1][axis], l[3][axis]))?;
            vectors[2][axis] = add(2, median_predict(l[1][axis], l[3][axis], vectors[0][axis]))?;
            vectors[1][axis] = add(
                1,
                median_predict(l[1][axis], vectors[0][axis], vectors[2][axis]),
            )?;
        } else {
            vectors[0][axis] = differences[0][axis];
            vectors[1][axis] = add(1, vectors[0][axis])?;
            vectors[2][axis] = add(2, vectors[0][axis])?;
        }
        vectors[3][axis] = add(
            3,
            median_predict(vectors[0][axis], vectors[1][axis], vectors[2][axis]),
        )?;
    }
    Ok(vectors)
}
