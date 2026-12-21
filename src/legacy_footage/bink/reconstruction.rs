//! Reconstruction of the picture slices from their coded macroblocks.

use super::entropy::{BlockType, EntropyReader};
use super::motion;
use super::spatial::{self, Frame, MatrixKind};

#[derive(Clone, Default)]
struct Macroblock {
    intra_quant: i32,
    inter_quant: i32,
    dc: [[i32; 16]; 3],
    vectors: [(i32, i32); 4],
    intra: bool,
}

fn averaged_dc(frame: &Frame, plane: usize, x: usize, y: usize) -> i32 {
    let scale = if plane == 0 { 1 } else { 2 };
    let width = frame.width / scale;
    let height = frame.height / scale;
    let mut sum = 0i32;
    for column in 0..8 {
        let pixel = |line: usize| -> i32 {
            let px = (x + column).min(width - 1);
            let py = (y + line).min(height - 1);
            i32::from(frame.planes[plane][py * width + px])
        };
        let pair = |a: i32, b: i32| (a + b + 1) >> 1;
        let first = pair(pixel(0), pixel(1));
        let second = pair(pixel(2), pixel(3));
        let third = pair(pixel(4), pixel(5));
        let fourth = pair(pixel(6), pixel(7));
        sum += pair(pair(first, second), pair(third, fourth));
    }
    sum
}

fn refresh_neighbor_dc(
    frame: &Frame,
    mb: &mut Macroblock,
    column: usize,
    row: usize,
) -> Result<(), String> {
    if mb.intra {
        return Ok(());
    }
    for plane in 0..3 {
        let luma = plane == 0;
        let scale = if luma { 1 } else { 2 };
        let count = if luma { 16 } else { 4 };
        for index in 0..count {
            let (bx, by) = if luma {
                spatial::luma_dc_position(index)?
            } else {
                (index & 1, index >> 1)
            };
            mb.dc[plane][index] = averaged_dc(
                frame,
                plane,
                column * 32 / scale + bx * 8,
                row * 32 / scale + by * 8,
            );
        }
    }
    Ok(())
}

fn quant_predict(
    top_left: Option<i32>,
    top: Option<i32>,
    left: Option<i32>,
    delta: i32,
    x: usize,
    y: usize,
) -> Result<i32, String> {
    let base = match (top_left, top, left) {
        (Some(c), Some(a), Some(b)) => spatial::median_predict(a, b, c),
        (_, Some(a), _) => a,
        (_, _, Some(a)) => a,
        _ => 16,
    };
    let value = base.checked_add(delta).ok_or("Bink quantizer overflow")?;
    if !(0..=36).contains(&value) {
        return Err(format!("Bink quantizer {value} is outside its coded range at macroblock ({x}, {y}) (predictor {base}, delta {delta})"));
    }
    Ok(value)
}

fn component(
    reader: &mut EntropyReader<'_>,
    frame: &mut Frame,
    state: &mut Macroblock,
    top: Option<&Macroblock>,
    top_left: Option<&Macroblock>,
    left: Option<&Macroblock>,
    x: usize,
    y: usize,
    plane: usize,
    previous_cbp: &mut u32,
    quant: u8,
    intra: bool,
    scan: &[usize; 64],
    frame_flags: u32,
) -> Result<(), String> {
    let luma = plane == 0;
    let cbp = if luma {
        reader.luma_cbp(*previous_cbp, frame_flags)?
    } else {
        reader.chroma_cbp(*previous_cbp)?
    };
    *previous_cbp = cbp;
    let count = if luma { 16 } else { 4 };
    let deltas = reader.dc_deltas(count)?;
    let pattern = i64::from(spatial::dc_pattern(quant.max(8))?);
    let mut differences = [0i32; 16];
    for index in 0..count {
        differences[index] = i32::try_from((i64::from(deltas[index]) * pattern + 511) >> 10)
            .map_err(|_| "Bink DC difference overflows")?;
    }
    state.dc[plane] = spatial::predict_dc(
        &differences,
        top.map(|mb| &mb.dc[plane]),
        top_left.map(|mb| &mb.dc[plane]),
        left.map(|mb| &mb.dc[plane]),
        luma,
        intra,
    );
    let kind = match (luma, intra) {
        (true, true) => MatrixKind::LumaIntra,
        (false, true) => MatrixKind::ChromaIntra,
        (true, false) => MatrixKind::LumaInter,
        (false, false) => MatrixKind::ChromaInter,
    };
    let matrix = if cbp & if luma { 0xffff } else { 0xf } != 0 {
        Some(spatial::quant_matrix(kind, quant)?)
    } else {
        None
    };
    let groups = if luma { 4 } else { 1 };
    for group in 0..groups {
        let coded = (cbp >> (group * 4)) & 15;
        let alternate = ((cbp >> (16 + group * 4)) & 15) != 0;
        for within in 0..4 {
            let index = group * 4 + within;
            let mut coefficients = if coded & (1 << within) != 0 {
                let levels = reader.ac_levels(alternate, scan)?;
                spatial::dequantize(
                    &levels,
                    matrix.as_ref().ok_or("Bink AC matrix is unavailable")?,
                    quant,
                )?
            } else {
                [0; 64]
            };
            coefficients[0] = state.dc[plane][index]
                .checked_mul(8)
                .and_then(|value| value.checked_add(32))
                .ok_or("Bink DC coefficient overflows")?;
            let (block_x, block_y) = if luma {
                spatial::luma_dc_position(index)?
            } else {
                (index & 1, index >> 1)
            };
            let scale = if luma { 1 } else { 2 };
            spatial::put_block(
                frame,
                plane,
                x / scale + block_x * 8,
                y / scale + block_y * 8,
                &coefficients,
                !intra,
            )?;
        }
    }
    Ok(())
}

fn slice(
    frame: &mut Frame,
    bytes: &[u8],
    start_row: usize,
    end_row: usize,
    keyframe: bool,
    previous: Option<&Frame>,
    frame_flags: u32,
) -> Result<(), String> {
    let columns = frame.width.div_ceil(32);
    let mut reader = EntropyReader::new(bytes);
    let mut prior = vec![Macroblock::default(); columns];
    let scan = spatial::coefficient_scan();
    for row in start_row..end_row {
        reader.reset_row();
        let mut current = vec![Macroblock::default(); columns];
        let mut cbp = [[0u32; 3]; 2];
        for column in 0..columns {
            let kind = reader.block_type(keyframe)?;
            if kind == BlockType::Intra && !keyframe {
                if row > start_row {
                    if column > 0 {
                        refresh_neighbor_dc(frame, &mut prior[column - 1], column - 1, row - 1)?;
                    }
                    refresh_neighbor_dc(frame, &mut prior[column], column, row - 1)?;
                    if column == 0 && column + 1 < columns {
                        refresh_neighbor_dc(frame, &mut prior[column + 1], column + 1, row - 1)?;
                    }
                }
                if column > 0 {
                    refresh_neighbor_dc(frame, &mut current[column - 1], column - 1, row)?;
                }
            }
            let top = if row > start_row {
                prior.get(column)
            } else {
                None
            };
            let top_left = if row > start_row && column > 0 {
                prior.get(column - 1)
            } else {
                None
            };
            let left = if column > 0 {
                current.get(column - 1).cloned()
            } else {
                None
            };
            let vector_top = top.map(|v| &v.vectors);
            let vector_top_left = top_left.map(|v| &v.vectors);
            let vector_left = left.as_ref().map(|v| &v.vectors);
            let x = column * 32;
            let y = row * 32;
            current[column].intra = kind == BlockType::Intra;
            match kind {
                BlockType::Intra => {
                    current[column].inter_quant = quant_predict(
                        top_left.map(|v| v.inter_quant),
                        top.map(|v| v.inter_quant),
                        left.as_ref().map(|v| v.inter_quant),
                        0,
                        x,
                        y,
                    )?;
                    current[column].intra_quant = quant_predict(
                        top_left.map(|v| v.intra_quant),
                        top.map(|v| v.intra_quant),
                        left.as_ref().map(|v| v.intra_quant),
                        reader.quant_delta()?,
                        x,
                        y,
                    )?;
                    if !keyframe {
                        current[column].vectors =
                            motion::predict_intra(vector_top, vector_top_left, vector_left)?;
                    }
                    let quant = current[column].intra_quant as u8;
                    for plane in [0, 2, 1] {
                        component(
                            &mut reader,
                            frame,
                            &mut current[column],
                            top,
                            top_left,
                            left.as_ref(),
                            x,
                            y,
                            plane,
                            &mut cbp[0][plane],
                            quant,
                            true,
                            &scan,
                            frame_flags,
                        )?;
                    }
                }
                BlockType::Skip => {
                    current[column].intra_quant = quant_predict(
                        top_left.map(|v| v.intra_quant),
                        top.map(|v| v.intra_quant),
                        left.as_ref().map(|v| v.intra_quant),
                        0,
                        x,
                        y,
                    )?;
                    current[column].inter_quant = quant_predict(
                        top_left.map(|v| v.inter_quant),
                        top.map(|v| v.inter_quant),
                        left.as_ref().map(|v| v.inter_quant),
                        0,
                        x,
                        y,
                    )?;
                    let reference = previous.ok_or("Bink skip block has no reference frame")?;
                    for plane in 0..3 {
                        let scale = if plane == 0 { 1 } else { 2 };
                        let width = frame.width / scale;
                        let height = frame.height / scale;
                        let x = x / scale;
                        let y = y / scale;
                        let side = 32 / scale;
                        for line in y..(y + side).min(height) {
                            let offset = line * width + x;
                            let count = side.min(width.saturating_sub(x));
                            frame.planes[plane][offset..offset + count]
                                .copy_from_slice(&reference.planes[plane][offset..offset + count]);
                        }
                    }
                }
                BlockType::Motion | BlockType::Inter => {
                    let reference = previous.ok_or("Bink motion block has no reference frame")?;
                    current[column].intra_quant = quant_predict(
                        top_left.map(|v| v.intra_quant),
                        top.map(|v| v.intra_quant),
                        left.as_ref().map(|v| v.intra_quant),
                        0,
                        x,
                        y,
                    )?;
                    current[column].vectors = motion::decode_and_copy(
                        &mut reader,
                        frame,
                        reference,
                        x,
                        y,
                        vector_top,
                        vector_top_left,
                        vector_left,
                    )
                    .map_err(|error| format!("macroblock ({x}, {y}): {error}"))?;
                    let delta = if kind == BlockType::Inter {
                        reader.quant_delta()?
                    } else {
                        0
                    };
                    current[column].inter_quant = quant_predict(
                        top_left.map(|v| v.inter_quant),
                        top.map(|v| v.inter_quant),
                        left.as_ref().map(|v| v.inter_quant),
                        delta,
                        x,
                        y,
                    )?;
                    if kind == BlockType::Inter {
                        let quant = current[column].inter_quant as u8;
                        component(
                            &mut reader,
                            frame,
                            &mut current[column],
                            None,
                            None,
                            None,
                            x,
                            y,
                            0,
                            &mut cbp[1][0],
                            quant,
                            false,
                            &scan,
                            frame_flags,
                        )?;
                        if reader.bit()? {
                            for plane in [2, 1] {
                                component(
                                    &mut reader,
                                    frame,
                                    &mut current[column],
                                    None,
                                    None,
                                    None,
                                    x,
                                    y,
                                    plane,
                                    &mut cbp[1][plane],
                                    quant,
                                    false,
                                    &scan,
                                    frame_flags,
                                )?;
                            }
                        } else {
                            cbp[1][1] = 0;
                            cbp[1][2] = 0;
                        }
                    }
                }
            }
        }
        prior = current;
    }
    Ok(())
}

pub(super) fn decode_frame(
    first: &[u8],
    second: Option<&[u8]>,
    flags: u32,
    keyframe: bool,
    width: usize,
    height: usize,
    split_row: usize,
    previous: Option<&Frame>,
) -> Result<Frame, String> {
    let mut frame = Frame::new(width, height)?;
    let rows = height.div_ceil(32);
    if split_row == 0 || split_row > rows || second.is_some() && split_row == rows {
        return Err("Bink 2 slice schedule is outside the picture".into());
    }
    slice(&mut frame, first, 0, split_row, keyframe, previous, flags)?;
    if let Some(second) = second {
        slice(
            &mut frame, second, split_row, rows, keyframe, previous, flags,
        )?;
    }
    Ok(frame)
}
