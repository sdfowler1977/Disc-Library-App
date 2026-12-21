//! Motion syntax integration for the four 16-by-16 regions of a picture macroblock.

use super::{
    entropy::EntropyReader,
    spatial::{self, Frame},
};

type Vectors = [(i32, i32); 4];

fn predict(
    differences: Vectors,
    single: bool,
    top: Option<&Vectors>,
    top_left: Option<&Vectors>,
    left: Option<&Vectors>,
) -> Result<Vectors, String> {
    let unpack = |values: &Vectors| values.map(|(x, y)| [x, y]);
    let delta = unpack(&differences);
    let above = top.map(unpack);
    let corner = top_left.map(unpack);
    let beside = left.map(unpack);
    let result = spatial::predict_mv(
        delta,
        single,
        above.as_ref(),
        corner.as_ref(),
        beside.as_ref(),
    )?;
    Ok(result.map(|[x, y]| (x, y)))
}

pub(super) fn predict_intra(
    top: Option<&Vectors>,
    top_left: Option<&Vectors>,
    left: Option<&Vectors>,
) -> Result<Vectors, String> {
    predict([(0, 0); 4], false, top, top_left, left)
}

pub(super) fn copy(
    frame: &mut Frame,
    reference: &Frame,
    x: usize,
    y: usize,
    vectors: &Vectors,
) -> Result<(), String> {
    if x >= frame.width || y >= frame.height || x % 32 != 0 || y % 32 != 0 {
        return Err("Bink motion macroblock position is invalid".into());
    }
    for (index, &(vx, vy)) in vectors.iter().enumerate() {
        let local_x = (index & 1) * 16;
        let local_y = (index >> 1) * 16;
        spatial::motion_copy(frame, reference, 0, x + local_x, y + local_y, 16, vx, vy)?;
        for component in 1..3 {
            spatial::motion_copy(
                frame,
                reference,
                component,
                x / 2 + local_x / 2,
                y / 2 + local_y / 2,
                8,
                vx,
                vy,
            )?;
        }
    }
    Ok(())
}

pub(super) fn decode_and_copy(
    reader: &mut EntropyReader<'_>,
    frame: &mut Frame,
    reference: &Frame,
    x: usize,
    y: usize,
    top: Option<&Vectors>,
    top_left: Option<&Vectors>,
    left: Option<&Vectors>,
) -> Result<Vectors, String> {
    let (differences, single) = reader.motion_vectors_with_count()?;
    let vectors = predict(differences, single, top, top_left, left)?;
    copy(frame, reference, x, y, &vectors)?;
    Ok(vectors)
}
