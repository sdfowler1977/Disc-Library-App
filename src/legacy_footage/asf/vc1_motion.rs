//! Progressive Simple/Main 1-MV motion prediction and repeat-padded compensation.
use super::intra::Planes;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct MotionVector {
    pub(super) x: i32,
    pub(super) y: i32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Interpolation {
    Bicubic,
    HalfPelBilinear,
}

fn median(a: i32, b: i32, c: i32) -> i32 {
    let mut values = [a, b, c];
    values.sort_unstable();
    values[1]
}

/// A is above, B is above-right (above-left at the right boundary), C is left.
/// The caller substitutes the top-left candidate for B at the right boundary.
/// Missing or intra candidates are zero in the median, with the specified
/// single-candidate exceptions. Hybrid selection and pullback follow at caller.
pub(super) fn predict_mv(
    left: Option<MotionVector>,
    top: Option<MotionVector>,
    top_right: Option<MotionVector>,
) -> MotionVector {
    let zero = MotionVector::default();
    match (top, left, top_right) {
        (Some(a), None, None) => a,
        (None, Some(c), _) => c,
        (None, None, _) => zero,
        (a, c, b) => {
            let (a, b, c) = (a.unwrap_or(zero), b.unwrap_or(zero), c.unwrap_or(zero));
            MotionVector {
                x: median(a.x, b.x, c.x),
                y: median(a.y, b.y, c.y),
            }
        }
    }
}

pub(super) fn pullback(
    mv: MotionVector,
    mb_x: usize,
    mb_y: usize,
    mb_width: usize,
    mb_height: usize,
) -> MotionVector {
    let x = (mb_x as i64) * 64;
    let y = (mb_y as i64) * 64;
    let max_x = (mb_width as i64) * 64 - 4;
    let max_y = (mb_height as i64) * 64 - 4;
    MotionVector {
        x: (mv.x as i64).clamp(-60 - x, max_x - x) as i32,
        y: (mv.y as i64).clamp(-60 - y, max_y - y) as i32,
    }
}

fn chroma_component(v: i32, fast: bool) -> i32 {
    let mut c = (v + i32::from((v & 3) == 3)) >> 1;
    if fast && c & 1 != 0 {
        c -= c.signum();
    }
    c
}

fn compensated_component(mv: i32, origin: i64, mb_extent: usize, block: i64) -> i64 {
    let v = mv as i64;
    let pos = origin + v.div_euclid(4);
    let limit = mb_extent as i64 * block;
    if pos < -block {
        (-block - origin) * 4 + v.rem_euclid(4)
    } else if pos > limit {
        (limit - origin) * 4 + v.rem_euclid(4)
    } else {
        v
    }
}

fn pixel(plane: &[u8], stride: usize, width: usize, height: usize, x: i64, y: i64) -> i32 {
    let x = x.clamp(0, width as i64 - 1) as usize;
    let y = y.clamp(0, height as i64 - 1) as usize;
    i32::from(plane[y * stride + x])
}

fn sample(
    plane: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    qx: i64,
    qy: i64,
    mode: Interpolation,
    rnd: i32,
    chroma: bool,
) -> u8 {
    let x = qx.div_euclid(4);
    let y = qy.div_euclid(4);
    let fx = qx.rem_euclid(4) as usize;
    let fy = qy.rem_euclid(4) as usize;
    if fx == 0 && fy == 0 {
        return pixel(plane, stride, width, height, x, y) as u8;
    }
    if chroma || mode == Interpolation::HalfPelBilinear {
        let a = pixel(plane, stride, width, height, x, y);
        let b = pixel(plane, stride, width, height, x + 1, y);
        let c = pixel(plane, stride, width, height, x, y + 1);
        let d = pixel(plane, stride, width, height, x + 1, y + 1);
        let fx = fx as i32;
        let fy = fy as i32;
        return (((4 - fx) * (4 - fy) * a + fx * (4 - fy) * b + (4 - fx) * fy * c + fx * fy * d + 8
            - rnd)
            >> 4)
            .clamp(0, 255) as u8;
    }
    const COEF: [[i32; 4]; 4] = [
        [0, 16, 0, 0],
        [-4, 53, 18, -3],
        [-1, 9, 9, -1],
        [-3, 18, 53, -4],
    ];
    let vertical = |cx: i64| -> i32 {
        if fy == 0 {
            return pixel(plane, stride, width, height, cx, y);
        }
        let sum = (0..4)
            .map(|k| COEF[fy][k] * pixel(plane, stride, width, height, cx, y + k as i64 - 1))
            .sum::<i32>();
        if fx == 0 {
            (sum + if fy == 2 { 8 } else { 32 } - (1 - rnd)) >> if fy == 2 { 4 } else { 6 }
        } else {
            let shift = if fy == 2 && fx == 2 {
                1
            } else if fy != 2 && fx != 2 {
                5
            } else {
                3
            };
            (sum + (1 << (shift - 1)) - 1 + rnd) >> shift
        }
    };
    let result = if fx == 0 {
        vertical(x)
    } else {
        let sum = (0..4)
            .map(|k| COEF[fx][k] * vertical(x + k as i64 - 1))
            .sum::<i32>();
        if fy == 0 {
            (sum + if fx == 2 { 8 } else { 32 } - rnd) >> if fx == 2 { 4 } else { 6 }
        } else {
            (sum + 64 - rnd) >> 7
        }
    };
    result.clamp(0, 255) as u8
}

/// One quarter-luma MV per macroblock in raster order. RND is the P-picture
/// rounding state (0 or 1); FASTUVMC is the sequence flag. The returned planes
/// are owned and may receive residual samples in place.
pub(super) fn compensate_with(
    reference: &Planes,
    vectors: &[MotionVector],
    mode: Interpolation,
    rnd: u8,
    fast_uv: bool,
) -> Result<Planes, String> {
    let (w, h, s) = (reference.width, reference.height, reference.stride);
    if w == 0
        || h == 0
        || w > i32::MAX as usize / 4
        || h > i32::MAX as usize / 4
        || s < w
        || s % 2 != 0
        || w % 2 != 0
        || h % 2 != 0
        || rnd > 1
    {
        return Err("Invalid VC-1 motion geometry or rounding state".into());
    }
    let cw = w / 2;
    let ch = h / 2;
    let cs = s / 2;
    let luma_len = s.checked_mul(h).ok_or("VC-1 plane size overflow")?;
    let chroma_len = cs.checked_mul(ch).ok_or("VC-1 plane size overflow")?;
    if reference.data[0].len() < luma_len
        || reference.data[1].len() < chroma_len
        || reference.data[2].len() < chroma_len
    {
        return Err("Truncated VC-1 reference planes".into());
    }
    let mw = w.div_ceil(16);
    let mh = h.div_ceil(16);
    if vectors.len() != mw.checked_mul(mh).ok_or("VC-1 motion geometry overflow")? {
        return Err("VC-1 motion vector count mismatch".into());
    }
    if mode == Interpolation::HalfPelBilinear
        && vectors.iter().any(|v| v.x & 1 != 0 || v.y & 1 != 0)
    {
        return Err("Quarter-pel luma vector in half-pel bilinear mode".into());
    }
    let mut out = reference.clone();
    for my in 0..mh {
        for mx in 0..mw {
            let v = vectors[my * mw + mx];
            let ox = (mx * 16) as i64;
            let oy = (my * 16) as i64;
            let lx = compensated_component(v.x, ox, mw, 16);
            let ly = compensated_component(v.y, oy, mh, 16);
            let cx = (mx * 8) as i64;
            let cy = (my * 8) as i64;
            let uvx = compensated_component(chroma_component(v.x, fast_uv), cx, mw, 8);
            let uvy = compensated_component(chroma_component(v.y, fast_uv), cy, mh, 8);
            for dy in 0..16 {
                for dx in 0..16 {
                    let px = ox + dx;
                    let py = oy + dy;
                    if px < w as i64 && py < h as i64 {
                        out.data[0][py as usize * s + px as usize] = sample(
                            &reference.data[0],
                            s,
                            w,
                            h,
                            4 * px + lx,
                            4 * py + ly,
                            mode,
                            rnd as i32,
                            false,
                        );
                    }
                }
            }
            for dy in 0..8 {
                for dx in 0..8 {
                    let px = cx + dx;
                    let py = cy + dy;
                    if px < cw as i64 && py < ch as i64 {
                        for plane in 1..3 {
                            out.data[plane][py as usize * cs + px as usize] = sample(
                                &reference.data[plane],
                                cs,
                                cw,
                                ch,
                                4 * px + uvx,
                                4 * py + uvy,
                                mode,
                                rnd as i32,
                                true,
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Reconstructs one progressive 4-MV macroblock into a caller-owned picture.
/// Intra luma blocks are left untouched. Chroma is intra-coded when fewer
/// than two luma blocks are inter-coded, and is likewise left untouched.
pub(super) fn compensate_four_into(
    reference: &Planes,
    output: &mut Planes,
    mb_x: usize,
    mb_y: usize,
    vectors: [MotionVector; 4],
    inter: [bool; 4],
    rnd: u8,
    fast_uv: bool,
) -> Result<(), String> {
    let (w, h, s) = (reference.width, reference.height, reference.stride);
    if w == 0
        || h == 0
        || w > i32::MAX as usize / 4
        || h > i32::MAX as usize / 4
        || w % 2 != 0
        || h % 2 != 0
        || s < w
        || s % 2 != 0
        || rnd > 1
        || output.width != w
        || output.height != h
        || output.stride != s
    {
        return Err("Invalid VC-1 four-vector picture geometry".into());
    }
    let cs = s / 2;
    let cw = w / 2;
    let ch = h / 2;
    let luma_len = s.checked_mul(h).ok_or("VC-1 plane size overflow")?;
    let chroma_len = cs.checked_mul(ch).ok_or("VC-1 plane size overflow")?;
    for picture in [&*reference, &*output] {
        if picture.data[0].len() < luma_len
            || picture.data[1].len() < chroma_len
            || picture.data[2].len() < chroma_len
        {
            return Err("Truncated VC-1 four-vector picture planes".into());
        }
    }
    let mw = w.div_ceil(16);
    let mh = h.div_ceil(16);
    if mb_x >= mw || mb_y >= mh {
        return Err("VC-1 four-vector macroblock outside picture".into());
    }
    for block in 0..4 {
        if !inter[block] {
            continue;
        }
        let bx = (mb_x * 2 + block % 2) * 8;
        let by = (mb_y * 2 + block / 2) * 8;
        let mv = vectors[block];
        let dx = compensated_component(mv.x, bx as i64, mw * 2, 8);
        let dy = compensated_component(mv.y, by as i64, mh * 2, 8);
        for row in 0..8 {
            for col in 0..8 {
                let x = bx + col;
                let y = by + row;
                if x < w && y < h {
                    output.data[0][y * s + x] = sample(
                        &reference.data[0],
                        s,
                        w,
                        h,
                        (x as i64) * 4 + dx,
                        (y as i64) * 4 + dy,
                        Interpolation::Bicubic,
                        rnd as i32,
                        false,
                    );
                }
            }
        }
    }
    let selected: Vec<_> = vectors
        .into_iter()
        .zip(inter)
        .filter_map(|(v, coded)| coded.then_some(v))
        .collect();
    if selected.len() >= 2 {
        let combine = |component: fn(MotionVector) -> i32| -> i32 {
            let a = selected[0];
            let b = selected[1];
            match selected.len() {
                2 => ((i64::from(component(a)) + i64::from(component(b))) / 2) as i32,
                3 => median(component(a), component(b), component(selected[2])),
                _ => {
                    let values = [
                        component(a),
                        component(b),
                        component(selected[2]),
                        component(selected[3]),
                    ];
                    (values.iter().map(|v| i64::from(*v)).sum::<i64>()
                        - i64::from(*values.iter().min().unwrap())
                        - i64::from(*values.iter().max().unwrap())) as i32
                        / 2
                }
            }
        };
        let ox = (mb_x * 8) as i64;
        let oy = (mb_y * 8) as i64;
        let dx = compensated_component(chroma_component(combine(|v| v.x), fast_uv), ox, mw, 8);
        let dy = compensated_component(chroma_component(combine(|v| v.y), fast_uv), oy, mh, 8);
        for row in 0..8 {
            for col in 0..8 {
                let x = ox + col;
                let y = oy + row;
                if x < cw as i64 && y < ch as i64 {
                    for plane in 1..3 {
                        output.data[plane][y as usize * cs + x as usize] = sample(
                            &reference.data[plane],
                            cs,
                            cw,
                            ch,
                            x * 4 + dx,
                            y * 4 + dy,
                            Interpolation::HalfPelBilinear,
                            rnd as i32,
                            true,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
