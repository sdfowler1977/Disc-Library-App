//! In-loop filtering for eight-bit intra pictures.
use super::{cabac, R};
#[derive(Clone, Copy, Default)]
pub(super) struct Offset {
    kind: u8,
    class: usize,
    values: [i32; 4],
}
#[derive(Clone, Copy)]
pub(super) struct Models {
    merge: cabac::Context,
    kind: cabac::Context,
}
impl Models {
    pub(super) fn new(qp: i32) -> Self {
        Self {
            merge: cabac::Context::new(153, qp),
            kind: cabac::Context::new(200, qp),
        }
    }
}
fn fixed(d: &mut cabac::Decoder<'_, '_>, bits: usize) -> R<usize> {
    let mut n = 0;
    for _ in 0..bits {
        n = n * 2 + usize::from(d.bypass()?);
    }
    Ok(n)
}
pub(super) fn parse(
    d: &mut cabac::Decoder<'_, '_>,
    m: &mut Models,
    enabled: [bool; 2],
    left: Option<[Offset; 3]>,
    top: Option<[Offset; 3]>,
) -> R<[Offset; 3]> {
    if let Some(v) = left {
        if d.bin(&mut m.merge)? {
            return Ok(v);
        }
    }
    if let Some(v) = top {
        if d.bin(&mut m.merge)? {
            return Ok(v);
        }
    }
    let mut out = [Offset::default(); 3];
    for c in 0..3 {
        if !enabled[usize::from(c > 0)] {
            continue;
        }
        let kind = if c == 2 {
            out[1].kind
        } else if d.bin(&mut m.kind)? {
            1 + u8::from(d.bypass()?)
        } else {
            0
        };
        out[c].kind = kind;
        if kind == 0 {
            continue;
        }
        for v in &mut out[c].values {
            while *v < 7 && d.bypass()? {
                *v += 1;
            }
        }
        if kind == 1 {
            for v in &mut out[c].values {
                if *v != 0 && d.bypass()? {
                    *v = -*v;
                }
            }
            out[c].class = fixed(d, 5)?;
        } else {
            out[c].values[2] = -out[c].values[2];
            out[c].values[3] = -out[c].values[3];
            out[c].class = if c == 2 { out[1].class } else { fixed(d, 2)? };
        }
    }
    Ok(out)
}
pub(super) fn offsets(
    plane: &mut [u8],
    width: usize,
    size: usize,
    params: &[[Offset; 3]],
    channel: usize,
) {
    let input = plane.to_vec();
    let height = input.len() / width;
    let cols = width / size;
    for y in 0..height {
        for x in 0..width {
            let p = params[(y / size) * cols + x / size][channel];
            let v = i32::from(input[y * width + x]);
            let offset = match p.kind {
                1 => {
                    let band = ((v as usize >> 3) + 32 - p.class) & 31;
                    if band < 4 {
                        p.values[band]
                    } else {
                        0
                    }
                }
                2 => {
                    let (dx, dy) = [(-1isize, 0isize), (0, -1), (-1, -1), (1, -1)][p.class];
                    let (ax, ay, bx, by) = (
                        x as isize + dx,
                        y as isize + dy,
                        x as isize - dx,
                        y as isize - dy,
                    );
                    if ax < 0
                        || ay < 0
                        || bx < 0
                        || by < 0
                        || ax >= width as isize
                        || bx >= width as isize
                        || ay >= height as isize
                        || by >= height as isize
                    {
                        0
                    } else {
                        let edge = (v - i32::from(input[ay as usize * width + ax as usize]))
                            .signum()
                            + (v - i32::from(input[by as usize * width + bx as usize])).signum();
                        match edge {
                            -2 => p.values[0],
                            -1 => p.values[1],
                            1 => p.values[2],
                            2 => p.values[3],
                            _ => 0,
                        }
                    }
                }
                _ => 0,
            };
            plane[y * width + x] = (v + offset).clamp(0, 255) as u8;
        }
    }
}
const TC: [i32; 54] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3,
    3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 24,
];
fn beta(q: i32) -> i32 {
    match q {
        0..=15 => 0,
        16..=28 => q - 10,
        _ => 2 * q - 38,
    }
}
fn samples(p: &[u8], at: usize, step: usize) -> ([i32; 4], [i32; 4]) {
    (
        std::array::from_fn(|i| i32::from(p[at - (i + 1) * step])),
        std::array::from_fn(|i| i32::from(p[at + i * step])),
    )
}
fn curvature(p: [i32; 4]) -> i32 {
    (p[2] - 2 * p[1] + p[0]).abs()
}
fn luma(p: &mut [u8], at: usize, step: usize, along: usize, b: i32, tc: i32) {
    let (a, z) = samples(p, at, step);
    let (a3, z3) = samples(p, at + 3 * along, step);
    let dp = curvature(a) + curvature(a3);
    let dq = curvature(z) + curvature(z3);
    if dp + dq >= b {
        return;
    }
    let strong = |a: [i32; 4], z: [i32; 4]| {
        2 * (curvature(a) + curvature(z)) < b >> 2
            && (a[3] - a[0]).abs() + (z[3] - z[0]).abs() < b >> 3
            && (a[0] - z[0]).abs() < (5 * tc + 1) >> 1
    };
    let strong = strong(a, z) && strong(a3, z3);
    for k in 0..4 {
        let at = at + k * along;
        let (a, z) = samples(p, at, step);
        let (mut pa, mut pz) = (a, z);
        if strong {
            for (s, t, o) in [(a, z, &mut pa), (z, a, &mut pz)] {
                let values = [
                    (s[2] + 2 * s[1] + 2 * s[0] + 2 * t[0] + t[1] + 4) >> 3,
                    (s[2] + s[1] + s[0] + t[0] + 2) >> 2,
                    (2 * s[3] + 3 * s[2] + s[1] + s[0] + t[0] + 4) >> 3,
                ];
                for i in 0..3 {
                    o[i] = values[i].clamp(s[i] - 2 * tc, s[i] + 2 * tc);
                }
            }
        } else {
            let delta = (9 * (z[0] - a[0]) - 3 * (z[1] - a[1]) + 8) >> 4;
            if delta.abs() >= 10 * tc {
                continue;
            }
            let delta = delta.clamp(-tc, tc);
            pa[0] += delta;
            pz[0] -= delta;
            if dp < (b + (b >> 1)) >> 3 {
                pa[1] +=
                    ((((a[2] + a[0] + 1) >> 1) - a[1] + delta) >> 1).clamp(-(tc >> 1), tc >> 1);
            }
            if dq < (b + (b >> 1)) >> 3 {
                pz[1] +=
                    ((((z[2] + z[0] + 1) >> 1) - z[1] - delta) >> 1).clamp(-(tc >> 1), tc >> 1);
            }
        }
        for i in 0..3 {
            p[at - (i + 1) * step] = pa[i].clamp(0, 255) as u8;
            p[at + i * step] = pz[i].clamp(0, 255) as u8;
        }
    }
}
pub(super) fn deblock(
    plane: &mut [u8],
    width: usize,
    qp: i32,
    beta_offset: i32,
    tc_offset: i32,
    splits: &[bool],
    chroma: bool,
) {
    let scale = if chroma { 2 } else { 1 };
    let size = 16 / scale;
    let columns = width / size;
    let height = plane.len() / width;
    let b = beta((qp + 2 * beta_offset).clamp(0, 51));
    let tc = TC[(qp + 2 + 2 * tc_offset).clamp(0, 53) as usize];
    for vertical in [true, false] {
        for edge in (8..if vertical { width } else { height }).step_by(8) {
            for along in (0..if vertical { height } else { width }).step_by(4) {
                let (x, y) = if vertical {
                    (edge, along)
                } else {
                    (along, edge)
                };
                if edge % size != 0 && !splits[(y / size) * columns + x / size] {
                    continue;
                }
                let at = y * width + x;
                let step = if vertical { 1 } else { width };
                let direction = if vertical { width } else { 1 };
                if chroma {
                    for k in 0..4 {
                        let at = at + k * direction;
                        let p0 = i32::from(plane[at - step]);
                        let p1 = i32::from(plane[at - 2 * step]);
                        let q0 = i32::from(plane[at]);
                        let q1 = i32::from(plane[at + step]);
                        let d = ((4 * (q0 - p0) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
                        plane[at - step] = (p0 + d).clamp(0, 255) as u8;
                        plane[at] = (q0 - d).clamp(0, 255) as u8;
                    }
                } else {
                    luma(plane, at, step, direction, b, tc);
                }
            }
        }
    }
}
