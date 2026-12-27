use super::{read_photo, Options, Picture, Slide, R};
use crate::scene_transitions::{Color, Direction, SceneChange, Transition, TransitionKind};

/// Frame slots include the outgoing transition. The incoming shot starts moving
/// during the overlap, so it does not jump back to its starting position at a cut.
pub(super) fn sequence(
    slides: &[Slide],
    boundaries: &[u32],
    opt: &Options,
    w: u32,
    h: u32,
    workers: usize,
    mut emit: impl FnMut(u32, Picture, bool) -> R<()>,
) -> R<()> {
    let kind = match opt.transition.as_str() {
        "cut" => TransitionKind::Cut,
        "wipe" => TransitionKind::Swipe {
            direction: Direction::Right,
            softness_px: (w / 40).max(1),
        },
        "slide" => TransitionKind::Slide {
            direction: Direction::Left,
        },
        "dip" => TransitionKind::FadeToColor {
            color: Color::from_rgb8(0, 0, 0),
        },
        _ => TransitionKind::CrossFade,
    };
    let span = if kind == TransitionKind::Cut {
        0
    } else {
        opt.frames_at(u64::from(opt.transition_ms))?
    };
    let mut current = read_photo(&slides[0].path)?;
    let mut lead = 0;
    for (i, ends) in boundaries.windows(2).enumerate() {
        let next = slides
            .get(i + 1)
            .map(|slide| read_photo(&slide.path))
            .transpose()?;
        let count = ends[1] - ends[0];
        let overlap = if next.is_some() {
            span.min(count.saturating_sub(1))
        } else {
            0
        };
        for local in 0..count {
            let t = (lead + local) as f64 / (lead + count - 1).max(1) as f64;
            let mut frame = view(&current, w, h, workers, opt, i, t)?;
            if let Some(incoming) = next.as_ref().filter(|_| local >= count - overlap) {
                let step = local - (count - overlap);
                let total = boundaries[i + 2] - ends[1] + overlap;
                let to = view(
                    incoming,
                    w,
                    h,
                    workers,
                    opt,
                    i + 1,
                    step as f64 / (total - 1) as f64,
                )?;
                // SceneChange only uses the ratio for these transition kinds.
                let change = Transition::new(kind.clone(), u64::from(overlap) + 1);
                frame = SceneChange::new(frame, to, change)?.render(u64::from(step) + 1);
            }
            emit(ends[0] + local, frame, local == 0 && lead == 0)?;
        }
        if let Some(p) = next {
            current = p;
        }
        lead = overlap;
    }
    Ok(())
}

fn view(
    src: &Picture,
    w: u32,
    h: u32,
    workers: usize,
    opt: &Options,
    index: usize,
    t: f64,
) -> R<Picture> {
    let progress = t * t * (3. - 2. * t);
    let fill = opt.fit == "fill";
    let (zoom, pan_x, pan_y) = match opt.motion.as_str() {
        "still" => (1., 0., 0.),
        "manual" => (
            (opt.zoom_start as f64 * (1. - progress) + opt.zoom_end as f64 * progress) / 100.,
            opt.pan_x as f64 / 100.,
            opt.pan_y as f64 / 100.,
        ),
        _ => {
            let p = if index % 2 == 0 {
                progress
            } else {
                1. - progress
            };
            let direction = if index % 2 == 0 { 1. } else { -1. };
            (
                if fill { 1. + 0.06 * p } else { 1. },
                0.16 * direction,
                -0.08 * direction,
            )
        }
    };
    let sx = w as f64 / src.width() as f64;
    let sy = h as f64 / src.height() as f64;
    let scale = zoom * if fill { sx.max(sy) } else { sx.min(sy) };
    // Pan travels only within actual overscan. Fit can move in its matte,
    // while Fill clamps sampling to the edge even at extreme pan and zoom.
    let axis = |out: u32, input: u32, travel: f64| {
        let margin = input as f64 * scale - out as f64;
        let origin = margin * (0.5 + travel * (progress - 0.5));
        (0..out)
            .map(|at| {
                let p = (at as f64 + 0.5 + origin) / scale;
                if !fill && !(0.0..input as f64).contains(&p) {
                    return None;
                }
                let x = (p - 0.5).clamp(0., (input - 1) as f64);
                let a = x as usize;
                Some((a, (a + 1).min(input as usize - 1), (x - a as f64) as f32))
            })
            .collect::<Vec<_>>()
    };
    let xs = axis(w, src.width(), pan_x);
    let ys = axis(h, src.height(), pan_y);
    let stride = w as usize * 4;
    let mut dst = Vec::new();
    dst.try_reserve_exact(stride * h as usize)
        .map_err(|e| e.to_string())?;
    dst.resize(stride * h as usize, 0u16);
    let pixels = src.samples();
    let pitch = src.width() as usize * 4;
    crate::projector_window::run_row_bands(&mut dst, stride, h as usize, workers, |start, band| {
        for (y, row) in band.chunks_exact_mut(stride).enumerate() {
            for (out, x) in row.chunks_exact_mut(4).zip(&xs) {
                out[3] = u16::MAX;
                let (Some((x0, x1, fx)), Some((y0, y1, fy))) = (*x, ys[start + y]) else {
                    continue;
                };
                let offsets = [
                    y0 * pitch + x0 * 4,
                    y0 * pitch + x1 * 4,
                    y1 * pitch + x0 * 4,
                    y1 * pitch + x1 * 4,
                ];
                let mut weights = [
                    (1. - fx) * (1. - fy),
                    fx * (1. - fy),
                    (1. - fx) * fy,
                    fx * fy,
                ];
                // Premultiply before interpolation, then flatten onto the matte.
                for (weight, offset) in weights.iter_mut().zip(offsets) {
                    *weight *= pixels[offset + 3] as f32 / 65535.;
                }
                for c in 0..3 {
                    out[c] = (pixels[offsets[0] + c] as f32 * weights[0]
                        + pixels[offsets[1] + c] as f32 * weights[1]
                        + pixels[offsets[2] + c] as f32 * weights[2]
                        + pixels[offsets[3] + c] as f32 * weights[3])
                        .round() as u16;
                }
            }
        }
    });
    Picture::new(w, h, dst)
}

// BT.709 studio range. Average chroma before quantization. In particular the
// 4:2:2 path never passes through an eight-bit surface or 4:2:0 subsampling.
fn planes<T: Copy + Send + Default>(
    p: &Picture,
    workers: usize,
    rows: usize,
    quantize: fn(f64) -> T,
) -> (Vec<T>, Vec<T>, Vec<T>) {
    let w = p.width() as usize;
    let h = p.height() as usize;
    let mut y = vec![T::default(); w * h];
    let mut u = vec![T::default(); w * h / 2 / rows];
    let mut v = vec![T::default(); u.len()];
    let band = (h / rows).div_ceil(workers);
    let samples = p.samples();
    std::thread::scope(|scope| {
        for (((src, ys), us), vs) in samples
            .chunks(4 * w * rows * band)
            .zip(y.chunks_mut(w * rows * band))
            .zip(u.chunks_mut(w / 2 * band))
            .zip(v.chunks_mut(w / 2 * band))
        {
            scope.spawn(move || {
                for (j, (cb, cr)) in us.iter_mut().zip(vs).enumerate() {
                    let base = j / (w / 2) * rows * w + j % (w / 2) * 2;
                    let (mut blue, mut red) = (0., 0.);
                    for r in 0..rows {
                        for i in base + r * w..base + r * w + 2 {
                            let rgb = &src[4 * i..4 * i + 3];
                            let luma = 0.2126 * rgb[0] as f64
                                + 0.7152 * rgb[1] as f64
                                + 0.0722 * rgb[2] as f64;
                            ys[i] = quantize(16. + 219. * luma / 65535.);
                            blue += rgb[2] as f64 - luma;
                            red += rgb[0] as f64 - luma;
                        }
                    }
                    let scale = 112. / (65535. * (2 * rows) as f64);
                    *cb = quantize(128. + scale * blue / 0.9278);
                    *cr = quantize(128. + scale * red / 0.7874);
                }
            });
        }
    });
    (y, u, v)
}

pub(super) fn planes_420(p: &Picture, workers: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    planes(p, workers, 2, |v| v.round() as u8)
}
pub(super) fn planes_422(p: &Picture, workers: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    planes(p, workers, 1, |v| (4. * v).round() as u16)
}
