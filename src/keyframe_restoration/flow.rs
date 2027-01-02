//! Pyramidal, overlapping patch flow with subpixel least-squares refinement.
//! At a motion boundary, favor the patches that explain the destination
//! sample. A second field runs the correspondence back to its origin.

use super::{Delta, Engine, Field, Picture, R};

type Vector = [f32; 2];

struct Plane {
    w: usize,
    h: usize,
    samples: Vec<f32>,
}

fn sample<const N: usize>(values: &[[f32; N]], w: usize, x: f32, y: f32) -> [f32; N] {
    let (col, row) = (x as usize, y as usize);
    let i = row * w + col;
    let j = i + usize::from(col + 1 < w);
    let step = if i + w < values.len() { w } else { 0 };
    let (a, b) = (x.fract(), y.fract());
    std::array::from_fn(|k| {
        let top = values[i][k] * (1. - a) + values[j][k] * a;
        let bottom = values[i + step][k] * (1. - a) + values[j + step][k] * a;
        top * (1. - b) + bottom * b
    })
}

impl Plane {
    fn at(&self, x: usize, y: usize) -> f32 {
        self.samples[y * self.w + x]
    }

    fn warped(&self, x: f32, y: f32) -> f32 {
        let x = x.clamp(0., (self.w - 1) as f32);
        let y = y.clamp(0., (self.h - 1) as f32);
        let (i, j) = (x as usize, y as usize);
        let (a, b) = (x.fract(), y.fract());
        let next = (i + 1).min(self.w - 1);
        let row = (j + 1).min(self.h - 1);
        (self.at(i, j) * (1. - a) + self.at(next, j) * a) * (1. - b)
            + (self.at(i, row) * (1. - a) + self.at(next, row) * a) * b
    }
}

impl Engine<'_> {
    fn pyramid(&self, picture: &Picture) -> R<Vec<Plane>> {
        let gray = self.map(picture.pixels().len(), |i| {
            let p = picture.pixels()[i];
            (0.2126 * f32::from(p.r) + 0.7152 * f32::from(p.g) + 0.0722 * f32::from(p.b)) / 65535.
        })?;
        let mut levels = vec![Plane {
            w: self.width,
            h: self.height,
            samples: gray,
        }];
        let mut radius = self.settings.search_radius.min(self.width.max(self.height));
        while radius > 1 {
            let p = levels.last().unwrap();
            let (w, h) = (p.w.div_ceil(2), p.h.div_ceil(2));
            // Stop when a patch would cover the entire shorter axis.
            if w.min(h) <= self.settings.window_radius.saturating_mul(2) {
                break;
            }
            const SMOOTH_HORIZONTAL: [f32; 9] = [0.0, 0.0, 0.0, 0.25, 0.5, 0.25, 0.0, 0.0, 0.0];
            let filtered = self
                .convolution
                .and_then(|convolve| convolve(&p.samples, p.w, p.h, &SMOOTH_HORIZONTAL))
                .filter(|values| {
                    values.len() == p.samples.len() && values.iter().all(|v| v.is_finite())
                });
            let filtered = match filtered {
                Some(values) => values,
                None => self.map(p.w * p.h, |i| {
                    let (x, y) = (i % p.w, i / p.w);
                    let left = if x == 0 { 0.0 } else { p.at(x - 1, y) };
                    let right = if x + 1 == p.w { 0.0 } else { p.at(x + 1, y) };
                    left * 0.25 + p.at(x, y) * 0.5 + right * 0.25
                })?,
            };
            let samples = self.map(w * h, |i| {
                let (x, y) = (2 * (i % w), 2 * (i / w));
                let (xx, yy) = ((x + 1).min(p.w - 1), (y + 1).min(p.h - 1));
                let at = |px: usize, py: usize| filtered[py * p.w + px];
                (at(x, y) + at(xx, y) + at(x, yy) + at(xx, yy)) * 0.25
            })?;
            levels.push(Plane { w, h, samples });
            radius = radius.div_ceil(2);
        }
        Ok(levels)
    }

    fn patch(
        &self,
        a: &Plane,
        b: &Plane,
        center: (usize, usize),
        guess: Vector,
        range: usize,
        coarse: bool,
    ) -> Vector {
        let (x, y) = center;
        let r = self.settings.window_radius;
        let xs = x.saturating_sub(r)..=x.saturating_add(r).min(a.w - 1);
        let ys = y.saturating_sub(r)..=y.saturating_add(r).min(a.h - 1);
        let bound = range as isize;
        let mut best = [0., 0.];
        let mut cost = f64::INFINITY;
        let mut distance = f32::INFINITY;
        // The candidate must put the patch centre on a visible sample.
        // Replicate border pixels where the overlap falls outside the image.
        let mut test = |dx: isize, dy: isize| {
            if dx.abs() > bound
                || dy.abs() > bound
                || !(0..a.w as isize).contains(&(x as isize + dx))
                || !(0..a.h as isize).contains(&(y as isize + dy))
            {
                return;
            }
            let mut sum = 0.;
            for j in ys.clone() {
                let ty = j.saturating_add_signed(dy).min(a.h - 1);
                for i in xs.clone() {
                    let tx = i.saturating_add_signed(dx).min(a.w - 1);
                    sum += f64::from((a.at(i, j) - b.at(tx, ty)).abs());
                }
                if sum > cost {
                    return;
                }
            }
            let d = (dx as f32 - guess[0]).powi(2) + (dy as f32 - guess[1]).powi(2);
            if sum < cost || (sum == cost && d < distance) {
                best = [dx as f32, dy as f32];
                cost = sum;
                distance = d;
            }
        };
        test(0, 0);
        let radius = if coarse { bound } else { 1 };
        let (gx, gy) = (guess[0].round() as isize, guess[1].round() as isize);
        for dy in (gy - radius).max(-(y as isize))..=(gy + radius).min((a.h - 1 - y) as isize) {
            if self.cancel.load(std::sync::atomic::Ordering::Relaxed) {
                return best;
            }
            for dx in (gx - radius).max(-(x as isize))..=(gx + radius).min((a.w - 1 - x) as isize) {
                test(dx, dy);
            }
        }
        if cost == 0. {
            return best;
        }
        // Inverse compositional update with a 2x2 structure tensor. A flat
        // or one-dimensional patch keeps the discrete solution.
        for _ in 0..self.settings.refinements {
            if self.cancel.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            let (mut xx, mut xy, mut yy, mut xt, mut yt) = (0f64, 0f64, 0f64, 0f64, 0f64);
            for j in ys.clone() {
                for i in xs.clone() {
                    let dx =
                        f64::from(a.at((i + 1).min(a.w - 1), j) - a.at(i.saturating_sub(1), j))
                            * 0.5;
                    let dy =
                        f64::from(a.at(i, (j + 1).min(a.h - 1)) - a.at(i, j.saturating_sub(1)))
                            * 0.5;
                    let dt =
                        f64::from(a.at(i, j) - b.warped(i as f32 + best[0], j as f32 + best[1]));
                    xx += dx * dx;
                    xy += dx * dy;
                    yy += dy * dy;
                    xt += dx * dt;
                    yt += dy * dt;
                }
            }
            let det = xx * yy - xy * xy;
            if det <= f64::EPSILON * (xx + yy).powi(2) {
                break;
            }
            let step = [(yy * xt - xy * yt) / det, (xx * yt - xy * xt) / det];
            let refined = std::array::from_fn(|k| {
                (best[k] + step[k] as f32).clamp(-(range as f32), range as f32)
            });
            if refined == best {
                break;
            }
            let mut error = 0.;
            for j in ys.clone() {
                for i in xs.clone() {
                    error += f64::from(
                        (a.at(i, j) - b.warped(i as f32 + refined[0], j as f32 + refined[1])).abs(),
                    );
                }
            }
            if error >= cost {
                break;
            }
            cost = error;
            best = refined;
        }
        best
    }

    fn flow(&self, from: &[Plane], to: &[Plane]) -> R<Vec<Vector>> {
        let mut field = Vec::new();
        let stride = self.settings.window_radius;
        for level in (0..from.len()).rev() {
            let (a, b) = (&from[level], &to[level]);
            let cols = (a.w - 1).div_ceil(stride) + 1;
            let rows = (a.h - 1).div_ceil(stride) + 1;
            let range = self
                .settings
                .search_radius
                .min(self.width.max(self.height))
                .div_ceil(1 << level);
            let grid = self.map(cols * rows, |i| {
                let x = (i % cols).saturating_mul(stride).min(a.w - 1);
                let y = (i / cols).saturating_mul(stride).min(a.h - 1);
                let guess = if field.is_empty() {
                    [0.; 2]
                } else {
                    let parent = &from[level + 1];
                    sample(
                        &field,
                        parent.w,
                        (x as f32 * 0.5).min((parent.w - 1) as f32),
                        (y as f32 * 0.5).min((parent.h - 1) as f32),
                    )
                    .map(|v| v * 2.)
                };
                self.patch(a, b, (x, y), guess, range, field.is_empty())
            })?;
            field = self.map(a.w * a.h, |i| {
                let (x, y) = (i % a.w, i / a.w);
                let (col, row) = (x / stride, y / stride);
                let mut v = [0.; 2];
                let mut weight = 0.;
                for gy in row..=(row + 1).min(rows - 1) {
                    for gx in col..=(col + 1).min(cols - 1) {
                        let d = grid[gy * cols + gx];
                        let error =
                            (a.samples[i] - b.warped(x as f32 + d[0], y as f32 + d[1])).abs();
                        let spatial = |p: usize, g: usize, extent: usize| {
                            let c = g.saturating_mul(stride).min(extent - 1);
                            1. - (p.abs_diff(c) as f32 / stride as f32)
                        };
                        let w = spatial(x, gx, a.w) * spatial(y, gy, a.h) / (error + 1. / 65535.);
                        weight += w;
                        v[0] += d[0] * w;
                        v[1] += d[1] * w;
                    }
                }
                v.map(|d| d / weight)
            })?;
        }
        Ok(field)
    }

    pub(super) fn transport(&self, from: &Picture, to: &Picture, field: &Field) -> R<Field> {
        let a = self.pyramid(from)?;
        let b = self.pyramid(to)?;
        let pull = self.flow(&b, &a)?;
        let push = self.flow(&a, &b)?;
        let tolerance = self.settings.color_tolerance as f32;
        self.map(pull.len(), |i| {
            let [u, v] = pull[i];
            let (x, y) = ((i % self.width) as f32 + u, (i / self.width) as f32 + v);
            if x < 0. || y < 0. || x > (self.width - 1) as f32 || y > (self.height - 1) as f32 {
                return [0.; 4];
            }
            let [rx, ry] = sample(&push, self.width, x, y);
            let round_trip = (rx + u).hypot(ry + v);
            if round_trip > self.settings.consistency as f32 {
                return [0.; 4];
            }
            let p = to.pixels()[i];
            let (col, row) = (x as usize, y as usize);
            let mut error = 0f32;
            for (ch, target) in [p.r, p.g, p.b].into_iter().enumerate() {
                let at = |xx: usize, yy: usize| {
                    let q = from.pixels()[yy * self.width + xx];
                    f32::from([q.r, q.g, q.b][ch])
                };
                let (xx, yy) = (
                    (col + 1).min(self.width - 1),
                    (row + 1).min(self.height - 1),
                );
                let (fx, fy) = (x.fract(), y.fract());
                let top = at(col, row) + (at(xx, row) - at(col, row)) * fx;
                let bottom = at(col, yy) + (at(xx, yy) - at(col, yy)) * fx;
                error = error.max((top + (bottom - top) * fy - f32::from(target)).abs() / 65535.);
            }
            if error > tolerance {
                return [0.; 4];
            }
            let confidence = if error == 0. {
                1.
            } else {
                1. - (error / tolerance).powi(2)
            };
            let mut delta: Delta = sample(field, self.width, x, y);
            for ch in &mut delta[..3] {
                *ch *= confidence * self.settings.decay as f32;
            }
            delta[3] *= confidence;
            delta
        })
    }
}
