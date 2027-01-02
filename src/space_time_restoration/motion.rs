//! Coarse-to-fine bidirectional optical flow with Gaussian-antialiased
//! pyramids, Scharr spatial gradients, structure-tensor inverse-compositional
//! Gauss-Newton sub-pixel refinement, and accelerator dispatch with CPU fallback.
use super::{Engine, Frame, Interval, MotionField, Stage, Track, Vector};

const GAUSS_3X3: [f32; 9] = [
    1.0 / 16.0,
    2.0 / 16.0,
    1.0 / 16.0,
    2.0 / 16.0,
    4.0 / 16.0,
    2.0 / 16.0,
    1.0 / 16.0,
    2.0 / 16.0,
    1.0 / 16.0,
];

/// Combined 1-in-2-out OIHW 3x3 Scharr gradient kernels (`gx`, `gy`).
const SCHARR_XY: [f32; 18] = [
    -3.0 / 32.0,
    0.0,
    3.0 / 32.0,
    -10.0 / 32.0,
    0.0,
    10.0 / 32.0,
    -3.0 / 32.0,
    0.0,
    3.0 / 32.0,
    -3.0 / 32.0,
    -10.0 / 32.0,
    -3.0 / 32.0,
    0.0,
    0.0,
    0.0,
    3.0 / 32.0,
    10.0 / 32.0,
    3.0 / 32.0,
];

struct Level {
    width: usize,
    height: usize,
    signal: Vec<f32>,
    gx: Vec<f32>,
    gy: Vec<f32>,
}

impl Level {
    fn from_frame(engine: &mut Engine<'_>, frame: &Frame) -> Result<Self, String> {
        let signal = engine.map_stage(Stage::Motion, frame.pixels.len(), |i| {
            let p = frame.pixels[i];
            let [r, g, b, a] = p.map(|v| f32::from(v) / 65535.0);
            let intensity = if frame.yuv {
                r
            } else {
                0.2126 * r + 0.7152 * g + 0.0722 * b
            };
            intensity * a
        })?;
        Self::with_gradients(engine, frame.width, frame.height, signal)
    }

    fn with_gradients(
        engine: &mut Engine<'_>,
        width: usize,
        height: usize,
        signal: Vec<f32>,
    ) -> Result<Self, String> {
        let plane = width * height;
        let grads = engine.convolve_stage(Stage::Motion, &signal, width, height, 1, 2, &SCHARR_XY)?;
        let (raw_gx, raw_gy) = grads.split_at(plane);
        let mut gx = raw_gx.to_vec();
        let mut gy = raw_gy.to_vec();
        // Repair 1-pixel border gradients so zero-padding never biases edge motion.
        for y in 0..height {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(height - 1);
            for x in [0, width - 1] {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(width - 1);
                let idx = y * width + x;
                gx[idx] = 0.5 * (signal[y * width + xp] - signal[y * width + xm]);
                gy[idx] = 0.5 * (signal[yp * width + x] - signal[ym * width + x]);
            }
        }
        for y in [0, height - 1] {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(height - 1);
            for x in 1..width.saturating_sub(1) {
                let idx = y * width + x;
                gx[idx] = 0.5 * (signal[y * width + (x + 1)] - signal[y * width + (x - 1)]);
                gy[idx] = 0.5 * (signal[yp * width + x] - signal[ym * width + x]);
            }
        }
        Ok(Self {
            width,
            height,
            signal,
            gx,
            gy,
        })
    }

    fn smaller(&self, engine: &mut Engine<'_>) -> Result<Self, String> {
        let smoothed = engine.convolve_stage(
            Stage::Motion,
            &self.signal,
            self.width,
            self.height,
            1,
            1,
            &GAUSS_3X3,
        )?;
        let width = self.width.div_ceil(2);
        let height = self.height.div_ceil(2);
        let (sw, sh) = (self.width, self.height);
        let src = &self.signal;
        let signal = engine.map_stage(Stage::Motion, width * height, |i| {
            let ox = i % width;
            let oy = i / width;
            let x = ox * 2;
            let y = oy * 2;
            let x1 = (x + 1).min(sw - 1);
            let y1 = (y + 1).min(sh - 1);
            // Use the accelerator-smoothed anti-aliased interior and exact
            // clamped box average on the 1-pixel border to avoid border darkening.
            let sample_at = |px: usize, py: usize| {
                if px > 0 && py > 0 && px + 1 < sw && py + 1 < sh {
                    smoothed[py * sw + px]
                } else {
                    src[py * sw + px]
                }
            };
            (sample_at(x, y) + sample_at(x1, y) + sample_at(x, y1) + sample_at(x1, y1)) * 0.25
        })?;
        Self::with_gradients(engine, width, height, signal)
    }

    #[inline]
    fn sample_clamped(&self, x: isize, y: isize) -> f32 {
        let cx = x.clamp(0, self.width as isize - 1) as usize;
        let cy = y.clamp(0, self.height as isize - 1) as usize;
        self.signal[cy * self.width + cx]
    }

    /// Catmull-Rom bicubic interpolation preserves high-frequency texture and
    /// grating amplitude near Nyquist during sub-pixel Gauss-Newton refinement.
    #[inline]
    fn warped_cubic(&self, x: f32, y: f32) -> f32 {
        let x = x.clamp(0.0, (self.width - 1) as f32);
        let y = y.clamp(0.0, (self.height - 1) as f32);
        let ix = x.floor() as isize;
        let iy = y.floor() as isize;
        let fx = x - ix as f32;
        let fy = y - iy as f32;
        if fx == 0.0 && fy == 0.0 {
            return self.signal[iy as usize * self.width + ix as usize];
        }
        let w = |t: f32| -> [f32; 4] {
            let t2 = t * t;
            let t3 = t2 * t;
            [
                -0.5 * t + t2 - 0.5 * t3,
                1.0 - 2.5 * t2 + 1.5 * t3,
                0.5 * t + 2.0 * t2 - 1.5 * t3,
                -0.5 * t2 + 0.5 * t3,
            ]
        };
        let wx = w(fx);
        let wy = w(fy);
        let mut sum = 0.0f32;
        for j in 0..4isize {
            let mut row = 0.0f32;
            for i in 0..4isize {
                row += self.sample_clamped(ix + i - 1, iy + j - 1) * wx[i as usize];
            }
            sum += row * wy[j as usize];
        }
        sum.clamp(0.0, 1.0)
    }
}

#[derive(Clone, Copy, Default)]
struct Match {
    vector: Vector,
    cost: f32,
}

struct Grid {
    width: usize,
    height: usize,
    step: usize,
    matches: Vec<Match>,
}

impl Grid {
    fn get(&self, side: usize, x: usize, y: usize) -> Match {
        let row = side * self.height + y.min(self.height - 1);
        self.matches[row * self.width + x.min(self.width - 1)]
    }

    // Choose a trajectory by correspondence at the pixel, not just distance
    // from a block centre. Averaging incompatible vectors smears boundaries.
    fn trajectory(&self, side: usize, frame: &Frame, other: &Frame, x: usize, y: usize) -> Vector {
        let gx = x / self.step;
        let gy = y / self.step;
        let mut best = f32::INFINITY;
        let mut result = Vector::default();
        let pixel = frame.pixels[y * frame.width + x];
        for j in gy..=gy + 1 {
            for i in gx..=gx + 1 {
                let candidate = self.get(side, i, j);
                let v = candidate.vector;
                let px = (x as f32 + v.x).clamp(0.0, (frame.width - 1) as f32);
                let py = (y as f32 + v.y).clamp(0.0, (frame.height - 1) as f32);
                let error = matching_error(pixel, other, px, py);
                let dist = (x.abs_diff(i * self.step) + y.abs_diff(j * self.step)) as f32
                    / self.step as f32;
                let score = error + candidate.cost + dist * 0.005;
                if score < best {
                    best = score;
                    result = v;
                }
            }
        }
        result
    }
}

pub(crate) fn difference(a: [u16; 4], b: [u16; 4]) -> f32 {
    let mut diff = 0;
    for i in 0..4 {
        diff = diff.max(a[i].abs_diff(b[i]));
    }
    f32::from(diff) / 65535.0
}

// Compare the same physical position. Rounding here would systematically
// mark the complementary half-pixel samples on textured edges as occluded.
pub(crate) fn matching_error(pixel: [u16; 4], frame: &Frame, x: f32, y: f32) -> f32 {
    let (dx, dy) = (x.fract(), y.fract());
    let (x, y) = (x as usize, y as usize);
    let p = &frame.pixels;
    let a = y * frame.width + x;
    if dx == 0.0 && dy == 0.0 {
        return difference(pixel, p[a]);
    }
    let b = a + usize::from(x + 1 < frame.width);
    let stride = if y + 1 < frame.height { frame.width } else { 0 };
    let mix = |u: u16, v: u16| f32::from(u) * (1.0 - dx) + f32::from(v) * dx;
    let mut error = 0_f32;
    for c in 0..4 {
        let upper = mix(p[a][c], p[b][c]);
        let lower = mix(p[a + stride][c], p[b + stride][c]);
        error = error.max((f32::from(pixel[c]) - (upper * (1.0 - dy) + lower * dy)).abs());
    }
    error / 65535.0
}

struct Patch<'a> {
    from: &'a Level,
    to: &'a Level,
    x: usize,
    y: usize,
    block: usize,
    radius: i32,
}

impl Patch<'_> {
    fn half_cost(&self, horizontal: bool, positive: bool) -> f32 {
        let (w, h) = (self.from.width, self.from.height);
        let (cols, rows, stride) = if horizontal { (w, h, 1) } else { (h, w, w) };
        let (u, v) = if horizontal {
            (self.x, self.y)
        } else {
            (self.y, self.x)
        };
        let lo = u
            .saturating_sub(self.block / 2)
            .max(if positive { 2 } else { 3 });
        let hi =
            (u + self.block.div_ceil(2)).min(cols.saturating_sub(if positive { 3 } else { 2 }));
        if lo >= hi {
            return f32::INFINITY;
        }
        let start = v.saturating_sub(self.block / 2);
        let end = (v + self.block.div_ceil(2)).min(rows);
        let signal = &self.to.signal;
        let mut sum = 0.0;
        for row in start..end {
            for col in lo..hi {
                let i = if horizontal {
                    row * w + col
                } else {
                    col * w + row
                };
                let j = if positive { i } else { i - stride };
                let half = (20.0 * (signal[j] + signal[j + stride])
                    - 5.0 * (signal[j - stride] + signal[j + 2 * stride])
                    + signal[j - 2 * stride]
                    + signal[j + 3 * stride])
                    / 32.0;
                sum += (self.from.signal[i] - half).abs();
            }
        }
        sum / ((hi - lo) * (end - start)) as f32
    }

    fn cost(&self, dx: i32, dy: i32) -> f32 {
        let w = self.from.width;
        let h = self.from.height;
        if dx.abs() > self.radius
            || dy.abs() > self.radius
            || !(0..w as i32).contains(&(self.x as i32 + dx))
            || !(0..h as i32).contains(&(self.y as i32 + dy))
        {
            return f32::INFINITY;
        }
        let x0 = self
            .x
            .saturating_sub(self.block / 2)
            .max((-dx).max(0) as usize);
        let y0 = self
            .y
            .saturating_sub(self.block / 2)
            .max((-dy).max(0) as usize);
        let x1 = (self.x + self.block.div_ceil(2)).min(w - dx.max(0) as usize);
        let y1 = (self.y + self.block.div_ceil(2)).min(h - dy.max(0) as usize);
        if x0 >= x1 || y0 >= y1 {
            return f32::INFINITY;
        }
        let mut sum = 0.0f32;
        let mut grad = 0.0f32;
        for y in y0..y1 {
            let a = y * w + x0;
            let b = (y as i32 + dy) as usize * w + (x0 as i32 + dx) as usize;
            let len = x1 - x0;
            sum += disc_os_ffi::simd::sum_abs_diff_f32(
                &self.from.signal[a..a + len],
                &self.to.signal[b..b + len],
            );
            grad += disc_os_ffi::simd::sum_abs_diff_f32(
                &self.from.gx[a..a + len],
                &self.to.gx[b..b + len],
            ) + disc_os_ffi::simd::sum_abs_diff_f32(
                &self.from.gy[a..a + len],
                &self.to.gy[b..b + len],
            );
        }
        let area = ((x1 - x0) * (y1 - y0)) as f32;
        (sum + 0.15 * grad) / area
    }

    fn warped_l1(&self, vx: f32, vy: f32) -> f32 {
        let w = self.from.width;
        let h = self.from.height;
        let x0 = self.x.saturating_sub(self.block / 2);
        let y0 = self.y.saturating_sub(self.block / 2);
        let x1 = (self.x + self.block.div_ceil(2)).min(w);
        let y1 = (self.y + self.block.div_ceil(2)).min(h);
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for y in y0..y1 {
            let ty = y as f32 + vy;
            if ty < 0.0 || ty > (h - 1) as f32 {
                continue;
            }
            for x in x0..x1 {
                let tx = x as f32 + vx;
                if tx < 0.0 || tx > (w - 1) as f32 {
                    continue;
                }
                sum += (self.from.signal[y * w + x] - self.to.warped_cubic(tx, ty)).abs();
                count += 1;
            }
        }
        if count == 0 {
            f32::INFINITY
        } else {
            sum / count as f32
        }
    }

    /// Structure-tensor inverse-compositional Gauss-Newton (Lucas-Kanade)
    /// refinement supporting both 2D corners/textures (full 2x2 solve) and
    /// 1D edges/gratings (rank-1 normal-flow solve along dominant gradient).
    fn refine_gauss_newton(&self, initial: Vector) -> (Vector, f32) {
        let w = self.from.width;
        let h = self.from.height;
        let x0 = self.x.saturating_sub(self.block / 2);
        let y0 = self.y.saturating_sub(self.block / 2);
        let x1 = (self.x + self.block.div_ceil(2)).min(w);
        let y1 = (self.y + self.block.div_ceil(2)).min(h);
        let limit = self.radius as f32;
        let mut v = initial;
        let mut best_err = self.warped_l1(v.x, v.y);
        if best_err == 0.0 || !best_err.is_finite() {
            return (v, best_err);
        }
        for _ in 0..4 {
            let (mut sxx, mut sxy, mut syy, mut sxt, mut syt) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for y in y0..y1 {
                let ty = y as f32 + v.y;
                if ty < 0.0 || ty > (h - 1) as f32 {
                    continue;
                }
                for x in x0..x1 {
                    let tx = x as f32 + v.x;
                    if tx < 0.0 || tx > (w - 1) as f32 {
                        continue;
                    }
                    let idx = y * w + x;
                    let gx = f64::from(self.from.gx[idx]);
                    let gy = f64::from(self.from.gy[idx]);
                    let dt = f64::from(self.from.signal[idx] - self.to.warped_cubic(tx, ty));
                    sxx += gx * gx;
                    sxy += gx * gy;
                    syy += gy * gy;
                    sxt += gx * dt;
                    syt += gy * dt;
                }
            }
            let trace = sxx + syy;
            if trace <= 1e-6 {
                break;
            }
            let damp = 1e-4 * trace;
            let (dxx, dyy) = (sxx + damp, syy + damp);
            let det = dxx * dyy - sxy * sxy;
            let (step_x, step_y) = if det > 1e-5 * trace * trace {
                ((dyy * sxt - sxy * syt) / det, (dxx * syt - sxy * sxt) / det)
            } else {
                // Rank-1 structure (pure 1D edge or grating): normal-flow step.
                (sxt / (trace + damp), syt / (trace + damp))
            };
            let step_x = (step_x as f32).clamp(-0.75, 0.75);
            let step_y = (step_y as f32).clamp(-0.75, 0.75);
            if !step_x.is_finite() || !step_y.is_finite() || (step_x.abs() + step_y.abs()) < 1e-3 {
                break;
            }
            // Monotonic backtracking line search guarantees non-degradation.
            let mut accepted = false;
            for scale in [1.0f32, 0.5] {
                let cand = Vector {
                    x: (v.x + step_x * scale).clamp(-limit, limit),
                    y: (v.y + step_y * scale).clamp(-limit, limit),
                };
                let err = self.warped_l1(cand.x, cand.y);
                if err + 1e-6 < best_err {
                    v = cand;
                    best_err = err;
                    accepted = true;
                    break;
                }
            }
            if !accepted {
                break;
            }
        }
        (v, best_err)
    }

    fn search(&self, seed: Option<Vector>, finest: bool) -> Match {
        let (mut dx, mut dy) = (0i32, 0i32);
        let mut cost = self.cost(0, 0);
        // Keep stationary flat patches fixed. The zero candidate is also a
        // fallback when a foreground seed lands on newly exposed background.
        if cost == 0.0 {
            return Match::default();
        }
        let centre = seed.unwrap_or_default();
        let (cx, cy) = (centre.x.round() as i32, centre.y.round() as i32);
        let range = if seed.is_some() { 2 } else { self.radius };
        for y in cy - range..=cy + range {
            for x in cx - range..=cx + range {
                let score = self.cost(x, y);
                if score < cost || (score == cost && x.abs() + y.abs() < dx.abs() + dy.abs()) {
                    (dx, dy, cost) = (x, y, score);
                }
            }
        }
        let eval_candidate = |base_x: i32, base_y: i32, base_cost: f32| -> (Vector, f32) {
            let mut v = Vector {
                x: base_x as f32,
                y: base_y as f32,
            };
            let mut l1 = self.warped_l1(v.x, v.y);
            let refine_1d = |lo: f32, hi: f32| {
                let curvature = lo + hi - 2.0 * base_cost;
                if base_cost == 0.0
                    || !curvature.is_finite()
                    || curvature <= 0.0
                    || base_cost > lo.min(hi)
                {
                    0.0
                } else {
                    (0.5 * (lo - hi) / curvature).clamp(-0.5, 0.5)
                }
            };
            let para = Vector {
                x: base_x as f32
                    + refine_1d(self.cost(base_x - 1, base_y), self.cost(base_x + 1, base_y)),
                y: base_y as f32
                    + refine_1d(self.cost(base_x, base_y - 1), self.cost(base_x, base_y + 1)),
            };
            let para_l1 = self.warped_l1(para.x, para.y);
            if para_l1 < l1 {
                v = para;
                l1 = para_l1;
            }
            if self.radius > 0 {
                let (gn_vec, gn_l1) = self.refine_gauss_newton(v);
                if gn_l1 < l1 {
                    v = gn_vec;
                    l1 = gn_l1;
                }
            }
            (v, l1)
        };
        let (mut best_vec, mut best_l1) = eval_candidate(dx, dy, cost);
        // When a coarse seed lands far from zero on a repeating texture, also
        // test the local small-motion hypothesis around (0, 0) with sub-pixel
        // refinement and prefer the shorter physical displacement when both
        // explain the patch equally well (eliminates wagon-wheel aliasing).
        if seed.is_some() && (dx.abs() > 2 || dy.abs() > 2) {
            let local_r = self.radius.min(2);
            let (mut ldx, mut ldy, mut lcost) = (0i32, 0i32, self.cost(0, 0));
            for y in -local_r..=local_r {
                for x in -local_r..=local_r {
                    let s = self.cost(x, y);
                    if s < lcost || (s == lcost && x.abs() + y.abs() < ldx.abs() + ldy.abs()) {
                        (ldx, ldy, lcost) = (x, y, s);
                    }
                }
            }
            let (lv, ll1) = eval_candidate(ldx, ldy, lcost);
            let score_best = best_l1 + 0.0005 * best_vec.x.hypot(best_vec.y);
            let score_local = ll1 + 0.0005 * lv.x.hypot(lv.y);
            if score_local < score_best {
                best_vec = lv;
                best_l1 = ll1;
                cost = lcost;
            }
        }
        if finest && cost > 0.0 && self.radius > 0 {
            for horizontal in [true, false] {
                for positive in [true, false] {
                    let hcost = self.half_cost(horizontal, positive);
                    if hcost < best_l1.min(cost) {
                        let d = if positive { 0.5 } else { -0.5 };
                        let cand = if horizontal {
                            Vector { x: d, y: 0.0 }
                        } else {
                            Vector { x: 0.0, y: d }
                        };
                        let (gn_vec, gn_l1) = self.refine_gauss_newton(cand);
                        if gn_l1 <= hcost {
                            best_vec = gn_vec;
                            best_l1 = gn_l1;
                        } else {
                            best_vec = cand;
                            best_l1 = hcost;
                        }
                    }
                }
            }
        }
        Match {
            vector: best_vec,
            cost: best_l1.min(cost),
        }
    }
}

#[inline]
fn sample_vector(vectors: &[Vector], width: usize, height: usize, x: f32, y: f32) -> Vector {
    let cx = x.clamp(0.0, (width - 1) as f32);
    let cy = y.clamp(0.0, (height - 1) as f32);
    let ix = cx as usize;
    let iy = cy as usize;
    let ix1 = (ix + 1).min(width - 1);
    let iy1 = (iy + 1).min(height - 1);
    let fx = cx - ix as f32;
    let fy = cy - iy as f32;
    let v00 = vectors[iy * width + ix];
    let v10 = vectors[iy * width + ix1];
    let v01 = vectors[iy1 * width + ix];
    let v11 = vectors[iy1 * width + ix1];
    let top_x = v00.x * (1.0 - fx) + v10.x * fx;
    let bot_x = v01.x * (1.0 - fx) + v11.x * fx;
    let top_y = v00.y * (1.0 - fx) + v10.y * fx;
    let bot_y = v01.y * (1.0 - fx) + v11.y * fx;
    Vector {
        x: top_x * (1.0 - fy) + bot_x * fy,
        y: top_y * (1.0 - fy) + bot_y * fy,
    }
}

impl Engine<'_> {
    fn vectors(&mut self, a: &Frame, b: &Frame) -> Result<Vec<Vector>, String> {
        let extent = a.width.max(a.height);
        let block = (self.options.block_size as usize).min(extent);
        let step = (block / 2).max(1);
        let radius = match self.options.search_radius {
            0 => extent.div_ceil(12),
            r => r as usize,
        }
        .min(extent - 1);
        let base_a = Level::from_frame(self, a)?;
        let base_b = Level::from_frame(self, b)?;
        let mut levels = vec![([base_a, base_b], radius)];
        while let Some((pair, range)) = levels.last() {
            self.check()?;
            if *range <= 4 || pair[0].width.min(pair[0].height) <= 4 {
                break;
            }
            let next_range = range.div_ceil(2);
            // Borrow pair cleanly via index to allow &mut self for accelerator dispatch.
            let idx = levels.len() - 1;
            let (next_l, next_r) = {
                let l_ptr: *const Level = &levels[idx].0[0];
                let r_ptr: *const Level = &levels[idx].0[1];
                // SAFETY: `levels` is not mutated while `smaller()` reads `l_ptr`/`r_ptr`.
                let nl = unsafe { (&*l_ptr).smaller(self)? };
                let nr = unsafe { (&*r_ptr).smaller(self)? };
                (nl, nr)
            };
            levels.push(([next_l, next_r], next_range));
        }
        let mut coarse: Option<Grid> = None;
        for (images, r) in levels.into_iter().rev() {
            let (w, h) = (images[0].width, images[0].height);
            let (width, height) = ((w - 1).div_ceil(step) + 1, (h - 1).div_ceil(step) + 1);
            let matches = self.map_stage(Stage::Motion, width * height * 2, |i| {
                let side = i / (width * height);
                let x = ((i % width) * step).min(w - 1);
                let y = (((i / width) % height) * step).min(h - 1);
                let seed = coarse.as_ref().map(|g| {
                    let v = g
                        .get(side, (x + step) / (step * 2), (y + step) / (step * 2))
                        .vector;
                    Vector {
                        x: v.x * 2.0,
                        y: v.y * 2.0,
                    }
                });
                Patch {
                    from: &images[side],
                    to: &images[1 - side],
                    x,
                    y,
                    radius: r as i32,
                    block,
                }
                .search(seed, w == a.width && h == a.height)
            })?;
            coarse = Some(Grid {
                width,
                height,
                step,
                matches,
            });
        }
        let grid = coarse.ok_or("Missing motion pyramid")?;
        let n = a.pixels.len();
        let frames = [a, b];
        self.map_stage(Stage::Motion, n * 2, |i| {
            let side = i / n;
            grid.trajectory(
                side,
                frames[side],
                frames[1 - side],
                i % a.width,
                (i % n) / a.width,
            )
        })
    }

    pub fn measure_motion(&mut self, a: &Frame, b: &Frame) -> Result<MotionField, String> {
        self.check()?;
        if a.width == 0
            || a.height == 0
            || (a.width, a.height, a.yuv, a.alpha) != (b.width, b.height, b.yuv, b.alpha)
        {
            return Err("Source picture geometry or components changed during restoration".into());
        }
        let n = a.pixels.len();
        let vectors = self.vectors(a, b)?;
        let threshold = self.options.occlusion_threshold;
        let frames = [a, b];
        let (w, h) = (a.width, a.height);
        let tracks = self.map_stage(Stage::Motion, n * 2, |i| {
            let side = i / n;
            let v = vectors[i];
            let x = (i % w) as f32 + v.x;
            let y = ((i % n) / w) as f32 + v.y;
            let hidden = Track {
                offset: Vector::default(),
                confidence: 0.0,
            };
            if x < 0.0 || y < 0.0 || x > (w - 1) as f32 || y > (h - 1) as f32 {
                return hidden;
            }
            let other_vecs = &vectors[(1 - side) * n..(2 - side) * n];
            let j = y.round() as usize * w + x.round() as usize;
            let back_nn = other_vecs[j];
            let back_bi = sample_vector(other_vecs, w, h, x, y);
            let cycle_nn = (v.x + back_nn.x).powi(2) + (v.y + back_nn.y).powi(2);
            let cycle_bi = (v.x + back_bi.x).powi(2) + (v.y + back_bi.y).powi(2);
            let (back, cycle) = if cycle_bi < cycle_nn {
                (back_bi, cycle_bi)
            } else {
                (back_nn, cycle_nn)
            };
            let error = matching_error(frames[side].pixels[i % n], frames[1 - side], x, y);
            let tolerance =
                0.5 + 0.01 * (v.x * v.x + v.y * v.y + back.x * back.x + back.y * back.y);
            if cycle > tolerance || error > threshold {
                return hidden;
            }
            let confidence = (-(error / threshold.max(f32::EPSILON) + cycle / tolerance)).exp();
            Track {
                offset: v,
                confidence,
            }
        })?;
        let hidden = tracks.iter().filter(|p| p.confidence == 0.0).count();
        let change = a
            .pixels
            .iter()
            .zip(&b.pixels)
            .map(|(&p, &q)| f64::from(difference(p, q)))
            .sum::<f64>()
            / n as f64;
        // A moving textured shot can change every pixel. Confirm a large
        // change with failed correspondences or a global colour shift.
        let mut bias = [0i64; 4];
        for (p, q) in a.pixels.iter().zip(&b.pixels) {
            for c in 0..4 {
                bias[c] += i64::from(p[c]) - i64::from(q[c]);
            }
        }
        let shift = bias.iter().map(|v| v.abs()).max().unwrap() as f64 / (65535.0 * n as f64);
        let cut = f64::from(self.options.scene_cut_threshold);
        let is_cut =
            change > 0.0 && change >= cut && (shift >= cut || hidden as f64 / (2 * n) as f64 >= cut);
        self.measurements.motion_pairs += 1;
        if is_cut {
            self.measurements.scene_cuts += 1;
        } else {
            self.measurements.occluded_samples += hidden as u64;
        }
        Ok(MotionField {
            tracks: (!is_cut).then_some(tracks),
        })
    }

    pub fn interval<'f>(&mut self, a: &'f Frame, b: &'f Frame) -> Result<Interval<'f>, String> {
        let field = self.measure_motion(a, b)?;
        Ok(Interval {
            first: a,
            second: b,
            tracks: field.tracks,
        })
    }
}
