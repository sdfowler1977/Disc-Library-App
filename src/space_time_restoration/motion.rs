//! Coarse-to-fine bidirectional registration and visibility.
use super::{Engine, Frame, Interval, Track, Vector};

struct Level {
    width: usize,
    height: usize,
    signal: Vec<f32>,
}

impl Level {
    fn new(frame: &Frame) -> Self {
        let signal = frame
            .pixels
            .iter()
            .map(|p| {
                let [r, g, b, a] = p.map(|v| f32::from(v) / 65535.);
                let intensity = if frame.yuv {
                    r
                } else {
                    0.2126 * r + 0.7152 * g + 0.0722 * b
                };
                intensity * a
            })
            .collect();
        Self {
            width: frame.width,
            height: frame.height,
            signal,
        }
    }

    fn smaller(&self) -> Self {
        let width = self.width.div_ceil(2);
        let height = self.height.div_ceil(2);
        let mut signal = Vec::with_capacity(width * height);
        for y in (0..self.height).step_by(2) {
            let y1 = (y + 1).min(self.height - 1);
            for x in (0..self.width).step_by(2) {
                let x1 = (x + 1).min(self.width - 1);
                signal.push(
                    (self.signal[y * self.width + x]
                        + self.signal[y * self.width + x1]
                        + self.signal[y1 * self.width + x]
                        + self.signal[y1 * self.width + x1])
                        * 0.25,
                );
            }
        }
        Self {
            width,
            height,
            signal,
        }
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
                let px = (x as f32 + v.x).clamp(0., (frame.width - 1) as f32);
                let py = (y as f32 + v.y).clamp(0., (frame.height - 1) as f32);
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

fn difference(a: [u16; 4], b: [u16; 4]) -> f32 {
    let mut diff = 0;
    for i in 0..4 {
        diff = diff.max(a[i].abs_diff(b[i]));
    }
    f32::from(diff) / 65535.
}

// Compare the same physical position. Rounding here would systematically
// mark the complementary half-pixel samples on textured edges as occluded.
fn matching_error(pixel: [u16; 4], frame: &Frame, x: f32, y: f32) -> f32 {
    let (dx, dy) = (x.fract(), y.fract());
    let (x, y) = (x as usize, y as usize);
    let p = &frame.pixels;
    let a = y * frame.width + x;
    if dx == 0. && dy == 0. {
        return difference(pixel, p[a]);
    }
    let b = a + usize::from(x + 1 < frame.width);
    let stride = if y + 1 < frame.height { frame.width } else { 0 };
    let mix = |u: u16, v: u16| f32::from(u) * (1. - dx) + f32::from(v) * dx;
    let mut error = 0_f32;
    for c in 0..4 {
        let upper = mix(p[a][c], p[b][c]);
        let lower = mix(p[a + stride][c], p[b + stride][c]);
        error = error.max((f32::from(pixel[c]) - (upper * (1. - dy) + lower * dy)).abs());
    }
    error / 65535.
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
    // An integer-only search can lock onto a distant repetition when the
    // camera moves a fraction of a pixel. Test the two phases on each axis
    // around the stationary hypothesis with a six-tap half-sample filter.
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
        let mut sum = 0.;
        for row in start..end {
            for col in lo..hi {
                let i = if horizontal {
                    row * w + col
                } else {
                    col * w + row
                };
                let j = if positive { i } else { i - stride };
                let half = (20. * (signal[j] + signal[j + stride])
                    - 5. * (signal[j - stride] + signal[j + 2 * stride])
                    + signal[j - 2 * stride]
                    + signal[j + 3 * stride])
                    / 32.;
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
        let mut sum = 0.;
        for y in y0..y1 {
            let a = y * w + x0;
            let b = (y as i32 + dy) as usize * w + (x0 as i32 + dx) as usize;
            let from = &self.from.signal[a..a + x1 - x0];
            let to = &self.to.signal[b..b + x1 - x0];
            for (&p, &q) in from.iter().zip(to) {
                sum += (p - q).abs();
            }
        }
        sum / ((x1 - x0) * (y1 - y0)) as f32
    }

    fn search(&self, seed: Option<Vector>, finest: bool) -> Match {
        let (mut dx, mut dy) = (0i32, 0i32);
        let mut cost = self.cost(0, 0);
        // Keep stationary flat patches fixed. The zero candidate is also a
        // fallback when a foreground seed lands on newly exposed background.
        if cost == 0. {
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
        // Parabolic residual around the discrete minimum gives fractional
        // source phases for the high-resolution accumulator.
        let refine = |lo: f32, hi: f32| {
            let curvature = lo + hi - 2. * cost;
            if cost == 0. || !curvature.is_finite() || curvature <= 0. || cost > lo.min(hi) {
                0.
            } else {
                0.5 * (lo - hi) / curvature
            }
        };
        let mut best = Match {
            vector: Vector {
                x: dx as f32 + refine(self.cost(dx - 1, dy), self.cost(dx + 1, dy)),
                y: dy as f32 + refine(self.cost(dx, dy - 1), self.cost(dx, dy + 1)),
            },
            cost,
        };
        if finest && cost > 0. && self.radius > 0 {
            for horizontal in [true, false] {
                for positive in [true, false] {
                    let cost = self.half_cost(horizontal, positive);
                    if cost < best.cost {
                        let d = if positive { 0.5 } else { -0.5 };
                        let vector = if horizontal {
                            Vector { x: d, y: 0. }
                        } else {
                            Vector { x: 0., y: d }
                        };
                        best = Match { vector, cost };
                    }
                }
            }
        }
        best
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
        let mut levels = vec![([Level::new(a), Level::new(b)], radius)];
        while let Some(([l, r], range)) = levels.last() {
            self.check()?;
            if *range <= 4 {
                break;
            }
            levels.push(([l.smaller(), r.smaller()], range.div_ceil(2)));
        }
        let mut coarse: Option<Grid> = None;
        for (images, r) in levels.into_iter().rev() {
            let (w, h) = (images[0].width, images[0].height);
            let (width, height) = ((w - 1).div_ceil(step) + 1, (h - 1).div_ceil(step) + 1);
            let matches = self.map(width * height * 2, |i| {
                let side = i / (width * height);
                let x = ((i % width) * step).min(w - 1);
                let y = (((i / width) % height) * step).min(h - 1);
                let seed = coarse.as_ref().map(|g| {
                    let v = g
                        .get(side, (x + step) / (step * 2), (y + step) / (step * 2))
                        .vector;
                    Vector {
                        x: v.x * 2.,
                        y: v.y * 2.,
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
        self.map(n * 2, |i| {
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

    pub fn interval<'f>(&mut self, a: &'f Frame, b: &'f Frame) -> Result<Interval<'f>, String> {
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
        let tracks = self.map(n * 2, |i| {
            let side = i / n;
            let v = vectors[i];
            let x = (i % a.width) as f32 + v.x;
            let y = ((i % n) / a.width) as f32 + v.y;
            let hidden = Track {
                offset: Vector::default(),
                confidence: 0.,
            };
            if x < 0. || y < 0. || x > (a.width - 1) as f32 || y > (a.height - 1) as f32 {
                return hidden;
            }
            let j = y.round() as usize * a.width + x.round() as usize;
            let back = vectors[(1 - side) * n + j];
            let error = matching_error(frames[side].pixels[i % n], frames[1 - side], x, y);
            let cycle = (v.x + back.x).powi(2) + (v.y + back.y).powi(2);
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
        let hidden = tracks.iter().filter(|p| p.confidence == 0.).count();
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
        let shift = bias.iter().map(|v| v.abs()).max().unwrap() as f64 / (65535. * n as f64);
        let cut = f64::from(self.options.scene_cut_threshold);
        let is_cut =
            change > 0. && change >= cut && (shift >= cut || hidden as f64 / (2 * n) as f64 >= cut);
        self.measurements.motion_pairs += 1;
        if is_cut {
            self.measurements.scene_cuts += 1;
        } else {
            self.measurements.occluded_samples += hidden as u64;
        }
        Ok(Interval {
            first: a,
            second: b,
            tracks: (!is_cut).then_some(tracks),
        })
    }
}
