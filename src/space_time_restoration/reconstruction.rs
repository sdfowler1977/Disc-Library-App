//! Multi-frame continuous cubic-Hermite trajectory projection and residual
//! iterative back-projection (IBP) onto the output grid, with accelerator
//! dispatch and deterministic multicore CPU fallback.
use super::motion::matching_error;
use super::{Engine, Frame, Interval, IntervalRef, Stage, Track, Vector};

const EMPTY: usize = usize::MAX;

const RESIDUAL_GAUSS_3X3: [f32; 9] = [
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

struct Point {
    x: f32,
    y: f32,
    weight: f32,
    source_id: u8,
    pixel_idx: u32,
    next: usize,
}

struct Projection {
    heads: Vec<usize>,
    points: Vec<Point>,
}

/// Evaluate cubic Hermite displacement from `0` to `v` with endpoint tangents
/// `m0` (at t=0) and `m1` (at t=1). For constant velocity (`m0 = m1 = v`),
/// this reduces identically to `t * v`.
#[inline]
fn hermite_displacement(v: Vector, m0: Vector, m1: Vector, t: f32) -> Vector {
    let t2 = t * t;
    let t3 = t2 * t;
    let h01 = 3.0 * t2 - 2.0 * t3;
    let h10 = t3 - 2.0 * t2 + t;
    let h11 = t3 - t2;
    Vector {
        x: h01 * v.x + h10 * m0.x + h11 * m1.x,
        y: h01 * v.y + h10 * m0.y + h11 * m1.y,
    }
}

#[inline]
fn velocities_consistent(a: Vector, b: Vector) -> bool {
    let diff = (a.x - b.x).hypot(a.y - b.y);
    let mag = a.x.hypot(a.y).max(b.x.hypot(b.y));
    diff <= 0.65 * mag + 2.0
}

impl Projection {
    fn new(
        engine: &mut Engine<'_>,
        prev: Option<IntervalRef<'_>>,
        current: IntervalRef<'_>,
        next: Option<IntervalRef<'_>>,
        tracks: &[Track],
        time: f32,
    ) -> Result<Self, String> {
        let a = current.first;
        let b = current.second;
        let w = a.width;
        let h = a.height;
        let n = a.pixels.len();
        let detail = engine.options.detail_strength;
        let occlusion = engine.options.occlusion_threshold;

        let prev_tracks = prev
            .filter(|p| !p.is_cut() && p.first.width == w && p.first.height == h)
            .and_then(|p| p.tracks.map(|t| (p.first, t)));
        let next_tracks = next
            .filter(|nx| !nx.is_cut() && nx.second.width == w && nx.second.height == h)
            .and_then(|nx| nx.tracks.map(|t| (nx.second, t)));

        // Core pair (F_k and F_{k+1}) with continuous cubic-Hermite trajectories
        // when adjacent same-shot intervals provide consistent velocities.
        let mut points = engine.map_stage(Stage::Reconstruction, tracks.len(), |i| {
            let track = tracks[i];
            let from_first = i < n;
            let pidx = i % n;
            let px = (pidx % w) as f32;
            let py = (pidx / w) as f32;
            let t = if from_first { time } else { 1.0 - time };
            let v = track.offset;
            let disp = if track.confidence == 0.0 {
                Vector {
                    x: t * v.x,
                    y: t * v.y,
                }
            } else if from_first {
                let m0 = prev_tracks
                    .map(|(_, pt)| pt[n + pidx])
                    .filter(|bt| bt.confidence > 0.25)
                    .map(|bt| Vector {
                        x: -bt.offset.x,
                        y: -bt.offset.y,
                    })
                    .filter(|&vin| velocities_consistent(vin, v))
                    .map_or(v, |vin| Vector {
                        x: 0.5 * (vin.x + v.x),
                        y: 0.5 * (vin.y + v.y),
                    });
                let dst_x = (px + v.x).round().clamp(0.0, (w - 1) as f32) as usize;
                let dst_y = (py + v.y).round().clamp(0.0, (h - 1) as f32) as usize;
                let m1 = next_tracks
                    .map(|(_, nt)| nt[dst_y * w + dst_x])
                    .filter(|ft| ft.confidence > 0.25 && velocities_consistent(ft.offset, v))
                    .map_or(v, |ft| Vector {
                        x: 0.5 * (v.x + ft.offset.x),
                        y: 0.5 * (v.y + ft.offset.y),
                    });
                hermite_displacement(v, m0, m1, t)
            } else {
                // Backward trajectory from F_{k+1} at s = 1 - t toward F_k.
                let m0 = next_tracks
                    .map(|(_, nt)| nt[pidx])
                    .filter(|ft| ft.confidence > 0.25)
                    .map(|ft| Vector {
                        x: -ft.offset.x,
                        y: -ft.offset.y,
                    })
                    .filter(|&vin| velocities_consistent(vin, v))
                    .map_or(v, |vin| Vector {
                        x: 0.5 * (vin.x + v.x),
                        y: 0.5 * (vin.y + v.y),
                    });
                let dst_x = (px + v.x).round().clamp(0.0, (w - 1) as f32) as usize;
                let dst_y = (py + v.y).round().clamp(0.0, (h - 1) as f32) as usize;
                let m1 = prev_tracks
                    .map(|(_, pt)| pt[n + dst_y * w + dst_x])
                    .filter(|bt| bt.confidence > 0.25 && velocities_consistent(bt.offset, v))
                    .map_or(v, |bt| Vector {
                        x: 0.5 * (v.x + bt.offset.x),
                        y: 0.5 * (v.y + bt.offset.y),
                    });
                hermite_displacement(v, m0, m1, t)
            };
            let x = (px + disp.x).clamp(0.0, (w - 1) as f32);
            let y = (py + disp.y).clamp(0.0, (h - 1) as f32);
            // At source instants, only an observation on a complementary
            // sampling phase can add resolution. Keep unsupported pixels on
            // their own side of an occlusion, with no cross-fade.
            let phase = (v.x - v.x.round()).abs().max((v.y - v.y.round()).abs()) * 2.0;
            let weight = if track.confidence == 0.0 {
                if t < 0.5 || (t == 0.5 && from_first) {
                    1.0 - t
                } else {
                    0.0
                }
            } else {
                (1.0 - t + t * detail * phase) * (1.0 - t + t * track.confidence)
            };
            Point {
                x,
                y,
                weight,
                source_id: if from_first { 0 } else { 1 },
                pixel_idx: pidx as u32,
                next: EMPTY,
            }
        })?;

        // Multi-frame sub-pixel observation gathering from F_{k-1} and F_{k+2}
        // when detail reconstruction is active and adjacent intervals belong to
        // the same continuous shot.
        if detail > 0.0 {
            if let Some((prev_frame, pt)) = prev_tracks {
                let extra_prev = engine.map_stage(Stage::Reconstruction, n, |pidx| {
                    let tr_p = pt[pidx];
                    if tr_p.confidence < 0.35 {
                        return None;
                    }
                    let px = (pidx % w) as f32;
                    let py = (pidx / w) as f32;
                    let qx = px + tr_p.offset.x;
                    let qy = py + tr_p.offset.y;
                    if qx < 0.0 || qy < 0.0 || qx > (w - 1) as f32 || qy > (h - 1) as f32 {
                        return None;
                    }
                    let q_idx = qy.round() as usize * w + qx.round() as usize;
                    let tr_c = tracks[q_idx];
                    if tr_c.confidence < 0.35 || !velocities_consistent(tr_p.offset, tr_c.offset) {
                        return None;
                    }
                    let err = matching_error(prev_frame.pixels[pidx], a, qx, qy);
                    if err > occlusion {
                        return None;
                    }
                    let m0 = Vector {
                        x: 0.5 * (tr_p.offset.x + tr_c.offset.x),
                        y: 0.5 * (tr_p.offset.y + tr_c.offset.y),
                    };
                    let disp = hermite_displacement(tr_c.offset, m0, tr_c.offset, time);
                    let x = qx + disp.x;
                    let y = qy + disp.y;
                    if x < 0.0 || y < 0.0 || x > (w - 1) as f32 || y > (h - 1) as f32 {
                        return None;
                    }
                    let total_dx = x - px;
                    let total_dy = y - py;
                    let phase = (total_dx - total_dx.round())
                        .abs()
                        .max((total_dy - total_dy.round()).abs())
                        * 2.0;
                    let photo = 1.0 - (err / occlusion.max(f32::EPSILON)).min(1.0);
                    let weight = 0.45
                        * detail
                        * tr_p.confidence
                        * tr_c.confidence
                        * photo
                        * (1.0 - 0.5 * time)
                        * (0.25 + 0.75 * phase);
                    (weight > 0.01).then_some(Point {
                        x,
                        y,
                        weight,
                        source_id: 2,
                        pixel_idx: pidx as u32,
                        next: EMPTY,
                    })
                })?;
                points.extend(extra_prev.into_iter().flatten());
            }

            if let Some((next_frame, nt)) = next_tracks {
                let extra_next = engine.map_stage(Stage::Reconstruction, n, |pidx| {
                    let tr_n = nt[n + pidx];
                    if tr_n.confidence < 0.35 {
                        return None;
                    }
                    let px = (pidx % w) as f32;
                    let py = (pidx / w) as f32;
                    let qx = px + tr_n.offset.x;
                    let qy = py + tr_n.offset.y;
                    if qx < 0.0 || qy < 0.0 || qx > (w - 1) as f32 || qy > (h - 1) as f32 {
                        return None;
                    }
                    let q_idx = qy.round() as usize * w + qx.round() as usize;
                    let tr_c = tracks[n + q_idx];
                    if tr_c.confidence < 0.35 || !velocities_consistent(tr_n.offset, tr_c.offset) {
                        return None;
                    }
                    let err = matching_error(next_frame.pixels[pidx], b, qx, qy);
                    if err > occlusion {
                        return None;
                    }
                    let m0 = Vector {
                        x: 0.5 * (tr_n.offset.x + tr_c.offset.x),
                        y: 0.5 * (tr_n.offset.y + tr_c.offset.y),
                    };
                    let disp = hermite_displacement(tr_c.offset, m0, tr_c.offset, 1.0 - time);
                    let x = qx + disp.x;
                    let y = qy + disp.y;
                    if x < 0.0 || y < 0.0 || x > (w - 1) as f32 || y > (h - 1) as f32 {
                        return None;
                    }
                    let total_dx = x - px;
                    let total_dy = y - py;
                    let phase = (total_dx - total_dx.round())
                        .abs()
                        .max((total_dy - total_dy.round()).abs())
                        * 2.0;
                    let photo = 1.0 - (err / occlusion.max(f32::EPSILON)).min(1.0);
                    let weight = 0.45
                        * detail
                        * tr_n.confidence
                        * tr_c.confidence
                        * photo
                        * (0.5 + 0.5 * time)
                        * (0.25 + 0.75 * phase);
                    (weight > 0.01).then_some(Point {
                        x,
                        y,
                        weight,
                        source_id: 3,
                        pixel_idx: pidx as u32,
                        next: EMPTY,
                    })
                })?;
                points.extend(extra_next.into_iter().flatten());
            }
        }

        let mut heads = vec![EMPTY; n];
        for (i, p) in points.iter_mut().enumerate() {
            if p.weight <= 0.0 {
                continue;
            }
            let bx = (p.x as usize).min(w - 1);
            let by = (p.y as usize).min(h - 1);
            let bin = by * w + bx;
            p.next = heads[bin];
            heads[bin] = i;
        }
        Ok(Self { heads, points })
    }
}

// Linear at zero detail. The interpolating cubic's negative lobes restore
// edge contrast at higher strengths. Constrain the result to the local range.
#[inline]
fn kernel(distance: f32, detail: f32) -> f32 {
    let d = distance.abs();
    if d >= 2.0 {
        return 0.0;
    }
    let linear = (1.0 - d).max(0.0);
    let cubic = if d < 1.0 {
        ((1.5 * d - 2.5) * d) * d + 1.0
    } else {
        -0.5 * (d - 1.0) * (d - 2.0) * (d - 2.0)
    };
    linear + detail * (cubic - linear)
}

#[inline]
fn ibp_kernel(dx: f32, dy: f32) -> f32 {
    let r2 = dx * dx + dy * dy;
    if r2 >= 4.0 {
        0.0
    } else {
        (-r2 / 0.85).exp()
    }
}

struct Accumulator {
    sum: [f32; 4],
    low: [u16; 4],
    high: [u16; 4],
    weight: f32,
    coverage: f32,
}

impl Default for Accumulator {
    fn default() -> Self {
        Self {
            sum: [0.0; 4],
            low: [u16::MAX; 4],
            high: [0; 4],
            weight: 0.0,
            coverage: 0.0,
        }
    }
}

impl Accumulator {
    fn add(&mut self, pixel: [u16; 4], weight: f32) {
        if weight == 0.0 {
            return;
        }
        let alpha = f32::from(pixel[3]);
        self.weight += weight;
        self.coverage += weight * alpha;
        for (c, &value) in pixel.iter().enumerate() {
            // Use premultiplied samples for filtering. Invisible colour must
            // never leak through a transparent edge.
            let scale = if c == 3 { weight } else { weight * alpha };
            self.sum[c] += scale * f32::from(value);
            self.low[c] = self.low[c].min(value);
            self.high[c] = self.high[c].max(value);
        }
    }

    fn finish(self) -> ([u16; 4], [u16; 4], [u16; 4]) {
        let pixel = std::array::from_fn(|c| {
            let divisor = if c == 3 { self.weight } else { self.coverage };
            if divisor <= 0.0 {
                return 0;
            }
            (self.sum[c] / divisor)
                .round()
                .clamp(f32::from(self.low[c]), f32::from(self.high[c])) as u16
        });
        (pixel, self.low, self.high)
    }
}

#[inline]
fn to_premul_f32(p: [u16; 4]) -> [f32; 4] {
    let a = f32::from(p[3]) / 65535.0;
    [
        (f32::from(p[0]) / 65535.0) * a,
        (f32::from(p[1]) / 65535.0) * a,
        (f32::from(p[2]) / 65535.0) * a,
        a,
    ]
}

#[inline]
fn from_premul_f32(p: [f32; 4], low: [u16; 4], high: [u16; 4]) -> [u16; 4] {
    let a = p[3].clamp(0.0, 1.0);
    let a_u16 = (a * 65535.0)
        .round()
        .clamp(f32::from(low[3]), f32::from(high[3])) as u16;
    if a <= 1e-6 {
        return [low[0], low[1], low[2], a_u16];
    }
    let inv_a = 1.0 / a;
    [
        ((p[0] * inv_a).clamp(0.0, 1.0) * 65535.0)
            .round()
            .clamp(f32::from(low[0]), f32::from(high[0])) as u16,
        ((p[1] * inv_a).clamp(0.0, 1.0) * 65535.0)
            .round()
            .clamp(f32::from(low[1]), f32::from(high[1])) as u16,
        ((p[2] * inv_a).clamp(0.0, 1.0) * 65535.0)
            .round()
            .clamp(f32::from(low[2]), f32::from(high[2])) as u16,
        a_u16,
    ]
}

/// Forward imaging PSF: simulate a low-resolution sensor sample from the
/// current high-resolution estimate at continuous high-resolution coordinates.
#[inline]
fn sample_hr_psf(
    hr: &[[f32; 4]],
    w: usize,
    h: usize,
    hx: f32,
    hy: f32,
    scale_x: f32,
    scale_y: f32,
) -> [f32; 4] {
    let rx = (scale_x * 0.75).ceil().max(1.0) as isize;
    let ry = (scale_y * 0.75).ceil().max(1.0) as isize;
    let sig_x = (0.5 * scale_x).max(0.55);
    let sig_y = (0.5 * scale_y).max(0.55);
    let inv_2sx2 = 0.5 / (sig_x * sig_x);
    let inv_2sy2 = 0.5 / (sig_y * sig_y);
    let cx = hx.round() as isize;
    let cy = hy.round() as isize;
    let mut acc = [0.0f32; 4];
    let mut wsum = 0.0f32;
    for dy in -ry..=ry {
        let yy = (cy + dy).clamp(0, h as isize - 1) as usize;
        let wy = (-((yy as f32 - hy).powi(2)) * inv_2sy2).exp();
        let row = yy * w;
        for dx in -rx..=rx {
            let xx = (cx + dx).clamp(0, w as isize - 1) as usize;
            let wt = wy * (-((xx as f32 - hx).powi(2)) * inv_2sx2).exp();
            let px = hr[row + xx];
            for c in 0..4 {
                acc[c] += px[c] * wt;
            }
            wsum += wt;
        }
    }
    if wsum > 0.0 {
        let inv = 1.0 / wsum;
        for v in &mut acc {
            *v *= inv;
        }
    }
    acc
}

impl Engine<'_> {
    pub fn still(&mut self, frame: &Frame) -> Result<Frame, String> {
        let interval = IntervalRef {
            first: frame,
            second: frame,
            tracks: None,
        };
        self.render_window(None, interval, None, 0.0)
    }

    pub fn render(&mut self, interval: &Interval<'_>, time: f32) -> Result<Frame, String> {
        self.render_window(None, interval.as_ref(), None, time)
    }

    pub fn render_window(
        &mut self,
        prev: Option<IntervalRef<'_>>,
        interval: IntervalRef<'_>,
        next: Option<IntervalRef<'_>>,
        time: f32,
    ) -> Result<Frame, String> {
        if !(0.0..=1.0).contains(&time) {
            return Err("Invalid interpolation time".into());
        }
        let (a, b) = (interval.first, interval.second);
        let (width, height) = self.options.dimensions(a.width, a.height)?;
        let (width, height) = (width as usize, height as usize);
        let len = width
            .checked_mul(height)
            .ok_or("Output picture size overflow")?;
        let detail = self.options.detail_strength;

        let has_prev = prev.is_some_and(|p| !p.is_cut());
        let has_next = next.is_some_and(|nx| !nx.is_cut());
        let projected = interval
            .tracks
            .map(|tracks| Projection::new(self, prev, interval, next, tracks, time))
            .transpose()?;
        if projected.is_some() && (has_prev || has_next) {
            self.measurements.multi_frame_windows += 1;
        }

        // Only the outgoing shot is visible until the next source timestamp.
        let nearest = if time == 1.0 || (projected.is_some() && time > 0.5) {
            b
        } else {
            a
        };

        // For 2x spatial-only frames (still pictures or scene cuts), attempt
        // native accelerator 2x bicubic resampling with deterministic CPU fallback.
        if projected.is_none()
            && detail > 0.0
            && width == a.width * 2
            && height == a.height * 2
        {
            let channels = if a.alpha { 4 } else { 3 };
            let mut hw_planes: Vec<Vec<f32>> = Vec::with_capacity(channels);
            let mut all_ok = true;
            for c in 0..channels {
                let src_plane: Vec<f32> = nearest
                    .pixels
                    .iter()
                    .map(|p| f32::from(p[c]) / 65535.0)
                    .collect();
                if let Some(up) =
                    self.resample_2x_stage(Stage::Reconstruction, &src_plane, a.width, a.height)
                {
                    hw_planes.push(up);
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok && hw_planes.len() == channels {
                let pixels = self.map_stage(Stage::Reconstruction, len, |i| {
                    let coord = |pos: usize, input: usize, output: usize| {
                        ((pos as f32 + 0.5) * input as f32 / output as f32 - 0.5)
                            .clamp(0.0, (input - 1) as f32)
                    };
                    let x = coord(i % width, a.width, width);
                    let y = coord(i / width, a.height, height);
                    let x0 = (x as usize).saturating_sub(1);
                    let y0 = (y as usize).saturating_sub(1);
                    let x1 = (x as usize + 1).min(a.width - 1);
                    let y1 = (y as usize + 1).min(a.height - 1);
                    let mut low = [u16::MAX; 4];
                    let mut high = [0u16; 4];
                    for row in y0..=y1 {
                        for col in x0..=x1 {
                            let p = nearest.pixels[row * a.width + col];
                            for ch in 0..4 {
                                low[ch] = low[ch].min(p[ch]);
                                high[ch] = high[ch].max(p[ch]);
                            }
                        }
                    }
                    std::array::from_fn(|c| {
                        if c < channels {
                            (hw_planes[c][i].clamp(0.0, 1.0) * 65535.0)
                                .round()
                                .clamp(f32::from(low[c]), f32::from(high[c]))
                                as u16
                        } else {
                            u16::MAX
                        }
                    })
                })?;
                self.measurements.frames_rendered += 1;
                return Ok(Frame {
                    width,
                    height,
                    pixels,
                    yuv: a.yuv,
                    alpha: a.alpha,
                });
            }
        }

        let prev_frame = prev.map(|p| p.first);
        let next_frame = next.map(|nx| nx.second);
        let source_pixel = |source_id: u8, pixel_idx: usize| -> [u16; 4] {
            match source_id {
                0 => a.pixels[pixel_idx],
                1 => b.pixels[pixel_idx],
                2 => prev_frame.map_or(a.pixels[pixel_idx], |f| f.pixels[pixel_idx]),
                _ => next_frame.map_or(b.pixels[pixel_idx], |f| f.pixels[pixel_idx]),
            }
        };

        let gathered = self.map_stage(Stage::Reconstruction, len, |i| {
            let coord = |pos: usize, input: usize, output: usize| {
                ((pos as f32 + 0.5) * input as f32 / output as f32 - 0.5)
                    .clamp(0.0, (input - 1) as f32)
            };
            let x = coord(i % width, a.width, width);
            let y = coord(i / width, a.height, height);
            let x0 = (x as usize).saturating_sub(2);
            let y0 = (y as usize).saturating_sub(2);
            let x1 = (x as usize + 2).min(a.width - 1);
            let y1 = (y as usize + 2).min(a.height - 1);
            if let Some(grid) = &projected {
                let mut sum = Accumulator::default();
                for row in y0..=y1 {
                    for col in x0..=x1 {
                        let index = row * a.width + col;
                        let mut j = grid.heads[index];
                        while j != EMPTY {
                            let p = &grid.points[j];
                            let weight =
                                kernel(p.x - x, detail) * kernel(p.y - y, detail) * p.weight;
                            let pixel = source_pixel(p.source_id, p.pixel_idx as usize);
                            sum.add(pixel, weight);
                            j = p.next;
                        }
                    }
                }
                // Signed lobes by themselves do not constitute coverage.
                if sum.weight > 0.125 {
                    let (px, low, high) = sum.finish();
                    return (px, low, high, true);
                }
            }
            let mut spatial = Accumulator::default();
            for row in y0..=y1 {
                let ky = kernel(row as f32 - y, detail);
                for col in x0..=x1 {
                    let local = ky * kernel(col as f32 - x, detail);
                    spatial.add(nearest.pixels[row * a.width + col], local);
                }
            }
            let (px, low, high) = spatial.finish();
            (px, low, high, false)
        })?;

        // Stage 2: Residual Motion Splatting / Iterative Back-Projection (IBP).
        // Projects the current high-resolution estimate back through the imaging
        // PSF to every contributing multi-frame observation, back-projects the
        // residual, filters via accelerator-dispatched 3x3 PSF regularization,
        // and clamps strictly to the local spatio-temporal sample bounds.
        let mut pixels: Vec<[u16; 4]> = Vec::with_capacity(len);
        if let Some(grid) = &projected {
            if detail > 0.0 {
                let upscaling = width > a.width || height > a.height;
                let iters = if upscaling { 2usize } else { 1usize };
                let step = if upscaling {
                    0.45 * detail
                } else {
                    0.20 * detail
                };
                let scale_x = width as f32 / a.width as f32;
                let scale_y = height as f32 / a.height as f32;
                let mut hr: Vec<[f32; 4]> = gathered
                    .iter()
                    .map(|(px, _, _, _)| to_premul_f32(*px))
                    .collect();
                let active_channels = if a.alpha { 4 } else { 3 };

                for _ in 0..iters {
                    self.check()?;
                    let residuals =
                        self.map_stage(Stage::Reconstruction, grid.points.len(), |j| {
                            let p = &grid.points[j];
                            if p.weight <= 0.0 {
                                return [0.0f32; 4];
                            }
                            let hx = ((p.x + 0.5) * scale_x - 0.5).clamp(0.0, (width - 1) as f32);
                            let hy = ((p.y + 0.5) * scale_y - 0.5).clamp(0.0, (height - 1) as f32);
                            let sim = sample_hr_psf(&hr, width, height, hx, hy, scale_x, scale_y);
                            let obs = to_premul_f32(source_pixel(p.source_id, p.pixel_idx as usize));
                            [
                                obs[0] - sim[0],
                                obs[1] - sim[1],
                                obs[2] - sim[2],
                                obs[3] - sim[3],
                            ]
                        })?;

                    let backproj = self.map_stage(Stage::Reconstruction, len, |i| {
                        if !gathered[i].3 {
                            return [0.0f32; 4];
                        }
                        let coord = |pos: usize, input: usize, output: usize| {
                            ((pos as f32 + 0.5) * input as f32 / output as f32 - 0.5)
                                .clamp(0.0, (input - 1) as f32)
                        };
                        let x = coord(i % width, a.width, width);
                        let y = coord(i / width, a.height, height);
                        let x0 = (x as usize).saturating_sub(2);
                        let y0 = (y as usize).saturating_sub(2);
                        let x1 = (x as usize + 2).min(a.width - 1);
                        let y1 = (y as usize + 2).min(a.height - 1);
                        let mut acc = [0.0f32; 4];
                        let mut wsum = 0.0f32;
                        for row in y0..=y1 {
                            for col in x0..=x1 {
                                let mut j = grid.heads[row * a.width + col];
                                while j != EMPTY {
                                    let p = &grid.points[j];
                                    let w = ibp_kernel(p.x - x, p.y - y) * p.weight;
                                    if w > 0.0 {
                                        let r = residuals[j];
                                        for c in 0..4 {
                                            acc[c] += r[c] * w;
                                        }
                                        wsum += w;
                                    }
                                    j = p.next;
                                }
                            }
                        }
                        if wsum > 1e-4 {
                            let inv = 1.0 / wsum;
                            [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv]
                        } else {
                            [0.0; 4]
                        }
                    })?;

                    // Accelerator-dispatched 3x3 PSF regularization on each active
                    // residual plane, with exact deterministic multicore CPU fallback.
                    let mut smoothed: Vec<Vec<f32>> = Vec::with_capacity(active_channels);
                    for c in 0..active_channels {
                        let plane: Vec<f32> = backproj.iter().map(|r| r[c]).collect();
                        let filtered = self.convolve_stage(
                            Stage::Reconstruction,
                            &plane,
                            width,
                            height,
                            1,
                            1,
                            &RESIDUAL_GAUSS_3X3,
                        )?;
                        smoothed.push(filtered);
                    }

                    for i in 0..len {
                        if !gathered[i].3 {
                            continue;
                        }
                        let ox = i % width;
                        let oy = i / width;
                        let interior = ox > 0 && oy > 0 && ox + 1 < width && oy + 1 < height;
                        for c in 0..active_channels {
                            let delta = if interior {
                                smoothed[c][i]
                            } else {
                                backproj[i][c]
                            };
                            hr[i][c] = (hr[i][c] + step * delta).clamp(0.0, 1.0);
                        }
                    }
                    self.measurements.ibp_iterations += 1;
                }

                for i in 0..len {
                    let (base, low, high, supported) = gathered[i];
                    if supported {
                        pixels.push(from_premul_f32(hr[i], low, high));
                    } else {
                        pixels.push(base);
                    }
                }
            } else {
                pixels.extend(gathered.into_iter().map(|(px, _, _, _)| px));
            }
        } else {
            pixels.extend(gathered.into_iter().map(|(px, _, _, _)| px));
        }

        self.measurements.frames_rendered += 1;
        Ok(Frame {
            width,
            height,
            pixels,
            yuv: a.yuv,
            alpha: a.alpha,
        })
    }
}
