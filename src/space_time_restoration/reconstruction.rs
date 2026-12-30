//! A spatial index for direct, visibility-weighted projection onto the output
//! grid. Each destination pixel gathers its own splats in a fixed order. No
//! floating-point atomics, holes from integer rounding or intermediate resize.
use super::{Engine, Frame, Interval, Track};

const EMPTY: usize = usize::MAX;

struct Point {
    x: f32,
    y: f32,
    weight: f32,
    next: usize,
}

struct Projection {
    heads: Vec<usize>,
    points: Vec<Point>,
}

impl Projection {
    fn new(
        engine: &mut Engine<'_>,
        a: &Frame,
        tracks: &[Track],
        time: f32,
    ) -> Result<Self, String> {
        let n = a.pixels.len();
        let detail = engine.options.detail_strength;
        let mut points = engine.map(tracks.len(), |i| {
            let track = tracks[i];
            let t = if i < n { time } else { 1. - time };
            let v = track.offset;
            let x = (i % a.width) as f32 + t * v.x;
            let y = ((i % n) / a.width) as f32 + t * v.y;
            // At source instants, only an observation on a complementary
            // sampling phase can add resolution. Keep unsupported pixels on
            // their own side of an occlusion, with no cross-fade.
            let phase = (v.x - v.x.round()).abs().max((v.y - v.y.round()).abs()) * 2.;
            let weight = if track.confidence == 0. {
                if t < 0.5 || (t == 0.5 && i < n) {
                    1. - t
                } else {
                    0.
                }
            } else {
                (1. - t + t * detail * phase) * (1. - t + t * track.confidence)
            };
            Point {
                x,
                y,
                weight,
                next: EMPTY,
            }
        })?;
        let mut heads = vec![EMPTY; n];
        for (i, p) in points.iter_mut().enumerate() {
            if p.weight == 0. {
                continue;
            }
            let bin = p.y as usize * a.width + p.x as usize;
            p.next = heads[bin];
            heads[bin] = i;
        }
        Ok(Self { heads, points })
    }
}

// Linear at zero detail. The interpolating cubic's negative lobes restore
// edge contrast at higher strengths. Constrain the result to the local range.
fn kernel(distance: f32, detail: f32) -> f32 {
    let d = distance.abs();
    if d >= 2. {
        return 0.;
    }
    let linear = (1. - d).max(0.);
    let cubic = if d < 1. {
        ((1.5 * d - 2.5) * d) * d + 1.
    } else {
        -0.5 * (d - 1.) * (d - 2.) * (d - 2.)
    };
    linear + detail * (cubic - linear)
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
            sum: [0.; 4],
            low: [u16::MAX; 4],
            high: [0; 4],
            weight: 0.,
            coverage: 0.,
        }
    }
}

impl Accumulator {
    fn add(&mut self, pixel: [u16; 4], weight: f32) {
        if weight == 0. {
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

    fn pixel(self) -> [u16; 4] {
        std::array::from_fn(|c| {
            let divisor = if c == 3 { self.weight } else { self.coverage };
            if divisor <= 0. {
                return 0;
            }
            (self.sum[c] / divisor)
                .round()
                .clamp(f32::from(self.low[c]), f32::from(self.high[c])) as u16
        })
    }
}

impl Engine<'_> {
    pub fn still(&mut self, frame: &Frame) -> Result<Frame, String> {
        self.render(
            &Interval {
                first: frame,
                second: frame,
                tracks: None,
            },
            0.,
        )
    }

    pub fn render(&mut self, interval: &Interval<'_>, time: f32) -> Result<Frame, String> {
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
        let projected = interval
            .tracks
            .as_ref()
            .map(|tracks| Projection::new(self, a, tracks, time))
            .transpose()?;
        // Only the outgoing shot is visible until the next source timestamp.
        let nearest = if time == 1. || (projected.is_some() && time > 0.5) {
            b
        } else {
            a
        };
        let pixels = self.map(len, |i| {
            let coord = |pos: usize, input: usize, output: usize| {
                ((pos as f32 + 0.5) * input as f32 / output as f32 - 0.5)
                    .clamp(0., (input - 1) as f32)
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
                            let pixel = if j < a.pixels.len() {
                                a.pixels[j]
                            } else {
                                b.pixels[j - a.pixels.len()]
                            };
                            sum.add(pixel, weight);
                            j = p.next;
                        }
                    }
                }
                // Signed lobes by themselves do not constitute coverage.
                if sum.weight > 0.125 {
                    return sum.pixel();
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
            spatial.pixel()
        })?;
        Ok(Frame {
            width,
            height,
            pixels,
            yuv: a.yuv,
            alpha: a.alpha,
        })
    }
}
