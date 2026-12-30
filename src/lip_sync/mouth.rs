use super::{storage, Region, R};

/// Exposure-relative mouth aperture and inter-picture motion measured on
/// the display interval, in milliseconds, of one actual decoded picture.
#[derive(Clone, Copy, Debug)]
pub struct Picture {
    pub start_ms: f64,
    pub end_ms: f64,
    pub aperture: f64,
    pub motion: f64,
}

impl Region {
    pub fn validate(self) -> R<()> {
        if ![self.x, self.y, self.width, self.height]
            .iter()
            .all(|n| (0.0..=1.0).contains(n))
            || self.width == 0.0
            || self.height == 0.0
            || self.x + self.width > 1.0
            || self.y + self.height > 1.0
        {
            return Err(
                "Mouth rectangle must have positive area inside the normalized picture".into(),
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Rect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

impl Rect {
    fn center(self) -> (f64, f64) {
        (
            (self.x as f64 + self.w as f64 / 2.),
            (self.y as f64 + self.h as f64 / 2.),
        )
    }
}

/// The detector searches for a horizontal dark opening with brighter
/// cheeks and chin and a red lip edge. An integral image lets it compare
/// candidate widths at the same cost. The tracked rectangle acts as a
/// spatial prior through closures, and can be fixed for a particular speaker.
pub struct MouthTracker {
    width: usize,
    height: usize,
    step: usize,
    grid: (usize, usize),
    fixed: bool,
    region: Rect,
    previous: Vec<f32>,
    current: Vec<f32>,
    integral: Vec<[f32; 2]>,
    seen: bool,
}

impl MouthTracker {
    pub fn new(
        width: usize,
        height: usize,
        analysis_width: usize,
        region: Option<Region>,
    ) -> R<Self> {
        if width < 4
            || height < 4
            || width
                .checked_mul(height)
                .and_then(|n| n.checked_mul(3))
                .is_none()
        {
            return Err("Invalid picture dimensions for mouth analysis".into());
        }
        if let Some(r) = region {
            r.validate()?;
        }
        let step = if analysis_width == 0 {
            1
        } else {
            width.div_ceil(analysis_width)
        };
        let (w, h) = (width / step, height / step);
        if w < 4 || h < 4 {
            return Err("Increase analysis_width to resolve the mouth".into());
        }
        let r = region.unwrap_or(Region {
            x: 0.32,
            y: 0.55,
            width: 0.36,
            height: 0.25,
        });
        let x = (r.x * w as f64) as usize;
        let y = (r.y * h as f64) as usize;
        let rect = Rect {
            x,
            y,
            w: (((r.x + r.width) * w as f64).ceil() as usize).min(w) - x,
            h: (((r.y + r.height) * h as f64).ceil() as usize).min(h) - y,
        };
        if rect.w < 2 || rect.h < 2 {
            return Err("Mouth region is too small at this analysis width".into());
        }
        Ok(Self {
            width,
            height,
            step,
            grid: (w, h),
            fixed: region.is_some(),
            region: rect,
            previous: storage(w * h, 0.)?,
            current: storage(w * h, 0.)?,
            integral: storage((w + 1) * (h + 1), [0.; 2])?,
            seen: false,
        })
    }

    pub fn region(&self) -> Region {
        let (w, h) = self.grid;
        let r = self.region;
        Region {
            x: r.x as f64 / w as f64,
            y: r.y as f64 / h as f64,
            width: r.w as f64 / w as f64,
            height: r.h as f64 / h as f64,
        }
    }

    fn mean(&self, x: usize, y: usize, w: usize, h: usize, plane: usize) -> f64 {
        let pitch = self.grid.0 + 1;
        let top = y * pitch + x;
        let bottom = top + h * pitch;
        let a = &self.integral;
        ((a[bottom + w][plane] - a[bottom][plane]) - (a[top + w][plane] - a[top][plane])) as f64
            / (w * h) as f64
    }

    fn locate(&self, previous: Option<Rect>) -> Rect {
        let (w, h) = self.grid;
        let mut best = (0., self.region);
        let mut half = (w.min(h) / 32).max(2);
        while 3 * half <= w && 2 * half <= h {
            let band = (half / 4).max(1);
            let stride = (band / 2).max(1);
            for y in (half..=h - half).step_by(stride) {
                for x in (half + half / 2..=w - half - half / 2).step_by(stride) {
                    let line = self.mean(x - half, y - band, 2 * half, 2 * band, 0);
                    let upper = self.mean(x - half, y - 2 * band, 2 * half, band, 0);
                    let lower = self.mean(x - half, y + band, 2 * half, band, 0);
                    let left = self.mean(x - half - half / 2, y - band, half / 2, 2 * band, 0);
                    let right = self.mean(x + half, y - band, half / 2, 2 * band, 0);
                    let contrast =
                        (upper.min(lower) - line).max(0.) + (left.min(right) - line).max(0.);
                    if contrast <= 0. {
                        continue;
                    }
                    let red = self.mean(x - half, y - band, 2 * half, 2 * band, 1);
                    let skin = self.mean(x - half, y - 2 * band, 2 * half, band, 1);
                    let prior = if let Some(r) = previous {
                        let (px, py) = r.center();
                        let distance = ((x as f64 - px).hypot(y as f64 - py)
                            + r.w.abs_diff(2 * half) as f64)
                            / r.w as f64;
                        1. + 2. / (1. + 8. * distance)
                    } else {
                        let dx = x as f64 / w as f64 - 0.5;
                        let dy = y as f64 / h as f64 - 0.66;
                        1. / (1. + dx * dx + 4. * dy * dy)
                    };
                    let score = prior * (contrast + (red - skin).max(0.)) * (half as f64).sqrt();
                    if score > best.0 {
                        best = (
                            score,
                            Rect {
                                x: x - half - half / 2,
                                y: y - half,
                                w: 2 * half + 2 * (half / 2),
                                h: 2 * half,
                            },
                        );
                    }
                }
            }
            half += (half / 2).max(1);
        }
        best.1
    }

    pub fn measure(&mut self, rgb: &[u8], start_ms: f64, end_ms: f64) -> R<Picture> {
        if rgb.len() != self.width * self.height * 3 {
            return Err("Incomplete RGB picture".into());
        }
        let (w, h) = self.grid;
        let mut global_change = 0.;
        for y in 0..h {
            let mut sum = [0f32; 2];
            for x in 0..w {
                let pos =
                    ((y * self.step + self.step / 2) * self.width + x * self.step + self.step / 2)
                        * 3;
                let red = rgb[pos] as f32;
                let green = rgb[pos + 1] as f32;
                let luma = 0.299 * red + 0.587 * green + 0.114 * rgb[pos + 2] as f32;
                self.current[y * w + x] = luma;
                global_change += (self.previous[y * w + x] - luma).abs() as f64;
                sum[0] += luma;
                sum[1] += red - green;
                let i = (y + 1) * (w + 1) + x + 1;
                for (p, &s) in sum.iter().enumerate() {
                    self.integral[i][p] = self.integral[i - w - 1][p] + s;
                }
            }
        }
        global_change /= (w * h) as f64;
        let old = self.region;
        if !self.fixed {
            self.region = self.locate((self.seen && global_change < 50.).then_some(old));
        }
        let r = self.region;
        let border = (r.h / 6).max(1);
        let reference = 0.5
            * (self.mean(r.x, r.y, r.w, border, 0)
                + self.mean(r.x, r.y + r.h - border, r.w, border, 0));
        let mut area = 0.;
        let mut motion = 0.;
        for v in 0..r.h {
            for u in 0..r.w {
                let pixel = self.current[(r.y + v) * w + r.x + u] as f64;
                // Integrate the dark cavity relative to nearby skin. Bound
                // the contribution of an exceptionally dark individual pixel.
                area += ((reference - pixel) / reference.max(1.)).clamp(0., 1.);
                let last = self.previous[(old.y + v * old.h / r.h) * w + old.x + u * old.w / r.w];
                motion += (pixel - last as f64).abs();
            }
        }
        let n = (r.w * r.h) as f64;
        let motion = if self.seen {
            (motion / n - global_change).max(0.) / 255.
        } else {
            0.
        };
        std::mem::swap(&mut self.current, &mut self.previous);
        self.seen = true;
        Ok(Picture {
            start_ms,
            end_ms,
            aperture: area / n,
            motion,
        })
    }
}
