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
    exposure: f64,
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
            exposure: 0.,
        })
    }

    // Include surrounding skin when measuring an automatically detected
    // centre line. An explicitly selected rectangle is already the full ROI.
    fn measurement_region(&self) -> Rect {
        let r = self.region;
        if self.fixed {
            return r;
        }
        let (w, h) = self.grid;
        let (cx, cy) = r.center();
        let width = (r.w * 3 / 2).min(w);
        let height = (r.h * 3 / 2).min(h);
        Rect {
            x: (cx as usize).saturating_sub(width / 2).min(w - width),
            y: (cy as usize).saturating_sub(height / 2).min(h - height),
            w: width,
            h: height,
        }
    }

    pub fn region(&self) -> Region {
        let (w, h) = self.grid;
        let r = self.measurement_region();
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
            // Restrict subsequent searches to the neighbourhood of the lips.
            // Keep the sampling grid aligned to the original image.
            let range = |edge: usize, extent: usize, start: usize, end: usize| {
                let first = edge + start.saturating_sub(edge).div_ceil(stride) * stride;
                (first..=end.min(extent - edge)).step_by(stride)
            };
            let search = previous.unwrap_or(Rect { x: 0, y: 0, w, h });
            for y in range(half, h, search.y, search.y + search.h) {
                for x in range(half + half / 2, w, search.x, search.x + search.w) {
                    let line = self.mean(x - half, y - band, 2 * half, 2 * band, 0);
                    let upper = self.mean(x - half, y - 2 * band, 2 * half, band, 0);
                    let lower = self.mean(x - half, y + band, 2 * half, band, 0);
                    let left = self.mean(x - half - half / 2, y - band, half / 2, 2 * band, 0);
                    let right = self.mean(x + half, y - band, half / 2, 2 * band, 0);
                    let vertical = upper.min(lower) - line;
                    let cheeks = left.min(right) - line;
                    let contrast = vertical.min(cheeks).max(0.);
                    if contrast <= 0. {
                        continue;
                    }
                    let red = self.mean(x - half, y - band, 2 * half, 2 * band, 1);
                    let skin = (self.mean(x - half, y - 2 * band, 2 * half, band, 1)
                        + self.mean(x - half, y + band, 2 * half, band, 1))
                        / 2.;
                    let redness = (red - skin).max(0.);
                    let prior = if let Some(r) = previous {
                        let (px, py) = r.center();
                        let distance = ((x as f64 - px).hypot(y as f64 - py)
                            + r.w.abs_diff(2 * half + 2 * (half / 2)) as f64)
                            / r.w as f64;
                        1. / (1. + 8. * distance * distance)
                    } else {
                        let dx = x as f64 / w as f64 - 0.5;
                        let dy = y as f64 / h as f64 - 0.66;
                        1. / (1. + 3. * dx * dx + 12. * dy * dy)
                    };
                    let score = prior * (contrast + 2. * redness) * (half as f64).sqrt().sqrt();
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
                sum[1] += red - 2. * green + rgb[pos + 2] as f32;
                let i = (y + 1) * (w + 1) + x + 1;
                for (p, &s) in sum.iter().enumerate() {
                    self.integral[i][p] = self.integral[i - w - 1][p] + s;
                }
            }
        }
        global_change /= (w * h) as f64;
        let old = self.region;
        // ITU-R BT.601 8-bit luma full-scale range is [0, 255]; a mean absolute
        // frame-wide shift of >= 50 levels (~19.6% of full scale) resets the
        // spatial prior and exposure reference across a hard scene cut.
        if !self.fixed {
            let prev = (self.seen && global_change < 50.).then_some(old);
            let mut next = self.locate(prev);
            if let Some(r) = prev {
                // A wider opening must increase measured area, even if the
                // best matching detection scale changes during a syllable.
                let (x, y) = next.center();
                next.x = (x as usize).saturating_sub(r.w / 2).min(w - r.w);
                next.y = (y as usize).saturating_sub(r.h / 2).min(h - r.h);
                next.w = r.w;
                next.h = r.h;
            }
            self.region = next;
        }
        let r = self.measurement_region();
        let border = (r.h / 6).max(1);
        let reference = 0.5
            * (self.mean(r.x, r.y, r.w, border, 0)
                + self.mean(r.x, r.y + r.h - border, r.w, border, 0));
        if !self.seen || global_change >= 50. {
            self.exposure = reference;
        } else {
            self.exposure += 0.1 * (reference - self.exposure);
        }
        // Floor at 1 LSB of 8-bit ITU-R BT.601 luma (1/255) so dark-cavity
        // normalization never divides by zero on an all-black frame.
        let edge = (self.exposure * 0.45).max(1.);
        let mut area = 0.;
        let mut motion = 0.;
        for v in 0..r.h {
            for u in 0..r.w {
                let pixel = self.current[(r.y + v) * w + r.x + u] as f64;
                // Normalized per-pixel cavity membership fraction in [0, 1]
                // (0 = bright skin, 1 = full dark oral cavity).
                area += ((edge - pixel) / (edge * 0.5)).clamp(0., 1.);
                let last = self.previous[(r.y + v) * w + r.x + u];
                motion += (pixel - last as f64).abs();
            }
        }
        let n = (r.w * r.h) as f64;
        // Excess local motion above global frame delta, non-negative and
        // normalized by 8-bit ITU-R BT.601 full-scale luma (u8::MAX = 255).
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
