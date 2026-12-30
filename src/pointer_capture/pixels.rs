//! Work in the movie's native sample space for direct crops, including
//! limited-range and high bit depth luma. Alpha is straight in RGB movies.
use super::{Follow, Job, Rect, R};
use crate::footage::PrecisionFrame;
use crate::media_pipeline::compute::parallel_map_workers;
use crate::time_remap::{ChromaSubsampling, ColorMetadata};

pub(super) type Pixel = [u16; 4];

pub(super) enum Source<'a> {
    Desktop(&'a [u8]),
    Movie(&'a PrecisionFrame, (i32, i32)),
}

pub(super) fn color(value: &str) -> R<[u8; 3]> {
    let digits = value.strip_prefix('#').unwrap_or(value);
    if digits.len() != 6 || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("must be an RGB color such as #ffcc00".into());
    }
    let rgb = u32::from_str_radix(digits, 16).map_err(|e| e.to_string())?;
    let [_, r, g, b] = rgb.to_be_bytes();
    Ok([r, g, b])
}

#[derive(Clone, Copy)]
pub(super) struct Format {
    pub depth: u8,
    pub rgb: bool,
    pub color: ColorMetadata,
}

impl Format {
    fn rgb16(self, [r, g, b, a]: Pixel) -> Pixel {
        if self.rgb {
            return [r, g, b, a];
        }
        let (kr, kb) = match self.color.matrix_coefficients {
            1 => (0.2126, 0.0722),
            9 | 10 => (0.2627, 0.0593),
            _ => (0.299, 0.114),
        };
        let [r, g, b] = [r, g, b].map(|c| f64::from(c) / 65535.0);
        let y = kr * r + (1.0 - kr - kb) * g + kb * b;
        let scale = f64::from(1u16 << (self.depth - 8));
        let max = 256.0 * scale - 1.0;
        let (offset, luma, chroma) = if self.color.full_range {
            (0.0, max, max)
        } else {
            (16.0 * scale, 219.0 * scale, 224.0 * scale)
        };
        let channel = |c: f64, k: f64| {
            (128.0 * scale + chroma * 0.5 * (c - y) / (1.0 - k))
                .round()
                .clamp(0.0, max) as u16
        };
        [
            (offset + luma * y).round() as u16,
            channel(b, kb),
            channel(r, kr),
            u16::MAX,
        ]
    }

    fn rgb8(self, [r, g, b]: [u8; 3]) -> Pixel {
        self.rgb16([r as u16 * 257, g as u16 * 257, b as u16 * 257, u16::MAX])
    }
}

fn blend(base: &mut Pixel, color: Pixel, opacity: f64) {
    let remaining = f64::from(base[3]) / 65535.0 * (1.0 - opacity);
    let alpha = opacity + remaining;
    if opacity > 0.0 {
        for i in 0..3 {
            base[i] = ((f64::from(base[i]) * remaining + f64::from(color[i]) * opacity) / alpha)
                .round() as u16;
        }
        base[3] = (alpha * 65535.0).round() as u16;
    }
}

// A two-tone arrow with the tip at the sampled hot spot. Rasterize directly
// at the requested size, without allocating a bitmap as large as the cursor.
fn arrow(x: f64, y: f64, size: u32) -> Option<bool> {
    let scale = f64::from(size);
    if x < 0.0 || y < 0.0 || x >= scale || y >= scale {
        return None;
    }
    let (x, y) = (x / scale, y / scale);
    let stem = x - 0.45 * y;
    let edge = (y - x)
        .min(x)
        .min(0.66 - y)
        .max((0.09 - stem.abs()).min(y - 0.5).min(0.98 - y));
    (edge >= 0.0).then_some(edge > 0.045)
}

struct Ring {
    x: f64,
    y: f64,
    radius: f64,
    inner: f64,
    opacity: f64,
    color: Pixel,
}

impl Ring {
    fn paint(&self, pixel: &mut Pixel, x: f64, y: f64) {
        let dx = (x - self.x).abs();
        let dy = (y - self.y).abs();
        if dx > self.radius + 0.5 || dy > self.radius + 0.5 {
            return;
        }
        let d = (dx * dx + dy * dy).sqrt();
        let coverage = (self.radius + 0.5 - d)
            .min(d - self.inner + 0.5)
            .clamp(0.0, 1.0);
        blend(pixel, self.color, self.opacity * coverage);
    }
}

pub(super) fn render(
    job: &Job,
    source: Source<'_>,
    rect: Rect,
    follow: &Follow,
    time_ms: f64,
    format: Format,
) -> R<(Vec<Pixel>, usize)> {
    let s = job.options;
    let (width, height) = s.size();
    let area = width as usize * height as usize;
    let p = follow.current.ok_or("Missing pointer sample")?;
    let left = (width - rect.width) / 2;
    let top = (height - rect.height) / 2;
    let black = format.rgb8([0; 3]);
    let white = format.rgb8([255; 3]);
    let mut rings = Vec::new();
    if s.halo {
        rings.push(Ring {
            x: p.x.into(),
            y: p.y.into(),
            radius: s.halo_radius.into(),
            inner: -1.0,
            opacity: s.halo_opacity,
            color: format.rgb8(color(&s.halo_color)?),
        });
    }
    for click in &follow.clicks {
        let age = (time_ms - click.press.time_ms) / s.click_ms as f64;
        let radius = f64::from(s.click_radius) * (0.5 + 0.5 * age);
        let tint = [&s.click_color, &s.middle_color, &s.right_color][click.button];
        rings.push(Ring {
            x: click.press.x.into(),
            y: click.press.y.into(),
            radius,
            inner: radius - f64::from(s.click_thickness),
            opacity: s.click_opacity * (1.0 - age),
            color: format.rgb8(color(tint)?),
        });
    }

    // The source rectangle must be fully contained before any worker indexes it.
    let mut offset = (0, 0);
    let rgb;
    let source = match source {
        Source::Desktop(bytes) => {
            if bytes.len() != rect.area() as usize * 4 {
                return Err("Screen grab did not cover the requested region".into());
            }
            source
        }
        Source::Movie(frame, origin) => {
            let (w, h) = match frame {
                PrecisionFrame::Rgb16(f) => (f.width(), f.height()),
                PrecisionFrame::Yuv(f) => (f.width(), f.height()),
            };
            let x = i64::from(rect.x) - i64::from(origin.0);
            let y = i64::from(rect.y) - i64::from(origin.1);
            if x < 0
                || y < 0
                || x + i64::from(rect.width) > i64::from(w)
                || y + i64::from(rect.height) > i64::from(h)
            {
                return Err("Display region falls outside the decoded picture".into());
            }
            offset = (x as usize, y as usize);
            if let PrecisionFrame::Yuv(f) = frame {
                if format.rgb {
                    rgb = PrecisionFrame::Rgb16(f.to_picture16());
                    Source::Movie(&rgb, origin)
                } else if f.bit_depth() != format.depth {
                    return Err("Source video changed bit depth during capture".into());
                } else {
                    source
                }
            } else {
                source
            }
        }
    };
    let sample = |col: usize, row: usize| {
        let (x, y) = (offset.0 + col, offset.1 + row);
        match &source {
            Source::Desktop(bytes) => {
                let i = (row * rect.width as usize + col) * 4;
                format.rgb8([bytes[i + 2], bytes[i + 1], bytes[i]])
            }
            Source::Movie(PrecisionFrame::Rgb16(f), _) => {
                let [r, g, b] = f.rgb_at(x, y);
                format.rgb16([r, g, b, f.alpha_at(x as u32, y as u32).unwrap_or(u16::MAX)])
            }
            Source::Movie(PrecisionFrame::Yuv(f), _) => {
                let i = y * f.width() as usize + x;
                let j = match f.chroma() {
                    ChromaSubsampling::Yuv420 => y / 2 * f.chroma_dimensions().0 as usize + x / 2,
                    ChromaSubsampling::Yuv422 => y * f.chroma_dimensions().0 as usize + x / 2,
                    ChromaSubsampling::Yuv444 => i,
                };
                [f.y()[i], f.cb()[j], f.cr()[j], u16::MAX]
            }
        }
    };
    // Independent contiguous spans include sub-row work for narrow captures.
    let count = job.workers.min(area);
    let spans: Vec<_> = (0..count)
        .map(|i| area * i / count..area * (i + 1) / count)
        .collect();
    let (strips, receipt) = parallel_map_workers(
        &job.topology,
        super::NAME,
        job.workers,
        s.workers != 0,
        &spans,
        |span| {
            let mut strip = Vec::new();
            strip
                .try_reserve_exact(span.len())
                .map_err(|e| e.to_string())?;
            for i in span.clone() {
                let col = (i % width as usize) as u32;
                let row = (i / width as usize) as u32;
                if col == 0 {
                    job.check()?;
                }
                if col < left || row < top || col >= left + rect.width || row >= top + rect.height {
                    strip.push(black);
                    continue;
                }
                let (col, row) = (col - left, row - top);
                let x = f64::from(rect.x) + f64::from(col);
                let y = f64::from(rect.y) + f64::from(row);
                let mut pixel = sample(col as usize, row as usize);
                for ring in &rings {
                    ring.paint(&mut pixel, x, y);
                }
                if s.cursor {
                    if let Some(fill) = arrow(x - f64::from(p.x), y - f64::from(p.y), s.cursor_size)
                    {
                        pixel = if fill { white } else { black };
                    }
                }
                strip.push(pixel);
            }
            Ok::<_, String>(strip)
        },
    );
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(area).map_err(|e| e.to_string())?;
    for strip in strips {
        pixels.extend(strip?);
    }
    Ok((pixels, receipt.threads))
}
