use super::{reserve, Frame, Policy, Rect, Style, R};
use disc_library::time_remap::{Colour, Picture};

type Rgb = [u16; 3];

/// Disjoint, ordered stripes. No pool is nested inside another worker.
pub(super) fn stripes<T: Send>(
    data: &mut [T],
    stride: usize,
    workers: usize,
    process: impl Fn(usize, &mut [T]) + Sync,
) -> R<()> {
    let rows = data.len() / stride;
    if workers == 1 || rows <= 1 {
        process(0, data);
        return Ok(());
    }
    std::thread::scope(|scope| {
        let mut threads = Vec::new();
        let mut rest = data;
        let mut y = 0;
        let process = &process;
        for i in 0..workers {
            if rest.is_empty() {
                break;
            }
            let take = rows / workers + usize::from(i < rows % workers);
            let (stripe, tail) = rest.split_at_mut(take * stride);
            rest = tail;
            threads.push(
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || process(y, stripe))
                    .map_err(|e| format!("Cannot start redaction worker: {e}"))?,
            );
            y += take;
        }
        for handle in threads {
            handle.join().map_err(|_| "Redaction worker failed")?;
        }
        Ok(())
    })
}

pub(super) trait Raster: Sync {
    fn size(&self) -> (usize, usize);
    fn rgb(&self, index: usize) -> Rgb;
    fn put(&mut self, x: usize, y: usize, rgb: Rgb);
    fn solid(&mut self, r: Rect, color: Rgb, workers: usize) -> R<()>;
}

impl Raster for Frame {
    fn size(&self) -> (usize, usize) {
        (self.width as usize, self.height as usize)
    }
    fn rgb(&self, i: usize) -> Rgb {
        let p = &self.bgra[4 * i..];
        [p[2], p[1], p[0]].map(|c| u16::from(c) * 257)
    }
    fn put(&mut self, x: usize, y: usize, rgb: Rgb) {
        let i = 4 * (y * self.width as usize + x);
        self.bgra[i..i + 4].copy_from_slice(&bgra(rgb));
    }
    fn solid(&mut self, r: Rect, color: Rgb, workers: usize) -> R<()> {
        let stride = self.width as usize * 4;
        let px = bgra(color);
        stripes(
            &mut self.bgra[r.y * stride..r.end_y * stride],
            stride,
            workers,
            |_, rows| {
                for row in rows.chunks_exact_mut(stride) {
                    for pixel in row[4 * r.x..4 * r.end_x].chunks_exact_mut(4) {
                        pixel.copy_from_slice(&px);
                    }
                }
            },
        )
    }
}

fn bgra([r, g, b]: Rgb) -> [u8; 4] {
    [(b >> 8) as u8, (g >> 8) as u8, (r >> 8) as u8, 255]
}

impl Raster for Picture {
    fn size(&self) -> (usize, usize) {
        (self.width() as usize, self.height() as usize)
    }
    fn rgb(&self, i: usize) -> Rgb {
        let p = self.pixels()[i];
        [p.r, p.g, p.b]
    }
    fn put(&mut self, x: usize, y: usize, [r, g, b]: Rgb) {
        self.set(x as u32, y as u32, Colour::new(r, g, b));
        if self.has_alpha() {
            self.set_alpha(x as u32, y as u32, u16::MAX);
        }
    }
    fn solid(&mut self, r: Rect, [red, green, blue]: Rgb, workers: usize) -> R<()> {
        let stride = self.width() as usize;
        let (pixels, alpha) = self.planes_mut();
        let color = Colour::new(red, green, blue);
        stripes(
            &mut pixels[r.y * stride..r.end_y * stride],
            stride,
            workers,
            |_, rows| {
                for row in rows.chunks_exact_mut(stride) {
                    row[r.x..r.end_x].fill(color);
                }
            },
        )?;
        if let Some(alpha) = alpha {
            for y in r.y..r.end_y {
                alpha[y * stride + r.x..y * stride + r.end_x].fill(u16::MAX);
            }
        }
        Ok(())
    }
}

fn average(sum: [u64; 3], n: usize) -> Rgb {
    sum.map(|c| (c / n as u64) as u16)
}

// A sliding sum keeps blur work linear even for a screen-sized window.
fn blur_line(
    len: usize,
    radius: usize,
    src: impl Fn(usize) -> Rgb,
    mut dst: impl FnMut(usize, Rgb),
) {
    let mut sum = [0u64; 3];
    let (mut start, mut end) = (0, 0);
    for i in 0..len {
        while start < i.saturating_sub(radius) {
            let p = src(start);
            for c in 0..3 {
                sum[c] -= u64::from(p[c]);
            }
            start += 1;
        }
        while end < (i + 1).saturating_add(radius).min(len) {
            let p = src(end);
            for c in 0..3 {
                sum[c] += u64::from(p[c]);
            }
            end += 1;
        }
        dst(i, average(sum, end - start));
    }
}

pub(super) fn paint(policy: &Policy, picture: &mut impl Raster, r: Rect) -> R<()> {
    let (stride, _) = picture.size();
    let (w, h) = (r.width(), r.height());
    // Recognition already parallelized the picture. Small text rectangles
    // need no second thread team for their row fills.
    let workers = if policy.text() && w < stride {
        1
    } else {
        policy.workers
    };
    let size = policy.strength;
    match policy.style {
        Style::Solid(color) => picture.solid(r, color, workers),
        Style::Pixelate => {
            // Distribute the remainder instead of leaking single-pixel edge tiles.
            let nx = (w / size).max(1);
            let ny = (h / size).max(1);
            let _lease = reserve(nx * ny * std::mem::size_of::<Rgb>())?;
            let mut pixels = vec![[0; 3]; nx * ny];
            stripes(&mut pixels, nx, workers, |start, chunk| {
                for (i, p) in chunk.iter_mut().enumerate() {
                    let (x, y) = (i % nx, start + i / nx);
                    let (left, right) = (x * w / nx, (x + 1) * w / nx);
                    let (top, bottom) = (y * h / ny, (y + 1) * h / ny);
                    let mut sum = [0u64; 3];
                    for row in top..bottom {
                        for col in left..right {
                            let v = picture.rgb((row + r.y) * stride + r.x + col);
                            for c in 0..3 {
                                sum[c] += u64::from(v[c]);
                            }
                        }
                    }
                    *p = average(sum, (right - left) * (bottom - top));
                }
            })?;
            for y in 0..h {
                for x in 0..w {
                    picture.put(
                        x + r.x,
                        y + r.y,
                        pixels[((y + 1) * ny - 1) / h * nx + ((x + 1) * nx - 1) / w],
                    );
                }
            }
            Ok(())
        }
        Style::Blur => {
            let _lease = reserve(w * h * std::mem::size_of::<Rgb>())?;
            let mut horizontal = vec![[0; 3]; w * h];
            stripes(&mut horizontal, w, workers, |start, chunk| {
                for (index, row) in chunk.chunks_mut(w).enumerate() {
                    let base = (start + index + r.y) * stride + r.x;
                    blur_line(w, size, |x| picture.rgb(base + x), |x, p| row[x] = p);
                }
            })?;
            for x in 0..w {
                blur_line(
                    h,
                    size,
                    |y| horizontal[y * w + x],
                    |y, p| picture.put(x + r.x, y + r.y, p),
                );
            }
            Ok(())
        }
    }
}
