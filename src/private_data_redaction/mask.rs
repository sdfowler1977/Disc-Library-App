use super::{reserve, Frame, Kind, Policy, Rect, Style, R};
use disc_library::time_remap::{Colour, Picture};

type Rgb = [u16; 3];

/// Disjoint, ordered stripes. No pool is nested inside another worker.
pub(crate) fn stripes<T: Send>(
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

// Split the union of covered rows once. Even overlapping masks have a single
// writer for each row and solid masks need only one team per picture.
fn covered_rows<T: Send>(
    plane: &mut [T],
    stride: usize,
    workers: usize,
    areas: &[(Rect, Kind)],
    fill: impl Fn(&mut [T], Rect) + Sync,
) -> R<()> {
    let Some(range) = areas.iter().map(|e| e.0).reduce(Rect::union) else {
        return Ok(());
    };
    stripes(
        &mut plane[range.y * stride..range.end_y * stride],
        stride,
        workers,
        |offset, rows| {
            let start = range.y + offset;
            let end = start + rows.len() / stride;
            for &(area, _) in areas {
                for y in area.y.max(start)..area.end_y.min(end) {
                    let i = (y - start) * stride;
                    fill(&mut rows[i..i + stride], area);
                }
            }
        },
    )
}

pub(crate) trait Raster: Sync {
    fn size(&self) -> (usize, usize);
    fn rgb(&self, index: usize) -> Rgb;
    fn put(&mut self, x: usize, y: usize, rgb: Rgb);
    fn solid(&mut self, areas: &[(Rect, Kind)], color: Rgb, workers: usize) -> R<()>;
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
    fn solid(&mut self, areas: &[(Rect, Kind)], color: Rgb, workers: usize) -> R<()> {
        let stride = self.width as usize * 4;
        let px = bgra(color);
        covered_rows(&mut self.bgra, stride, workers, areas, |row, r| {
            for pixel in row[4 * r.x..4 * r.end_x].chunks_exact_mut(4) {
                pixel.copy_from_slice(&px);
            }
        })
    }
}

fn bgra([r, g, b]: Rgb) -> [u8; 4] {
    // Frame pixels are 8-bit; Rgb stores their exact 8-bit expansion by 257.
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
    fn solid(&mut self, areas: &[(Rect, Kind)], [red, green, blue]: Rgb, workers: usize) -> R<()> {
        let stride = self.width() as usize;
        let (pixels, alpha) = self.planes_mut();
        let color = Colour::new(red, green, blue);
        covered_rows(pixels, stride, workers, areas, |row, r| {
            row[r.x..r.end_x].fill(color)
        })?;
        if let Some(alpha) = alpha {
            covered_rows(alpha, stride, workers, areas, |row, r| {
                row[r.x..r.end_x].fill(u16::MAX)
            })?;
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
        // A radius of r uses at most 2r+1 source samples, clipped to this
        // region axis; the exact window is recorded in the feature docs.
        dst(i, average(sum, end - start));
    }
}

pub(crate) fn paint_all(
    policy: &Policy,
    picture: &mut impl Raster,
    areas: &[(Rect, Kind)],
) -> R<()> {
    if let Style::Solid(color) = policy.style {
        return picture.solid(areas, color, policy.workers);
    }
    for &(r, _) in areas {
        paint(policy, picture, r)?;
    }
    Ok(())
}

pub(super) fn paint(policy: &Policy, picture: &mut impl Raster, r: Rect) -> R<()> {
    let (stride, _) = picture.size();
    let (w, h) = (r.width(), r.height());
    let workers = policy.workers;
    let size = policy.strength;
    match policy.style {
        Style::Solid(color) => picture.solid(&[(r, Kind::Region)], color, workers),
        Style::Pixelate => {
            // Ceil division gives one or more tiles per nonempty axis, each
            // no larger than the requested block size, including remainders.
            let nx = w.div_ceil(size);
            let ny = h.div_ceil(size);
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
