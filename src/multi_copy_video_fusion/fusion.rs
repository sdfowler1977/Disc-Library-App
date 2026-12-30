use super::*;
use media::Format;

pub(super) type Pixel = [u16; 4];

// Each stage owns the worker budget in turn. Include the caller in the
// requested width and assemble partial results in input order.
fn parallel<T: Send, U: Send>(
    items: &mut [T],
    workers: usize,
    work: impl Fn(usize, &mut [T]) -> R<U> + Sync,
) -> R<Vec<U>> {
    std::thread::scope(|scope| {
        let mut threads = Vec::new();
        threads
            .try_reserve_exact(workers - 1)
            .map_err(|e| format!("Worker allocation: {e}"))?;
        let mut rest = items;
        let mut start = 0;
        let task = &work;
        for w in 1..workers {
            let (chunk, tail) = rest.split_at_mut(rest.len().div_ceil(workers - w + 1));
            let length = chunk.len();
            threads.push(
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || task(start, chunk))
                    .map_err(|e| format!("Cannot start fusion worker: {e}"))?,
            );
            rest = tail;
            start += length;
        }
        let last = task(start, rest)?;
        let mut result = Vec::with_capacity(workers);
        for worker in threads {
            result.push(worker.join().map_err(|_| "Fusion worker stopped")??);
        }
        result.push(last);
        Ok(result)
    })
}

pub(super) struct Raster {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<Pixel>,
    pub light: Vec<f32>,
}

#[derive(Clone, Copy, PartialEq)]
struct Region {
    x: usize,
    y: usize,
    end_x: usize,
    end_y: usize,
}

impl Raster {
    fn region(&self) -> Region {
        Region {
            x: 0,
            y: 0,
            end_x: self.width,
            end_y: self.height,
        }
    }

    fn index(&self, x: f64, y: f64) -> Option<usize> {
        if x < 0. || y < 0. || x > (self.width - 1) as f64 || y > (self.height - 1) as f64 {
            return None;
        }
        Some(y as usize * self.width + x as usize)
    }

    fn sample(&self, x: f64, y: f64) -> Option<(Pixel, f64)> {
        let i = self.index(x, y)?;
        let (fx, fy) = (x.fract(), y.fract());
        if fx == 0. && fy == 0. {
            return Some((self.pixels[i], self.light[i] as f64));
        }
        let right = usize::from(fx > 0.);
        let down = if fy > 0. { self.width } else { 0 };
        let taps = [
            (i, (1. - fx) * (1. - fy)),
            (i + right, fx * (1. - fy)),
            (i + down, (1. - fx) * fy),
            (i + right + down, fx * fy),
        ];
        let mut channels = [0.; 4];
        let mut light = 0.;
        for (j, w) in taps {
            for (acc, v) in channels.iter_mut().zip(self.pixels[j]) {
                *acc += w * v as f64;
            }
            light += w * self.light[j] as f64;
        }
        Some((channels.map(|v| v.round() as u16), light))
    }

    // Reject an isolated impulse only if the neighbours on both sides
    // agree. A real edge has at least one supporting neighbour.
    fn impulse(&self, x: usize, y: usize, v: f64) -> f64 {
        let i = y * self.width + x;
        let pair = |d: usize| {
            let a = v - self.light[i - d] as f64;
            let b = v - self.light[i + d] as f64;
            if a * b > 0. {
                a.abs().min(b.abs())
            } else {
                0.
            }
        };
        if x == 0 || y == 0 || x + 1 == self.width || y + 1 == self.height {
            0.
        } else {
            pair(1).min(pair(self.width))
        }
    }
}

// Truncated absolute deviations keep dropouts from steering the warp.
// Penalize small overlaps so a match on a sliver cannot win by accident.
fn error(a: &Raster, b: &Raster, r: Region, d: Shift, s: &Settings) -> (f64, f64) {
    let mut count = 0usize;
    let mut loss = 0.;
    let step = s.sample_step.min(r.end_x - r.x).min(r.end_y - r.y);
    let possible = (r.end_x - r.x).div_ceil(step) * (r.end_y - r.y).div_ceil(step);
    for y in (r.y..r.end_y).step_by(step) {
        let by = y as f64 + d.y;
        if by < 0. || by > (b.height - 1) as f64 {
            continue;
        }
        for x in (r.x..r.end_x).step_by(step) {
            let bx = x as f64 + d.x;
            let Some(j) = b.index(bx, by) else {
                continue;
            };
            let mut v = b.light[j] as f64;
            if bx.fract() != 0. {
                v += (b.light[j + 1] as f64 - v) * bx.fract();
            }
            if by.fract() != 0. {
                let mut lower = b.light[j + b.width] as f64;
                if bx.fract() != 0. {
                    lower += (b.light[j + b.width + 1] as f64 - lower) * bx.fract();
                }
                v += (lower - v) * by.fract();
            }
            loss += (a.light[y * a.width + x] as f64 - v)
                .abs()
                .min(s.damage_threshold);
            count += 1;
        }
    }
    if count == 0 {
        return (f64::INFINITY, f64::INFINITY);
    }
    // A single matching border sample has zero residual regardless of how
    // little of the frame it explains. Charge missing area during search.
    // The quadratic keeps small edge losses inexpensive.
    let missing = (possible - count) as f64 / possible as f64;
    // Keep the residual separate so that max_error=0 still allows an
    // exact translation whose borders extend outside the reference.
    let residual = loss / count as f64;
    (residual + s.damage_threshold * missing * missing, residual)
}

fn register(
    a: &Raster,
    b: &Raster,
    area: Region,
    center: Shift,
    radius: usize,
    s: &Settings,
    job: &Job,
) -> R<(Shift, f64)> {
    let evaluate = |d| error(a, b, area, d, s).0;
    let mut best = center;
    let (mut score, original) = error(a, b, area, center, s);
    if radius == 0 || original == 0. {
        return Ok((best, original));
    }
    let bounds = |size: usize, c: f64| {
        let edge = (size - 1) as f64;
        (
            (-edge - c).ceil().max(-(radius as f64)) as i64,
            (edge - c).floor().min(radius as f64) as i64,
        )
    };
    let (x0, x1) = bounds(a.width, center.x);
    let (y0, y1) = bounds(a.height, center.y);
    if x0 > x1 || y0 > y1 {
        return Ok((best, original));
    }
    let mut rows = vec![(score, 0., center); (y1 - y0 + 1) as usize];
    let search = |start: usize, chunk: &mut [(f64, f64, Shift)]| -> R<()> {
        for (j, row) in chunk.iter_mut().enumerate() {
            job.check()?;
            let y = y0 + (start + j) as i64;
            for x in x0..=x1 {
                job.check()?;
                let d = Shift {
                    x: center.x + x as f64,
                    y: center.y + y as f64,
                };
                let candidate = (evaluate(d), (x as f64).hypot(y as f64));
                if candidate < (row.0, row.1) {
                    *row = (candidate.0, candidate.1, d);
                }
            }
        }
        Ok(())
    };
    if area == a.region() {
        parallel(&mut rows, s.workers, search)?;
    } else {
        search(0, &mut rows)?;
    }
    (score, _, best) = rows
        .into_iter()
        .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)))
        .unwrap();
    if s.subpixel && score.is_finite() && score > 0. {
        let parabola = |left: f64, right: f64| {
            let curvature = left + right - 2. * score;
            if curvature.is_finite() && curvature > 0. {
                ((left - right) / (2. * curvature)).clamp(-0.5, 0.5)
            } else {
                0.
            }
        };
        let dx = parabola(
            evaluate(Shift {
                x: best.x - 1.,
                ..best
            }),
            evaluate(Shift {
                x: best.x + 1.,
                ..best
            }),
        );
        let dy = parabola(
            evaluate(Shift {
                y: best.y - 1.,
                ..best
            }),
            evaluate(Shift {
                y: best.y + 1.,
                ..best
            }),
        );
        let refined = Shift {
            x: (best.x + dx).clamp(center.x - radius as f64, center.x + radius as f64),
            y: (best.y + dy).clamp(center.y - radius as f64, center.y + radius as f64),
        };
        let e = evaluate(refined);
        if e < score {
            best = refined;
        }
    }
    Ok((best, error(a, b, area, best, s).1))
}

struct Layer {
    index: usize,
    raster: Raster,
    shift: Shift,
    quality: f64,
    weight: f64,
    blank: bool,
    warp: Vec<Shift>,
}

impl Layer {
    fn local(&self, x: usize, y: usize, tile: usize) -> Shift {
        if self.warp.is_empty() {
            return self.shift;
        }
        let cols = self.raster.width.div_ceil(tile);
        let rows = self.raster.height.div_ceil(tile);
        let gx = ((x as f64 + 0.5) / tile as f64 - 0.5).clamp(0., (cols - 1) as f64);
        let gy = ((y as f64 + 0.5) / tile as f64 - 0.5).clamp(0., (rows - 1) as f64);
        let (x0, y0) = (gx as usize, gy as usize);
        let (x1, y1) = ((x0 + 1).min(cols - 1), (y0 + 1).min(rows - 1));
        let lerp = |a: Shift, b: Shift, t: f64| Shift {
            x: a.x + (b.x - a.x) * t,
            y: a.y + (b.y - a.y) * t,
        };
        lerp(
            lerp(
                self.warp[y0 * cols + x0],
                self.warp[y0 * cols + x1],
                gx.fract(),
            ),
            lerp(
                self.warp[y1 * cols + x0],
                self.warp[y1 * cols + x1],
                gx.fract(),
            ),
            gy.fract(),
        )
    }
}

// The first available match can itself be a dropout. Look ahead to the
// first intact pair once, so leading missing fields have a spatial anchor.
pub(super) fn initial_shifts(
    inputs: &mut [Input],
    format: &Format,
    s: &Settings,
    job: &Job,
) -> R<()> {
    for i in 0..inputs.len() {
        if i == s.reference {
            continue;
        }
        let Some(first) = inputs[i].frames.iter().position(Option::is_some) else {
            continue;
        };
        if !inputs[s.reference].descriptors[first].blank {
            continue;
        }
        for frame in first + 1..inputs[i].frames.len() {
            job.check()?;
            let Some(k) = inputs[i].frames[frame] else {
                continue;
            };
            if inputs[s.reference].descriptors[frame].blank || inputs[i].descriptors[k].blank {
                continue;
            }
            let a = format.raster(inputs[s.reference].reader.load_frame(frame)?)?;
            let b = format.raster(inputs[i].reader.load_frame(k)?)?;
            let (d, loss) = register(
                &a,
                &b,
                a.region(),
                inputs[i].spec.shift,
                s.spatial_radius,
                s,
                job,
            )?;
            if loss <= s.max_error {
                inputs[i].stats.last = Some(d);
                break;
            }
        }
    }
    Ok(())
}

fn layers(
    inputs: &mut [Input],
    format: &Format,
    frame: usize,
    s: &Settings,
    job: &Job,
) -> R<Vec<Layer>> {
    let mut layers: Vec<Layer> = Vec::with_capacity(inputs.len());
    // Reference is always vote zero, regardless of its input-list position.
    for i in std::iter::once(s.reference).chain((0..inputs.len()).filter(|&i| i != s.reference)) {
        job.check()?;
        let c = &mut inputs[i];
        let Some(k) = c.frames[frame] else {
            continue;
        };
        let p = format.raster(c.reader.load_frame(k)?)?;
        let desc = &c.descriptors[k];
        let stats = &mut c.stats;
        stats.matched += 1;
        stats.quality += desc.quality;
        let mut shift = c.spec.shift;
        let mut warp = Vec::new();
        let mut loss = 0.;
        if let Some(base) = layers.first() {
            if desc.blank && !base.blank {
                continue;
            }
            if base.blank && !desc.blank {
                // A missing picture has no gradients. Use an adjacent
                // verified registration, never a fit against a black field.
                if let Some(anchor) = stats.last {
                    shift = anchor;
                } else if s.temporal_radius != 0 || s.spatial_radius != 0 {
                    continue;
                }
            } else {
                (shift, loss) = register(
                    &base.raster,
                    &p,
                    p.region(),
                    shift,
                    s.spatial_radius,
                    s,
                    job,
                )?;
                if !loss.is_finite() {
                    continue;
                }
                if loss > s.max_error {
                    continue;
                }
                if !base.blank {
                    stats.last = Some(shift);
                }
                if s.local_radius > 0 && loss > 0. && !base.blank {
                    let cols = p.width.div_ceil(s.tile_size);
                    let rows = p.height.div_ceil(s.tile_size);
                    warp.resize(cols * rows, shift);
                    let tiles = |start: usize, part: &mut [Shift]| -> R<()> {
                        for (k, tile) in part.iter_mut().enumerate() {
                            job.check()?;
                            let x = (start + k) % cols * s.tile_size;
                            let y = (start + k) / cols * s.tile_size;
                            let area = Region {
                                x,
                                y,
                                end_x: x.saturating_add(s.tile_size).min(p.width),
                                end_y: y.saturating_add(s.tile_size).min(p.height),
                            };
                            let (d, e) =
                                register(&base.raster, &p, area, shift, s.local_radius, s, job)?;
                            // Retain the global estimate inside damaged tiles.
                            if e <= s.max_error {
                                *tile = d;
                            }
                        }
                        Ok(())
                    };
                    // A full-frame search already divides its candidate rows
                    // across the workers. Never nest both worker groups.
                    if warp.len() == 1 {
                        tiles(0, &mut warp)?;
                    } else {
                        parallel(&mut warp, s.workers, tiles)?;
                    }
                }
            }
        }
        if shift.x.abs() > (format.width - 1) as f64 || shift.y.abs() > (format.height - 1) as f64 {
            continue;
        }
        stats.error += loss;
        stats.dx += shift.x;
        stats.dy += shift.y;
        stats.used += 1;
        layers.push(Layer {
            index: i,
            raster: p,
            shift,
            quality: desc.quality,
            weight: c.spec.weight.ln() - (loss / s.damage_threshold).ln_1p(),
            blank: desc.blank,
            warp,
        });
    }
    // Relative weights avoid overflow for large quality exponents and
    // arbitrary positive user weights. Scaling all weights is immaterial.
    let peak = layers.iter().map(|l| l.quality).fold(0., f64::max);
    let mut max_log = f64::NEG_INFINITY;
    for l in &mut layers {
        l.weight += s.quality_power * (l.quality / peak).ln();
        max_log = max_log.max(l.weight);
    }
    for l in &mut layers {
        l.weight = (l.weight - max_log).exp().max(f64::MIN_POSITIVE);
        inputs[l.index].stats.weight += l.weight;
    }
    Ok(layers)
}

#[derive(Clone, Copy)]
struct Vote {
    index: usize,
    pixel: Pixel,
    weight: f64,
    suspect: bool,
    support: usize,
}

fn deviation(a: Pixel, b: Pixel) -> f64 {
    a.iter().zip(b).map(|(x, y)| x.abs_diff(y)).max().unwrap() as f64 / 65535.
}

#[derive(Default)]
struct Totals {
    repaired: u64,
    changed: u64,
    supplied: Vec<u64>,
}

fn combine(votes: &mut Vec<Vote>, s: &Settings, totals: &mut Totals) -> Pixel {
    let original = votes[0].pixel;
    if votes.len() == 1 || s.strength == 0. {
        totals.supplied[votes[0].index] += 1;
        return original;
    }
    // Independent agreement overrides an isolated high-quality outlier.
    // With two disagreeing observations prefer an intact sample over a
    // clipped, transparent or impulsive one. Otherwise protect the reference.
    let mut strongest = 0;
    for i in 0..votes.len() {
        let support = votes
            .iter()
            .filter(|v| deviation(v.pixel, votes[i].pixel) <= s.damage_threshold)
            .count();
        votes[i].support = support;
        strongest = strongest.max(support);
    }
    let mut anchor = 0;
    for i in 1..votes.len() {
        let (a, b) = (votes[anchor], votes[i]);
        if b.support > a.support || (b.support == a.support && a.suspect && !b.suspect) {
            anchor = i;
        }
    }
    let consensus = votes[anchor].pixel;
    let damaged = deviation(original, consensus) > s.damage_threshold;
    if s.mode == Mode::Repair && !damaged {
        totals.supplied[votes[0].index] += 1;
        return original;
    }
    votes.retain(|v| deviation(v.pixel, consensus) <= s.damage_threshold);
    let fused = match s.mode {
        Mode::Best => {
            let best = votes
                .iter()
                .reduce(|a, b| if b.weight > a.weight { b } else { a })
                .unwrap();
            totals.supplied[best.index] += 1;
            best.pixel
        }
        Mode::Median => {
            let n = votes.len();
            for v in votes.iter() {
                totals.supplied[v.index] += 1;
            }
            std::array::from_fn(|ch| {
                votes.sort_unstable_by_key(|v| v.pixel[ch]);
                (u32::from(votes[(n - 1) / 2].pixel[ch]) + u32::from(votes[n / 2].pixel[ch]))
                    .div_ceil(2) as u16
            })
        }
        Mode::Repair | Mode::Weighted => {
            let mut sum = [0.; 4];
            let mut total = 0.;
            for v in votes.iter() {
                let weight = v.weight * (v.support as f64 / strongest as f64);
                totals.supplied[v.index] += 1;
                total += weight;
                for (acc, c) in sum.iter_mut().zip(v.pixel) {
                    *acc += weight * c as f64;
                }
            }
            sum.map(|v| (v / total).round() as u16)
        }
    };
    let result = std::array::from_fn(|ch| {
        (original[ch] as f64 * (1. - s.strength) + fused[ch] as f64 * s.strength).round() as u16
    });
    if result != original {
        totals.changed += 1;
        totals.repaired += u64::from(damaged);
    }
    result
}

pub(super) struct ResultFrame {
    pub pixels: Vec<Pixel>,
    pub repaired: u64,
    pub changed: u64,
    pub supported: bool,
}

pub(super) fn render(
    inputs: &mut [Input],
    format: &Format,
    frame: usize,
    s: &Settings,
    job: &Job,
) -> R<ResultFrame> {
    let layers = layers(inputs, format, frame, s, job)?;
    let mut pixels = vec![[0; 4]; format.width * format.height];
    let mut result = ResultFrame {
        pixels: Vec::new(),
        repaired: 0,
        changed: 0,
        supported: layers.len() > 1,
    };
    let count = inputs.len();
    let process = |start: usize, chunk: &mut [Pixel]| -> R<Totals> {
        let mut totals = Totals {
            supplied: vec![0; count],
            ..Default::default()
        };
        let mut votes = Vec::with_capacity(layers.len());
        for (k, out) in chunk.iter_mut().enumerate() {
            let x = (start + k) % format.width;
            let y = (start + k) / format.width;
            if x == 0 {
                job.check()?;
            }
            votes.clear();
            for layer in &layers {
                let shift = layer.local(x, y, s.tile_size);
                let (sx, sy) = (x as f64 + shift.x, y as f64 + shift.y);
                if let Some((pixel, light)) = layer.raster.sample(sx, sy) {
                    let suspect = pixel[3] == 0
                        || light <= s.clip_margin
                        || light >= 1. - s.clip_margin
                        || layer
                            .raster
                            .impulse(sx.round() as usize, sy.round() as usize, light)
                            > s.damage_threshold;
                    votes.push(Vote {
                        index: layer.index,
                        pixel,
                        weight: layer.weight,
                        suspect,
                        support: 0,
                    });
                }
            }
            *out = combine(&mut votes, s, &mut totals);
        }
        Ok(totals)
    };
    for t in parallel(&mut pixels, s.workers, process)? {
        result.changed += t.changed;
        result.repaired += t.repaired;
        for (c, n) in inputs.iter_mut().zip(t.supplied) {
            c.stats.supplied += n;
        }
    }
    result.pixels = pixels;
    Ok(result)
}

#[cfg(test)]
mod tests;
