//! Canvas extension in the source's sample space. Neighbours are always original
//! pictures. Only the immediately preceding result may provide a synthetic prior.
use std::sync::atomic::{AtomicUsize, Ordering};

pub type Pixel = [u16; 4];
type R<T> = Result<T, String>;
type Stop<'a> = &'a (dyn Fn() -> bool + Sync);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Extension {
    Both,
    Before,
    After,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub aspect_ratio: Option<(u32, u32)>,
    pub horizontal: Extension,
    pub vertical: Extension,
    pub patch_size: usize,
    pub candidates: usize,
    pub blend: f64,
    pub feather: usize,
    pub protect_source: bool,
    pub temporal_radius: usize,
    pub temporal_strength: f64,
    pub search_radius: usize,
    pub scene_cut_threshold: f64,
    pub workers: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            width: None,
            height: None,
            aspect_ratio: None,
            horizontal: Extension::Both,
            vertical: Extension::Both,
            patch_size: 16,
            candidates: 48,
            blend: 0.8,
            feather: 8,
            protect_source: true,
            temporal_radius: 2,
            temporal_strength: 1.0,
            search_radius: 24,
            scene_cut_threshold: 0.16,
            workers: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Canvas {
    pub width: usize,
    pub height: usize,
    pub left: usize,
    pub top: usize,
    pub source_width: usize,
    pub source_height: usize,
}

impl Settings {
    pub fn validate(&self) -> R<()> {
        if self.patch_size == 0 || self.candidates == 0 {
            return Err("patch_size and candidates must be positive".into());
        }
        for (field, value) in [
            ("blend", self.blend),
            ("temporal_strength", self.temporal_strength),
            ("scene_cut_threshold", self.scene_cut_threshold),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!("{field} must be a fraction between 0 and 1"));
            }
        }
        if self.width == Some(0) || self.height == Some(0) {
            return Err("Canvas dimensions must be positive".into());
        }
        if let Some((x, y)) = self.aspect_ratio {
            if x == 0 || y == 0 || self.width.is_some() || self.height.is_some() {
                return Err("Choose a positive aspect_ratio or explicit width and height".into());
            }
        }
        Ok(())
    }

    pub fn worker_count(&self) -> usize {
        if self.workers == 0 {
            crate::memory_budget::host_cpu_cores()
        } else {
            self.workers
        }
    }

    pub fn radius(&self) -> usize {
        if self.temporal_strength == 0.0 {
            0
        } else {
            self.temporal_radius
        }
    }

    /// Fit the smallest *exact* whole-pixel ratio without cropping or resampling.
    pub fn canvas(&self, source_width: usize, source_height: usize) -> R<Canvas> {
        self.validate()?;
        if source_width == 0 || source_height == 0 {
            return Err("The source picture is empty".into());
        }
        let w = u32::try_from(source_width).map_err(|_| "Source width overflow")?;
        let h = u32::try_from(source_height).map_err(|_| "Source height overflow")?;
        let (width, height) = if let Some((x, y)) = self.aspect_ratio {
            let (mut a, mut b) = (x, y);
            while b != 0 {
                (a, b) = (b, a % b);
            }
            let (x, y) = (x / a, y / a);
            let scale = w.div_ceil(x).max(h.div_ceil(y));
            (
                x.checked_mul(scale).ok_or("Canvas width overflow")?,
                y.checked_mul(scale).ok_or("Canvas height overflow")?,
            )
        } else {
            if self.width.is_none() && self.height.is_none() {
                return Err("Choose an aspect_ratio, width or height".into());
            }
            (self.width.unwrap_or(w), self.height.unwrap_or(h))
        };
        if width < w || height < h {
            return Err(
                "The canvas must contain the entire source at its original resolution".into(),
            );
        }
        if width == w && height == h {
            return Err("The requested canvas does not extend the source".into());
        }
        let offset = |extra: u32, side| match side {
            Extension::Before => extra,
            Extension::After => 0,
            Extension::Both => extra / 2,
        } as usize;
        let layout = Canvas {
            width: width as usize,
            height: height as usize,
            left: offset(width - w, self.horizontal),
            top: offset(height - h, self.vertical),
            source_width,
            source_height,
        };
        layout.len()?;
        Ok(layout)
    }
}

impl Canvas {
    fn len(self) -> R<usize> {
        self.width
            .checked_mul(self.height)
            .filter(|&n| n <= isize::MAX as usize / size_of::<Pixel>())
            .ok_or_else(|| "Canvas exceeds addressable memory".into())
    }

    fn inside(self, x: usize, y: usize) -> bool {
        (self.left..self.left + self.source_width).contains(&x)
            && (self.top..self.top + self.source_height).contains(&y)
    }
}

fn check(stop: Stop<'_>) -> R<()> {
    if stop() {
        Err("Video outpainting cancelled".into())
    } else {
        Ok(())
    }
}

fn buffer<T: Clone>(len: usize, value: T) -> R<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|e| format!("Canvas allocation failed: {e}"))?;
    data.resize(len, value);
    Ok(data)
}

// Claim independent strips dynamically, then assemble by index. Do not reduce
// a requested team to the host core count, or silently retry on spawn failure.
fn parallel<T: Send>(
    jobs: usize,
    workers: usize,
    work: impl Fn(usize) -> R<T> + Sync,
) -> R<Vec<T>> {
    if workers == 1 {
        return (0..jobs).map(work).collect();
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let mut threads = Vec::new();
        threads
            .try_reserve_exact(workers)
            .map_err(|e| format!("Invalid worker count: {e}"))?;
        let task = || {
            let mut results = Vec::new();
            loop {
                let job = next.fetch_add(1, Ordering::Relaxed);
                if job >= jobs {
                    break;
                }
                results.push((job, work(job)?));
            }
            Ok::<_, String>(results)
        };
        for _ in 1..workers {
            threads.push(
                std::thread::Builder::new()
                    .spawn_scoped(scope, task)
                    .map_err(|e| format!("Cannot start outpainting worker: {e}"))?,
            );
        }
        let mut results = task()?;
        for thread in threads {
            results.extend(thread.join().map_err(|_| "Outpainting worker failed")??);
        }
        results.sort_unstable_by_key(|p| p.0);
        Ok(results.into_iter().map(|p| p.1).collect())
    })
}

fn mix(a: Pixel, b: Pixel, weight: f64) -> Pixel {
    std::array::from_fn(|i| {
        let x = f64::from(a[i]);
        (x + (f64::from(b[i]) - x) * weight).round() as u16
    })
}

fn error(a: Pixel, b: Pixel) -> u64 {
    (0..4).map(|i| u64::from(a[i].abs_diff(b[i]))).sum()
}

fn smooth(x: f64) -> f64 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A common local coordinate system for the four growing edges. Increasing
/// depth always points out of the picture. Vertical passes include the newly
/// quilted side strips, so the corner textures have context on both axes.
#[derive(Clone, Copy)]
struct Edge {
    base: usize,
    along: usize,
    normal: isize,
    span: usize,
    extent: usize,
    extra: usize,
}

impl Edge {
    fn at(self, t: usize, d: isize) -> usize {
        (self.base + t * self.along)
            .checked_add_signed(self.normal * d)
            .unwrap()
    }

    fn strip(
        self,
        input: &[Pixel],
        start: usize,
        size: usize,
        opt: &Settings,
        stop: Stop<'_>,
    ) -> R<Vec<Pixel>> {
        let mut strip = buffer(size * self.extra, [0; 4])?;
        let context = opt.patch_size.div_ceil(4).min((self.extent / 2).max(1));
        let reach = opt.patch_size.min((self.extent - context).max(1));
        // A translated donor would introduce a sawtooth on a colour ramp.
        // Test the original samples once per scan line, independently for
        // each channel. Do not infer a new slope from already clipped output.
        let mut ramps = buffer(size, [None; 4])?;
        let support = self.extent.min(opt.patch_size.max(4));
        if support >= 4 {
            for (t, channels) in ramps.iter_mut().enumerate() {
                check(stop)?;
                let at = |d: usize| input[self.at(start + t, -(d as isize))];
                let (last, previous) = (at(1), at(2));
                for c in 0..4 {
                    let base = i64::from(last[c]);
                    let step = base - i64::from(previous[c]);
                    if (3..=support).all(|d| i64::from(at(d)[c]) == base - (d - 1) as i64 * step) {
                        channels[c] = Some((base, step));
                    }
                }
            }
        }
        let mut depth = 0;
        while depth < self.extra {
            check(stop)?;
            let run = reach.min(self.extra - depth);
            let (history, upcoming) = strip.split_at_mut(depth * size);
            let known = |t: usize, back: usize| {
                if back > depth {
                    input[self.at(start + t, depth as isize - back as isize)]
                } else {
                    history[(depth - back) * size + t]
                }
            };
            // Compare the already known overlap with candidate interiors. The
            // first candidates follow the same scan lines to continue stripes.
            let normals = (self.extent - run).saturating_sub(context) + 1;
            let tangents = self.span - size + 1;
            let count = opt.candidates.min(normals * tangents);
            let mut best = (u128::MAX, 0, 0);
            let mut state = (start as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ depth as u64;
            let mut draw = |range: usize| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((u128::from(state) * range as u128) >> 64) as usize
            };
            for i in 0..count {
                if i % 64 == 0 {
                    check(stop)?;
                }
                let (offset, distance) = if i < normals && (i == 0 || i < count.div_ceil(2)) {
                    (start, run + i)
                } else if count == normals * tangents {
                    ((start + i / normals) % tangents, run + i % normals)
                } else {
                    (draw(tangents), run + draw(normals))
                };
                let mut cost = 0u128;
                for j in 1..=context {
                    if j % 64 == 0 {
                        check(stop)?;
                    }
                    let d = (distance + j).min(self.extent);
                    for t in 0..size {
                        let donor = input[self.at(offset + t, -(d as isize))];
                        let delta = error(known(t, j), donor);
                        cost += u128::from(delta * delta);
                    }
                    if cost >= best.0 {
                        break;
                    }
                }
                if cost < best.0 {
                    best = (cost, offset, distance);
                }
                if cost == 0 {
                    break;
                }
            }
            let (_, offset, distance) = best;
            for t in 0..size {
                if t % 64 == 0 {
                    check(stop)?;
                }
                let last = known(t, 1);
                let previous = known(t, 2.min(self.extent));
                let third = known(t, 3.min(self.extent));
                let prior = input[self.at(offset + t, -((distance + 1).min(self.extent) as isize))];
                // Translate the patch by its seam residual. On a smooth ramp,
                // continue the local slope. Curvature suppresses extrapolation
                // on texture boundaries and prevents high-contrast streaks.
                let slope: [f64; 4] = std::array::from_fn(|c| {
                    let a = f64::from(last[c]) - f64::from(previous[c]);
                    let b = f64::from(previous[c]) - f64::from(third[c]);
                    let agreement = 1.0 - (a - b).abs() / (a.abs() + b.abs() + 1.0);
                    a * agreement * agreement
                });
                for j in 0..run {
                    let donor = input[self.at(offset + t, -((distance - j) as isize))];
                    let corrected = std::array::from_fn(|c| {
                        let residual = f64::from(last[c]) - f64::from(prior[c]);
                        let prediction = f64::from(last[c]) + slope[c] * (j + 1) as f64;
                        let variation = f64::from(donor[c]) - f64::from(prior[c]);
                        let gain = (variation - slope[c] * (j + 1) as f64).abs();
                        let confidence = 1.0 / (1.0 + gain / (slope[c].abs() + 1.0));
                        let shifted = f64::from(donor[c]) + residual;
                        (shifted + (prediction - shifted) * confidence).round() as u16
                    });
                    let blend = opt.blend * smooth(1.0 - j as f64 / (opt.feather.max(1) as f64));
                    let mut sample = if opt.feather == 0 {
                        donor
                    } else {
                        mix(donor, corrected, blend)
                    };
                    for (c, ramp) in ramps[t].iter().enumerate() {
                        if let Some((base, step)) = ramp {
                            let prediction = base + (depth + j + 1) as i64 * step;
                            sample[c] = prediction.clamp(0, i64::from(u16::MAX)) as u16;
                        }
                    }
                    upcoming[j * size + t] = sample;
                }
            }
            depth += run;
        }
        Ok(strip)
    }
}

fn quilt(canvas: &mut [Pixel], edges: [Edge; 2], opt: &Settings, stop: Stop<'_>) -> R<()> {
    let overlap = opt.patch_size / 3;
    let step = opt.patch_size - overlap;
    let count = |e: Edge| {
        if e.extra == 0 {
            0
        } else {
            1 + e.span.saturating_sub(opt.patch_size).div_ceil(step)
        }
    };
    let first = count(edges[0]);
    let jobs = first + count(edges[1]);
    if jobs == 0 {
        return Ok(());
    }
    let strips = parallel(jobs, opt.worker_count(), |job| {
        let (edge, k) = if job < first {
            (edges[0], job)
        } else {
            (edges[1], job - first)
        };
        let start = k * step;
        let size = (edge.span - start).min(opt.patch_size);
        Ok((
            edge,
            start,
            size,
            edge.strip(canvas, start, size, opt, stop)?,
        ))
    })?;
    for (edge, start, size, pixels) in strips {
        check(stop)?;
        for (j, row) in pixels.chunks_exact(size).enumerate() {
            for (t, &px) in row.iter().enumerate() {
                let idx = edge.at(start + t, j as isize);
                canvas[idx] = if start > 0 && t < overlap {
                    mix(
                        canvas[idx],
                        px,
                        smooth((t + 1) as f64 / (overlap + 1) as f64),
                    )
                } else {
                    px
                };
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default)]
struct Motion {
    dx: isize,
    dy: isize,
    cost: f64,
}

impl Motion {
    fn key(self) -> (f64, usize) {
        (self.cost, self.dx.unsigned_abs() + self.dy.unsigned_abs())
    }
}

#[derive(Clone, Copy)]
struct Match<'a> {
    layout: Canvas,
    current: &'a [Pixel],
    neighbour: &'a [Pixel],
    opt: &'a Settings,
}

impl Match<'_> {
    // The grid is in source space. Only compare the intersection of both
    // views. Penalise poor coverage so that a single coincident pixel at a
    // distant corner cannot win the camera motion estimate.
    fn score(
        self,
        dx: isize,
        dy: isize,
        region: (usize, usize, usize, usize),
        step: usize,
    ) -> Motion {
        let (x, y, right, bottom) = region;
        let w = self.layout.source_width;
        let h = self.layout.source_height;
        let x0 = x.max((-dx).max(0) as usize);
        let y0 = y.max((-dy).max(0) as usize);
        let x1 = right.min(w.saturating_sub(dx.max(0) as usize));
        let y1 = bottom.min(h.saturating_sub(dy.max(0) as usize));
        let mut sum = 0u64;
        let mut count = 0u64;
        for row in (y0..y1).step_by(step) {
            let a = row * w;
            let b = (row as isize + dy) as usize * w;
            for col in (x0..x1).step_by(step) {
                sum += error(
                    self.current[a + col],
                    self.neighbour[b + (col as isize + dx) as usize],
                );
                count += 1;
            }
        }
        let coverage = (x1.saturating_sub(x0) * y1.saturating_sub(y0)) as f64
            / ((right - x) * (bottom - y)) as f64;
        let cost = if count == 0 {
            f64::INFINITY
        } else {
            sum as f64 / (count as f64 * 3.0 * 65535.0 * coverage)
        };
        Motion { dx, dy, cost }
    }

    fn limits(self) -> (isize, isize) {
        let c = self.layout;
        (
            self.opt.search_radius.min(c.source_width - 1) as isize,
            self.opt.search_radius.min(c.source_height - 1) as isize,
        )
    }

    fn global(self, stop: Stop<'_>) -> R<Motion> {
        let c = self.layout;
        let area = (0, 0, c.source_width, c.source_height);
        let spacing = c
            .source_width
            .min(c.source_height)
            .div_ceil(self.opt.patch_size);
        let (rx, ry) = self.limits();
        let mut best = self.score(0, 0, area, spacing);
        if best.cost == 0.0 {
            return Ok(best);
        }
        // Search the full displacement window for typical pans. Larger
        // searches use successively finer lattices around the best match.
        let mut step = (rx.max(ry) as usize / self.opt.patch_size).max(1);
        let mut bounds = (-rx, rx, -ry, ry);
        loop {
            for dy in (bounds.2..=bounds.3).step_by(step) {
                check(stop)?;
                for dx in (bounds.0..=bounds.1).step_by(step) {
                    let m = self.score(dx, dy, area, spacing);
                    if m.key() < best.key() {
                        best = m;
                    }
                }
            }
            if step == 1 {
                return Ok(best);
            }
            let d = step as isize;
            bounds = (
                (best.dx - d).max(-rx),
                (best.dx + d).min(rx),
                (best.dy - d).max(-ry),
                (best.dy + d).min(ry),
            );
            step = step.div_ceil(2);
        }
    }

    // Refine the camera estimate near the visible boundary. Prefer the
    // coherent camera field in flat regions and reject occluded blocks.
    fn local(self, x: usize, y: usize, global: Motion) -> Motion {
        let c = self.layout;
        let p = self.opt.patch_size;
        let region = (
            x.saturating_sub(p),
            y.saturating_sub(p),
            x.saturating_add(p).min(c.source_width),
            y.saturating_add(p).min(c.source_height),
        );
        let mut best = self.score(global.dx, global.dy, region, 1);
        if best.cost == 0.0 {
            return best;
        }
        let (rx, ry) = self.limits();
        let mut step = (p.min(rx.max(ry) as usize) / 2).max(1) as isize;
        loop {
            let center = best;
            for dy in [-step, 0, step] {
                for dx in [-step, 0, step] {
                    let u = (center.dx + dx).clamp(-rx, rx);
                    let v = (center.dy + dy).clamp(-ry, ry);
                    let m = self.score(u, v, region, 1);
                    if m.cost < best.cost {
                        best = m;
                    }
                }
            }
            if step == 1 {
                break;
            }
            step = (step + 1) / 2;
        }
        best
    }
}

#[derive(Default, Debug)]
pub struct Metrics {
    pub revealed_pixels: u64,
    pub propagated_pixels: u64,
    pub excluded_neighbours: usize,
}

struct Reference<'a> {
    pair: Match<'a>,
    motion: Motion,
    distance: usize,
    previous: bool,
}

impl Settings {
    fn confidence(&self, cost: f64) -> f64 {
        if cost == 0.0 {
            1.0
        } else if cost >= self.scene_cut_threshold {
            0.0
        } else {
            1.0 - smooth(cost / self.scene_cut_threshold)
        }
    }

    fn temporal(
        &self,
        c: Canvas,
        canvas: &mut [Pixel],
        frames: &[&[Pixel]],
        center: usize,
        prior: Option<&[Pixel]>,
        stop: Stop<'_>,
    ) -> R<Metrics> {
        let mut stats = Metrics::default();
        let pairs = frames
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != center && i.abs_diff(center) <= self.radius())
            .map(|(i, other)| {
                (
                    i,
                    Match {
                        layout: c,
                        current: frames[center],
                        neighbour: other,
                        opt: self,
                    },
                )
            })
            .collect::<Vec<_>>();
        if pairs.is_empty() {
            return Ok(stats);
        }
        let motions = parallel(pairs.len(), self.worker_count(), |i| {
            pairs[i].1.global(stop)
        })?;
        let mut refs = Vec::new();
        for past in [true, false] {
            let mut side = pairs
                .iter()
                .zip(&motions)
                .filter(|((i, _), _)| (*i < center) == past)
                .collect::<Vec<_>>();
            if past {
                side.reverse();
            }
            for ((i, pair), &motion) in side {
                if self.confidence(motion.cost) == 0.0 {
                    break;
                }
                refs.push(Reference {
                    pair: *pair,
                    motion,
                    distance: i.abs_diff(center),
                    previous: past && i + 1 == center,
                });
            }
        }
        stats.excluded_neighbours = pairs.len() - refs.len();
        if refs.is_empty() {
            return Ok(stats);
        }
        // Cache the motion of each boundary patch once, even for very wide extensions.
        let p = self.patch_size;
        let cols = c.source_width.div_ceil(p);
        let rows = c.source_height.div_ceil(p);
        let mut blocks = Vec::new();
        for by in 0..rows {
            if by == 0 || by + 1 == rows {
                blocks.extend((0..cols).map(|bx| (bx, by)));
            } else {
                blocks.push((0, by));
                if cols > 1 {
                    blocks.push((cols - 1, by));
                }
            }
        }
        let offsets = parallel(blocks.len(), self.worker_count(), |i| {
            check(stop)?;
            let (bx, by) = blocks[i];
            let x = (bx * p + p / 2).min(c.source_width - 1);
            let y = (by * p + p / 2).min(c.source_height - 1);
            Ok(refs
                .iter()
                .map(|r| r.pair.local(x, y, r.motion))
                .collect::<Vec<_>>())
        })?;
        let mut index = std::collections::BTreeMap::new();
        for (pos, field) in blocks.into_iter().zip(offsets) {
            index.insert(pos, field);
        }
        let strips = parallel(c.height, self.worker_count(), |row| {
            check(stop)?;
            let y = row as isize - c.top as isize;
            let by = (y.clamp(0, c.source_height as isize - 1) as usize) / p;
            let mut results = Vec::new();
            for col in 0..c.width {
                if c.inside(col, row) {
                    continue;
                }
                let x = col as isize - c.left as isize;
                let bx = (x.clamp(0, c.source_width as isize - 1) as usize) / p;
                let field = &index[&(bx, by)];
                let mut seen = [0.0; 4];
                let mut total = 0.0;
                let mut confidence = 0.0_f64;
                let mut history = None;
                for (r, m) in refs.iter().zip(field) {
                    let trust = self.confidence(m.cost);
                    if trust == 0.0 {
                        continue;
                    }
                    let (u, v) = (x + m.dx, y + m.dy);
                    if (0..c.source_width as isize).contains(&u)
                        && (0..c.source_height as isize).contains(&v)
                    {
                        let observed = r.pair.neighbour[v as usize * c.source_width + u as usize];
                        let weight = trust / r.distance as f64;
                        for i in 0..4 {
                            seen[i] += f64::from(observed[i]) * weight;
                        }
                        total += weight;
                        confidence = confidence.max(trust);
                    } else if r.previous {
                        if let Some(old) = prior {
                            let (px, py) = (u + c.left as isize, v + c.top as isize);
                            if (0..c.width as isize).contains(&px)
                                && (0..c.height as isize).contains(&py)
                            {
                                history = Some((old[py as usize * c.width + px as usize], trust));
                            }
                        }
                    }
                }
                let at = row * c.width + col;
                let current = canvas[at];
                if total > 0.0 {
                    results.push((
                        at,
                        mix(
                            current,
                            seen.map(|s| (s / total).round() as u16),
                            self.temporal_strength * confidence,
                        ),
                        true,
                    ));
                } else if let Some((old, trust)) = history {
                    // A finite window's worth of history, with a fresh spatial
                    // contribution on every picture (no indefinite freeze).
                    let weight = refs.len() as f64 / (refs.len() + 1) as f64;
                    results.push((
                        at,
                        mix(current, old, self.temporal_strength * trust * weight),
                        false,
                    ));
                }
            }
            Ok(results)
        })?;
        for (at, value, revealed) in strips.into_iter().flatten() {
            canvas[at] = value;
            if revealed {
                stats.revealed_pixels += 1;
            } else {
                stats.propagated_pixels += 1;
            }
        }
        Ok(stats)
    }

    /// Input frames are chronological, with `center` identifying the frame to
    /// extend. All four channels retain their full original precision.
    pub fn render(
        &self,
        width: usize,
        height: usize,
        frames: &[&[Pixel]],
        center: usize,
        previous_canvas: Option<&[Pixel]>,
        stop: Stop<'_>,
    ) -> R<(Vec<Pixel>, Metrics)> {
        check(stop)?;
        let c = self.canvas(width, height)?;
        let len = c.len()?;
        if center >= frames.len()
            || frames.iter().any(|f| f.len() != width * height)
            || previous_canvas.is_some_and(|f| f.len() != len)
        {
            return Err("Frame window does not match the canvas".into());
        }
        let mut out = buffer(len, [0; 4])?;
        let origin = c.top * c.width + c.left;
        for (y, row) in frames[center].chunks_exact(width).enumerate() {
            let at = origin + y * c.width;
            out[at..at + width].copy_from_slice(row);
        }
        let sides = Edge {
            base: origin.saturating_sub(1),
            along: c.width,
            normal: -1,
            span: height,
            extent: width,
            extra: c.left,
        };
        quilt(
            &mut out,
            [
                sides,
                Edge {
                    base: origin + width,
                    normal: 1,
                    extra: c.width - c.left - width,
                    ..sides
                },
            ],
            self,
            stop,
        )?;
        let ends = Edge {
            base: c.top.saturating_sub(1) * c.width,
            along: 1,
            normal: -(c.width as isize),
            span: c.width,
            extent: height,
            extra: c.top,
        };
        quilt(
            &mut out,
            [
                ends,
                Edge {
                    base: (c.top + height) * c.width,
                    normal: c.width as isize,
                    extra: c.height - c.top - height,
                    ..ends
                },
            ],
            self,
            stop,
        )?;
        let stats = self.temporal(c, &mut out, frames, center, previous_canvas, stop)?;
        if !self.protect_source && self.feather > 0 && self.blend > 0.0 {
            for y in 0..height {
                check(stop)?;
                for x in 0..width {
                    let at = origin + y * c.width + x;
                    let mut nearest = (usize::MAX, at);
                    if c.left > 0 {
                        nearest = nearest.min((x, at - x - 1));
                    }
                    if c.left + width < c.width {
                        nearest = nearest.min((width - 1 - x, at + width - x));
                    }
                    if c.top > 0 {
                        nearest = nearest.min((y, at - (y + 1) * c.width));
                    }
                    if c.top + height < c.height {
                        nearest = nearest.min((height - 1 - y, at + (height - y) * c.width));
                    }
                    if nearest.0 < self.feather {
                        let weight =
                            self.blend * smooth(1.0 - nearest.0 as f64 / self.feather as f64) / 2.0;
                        out[at] = mix(out[at], out[nearest.1], weight);
                    }
                }
            }
        }
        check(stop)?;
        Ok((out, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn panorama(left: usize) -> Vec<Pixel> {
        (0..24 * 12)
            .map(|i| {
                let (x, y) = (left + i % 24, i / 24);
                [
                    ((x * 13231 + y * 7291) % 65536) as u16,
                    (x * 1307) as u16,
                    (y * 4444) as u16,
                    65535,
                ]
            })
            .collect()
    }

    #[test]
    fn aspect_is_reduced_and_covering_with_directional_placement() {
        let mut opt = Settings {
            aspect_ratio: Some((32, 18)),
            vertical: Extension::Before,
            horizontal: Extension::After,
            ..Settings::default()
        };
        let c = opt.canvas(31, 15).unwrap();
        assert_eq!((c.width, c.height, c.left, c.top), (32, 18, 0, 3));
        opt.width = Some(32);
        assert!(opt.canvas(31, 15).is_err());
        opt.aspect_ratio = None;
        assert!(opt.canvas(33, 10).is_err());
        assert!(opt.canvas(32, 10).is_err());
        opt.width = Some(u32::MAX);
        opt.height = Some(u32::MAX);
        assert!(opt.canvas(1, 1).is_err());
    }

    #[test]
    fn pan_recovers_observations_from_both_directions_and_rejects_cuts() {
        let opt = Settings {
            width: Some(30),
            workers: 3,
            search_radius: 5,
            patch_size: 6,
            ..Settings::default()
        };
        let (a, b, c) = (panorama(0), panorama(3), panorama(6));
        let (pixels, stats) = opt
            .render(24, 12, &[&a, &b, &c], 1, None, &|| false)
            .unwrap();
        assert_eq!(stats.revealed_pixels, 6 * 12);
        for y in 0..12 {
            assert_eq!(&pixels[y * 30..y * 30 + 3], &a[y * 24..y * 24 + 3]);
            assert_eq!(
                &pixels[y * 30 + 27..y * 30 + 30],
                &c[y * 24 + 21..y * 24 + 24]
            );
        }
        let cut = vec![[65535; 4]; 24 * 12];
        let (alone, _) = opt.render(24, 12, &[&b], 0, None, &|| false).unwrap();
        let (after, stats) = opt
            .render(24, 12, &[&a, &cut, &b], 2, Some(&pixels), &|| false)
            .unwrap();
        assert_eq!(after, alone);
        assert_eq!(stats.excluded_neighbours, 2);
    }

    #[test]
    fn temporal_prior_is_warped_only_outside_source_and_can_be_disabled() {
        let mut opt = Settings {
            width: Some(40),
            workers: 2,
            search_radius: 4,
            ..Settings::default()
        };
        let (a, b) = (panorama(0), panorama(3));
        let old = vec![[65535; 4]; 40 * 12];
        let (out, stats) = opt
            .render(24, 12, &[&a, &b], 1, Some(&old), &|| false)
            .unwrap();
        assert!(stats.propagated_pixels > 0 && stats.revealed_pixels > 0);
        opt.temporal_strength = 0.0;
        let (spatial, stats) = opt
            .render(24, 12, &[&a, &b], 1, Some(&old), &|| false)
            .unwrap();
        assert_eq!(stats.propagated_pixels + stats.revealed_pixels, 0);
        assert_ne!(out, spatial);
        for y in 0..12 {
            assert_eq!(&out[40 * y + 8..40 * y + 32], &b[y * 24..y * 24 + 24]);
        }
    }

    #[test]
    fn protected_samples_and_corners_are_independent_of_worker_count() {
        let input = panorama(2);
        let mut opt = Settings {
            width: Some(67),
            height: Some(39),
            workers: 1,
            patch_size: 5,
            feather: 2,
            ..Settings::default()
        };
        let run = |s: &Settings| s.render(24, 12, &[&input], 0, None, &|| false).unwrap().0;
        let single = run(&opt);
        assert!(single.iter().all(|p| p[3] == 65535));
        let c = opt.canvas(24, 12).unwrap();
        for y in 0..12 {
            let origin = (c.top + y) * 67 + c.left;
            assert_eq!(&single[origin..origin + 24], &input[y * 24..y * 24 + 24]);
        }
        opt.workers = 37;
        assert_eq!(opt.worker_count(), 37);
        assert_eq!(single, run(&opt));
        opt.workers = 2;
        opt.protect_source = false;
        let blended = run(&opt);
        assert_ne!(blended, single);
        for y in 2..10 {
            let start = (c.top + y) * 67 + c.left + 2;
            assert_eq!(blended[start..start + 20], single[start..start + 20]);
        }
        opt.protect_source = true;
        opt.blend = 0.0;
        assert_ne!(single, run(&opt));
    }

    #[test]
    fn smooth_gradients_continue_through_multiple_patches_and_corners() {
        let opt = Settings {
            width: Some(53),
            height: Some(42),
            workers: 3,
            patch_size: 6,
            ..Settings::default()
        };
        let c = opt.canvas(14, 13).unwrap();
        let ramp = |x: usize, y: usize| {
            [
                (x * 251 + y * 397) as u16,
                (49152 - x * 709) as u16,
                (y * 1025) as u16,
                65535,
            ]
        };
        let input: Vec<_> = (0..14 * 13)
            .map(|i| ramp(i % 14 + c.left, i / 14 + c.top))
            .collect();
        let (pixels, _) = opt.render(14, 13, &[&input], 0, None, &|| false).unwrap();
        for (i, &pixel) in pixels.iter().enumerate() {
            assert_eq!(pixel, ramp(i % c.width, i / c.width));
        }
    }

    #[test]
    fn large_search_and_patch_sizes_use_the_available_motion_support() {
        let opt = Settings {
            width: Some(26),
            workers: 1,
            patch_size: usize::MAX,
            search_radius: usize::MAX,
            ..Settings::default()
        };
        let current = panorama(3);
        let mut neighbour = panorama(4);
        for p in &mut neighbour {
            p[0] ^= 1;
        }
        let (_, stats) = opt
            .render(24, 12, &[&current, &neighbour], 0, None, &|| false)
            .unwrap();
        assert_eq!(stats.revealed_pixels, 12);
    }

    #[test]
    fn small_sources_and_large_patches_do_not_wrap_or_read_unwritten_samples() {
        for (w, h) in [(1, 1), (1, 7), (9, 1), (3, 2)] {
            for patch_size in [1, 2, 3, 16, 1024] {
                let opt = Settings {
                    width: Some(14),
                    height: Some(11),
                    workers: 1,
                    patch_size,
                    ..Settings::default()
                };
                let sample = [13, 567, 12355, 41654];
                let src = vec![sample; w * h];
                let (pixels, _) = opt.render(w, h, &[&src], 0, None, &|| false).unwrap();
                assert!(pixels.iter().all(|p| *p == sample));
            }
        }
        let opt = Settings {
            width: Some(30),
            ..Settings::default()
        };
        assert!(opt
            .render(24, 12, &[&panorama(0)], 0, None, &|| true)
            .unwrap_err()
            .contains("cancelled"));
    }
}
