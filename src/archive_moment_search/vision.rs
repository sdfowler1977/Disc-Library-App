//! Pixel measurements, spatial colour/shape/texture/HOG descriptors, multi-object
//! foreground tracking, camera motion, optical text, and image/video-conditioned matching.
use super::{check, Event, Options, R};
use disc_library::motion_graphics::{FontBook, GlyphCoverage};
use std::sync::{atomic::AtomicBool, OnceLock};

const COLORS: [&str; 12] = [
    "black", "gray", "white", "red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink",
    "brown",
];

fn color(p: &[u8]) -> usize {
    let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
    let max = r.max(g).max(b);
    let diff = max - r.min(g).min(b);
    if max < 35 {
        return 0;
    }
    if diff < 20.max(max / 7) {
        return if max >= 211 { 2 } else { 1 };
    }
    let hue = if max == r {
        (60 * (g - b) / diff).rem_euclid(360)
    } else if max == g {
        120 + 60 * (b - r) / diff
    } else {
        240 + 60 * (r - g) / diff
    };
    match hue {
        15..=44 if max < 170 => 11,
        15..=44 => 4,
        45..=73 => 5,
        74..=160 => 6,
        161..=197 => 7,
        198..=259 => 8,
        260..=303 => 9,
        304..=344 => 10,
        _ => 3,
    }
}

pub(super) const GRID: usize = 12;
pub(super) const HOG_CELLS: usize = 4;
pub(super) const HOG_BINS: usize = 8;
pub(super) const HOG_LEN: usize = HOG_CELLS * HOG_CELLS * HOG_BINS;
pub(super) type Grid = [[u8; 3]; GRID * GRID];
pub(super) type Hog = [u8; HOG_LEN];

/// Compact visual descriptor stored per sampled frame in the index, enabling
/// query-time image-conditioned, object-region, and video-clip DTW retrieval
/// without re-decoding the archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct VisualFrame {
    pub at: u64,
    pub grid: Grid,
    pub hog: Hog,
    pub motion: [i8; 2],
}

/// Representative scene keyframe kept briefly in memory only when an optional
/// AI vision peer is configured to annotate scenes during indexing.
pub(super) struct Keyframe {
    pub start: u64,
    pub end: u64,
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    pub hint: String,
}

pub(super) struct Sample {
    pub at: u64,
    pub desc: String,
    pub grid: Grid,
    pub hog: Hog,
    avg_luma: u8,
    centre: Option<(f64, f64)>,
    text: Vec<(String, f64)>,
    matches: Vec<(String, f64)>,
    rgb: Option<(usize, usize, Vec<u8>)>,
}

pub(super) struct Example {
    pub name: String,
    pub grid: Grid,
    pub hog: Hog,
}

/// Compute a 4x4x8 L2-normalized spatial Histogram of Oriented Gradients from luma.
pub(super) fn compute_hog(luma: &[u8], w: usize, h: usize) -> (Hog, f64, [f64; 4]) {
    let mut bins = [0.0f64; HOG_LEN];
    let mut total_mag = 0.0f64;
    let mut orient_totals = [0.0f64; 4]; // 0=horiz, 1=diag1, 2=vert, 3=diag2
    if w >= 3 && h >= 3 {
        let step_y = (h / 96).max(1);
        let step_x = (w / 96).max(1);
        let mut samples = 0usize;
        let mut y = 1;
        while y + 1 < h {
            let cy = (y * HOG_CELLS / h).min(HOG_CELLS - 1);
            let mut x = 1;
            while x + 1 < w {
                let gx = luma[y * w + x + 1] as f64 - luma[y * w + x - 1] as f64;
                let gy = luma[(y + 1) * w + x] as f64 - luma[(y - 1) * w + x] as f64;
                let mag = (gx * gx + gy * gy).sqrt();
                total_mag += mag;
                samples += 1;
                if mag > 4.0 {
                    // Unsigned orientation in [0, pi) mapped to 8 bins.
                    let mut angle = gy.atan2(gx);
                    if angle < 0.0 {
                        angle += std::f64::consts::PI;
                    }
                    let bin = ((angle / std::f64::consts::PI) * HOG_BINS as f64) as usize;
                    let bin = bin.min(HOG_BINS - 1);
                    let cx = (x * HOG_CELLS / w).min(HOG_CELLS - 1);
                    bins[(cy * HOG_CELLS + cx) * HOG_BINS + bin] += mag;
                    orient_totals[bin / 2] += mag;
                }
                x += step_x;
            }
            y += step_y;
        }
        if samples > 0 {
            total_mag /= samples as f64;
        }
    }
    let norm = bins.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut out = [0u8; HOG_LEN];
    if norm > 1e-6 {
        for (dst, &val) in out.iter_mut().zip(&bins) {
            *dst = ((val / norm) * 255.0).clamp(0.0, 255.0).round() as u8;
        }
    }
    (out, total_mag, orient_totals)
}

/// Normalize example pictures to the same spatial colour cells and HOG structure
/// as the source frames. The name labels an example, never the media being indexed.
pub(super) fn example(path: &std::path::Path, cancel: &AtomicBool) -> R<Example> {
    use disc_library::preview_media_io::{read_source_frame, FrameSelector};
    check(cancel)?;
    let image = read_source_frame(path, &FrameSelector::default(), 0)?;
    let (w, h) = (image.width as usize, image.height as usize);
    if w == 0 || h == 0 || image.rgb.len() != w * h * 3 {
        return Err("Invalid example picture".into());
    }
    let mut cells = [[0u64; 4]; GRID * GRID];
    let mut luma = Vec::with_capacity(w * h);
    for (y, row) in image.rgb.chunks_exact(w * 3).enumerate() {
        check(cancel)?;
        for (x, pixel) in row.chunks_exact(3).enumerate() {
            luma.push(
                ((54 * u32::from(pixel[0]) + 183 * u32::from(pixel[1]) + 19 * u32::from(pixel[2]))
                    >> 8) as u8,
            );
            accumulate(&mut cells[(y * GRID / h) * GRID + x * GRID / w], pixel);
        }
    }
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or("Invalid example picture name")?
        .replace('_', " ");
    let (hog, _, _) = compute_hog(&luma, w, h);
    Ok(Example {
        name,
        grid: average(cells, &image.rgb, w, h),
        hog,
    })
}

fn accumulate(cell: &mut [u64; 4], pixel: &[u8]) {
    for k in 0..3 {
        cell[k] += u64::from(pixel[k]);
    }
    cell[3] += 1;
}

fn average(cells: [[u64; 4]; GRID * GRID], rgb: &[u8], w: usize, h: usize) -> Grid {
    std::array::from_fn(|i| {
        let p = cells[i];
        if p[3] == 0 {
            let x = (i % GRID) * w / GRID;
            let y = (i / GRID) * h / GRID;
            std::array::from_fn(|k| rgb[(y * w + x) * 3 + k])
        } else {
            std::array::from_fn(|k| (p[k] / p[3]) as u8)
        }
    })
}

fn grid_rms_similarity(a: &Grid, b: &Grid) -> f64 {
    let squared: u64 = a
        .iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| u64::from(x.abs_diff(*y)).pow(2))
        .sum();
    let rms = (squared as f64 / (GRID * GRID * 3) as f64).sqrt();
    (1.0 - rms / 255.0).clamp(0.0, 1.0)
}

fn hog_cosine(a: &Hog, b: &Hog) -> Option<f64> {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na < 16.0 || nb < 16.0 {
        return None;
    }
    Some((dot / (na.sqrt() * nb.sqrt())).clamp(0.0, 1.0))
}

/// Exposure-robust whole-frame similarity combining spatial RGB layout and HOG edges.
pub(super) fn frame_similarity(a_grid: &Grid, a_hog: &Hog, b_grid: &Grid, b_hog: &Hog) -> f64 {
    let rms = grid_rms_similarity(a_grid, b_grid);
    // Brightness-adjusted RMS handles mild exposure/gamma shifts while keeping
    // distinct hues well separated.
    let mean_a = a_grid.iter().flatten().map(|&v| f64::from(v)).sum::<f64>()
        / (GRID * GRID * 3) as f64;
    let mean_b = b_grid.iter().flatten().map(|&v| f64::from(v)).sum::<f64>()
        / (GRID * GRID * 3) as f64;
    let shift = (mean_a - mean_b).clamp(-45.0, 45.0);
    let adj_sq: f64 = a_grid
        .iter()
        .flatten()
        .zip(b_grid.iter().flatten())
        .map(|(&x, &y)| {
            let d = (f64::from(x) - (f64::from(y) + shift)).abs();
            d * d
        })
        .sum();
    let adj_rms = (1.0 - (adj_sq / (GRID * GRID * 3) as f64).sqrt() / 255.0).clamp(0.0, 1.0);
    let color_score = rms.max(0.85 * adj_rms + 0.15 * rms);

    match hog_cosine(a_hog, b_hog) {
        Some(hog_sim) => (0.58 * color_score + 0.42 * hog_sim).clamp(0.0, 1.0),
        None => {
            // If only one frame has strong edges and the other is flat, penalize slightly.
            let a_has = a_hog.iter().any(|&v| v > 20);
            let b_has = b_hog.iter().any(|&v| v > 20);
            if a_has != b_has {
                color_score * 0.88
            } else {
                rms
            }
        }
    }
}

/// Multi-scale sliding-window sub-frame similarity for cropped object / region
/// image-conditioned retrieval (e.g. locating a cropped sign or foreground
/// object anywhere inside a larger frame).
fn region_similarity(query: &Grid, target: &Grid) -> f64 {
    // Only search sub-regions when the target itself has spatial contrast;
    // a solid uniform target should match via whole-frame similarity.
    let target_var = grid_variance(target);
    if target_var < 64.0 {
        return 0.0;
    }
    let mut best = 0.0f64;
    for win in [3usize, 4, 6, 8] {
        // Resample query grid down to win x win cells.
        let mut q = vec![[0u8; 3]; win * win];
        for wy in 0..win {
            let sy0 = wy * GRID / win;
            let sy1 = ((wy + 1) * GRID / win).max(sy0 + 1);
            for wx in 0..win {
                let sx0 = wx * GRID / win;
                let sx1 = ((wx + 1) * GRID / win).max(sx0 + 1);
                let mut sum = [0u64; 3];
                let mut cnt = 0u64;
                for sy in sy0..sy1 {
                    for sx in sx0..sx1 {
                        let c = query[sy * GRID + sx];
                        for k in 0..3 {
                            sum[k] += u64::from(c[k]);
                        }
                        cnt += 1;
                    }
                }
                q[wy * win + wx] = std::array::from_fn(|k| (sum[k] / cnt.max(1)) as u8);
            }
        }
        let step = 1;
        let mut ty = 0;
        while ty + win <= GRID {
            let mut tx = 0;
            while tx + win <= GRID {
                let mut sq = 0u64;
                for wy in 0..win {
                    for wx in 0..win {
                        let a = q[wy * win + wx];
                        let b = target[(ty + wy) * GRID + (tx + wx)];
                        for k in 0..3 {
                            sq += u64::from(a[k].abs_diff(b[k])).pow(2);
                        }
                    }
                }
                let rms = (sq as f64 / (win * win * 3) as f64).sqrt();
                let score = (1.0 - rms / 255.0).clamp(0.0, 1.0);
                if score > best {
                    best = score;
                }
                tx += step;
            }
            ty += step;
        }
    }
    best
}

fn grid_variance(grid: &Grid) -> f64 {
    let n = (GRID * GRID * 3) as f64;
    let mean = grid.iter().flatten().map(|&v| f64::from(v)).sum::<f64>() / n;
    grid.iter()
        .flatten()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / n
}

impl Example {
    pub(super) fn score_against(&self, grid: &Grid, hog: &Hog, allow_region: bool) -> f64 {
        let whole = frame_similarity(&self.grid, &self.hog, grid, hog);
        if allow_region {
            let reg = region_similarity(&self.grid, grid);
            whole.max(reg * 0.96)
        } else {
            whole
        }
    }
}

impl Sample {
    pub(super) fn compare(&mut self, examples: &[Example], threshold: f64) {
        for example in examples {
            let score = example.score_against(&self.grid, &self.hog, false);
            if score >= threshold {
                self.matches.push((example.name.clone(), score));
            }
        }
    }
}

/// Search-time image-conditioned retrieval directly against stored visual
/// frames in the index (whole-scene + multi-scale object/region matching).
pub(super) fn match_image_query(
    example: &Example,
    frames: &[VisualFrame],
    duration: u64,
    threshold: f64,
    cancel: &AtomicBool,
) -> R<Vec<Event>> {
    let mut events: Vec<Event> = Vec::new();
    for (idx, frame) in frames.iter().enumerate() {
        check(cancel)?;
        let score = example.score_against(&frame.grid, &frame.hog, true);
        if score < threshold {
            continue;
        }
        let end = frames
            .get(idx + 1)
            .map(|next| next.at)
            .unwrap_or(duration)
            .max(frame.at.saturating_add(1))
            .min(duration);
        if end <= frame.at {
            continue;
        }
        if let Some(last) = events.last_mut().filter(|e| e.end >= frame.at) {
            last.end = last.end.max(end);
            last.confidence = last.confidence.max(score);
        } else {
            events.push(Event::new(
                frame.at,
                end,
                "visual",
                "image match",
                example.name.clone(),
                score,
            ));
        }
    }
    Ok(events)
}

/// Search-time video-conditioned temporal sequence retrieval via subsequence
/// Dynamic Time Warping over stored visual descriptors (color + HOG + motion).
pub(super) fn match_video_query(
    name: &str,
    query: &[VisualFrame],
    frames: &[VisualFrame],
    duration: u64,
    threshold: f64,
    cancel: &AtomicBool,
) -> R<Vec<Event>> {
    if query.is_empty() || frames.is_empty() {
        return Ok(Vec::new());
    }
    if query.len() == 1 {
        let ex = Example {
            name: name.to_owned(),
            grid: query[0].grid,
            hog: query[0].hog,
        };
        let mut hits = match_image_query(&ex, frames, duration, threshold, cancel)?;
        for h in &mut hits {
            h.origin = "video match".into();
        }
        return Ok(hits);
    }
    #[derive(Clone, Copy)]
    struct PathCost {
        cost: f64,
        start: usize,
        length: usize,
    }
    let n = query.len();
    let empty = PathCost {
        cost: f64::INFINITY,
        start: 0,
        length: 0,
    };
    let mut prior = vec![empty; n + 1];
    let mut row = prior.clone();
    let mut matches: Vec<Event> = Vec::new();
    for (i, frame) in frames.iter().enumerate() {
        check(cancel)?;
        prior[0] = PathCost {
            cost: 0.0,
            start: i,
            length: 0,
        };
        for (j, reference) in query.iter().enumerate() {
            let vis = frame_similarity(&frame.grid, &frame.hog, &reference.grid, &reference.hog);
            let mdx = (i32::from(frame.motion[0]) - i32::from(reference.motion[0])).abs() as f64;
            let mdy = (i32::from(frame.motion[1]) - i32::from(reference.motion[1])).abs() as f64;
            let motion_sim = (1.0 - (mdx + mdy) / 254.0).clamp(0.0, 1.0);
            let sim = (0.90 * vis + 0.10 * motion_sim).clamp(0.0, 1.0);
            let mut p = prior[j];
            for other in [prior[j + 1], row[j]] {
                if other.cost < p.cost {
                    p = other;
                }
            }
            row[j + 1] = PathCost {
                cost: p.cost + (1.0 - sim),
                start: p.start,
                length: p.length + 1,
            };
        }
        std::mem::swap(&mut row, &mut prior);
        let path = prior[n];
        if path.length == 0 {
            continue;
        }
        let score = (1.0 - path.cost / path.length as f64).clamp(0.0, 1.0);
        if score < threshold {
            continue;
        }
        let start = frames[path.start].at;
        let end = frames
            .get(i + 1)
            .map(|next| next.at)
            .unwrap_or(duration)
            .max(frame.at.saturating_add(1))
            .min(duration);
        if end <= start {
            continue;
        }
        let hit = Event::new(start, end, "visual", "video match", name.to_owned(), score);
        if let Some(last) = matches.last_mut().filter(|e| e.end > hit.start) {
            if last.confidence < score {
                *last = hit;
            }
        } else {
            matches.push(hit);
        }
    }
    Ok(matches)
}

#[derive(Clone, Copy)]
struct Bounds {
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
}
impl Bounds {
    fn pixel(x: usize, y: usize) -> Self {
        Self {
            left: x,
            top: y,
            right: x,
            bottom: y,
        }
    }
    fn extend(&mut self, x: usize, y: usize) {
        self.left = self.left.min(x);
        self.top = self.top.min(y);
        self.right = self.right.max(x);
        self.bottom = self.bottom.max(y);
    }
    fn width(&self) -> usize {
        self.right - self.left + 1
    }
    fn height(&self) -> usize {
        self.bottom - self.top + 1
    }
}

pub(super) fn sample(
    rgb: &[u8],
    w: usize,
    h: usize,
    at: u64,
    opts: &Options,
    cancel: &AtomicBool,
) -> R<Sample> {
    sample_with_capture(rgb, w, h, at, opts, false, cancel)
}

pub(super) fn sample_with_capture(
    rgb: &[u8],
    w: usize,
    h: usize,
    at: u64,
    opts: &Options,
    keep_rgb: bool,
    cancel: &AtomicBool,
) -> R<Sample> {
    if w == 0 || h == 0 || w.checked_mul(h).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
        return Err("Invalid picture geometry".into());
    }
    let mut counts = [[0usize; COLORS.len()]; 3];
    let mut cells = [[0u64; 4]; GRID * GRID];
    let mut brightness = 0u64;
    let mut bright_sq = 0u64;
    let mut warm_bias = 0i64;
    let mut luma = Vec::new();
    if opts.ocr || opts.visual {
        luma.try_reserve_exact(w * h).map_err(|e| e.to_string())?;
    }
    for (y, row) in rgb.chunks_exact(w * 3).enumerate() {
        check(cancel)?;
        for (x, p) in row.chunks_exact(3).enumerate() {
            let light =
                ((54 * u32::from(p[0]) + 183 * u32::from(p[1]) + 19 * u32::from(p[2])) >> 8) as u8;
            if opts.ocr || opts.visual {
                luma.push(light);
            }
            if !opts.visual {
                continue;
            }
            let lf = u64::from(light);
            brightness += lf;
            bright_sq += lf * lf;
            warm_bias += i64::from(p[0]) - i64::from(p[2]);
            let c = color(p);
            counts[0][c] += 1;
            counts[1 + usize::from(y >= h / 2)][c] += 1;
            accumulate(&mut cells[(y * GRID / h) * GRID + x * GRID / w], p);
        }
    }
    let text = if opts.ocr {
        read_text(&luma, w, h, opts, cancel)?
    } else {
        vec![]
    };
    let grid = average(cells, rgb, w, h);
    let (hog, edge_density, orient_totals) = if opts.visual {
        compute_hog(&luma, w, h)
    } else {
        ([0u8; HOG_LEN], 0.0, [0.0; 4])
    };
    let mut tags = vec!["scene"];
    let size = w * h;
    let dominant = counts[0]
        .iter()
        .enumerate()
        .max_by_key(|(_, v)| **v)
        .unwrap()
        .0;
    tags.push(COLORS[dominant]);
    for (k, count) in counts[0].iter().enumerate() {
        if k != dominant && *count > size / 12 {
            tags.push(COLORS[k]);
        }
    }
    let avg = brightness / size as u64;
    let luma_var = (bright_sq as f64 / size as f64 - (avg as f64) * (avg as f64)).max(0.0);
    let luma_std = luma_var.sqrt();
    if avg < 38 {
        tags.extend(["dark", "night"]);
    } else if avg < 70 {
        tags.push("dark");
    } else if avg > 175 {
        tags.push("bright");
    }
    if luma_std > 62.0 {
        tags.push("high contrast");
    } else if luma_std < 18.0 && counts[0][dominant] != size {
        tags.push("low contrast");
    }
    let mono_share = counts[0][..3].iter().sum::<usize>() as f64 / size as f64;
    if mono_share > 0.93 {
        tags.push("monochrome");
    } else {
        tags.push("colorful");
        let avg_warm = warm_bias as f64 / size as f64;
        if avg_warm > 28.0 {
            tags.push("warm");
        } else if avg_warm < -28.0 {
            tags.push("cool");
        }
    }
    if counts[0][dominant] == size {
        tags.extend(["solid", "minimal"]);
    } else if edge_density > 26.0 {
        tags.extend(["textured", "cluttered"]);
    } else if edge_density > 10.0 {
        tags.push("structured");
        let orient_sum: f64 = orient_totals.iter().sum();
        if orient_sum > 0.0 {
            if orient_totals[0] / orient_sum > 0.42 {
                tags.push("vertical lines");
            }
            if orient_totals[2] / orient_sum > 0.42 {
                tags.push("horizontal lines");
            }
        }
    } else {
        tags.push("minimal");
    }
    if !text.is_empty() && counts[0][dominant] > size / 2 {
        tags.push("title card");
    }
    if counts[1][7] + counts[1][8] > size / 5 && counts[2][7] + counts[2][8] < size / 5 {
        tags.extend(["blue sky", "outdoor", "horizon"]);
        if counts[2][6] > size / 8 {
            tags.extend(["landscape", "vegetation"]);
        }
        if counts[2][11] + counts[2][5] > size / 8 {
            tags.push("sand beach");
        }
    }
    if counts[2][7] + counts[2][8] > size / 4 && counts[1][7] + counts[1][8] < size / 5 {
        tags.extend(["water", "outdoor", "horizon"]);
    }
    if counts[1][3] + counts[1][4] > size / 6 && counts[2][0] > size / 4 {
        tags.push("sunset");
    }
    // Multi-object foreground segmentation: inspect up to 4 prominent non-dominant
    // color objects and record shape, position, and the primary foreground centroid.
    let mut centre = None;
    if opts.visual && counts[0][dominant] > size / 2 && counts[0][dominant] != size {
        let mut object_colors: Vec<usize> = (0..COLORS.len())
            .filter(|&k| k != dominant && counts[0][k] > size / 500)
            .collect();
        object_colors.sort_by_key(|&k| std::cmp::Reverse(counts[0][k]));
        object_colors.truncate(4);

        let mut all_bounds: [Option<Bounds>; COLORS.len()] = [None; COLORS.len()];
        let mut wanted = [false; COLORS.len()];
        for &k in &object_colors {
            wanted[k] = true;
        }
        for (i, p) in rgb.chunks_exact(3).enumerate() {
            let c = color(p);
            if wanted[c] {
                all_bounds[c]
                    .get_or_insert_with(|| Bounds::pixel(i % w, i / w))
                    .extend(i % w, i / w);
            }
        }
        for (rank, &object) in object_colors.iter().enumerate() {
            if let Some(b) = all_bounds[object].filter(|b| b.width() < w && b.height() < h) {
                let fill = counts[0][object] as f64 / (b.width() * b.height()) as f64;
                let aspect = b.width() as f64 / b.height() as f64;
                let square = (0.85..1.18).contains(&aspect);
                if fill > 0.92 {
                    if !tags.contains(&"rectangle") {
                        tags.push("rectangle");
                    }
                    if square && !tags.contains(&"square") {
                        tags.push("square");
                    }
                } else if (0.68..0.88).contains(&fill) {
                    let shape = if square { "circle" } else { "ellipse" };
                    if !tags.contains(&shape) {
                        tags.push(shape);
                    }
                } else if (0.45..0.56).contains(&fill) && !tags.contains(&"triangle") {
                    tags.push("triangle");
                }
                if !tags.contains(&COLORS[object]) {
                    tags.push(COLORS[object]);
                }
                let x = (b.left + b.right + 1) as f64 / (2 * w) as f64;
                let y = (b.top + b.bottom + 1) as f64 / (2 * h) as f64;
                if rank == 0 {
                    centre = Some((x, y));
                }
                let hx = if x < 0.35 {
                    "left"
                } else if x > 0.65 {
                    "right"
                } else {
                    "center"
                };
                if !tags.contains(&hx) {
                    tags.push(hx);
                }
                if y < 0.35 && !tags.contains(&"top") {
                    tags.push("top");
                } else if y > 0.65 && !tags.contains(&"bottom") {
                    tags.push("bottom");
                }
            }
        }
    }
    Ok(Sample {
        at,
        grid,
        hog,
        avg_luma: avg as u8,
        desc: tags.join(" "),
        centre,
        text,
        matches: Vec::new(),
        rgb: if keep_rgb {
            Some((w, h, rgb.to_vec()))
        } else {
            None
        },
    })
}

/// Estimate coarse global camera shift (dx, dy) in grid cells between two frames.
fn estimate_global_shift(prev: &Grid, curr: &Grid) -> (i8, i8) {
    let mut best_err = u64::MAX;
    let mut best = (0i8, 0i8);
    let mut zero_err = u64::MAX;
    for dy in -2i32..=2 {
        for dx in -2i32..=2 {
            let mut err = 0u64;
            let mut cnt = 0u64;
            for y in 2..(GRID as i32 - 2) {
                for x in 2..(GRID as i32 - 2) {
                    let a = prev[(y as usize) * GRID + (x as usize)];
                    let b = curr[((y + dy) as usize) * GRID + ((x + dx) as usize)];
                    for k in 0..3 {
                        err += u64::from(a[k].abs_diff(b[k]));
                    }
                    cnt += 3;
                }
            }
            let avg = err * 100 / cnt.max(1);
            if dx == 0 && dy == 0 {
                zero_err = avg;
            }
            if avg < best_err {
                best_err = avg;
                best = (dx as i8, dy as i8);
            }
        }
    }
    // Only report a pan/tilt shift when it meaningfully improves alignment over (0, 0).
    if best != (0, 0) && best_err + 400 < zero_err {
        best
    } else {
        (0, 0)
    }
}

#[derive(Default)]
pub(super) struct Timeline {
    last: Option<Sample>,
    visual: Vec<Event>,
    readings: Vec<Event>,
    pending: Vec<usize>,
    frames: Vec<VisualFrame>,
    keyframes: Vec<Keyframe>,
}

impl Timeline {
    pub(super) fn push(&mut self, mut s: Sample, opts: &Options) {
        let mut desc = s.desc.clone();
        let mut cut = false;
        let mut motion = [0i8; 2];
        if let Some(prev) = &self.last {
            let delta: f64 = prev
                .grid
                .iter()
                .zip(&s.grid)
                .map(|(a, b)| (0..3).map(|i| a[i].abs_diff(b[i])).max().unwrap() as f64)
                .sum::<f64>()
                / (255. * s.grid.len() as f64);
            cut = delta >= opts.threshold && delta > 0.;
            let shift = prev
                .centre
                .zip(s.centre)
                .map(|((x, y), (u, v))| (u - x, v - y));
            if !cut && shift.is_some_and(|(x, y)| x.abs().max(y.abs()) > 0.005) {
                let (x, y) = shift.unwrap();
                motion = [
                    (x * 127.0).clamp(-127.0, 127.0).round() as i8,
                    (y * 127.0).clamp(-127.0, 127.0).round() as i8,
                ];
                desc.push_str(if x.abs() > y.abs() {
                    if x < 0. {
                        " motion left"
                    } else {
                        " motion right"
                    }
                } else if y < 0. {
                    " motion up"
                } else {
                    " motion down"
                });
            } else if !cut && delta > 0.03 {
                let (gx, gy) = estimate_global_shift(&prev.grid, &s.grid);
                if gx != 0 || gy != 0 {
                    motion = [gx.saturating_mul(32), gy.saturating_mul(32)];
                    if gx.abs() >= gy.abs() {
                        desc.push_str(if gx > 0 {
                            " motion pan left"
                        } else {
                            " motion pan right"
                        });
                    } else {
                        desc.push_str(if gy > 0 {
                            " motion tilt up"
                        } else {
                            " motion tilt down"
                        });
                    }
                } else {
                    let luma_diff = i32::from(s.avg_luma) - i32::from(prev.avg_luma);
                    if luma_diff >= 18 {
                        desc.push_str(" motion fade in");
                    } else if luma_diff <= -18 {
                        desc.push_str(" motion fade out");
                    } else {
                        desc.push_str(" motion");
                    }
                }
            }
        }
        if !desc.contains("motion") {
            desc.push_str(" still");
        }
        if opts.visual {
            self.frames.push(VisualFrame {
                at: s.at,
                grid: s.grid,
                hog: s.hog,
                motion,
            });
            let changed = self
                .visual
                .last()
                .is_none_or(|e| e.text.trim_end_matches(" cut") != desc);
            if cut || changed {
                if let Some(prev) = self.visual.last_mut() {
                    prev.end = s.at;
                }
                if let Some(kf) = self.keyframes.last_mut() {
                    kf.end = s.at;
                }
                if cut {
                    desc.push_str(" cut");
                }
                if let Some((w, h, rgb)) = s.rgb.take() {
                    self.keyframes.push(Keyframe {
                        start: s.at,
                        end: s.at,
                        width: w,
                        height: h,
                        rgb,
                        hint: desc.clone(),
                    });
                }
                self.visual
                    .push(Event::new(s.at, s.at, "visual", "pixels", desc, 1.0));
            }
        }
        let old = std::mem::take(&mut self.pending);
        for &i in &old {
            self.readings[i].end = s.at;
        }
        for (channel, origin, (line, confidence)) in s
            .text
            .iter()
            .map(|e| ("ocr", "pixels", e))
            .chain(s.matches.iter().map(|e| ("visual", "picture match", e)))
        {
            let index =
                if let Some(&i) = old.iter().chain(&self.pending).find(|&&i| {
                    self.readings[i].channel == channel && self.readings[i].text == *line
                }) {
                    self.readings[i].confidence = self.readings[i].confidence.max(*confidence);
                    i
                } else {
                    self.readings.push(Event::new(
                        s.at,
                        s.at,
                        channel,
                        origin,
                        line.clone(),
                        *confidence,
                    ));
                    self.readings.len() - 1
                };
            if !self.pending.contains(&index) {
                self.pending.push(index);
            }
        }
        s.rgb = None;
        self.last = Some(s);
    }

    pub(super) fn finish(
        mut self,
        duration: u64,
        events: &mut Vec<Event>,
    ) -> (Vec<VisualFrame>, Vec<Keyframe>) {
        if let Some(last) = self.visual.last_mut() {
            last.end = duration;
        }
        if let Some(last) = self.keyframes.last_mut() {
            last.end = duration;
        }
        for i in self.pending {
            self.readings[i].end = duration;
        }
        events.extend(
            self.visual
                .into_iter()
                .chain(self.readings)
                .filter(|e| e.end > e.start),
        );
        self.keyframes.retain(|kf| kf.end > kf.start);
        (self.frames, self.keyframes)
    }
}

// A two-polarity connected-component reader for high contrast titles. The
// templates come from the same owned lettering used by titles and slates.
struct Letter {
    ch: char,
    bits: u64,
    aspect: f64,
}
fn templates() -> &'static [Letter] {
    static LETTERS: OnceLock<Vec<Letter>> = OnceLock::new();
    LETTERS.get_or_init(|| {
        let mut letters = Vec::new();
        let book = FontBook::new();
        for ch in ('A'..='Z').chain('0'..='9') {
            let columns = crate::timecode_slate::glyph_of(ch);
            let slate = (0..35)
                .map(|i| u8::from(columns[i % 5] & (1 << (i / 5)) != 0))
                .collect::<Vec<_>>();
            let mut add = |pixels: &[u8], stride| {
                let mut b = Bounds {
                    left: stride,
                    right: 0,
                    top: pixels.len() / stride,
                    bottom: 0,
                };
                for (i, &v) in pixels.iter().enumerate() {
                    if v != 0 {
                        b.extend(i % stride, i / stride);
                    }
                }
                if b.left <= b.right {
                    letters.push(Letter {
                        ch,
                        bits: normalized(pixels, stride, b, 1),
                        aspect: b.width() as f64 / b.height() as f64,
                    });
                }
            };
            let (rows, _) = disc_library::ui_font::glyph_6x9(ch);
            let face = (0..54)
                .map(|i| u8::from(rows[i / 6] & (1 << (5 - i % 6)) != 0))
                .collect::<Vec<_>>();
            add(&face, 6);
            add(&slate, 5);
            if let Some(glyph) = book.font("default").and_then(|font| font.glyphs.get(&ch)) {
                if let GlyphCoverage::Bitmap { data, .. } = &glyph.coverage {
                    add(
                        &data.iter().map(|&x| u8::from(x > 0.)).collect::<Vec<_>>(),
                        5,
                    );
                }
            }
        }
        letters
    })
}

fn normalized(mask: &[u8], stride: usize, b: Bounds, ink: u8) -> u64 {
    let mut bits = 0;
    for y in 0..7 {
        for x in 0..5 {
            let u = b.left + (2 * x + 1) * b.width() / 10;
            let v = b.top + (2 * y + 1) * b.height() / 14;
            bits = (bits << 1) | u64::from(mask[v * stride + u] == ink);
        }
    }
    bits
}

fn threshold(luma: &[u8]) -> Option<u8> {
    let mut hist = [0u64; 256];
    for &v in luma {
        hist[v as usize] += 1;
    }
    let sum = luma.iter().map(|&v| v as f64).sum::<f64>();
    let (mut left, mut area, mut best, mut value) = (0., 0., 0., None);
    for (t, &count) in hist.iter().enumerate() {
        area += count as f64;
        left += count as f64 * t as f64;
        let right = luma.len() as f64 - area;
        if area == 0. || right == 0. {
            continue;
        }
        let contrast = (sum - left) / right - left / area;
        let variance = area * right * contrast * contrast;
        if variance > best && contrast > 20. {
            best = variance;
            value = Some(t as u8);
        }
    }
    value
}

fn read_text(
    luma: &[u8],
    w: usize,
    h: usize,
    opts: &Options,
    cancel: &AtomicBool,
) -> R<Vec<(String, f64)>> {
    let mut out = Vec::new();
    let Some(split) = threshold(luma) else {
        return Ok(out);
    };
    use crate::subtitle_image_recognition::{language, layout, picture_lines};
    let profile = language::profile(&opts.ocr_language).ok_or("Unknown text language")?;
    let min_score = opts.ocr_confidence;
    for light in [true, false] {
        let mut mask: Vec<u8> = luma
            .iter()
            .map(|&v| u8::from((v > split) == light))
            .collect();
        let mut chars = Vec::new();
        let mut stack = Vec::new();
        for i in 0..mask.len() {
            if i % w == 0 {
                check(cancel)?;
            }
            if mask[i] != 1 {
                continue;
            }
            let mut b = Bounds::pixel(i % w, i / w);
            mask[i] = 2;
            stack.push(i);
            let mut area = 0;
            while let Some(index) = stack.pop() {
                let (x, y) = (index % w, index / w);
                b.extend(x, y);
                area += 1;
                for row in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                    for col in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                        let j = row * w + col;
                        if mask[j] == 1 {
                            mask[j] = 2;
                            stack.push(j);
                        }
                    }
                }
            }
            if b.height() < 5
                || b.width() > b.height() * 2
                || area == b.width() * b.height()
                || area > w * h / 2
            {
                continue;
            }
            let bits = normalized(&mask, w, b, 2);
            let ratio = b.width() as f64 / b.height() as f64;
            let (score, ch) = templates()
                .iter()
                .map(|letter| {
                    let diff = (bits ^ letter.bits).count_ones();
                    let distance = diff as f64 / 35. + 0.10 * (ratio / letter.aspect).ln().abs();
                    (1. - distance, letter.ch)
                })
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap();
            chars.push((b, ch, score));
        }
        chars.sort_by_key(|(b, _, _)| (b.top, b.left));
        while let Some((first, _, _)) = chars.first().copied() {
            check(cancel)?;
            let mut line = Vec::new();
            chars.retain(|entry| {
                let b = entry.0;
                if b.top.abs_diff(first.top) <= first.height() / 3
                    && b.height().abs_diff(first.height()) <= first.height() / 3
                {
                    line.push(*entry);
                    false
                } else {
                    true
                }
            });
            line.sort_by_key(|e| e.0.left);
            // Proportional fonts and descenders need the line's baseline,
            // stroke width, gaps and character context. Reuse the subtitle
            // reader on just this band, preserving the original polarity.
            if line.len() > 1
                && (line.iter().any(|e| e.2 < min_score)
                    || profile.script == crate::subtitle_image_recognition::font::Script::Cyrillic)
            {
                let x0 = line[0].0.left;
                let x1 = line.iter().map(|e| e.0.right).max().unwrap() + 1;
                let y0 = first.top;
                let y1 = line.iter().map(|e| e.0.bottom).max().unwrap() + 1;
                let ink: Vec<_> = (y0..y1)
                    .flat_map(|y| {
                        mask[y * w + x0..y * w + x1]
                            .iter()
                            .map(|&v| u8::from(v != 0))
                    })
                    .collect();
                let coverage = ink.iter().map(|v| f32::from(*v)).collect();
                let band = layout::mask_from_ink(coverage, ink, x1 - x0, y1 - y0);
                let lines = picture_lines(&band, &profile, min_score as f32);
                if !lines.is_empty() {
                    out.extend(lines.into_iter().map(|l| (l.text, f64::from(l.confidence))));
                    continue;
                }
            }
            line.retain(|e| e.2 >= min_score);
            let mut text = String::new();
            let mut confidence = 0.;
            let mut last = None;
            for &(b, ch, score) in &line {
                if last.is_some_and(|x| b.left.saturating_sub(x) > first.height() / 2) {
                    text.push(' ');
                }
                text.push(ch);
                confidence += score;
                last = Some(b.right + 1);
            }
            if !line.is_empty() {
                out.push((text, confidence / line.len() as f64));
            }
        }
    }
    Ok(out)
}
