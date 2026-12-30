//! Signal-level preprocessing for burned-in camcorder overlays:
//! - Interlace combing detection and edge-directed field reconstruction
//! - Multi-channel luma and chromaticity plane extraction
//! - Separable blur estimation and unsharp restoration
//! - Global Otsu, integral-image local adaptive (Sauvola), and morphological
//!   top-hat binarization for uneven scenes and outlined overlays
//! - Controlled dot-matrix stroke bridging for CRT character generators
use super::{check_cancel, Options, R};
use std::sync::atomic::AtomicBool;

#[derive(Clone, Copy, Debug)]
pub(super) struct Rect {
    pub x: usize,
    pub y: usize,
    pub right: usize,
    pub bottom: usize,
}

impl Rect {
    pub fn w(self) -> usize {
        self.right.saturating_sub(self.x)
    }
    pub fn h(self) -> usize {
        self.bottom.saturating_sub(self.y)
    }
    pub fn join(self, b: Self) -> Self {
        Self {
            x: self.x.min(b.x),
            y: self.y.min(b.y),
            right: self.right.max(b.right),
            bottom: self.bottom.max(b.bottom),
        }
    }
}

/// Extract a crop from an RGB24 frame into a contiguous RGB buffer.
pub(super) fn crop_rgb(
    pixels: &[u8],
    frame_w: usize,
    area: Rect,
    cancel: Option<&AtomicBool>,
) -> R<Vec<u8>> {
    let w = area.w();
    let h = area.h();
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        if y % 32 == 0 {
            check_cancel(cancel)?;
        }
        let src_start = ((area.y + y) * frame_w + area.x) * 3;
        let dst_start = y * w * 3;
        out[dst_start..dst_start + w * 3]
            .copy_from_slice(&pixels[src_start..src_start + w * 3]);
    }
    Ok(out)
}

/// Measure bidirectional vertical combing energy inside a luma plane.
///
/// Interlaced motion combing and single-field overlays both create pixels that
/// are strictly brighter or strictly darker than both immediate vertical
/// neighbours (`y - 1` and `y + 1`) while remaining coherent with same-field
/// neighbours (`y - 2` and `y + 2`).
pub(super) fn combing_score(luma: &[u8], w: usize, h: usize) -> f32 {
    if w < 4 || h < 6 {
        return 0.0;
    }
    let mut combed = 0usize;
    let mut textured = 0usize;
    for y in 2..h - 2 {
        let row = y * w;
        let up1 = (y - 1) * w;
        let dn1 = (y + 1) * w;
        let up2 = (y - 2) * w;
        let dn2 = (y + 2) * w;
        for x in 0..w {
            let c = luma[row + x] as i32;
            let a = luma[up1 + x] as i32;
            let b = luma[dn1 + x] as i32;
            let da = c - a;
            let db = c - b;
            let prod = da * db;
            if da.abs().max(db.abs()) >= 14 {
                textured += 1;
            }
            if prod > 225 {
                let sf = ((luma[up2 + x] as i32 - c).abs()
                    + (luma[dn2 + x] as i32 - c).abs())
                    / 2;
                let inter = (da.abs() + db.abs()) / 2;
                if inter > sf + 6 || prod > 900 {
                    combed += 1;
                }
            }
        }
    }
    if textured < 8 {
        return 0.0;
    }
    (combed as f32 / textured as f32).clamp(0.0, 1.0)
}

/// Extract either the top (even scanlines) or bottom (odd scanlines) field
/// from an RGB crop and reconstruct the missing scanlines using 3-direction
/// edge-directed interpolation (ELA) to preserve diagonal character strokes.
pub(super) fn reconstruct_field_rgb(
    rgb: &[u8],
    w: usize,
    h: usize,
    area_y: usize,
    bottom_field: bool,
) -> Vec<u8> {
    if h < 2 || w == 0 {
        return rgb.to_vec();
    }
    let mut out = vec![0u8; w * h * 3];
    let want_parity = usize::from(bottom_field);
    // Copy native lines of the selected field first.
    for y in 0..h {
        if (area_y + y) % 2 == want_parity {
            let start = y * w * 3;
            out[start..start + w * 3].copy_from_slice(&rgb[start..start + w * 3]);
        }
    }
    let luma_at = |buf: &[u8], x: usize, y: usize| -> i32 {
        let p = (y * w + x) * 3;
        (77 * buf[p] as i32 + 150 * buf[p + 1] as i32 + 29 * buf[p + 2] as i32) >> 8
    };
    // Reconstruct missing lines from the two bracketing kept field lines.
    for y in 0..h {
        if (area_y + y) % 2 == want_parity {
            continue;
        }
        let top = if y > 0 { y - 1 } else { (y + 1).min(h - 1) };
        let bot = if y + 1 < h { y + 1 } else { y.saturating_sub(1) };
        if top == bot {
            let src = top * w * 3;
            let dst = y * w * 3;
            out.copy_within(src..src + w * 3, dst);
            continue;
        }
        for x in 0..w {
            let (tx, bx) = if x > 0 && x + 1 < w {
                let d_vert = (luma_at(&out, x, top) - luma_at(&out, x, bot)).abs();
                let d_left = (luma_at(&out, x - 1, top) - luma_at(&out, x + 1, bot)).abs();
                let d_right = (luma_at(&out, x + 1, top) - luma_at(&out, x - 1, bot)).abs();
                if d_left + 8 < d_vert && d_left <= d_right {
                    (x - 1, x + 1)
                } else if d_right + 8 < d_vert {
                    (x + 1, x - 1)
                } else {
                    (x, x)
                }
            } else {
                (x, x)
            };
            let pt = (top * w + tx) * 3;
            let pb = (bot * w + bx) * 3;
            let pd = (y * w + x) * 3;
            for c in 0..3 {
                out[pd + c] = ((out[pt + c] as u16 + out[pb + c] as u16 + 1) >> 1) as u8;
            }
        }
    }
    out
}

/// Extract luma and significant chromaticity contrast planes from an RGB crop.
pub(super) fn extract_planes(
    rgb: &[u8],
    w: usize,
    h: usize,
    contrast: usize,
    cancel: Option<&AtomicBool>,
) -> R<Vec<Vec<u8>>> {
    let n = w * h;
    let mut luma = Vec::with_capacity(n);
    let mut warm = Vec::with_capacity(n);
    let mut cool = Vec::with_capacity(n);
    let mut red = Vec::with_capacity(n);
    let mut has_warm = false;
    let mut has_cool = false;
    let mut has_red = false;
    let mut max_warm = 0u8;
    let mut min_warm = 255u8;
    let mut max_cool = 0u8;
    let mut min_cool = 255u8;
    let mut max_red = 0u8;
    let mut min_red = 255u8;
    let mut max_luma = 0u8;
    let mut min_luma = 255u8;

    for y in 0..h {
        if y % 32 == 0 {
            check_cancel(cancel)?;
        }
        let row = y * w * 3;
        for x in 0..w {
            let p = row + x * 3;
            let (r, g, b) = (rgb[p], rgb[p + 1], rgb[p + 2]);
            let yv = ((77 * r as u32 + 150 * g as u32 + 29 * b as u32) >> 8) as u8;
            let wv = r.max(g).saturating_sub(b);
            let cv = g.max(b).saturating_sub(r);
            let rv = r.saturating_sub(g.min(b));
            luma.push(yv);
            warm.push(wv);
            cool.push(cv);
            red.push(rv);
            max_luma = max_luma.max(yv);
            min_luma = min_luma.min(yv);
            max_warm = max_warm.max(wv);
            min_warm = min_warm.min(wv);
            max_cool = max_cool.max(cv);
            min_cool = min_cool.min(cv);
            max_red = max_red.max(rv);
            min_red = min_red.min(rv);
            has_warm |= wv as usize >= contrast;
            has_cool |= cv as usize >= contrast;
            has_red |= rv as usize >= contrast;
        }
    }

    let red_distinct = !has_warm
        || (0..n)
            .step_by((n / 256).max(1))
            .any(|i| red[i].abs_diff(warm[i]) >= 24);
    let mut planes = Vec::with_capacity(4);
    if (max_luma - min_luma) as usize >= contrast || !(has_warm || has_cool || has_red) {
        planes.push(luma);
    }
    if has_warm && (max_warm - min_warm) as usize >= contrast {
        planes.push(warm);
    }
    if has_cool && (max_cool - min_cool) as usize >= contrast {
        planes.push(cool);
    }
    if has_red && (max_red - min_red) as usize >= contrast && red_distinct {
        planes.push(red);
    }
    Ok(planes)
}

/// Estimate edge sharpness in `[0, 1]`. Lower values indicate optical blur,
/// analog horizontal softening, or upscaled low-resolution video.
pub(super) fn sharpness_score(plane: &[u8], w: usize, h: usize) -> f32 {
    if w < 5 || h < 5 {
        return 1.0;
    }
    let mut grad_sum = 0u64;
    let mut lap_sum = 0u64;
    let mut edges = 0u64;
    for y in 1..h - 1 {
        let r = y * w;
        for x in 1..w - 1 {
            let c = plane[r + x] as i32;
            let gx = (plane[r + x + 1] as i32 - plane[r + x - 1] as i32).abs();
            let gy = (plane[r + w + x] as i32 - plane[r - w + x] as i32).abs();
            let g = gx.max(gy);
            if g >= 16 {
                let lap = (4 * c
                    - plane[r + x - 1] as i32
                    - plane[r + x + 1] as i32
                    - plane[r - w + x] as i32
                    - plane[r + w + x] as i32)
                    .abs();
                grad_sum += g as u64;
                lap_sum += lap as u64;
                edges += 1;
            }
        }
    }
    if edges < 12 || grad_sum == 0 {
        return 1.0;
    }
    (lap_sum as f32 / (grad_sum as f32 * 1.5)).clamp(0.0, 1.0)
}

/// Separable 5-tap Gaussian blur (`[1, 4, 6, 4, 1] / 16`).
fn gaussian_5tap(plane: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut tmp = vec![0u16; w * h];
    for y in 0..h {
        let r = y * w;
        for x in 0..w {
            let xm2 = x.saturating_sub(2);
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(w - 1);
            let xp2 = (x + 2).min(w - 1);
            tmp[r + x] = plane[r + xm2] as u16
                + 4 * plane[r + xm1] as u16
                + 6 * plane[r + x] as u16
                + 4 * plane[r + xp1] as u16
                + plane[r + xp2] as u16;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let ym2 = y.saturating_sub(2) * w;
        let ym1 = y.saturating_sub(1) * w;
        let y0 = y * w;
        let yp1 = (y + 1).min(h - 1) * w;
        let yp2 = (y + 2).min(h - 1) * w;
        for x in 0..w {
            let sum = tmp[ym2 + x] as u32
                + 4 * tmp[ym1 + x] as u32
                + 6 * tmp[y0 + x] as u32
                + 4 * tmp[yp1 + x] as u32
                + tmp[yp2 + x] as u32;
            out[y0 + x] = ((sum + 128) >> 8).min(255) as u8;
        }
    }
    out
}

/// Apply unsharp masking to restore blurred glyph edges and reopen valleys
/// between touching characters.
pub(super) fn unsharp_mask(plane: &[u8], w: usize, h: usize, amount: f32) -> Vec<u8> {
    if w < 3 || h < 3 || amount <= 0.0 {
        return plane.to_vec();
    }
    let blurred = gaussian_5tap(plane, w, h);
    let mut out = Vec::with_capacity(plane.len());
    for (&orig, &blur) in plane.iter().zip(&blurred) {
        let v = orig as f32 + amount * (orig as f32 - blur as f32);
        out.push(v.round().clamp(0.0, 255.0) as u8);
    }
    out
}

/// Global Otsu and high/low peak threshold cuts (or explicit fixed threshold).
pub(super) fn global_thresholds(plane: &[u8], options: &Options) -> Vec<(u8, bool)> {
    let mut bins = [0usize; 256];
    for &v in plane {
        bins[v as usize] += 1;
    }
    let lo = bins.iter().position(|n| *n > 0).unwrap_or(0);
    let hi = bins.iter().rposition(|n| *n > 0).unwrap_or(0);
    if hi - lo < options.contrast {
        return vec![];
    }
    let total: usize = bins.iter().enumerate().map(|(v, n)| v * n).sum();
    let (mut n, mut sum, mut best, mut level) = (0, 0, 0., lo);
    for (v, count) in bins.iter().enumerate().take(hi) {
        n += count;
        sum += count * v;
        if n == 0 {
            continue;
        }
        let diff = total as f64 * n as f64 - sum as f64 * plane.len() as f64;
        let variance = diff * diff / (n as f64 * (plane.len() - n) as f64);
        if variance > best {
            best = variance;
            level = v;
        }
    }
    let mut cuts = Vec::new();
    for light in [true, false] {
        if (light && options.polarity == "dark") || (!light && options.polarity == "light") {
            continue;
        }
        if options.threshold != 0 {
            cuts.push((options.threshold as u8, light));
            continue;
        }
        let edge = if light {
            hi - options.contrast / 2
        } else {
            lo + options.contrast / 2
        };
        let mid = if light { level + 1 } else { level };
        cuts.push((edge as u8, light));
        if bins[mid.min(edge)..=mid.max(edge)].iter().sum::<usize>() > 0 && mid != edge {
            cuts.push((mid as u8, light));
        }
    }
    cuts
}

/// Integral-image local adaptive Sauvola thresholding.
///
/// Handles strong background gradients (e.g., bright sky transitioning to dark
/// foliage across the same timestamp) and black-outlined white OSD lettering.
pub(super) fn adaptive_sauvola_masks(
    plane: &[u8],
    w: usize,
    h: usize,
    options: &Options,
) -> Vec<(Vec<u8>, bool)> {
    if w < 8 || h < 8 {
        return Vec::new();
    }
    let stride = w + 1;
    let mut integral = vec![0u64; stride * (h + 1)];
    let mut integral_sq = vec![0u64; stride * (h + 1)];
    for y in 0..h {
        let mut row_s = 0u64;
        let mut row_sq = 0u64;
        let src = y * w;
        let dst = (y + 1) * stride;
        let prev = y * stride;
        for x in 0..w {
            let v = plane[src + x] as u64;
            row_s += v;
            row_sq += v * v;
            integral[dst + x + 1] = integral[prev + x + 1] + row_s;
            integral_sq[dst + x + 1] = integral_sq[prev + x + 1] + row_sq;
        }
    }

    let radius = (options.height.max(8) * 2).clamp(9, 24).min(w.min(h) / 2).max(4);
    let min_delta = (options.contrast as f32 * 0.65).max(18.0);
    let mut masks = Vec::new();

    for light in [true, false] {
        if (light && options.polarity == "dark") || (!light && options.polarity == "light") {
            continue;
        }
        let mut mask = vec![0u8; w * h];
        let mut count = 0usize;
        for y in 0..h {
            let y0 = y.saturating_sub(radius);
            let y1 = (y + radius + 1).min(h);
            let r0 = y0 * stride;
            let r1 = y1 * stride;
            for x in 0..w {
                let x0 = x.saturating_sub(radius);
                let x1 = (x + radius + 1).min(w);
                let area = ((x1 - x0) * (y1 - y0)) as f32;
                let s = (integral[r1 + x1] + integral[r0 + x0]
                    - integral[r1 + x0]
                    - integral[r0 + x1]) as f32;
                let sq = (integral_sq[r1 + x1] + integral_sq[r0 + x0]
                    - integral_sq[r1 + x0]
                    - integral_sq[r0 + x1]) as f32;
                let mean = s / area;
                let var = (sq / area - mean * mean).max(0.0);
                let std = var.sqrt();
                let v = plane[y * w + x] as f32;
                let hit = if light {
                    let thresh = mean + (0.34 * std).max(min_delta);
                    v >= thresh && v > mean + 8.0
                } else {
                    let thresh = mean - (0.34 * std).max(min_delta);
                    v <= thresh && v + 8.0 < mean
                };
                if hit {
                    mask[y * w + x] = 1;
                    count += 1;
                }
            }
        }
        // Reject degenerate all-empty or flooded masks.
        if count > 4 && count * 3 < mask.len() * 2 {
            masks.push((mask, light));
        }
    }
    masks
}

/// Fast separable 1D morphological erode/dilate for top-hat/black-hat isolation.
fn morph_1d_minmax(src: &[u8], w: usize, h: usize, radius: usize, take_max: bool) -> Vec<u8> {
    let mut tmp = vec![0u8; w * h];
    for y in 0..h {
        let r = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius + 1).min(w);
            let mut acc = src[r + x];
            if take_max {
                for xx in x0..x1 {
                    acc = acc.max(src[r + xx]);
                }
            } else {
                for xx in x0..x1 {
                    acc = acc.min(src[r + xx]);
                }
            }
            tmp[r + x] = acc;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius + 1).min(h);
        for x in 0..w {
            let mut acc = tmp[y * w + x];
            if take_max {
                for yy in y0..y1 {
                    acc = acc.max(tmp[yy * w + x]);
                }
            } else {
                for yy in y0..y1 {
                    acc = acc.min(tmp[yy * w + x]);
                }
            }
            out[y * w + x] = acc;
        }
    }
    out
}

/// Morphological White Top-Hat (bright strokes on bright/gradient scenes) and
/// Black Top-Hat (dark strokes on dark/gradient scenes).
pub(super) fn tophat_masks(
    plane: &[u8],
    w: usize,
    h: usize,
    options: &Options,
) -> Vec<(Vec<u8>, bool)> {
    if w < 10 || h < 10 {
        return Vec::new();
    }
    let radius = (options.height / 2).clamp(3, 8);
    let cut = (options.contrast * 3 / 4).clamp(24, 140) as u8;
    let mut masks = Vec::new();

    if options.polarity != "dark" {
        let eroded = morph_1d_minmax(plane, w, h, radius, false);
        let opened = morph_1d_minmax(&eroded, w, h, radius, true);
        let mut residual = vec![0u8; w * h];
        let mut max_r = 0u8;
        for i in 0..plane.len() {
            let v = plane[i].saturating_sub(opened[i]);
            residual[i] = v;
            max_r = max_r.max(v);
        }
        if max_r >= cut {
            let thresh = (max_r as usize * 42 / 100).max(cut as usize) as u8;
            let mask: Vec<u8> = residual.iter().map(|&v| u8::from(v >= thresh)).collect();
            let count: usize = mask.iter().map(|&v| v as usize).sum();
            if count > 4 && count * 3 < mask.len() * 2 {
                masks.push((mask, true));
            }
        }
    }
    if options.polarity != "light" {
        let dilated = morph_1d_minmax(plane, w, h, radius, true);
        let closed = morph_1d_minmax(&dilated, w, h, radius, false);
        let mut residual = vec![0u8; w * h];
        let mut max_r = 0u8;
        for i in 0..plane.len() {
            let v = closed[i].saturating_sub(plane[i]);
            residual[i] = v;
            max_r = max_r.max(v);
        }
        if max_r >= cut {
            let thresh = (max_r as usize * 42 / 100).max(cut as usize) as u8;
            let mask: Vec<u8> = residual.iter().map(|&v| u8::from(v >= thresh)).collect();
            let count: usize = mask.iter().map(|&v| v as usize).sum();
            if count > 4 && count * 3 < mask.len() * 2 {
                masks.push((mask, false));
            }
        }
    }
    masks
}

/// Bridge isolated dots of CRT dot-matrix character generators into unified
/// character strokes without merging adjacent characters.
///
/// Only activates when a mask has a high concentration of tiny isolated
/// components (typical of 5x7 or 7x9 dot-matrix OSD overlays).
pub(super) fn bridge_dot_matrix_mask(
    mask: &[u8],
    w: usize,
    h: usize,
    parts: &[Rect],
    min_height: usize,
) -> Option<Vec<u8>> {
    let tiny: Vec<Rect> = parts
        .iter()
        .copied()
        .filter(|r| r.w() <= 5 && r.h() <= 5 && r.w() >= 1 && r.h() >= 1)
        .collect();
    if tiny.len() < 12 {
        return None;
    }
    // Check that tiny dots concentrate inside a horizontal text-like band
    // rather than being sparse background dust alongside already-solid text.
    let tall = parts
        .iter()
        .filter(|r| r.h() >= min_height.max(10) && r.w() >= 4)
        .count();
    if tall * 2 >= tiny.len() {
        return None;
    }
    let mut widths: Vec<usize> = tiny.iter().map(|r| r.w()).collect();
    let mut heights: Vec<usize> = tiny.iter().map(|r| r.h()).collect();
    widths.sort_unstable();
    heights.sort_unstable();
    let dot_w = widths[widths.len() / 2].max(1);
    let dot_h = heights[heights.len() / 2].max(1);

    // Measure vertical and horizontal spacing between nearby dots so we bridge
    // intra-character dot pitch without fusing neighbouring characters.
    let mut v_gaps = Vec::new();
    let mut h_gaps = Vec::new();
    for (i, a) in tiny.iter().enumerate().take(240) {
        for b in tiny.iter().skip(i + 1).take(48) {
            if a.x.abs_diff(b.x) <= dot_w && b.y >= a.bottom {
                let g = b.y - a.bottom;
                if g >= 1 && g <= dot_h * 3 {
                    v_gaps.push(g);
                }
            }
            if a.y.abs_diff(b.y) <= dot_h && b.x >= a.right {
                let g = b.x - a.right;
                if g >= 1 && g <= dot_w * 3 {
                    h_gaps.push(g);
                }
            }
        }
    }
    if v_gaps.len() < 6 {
        return None;
    }
    v_gaps.sort_unstable();
    let v_bridge = v_gaps[v_gaps.len() / 3].clamp(1, 3);
    let h_bridge = if h_gaps.len() >= 6 {
        h_gaps.sort_unstable();
        h_gaps[h_gaps.len() / 3].clamp(1, 2)
    } else {
        1
    };

    // Exact gap-closing in vertical, horizontal, and 1-step diagonal directions
    // bridges intra-character dot-matrix grids (including curved corners and
    // diagonal slashes) without bridging wider inter-character gaps.
    let mut out = mask.to_vec();
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] != 0 {
                continue;
            }
            let has_above = (1..=v_bridge).any(|d| y >= d && mask[(y - d) * w + x] != 0);
            let has_below = (1..=v_bridge).any(|d| y + d < h && mask[(y + d) * w + x] != 0);
            if has_above && has_below {
                out[y * w + x] = 1;
            }
        }
    }
    let v_closed = out.clone();
    for y in 0..h {
        let r = y * w;
        for x in 0..w {
            if v_closed[r + x] != 0 {
                continue;
            }
            let has_left = (1..=h_bridge).any(|d| x >= d && v_closed[r + x - d] != 0);
            let has_right = (1..=h_bridge).any(|d| x + d < w && v_closed[r + x + d] != 0);
            let has_diag_1 = y >= 1
                && y + 1 < h
                && x >= 1
                && x + 1 < w
                && v_closed[(y - 1) * w + (x - 1)] != 0
                && v_closed[(y + 1) * w + (x + 1)] != 0;
            let has_diag_2 = y >= 1
                && y + 1 < h
                && x >= 1
                && x + 1 < w
                && v_closed[(y - 1) * w + (x + 1)] != 0
                && v_closed[(y + 1) * w + (x - 1)] != 0;
            if (has_left && has_right) || has_diag_1 || has_diag_2 {
                out[r + x] = 1;
            }
        }
    }
    // Second short pass joins 2x2 diagonal dot corners separated by 1px in X and Y.
    let d_closed = out.clone();
    for y in 1..h.saturating_sub(1) {
        let r = y * w;
        for x in 1..w.saturating_sub(1) {
            if d_closed[r + x] != 0 {
                continue;
            }
            let tl_br = d_closed[(y - 1) * w + (x - 1)] != 0 && d_closed[(y + 1) * w + (x + 1)] != 0;
            let tr_bl = d_closed[(y - 1) * w + (x + 1)] != 0 && d_closed[(y + 1) * w + (x - 1)] != 0;
            if tl_br || tr_bl {
                out[r + x] = 1;
            }
        }
    }
    Some(out)
}
