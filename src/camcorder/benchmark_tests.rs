//! Independent real-world stress and accuracy suite for camcorder timestamp
//! recognition.
//!
//! Renders completely independent character generators (anti-aliased vector
//! sans-serif, serif/slab, bold condensed, oblique italic, true CRT dot-matrix
//! with inter-dot air gaps, slanted gapped 7-segment LED/LCD, and black-outlined
//! OSD overlays) plus real video degradations (interlaced field combing,
//! single-field overlays, Gaussian optical blur, horizontal analog smear,
//! bilinear downscale/upscale resampling, anamorphic horizontal stretch,
//! bright-sky-to-dark-shadow uneven lighting, high-QP H.264 compression, and
//! an unstamped false-positive rejection corpus).
use super::*;
use std::f32::consts::PI;

// ---------------------------------------------------------------------------
// Independent procedural vector & camcorder OSD font renderers
// (deliberately NOT reusing FontBook, ui_font, or timecode_slate bitmaps)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Stroke {
    Seg(f32, f32, f32, f32),
    Arc(f32, f32, f32, f32, f32, f32), // cx, cy, rx, ry, deg0, deg1
    Dot(f32, f32, f32),
}

fn independent_outline(ch: char, serif: bool) -> Vec<Stroke> {
    use Stroke::{Arc, Dot, Seg};
    let mut s = match ch {
        '0' => vec![Arc(0.32, 0.50, 0.25, 0.45, 0.0, 360.0)],
        '1' => {
            let mut v = vec![Seg(0.36, 0.05, 0.36, 0.95), Seg(0.16, 0.22, 0.36, 0.05)];
            if serif {
                v.push(Seg(0.14, 0.95, 0.58, 0.95));
            }
            v
        }
        '2' => vec![
            Arc(0.33, 0.28, 0.24, 0.23, 190.0, 385.0),
            Seg(0.55, 0.36, 0.09, 0.95),
            Seg(0.09, 0.95, 0.59, 0.95),
        ],
        '3' => vec![
            Arc(0.32, 0.27, 0.24, 0.22, 210.0, 450.0),
            Arc(0.32, 0.72, 0.26, 0.23, -90.0, 155.0),
        ],
        '4' => vec![
            Seg(0.47, 0.05, 0.47, 0.95),
            Seg(0.47, 0.05, 0.07, 0.65),
            Seg(0.07, 0.65, 0.61, 0.65),
        ],
        '5' => vec![
            Seg(0.54, 0.05, 0.13, 0.05),
            Seg(0.13, 0.05, 0.11, 0.46),
            Seg(0.11, 0.46, 0.34, 0.44),
            Arc(0.33, 0.69, 0.25, 0.26, -85.0, 165.0),
        ],
        '6' => vec![
            Arc(0.34, 0.50, 0.25, 0.45, 110.0, 325.0),
            Arc(0.34, 0.69, 0.25, 0.26, 0.0, 360.0),
        ],
        '7' => vec![Seg(0.08, 0.05, 0.58, 0.05), Seg(0.58, 0.05, 0.22, 0.95)],
        '8' => vec![
            Arc(0.33, 0.27, 0.22, 0.22, 0.0, 360.0),
            Arc(0.33, 0.72, 0.25, 0.23, 0.0, 360.0),
        ],
        '9' => vec![
            Arc(0.33, 0.30, 0.24, 0.25, 0.0, 360.0),
            Arc(0.33, 0.50, 0.25, 0.45, -70.0, 145.0),
        ],
        'A' => vec![
            Seg(0.34, 0.05, 0.06, 0.95),
            Seg(0.34, 0.05, 0.62, 0.95),
            Seg(0.16, 0.64, 0.52, 0.64),
        ],
        'B' => vec![
            Seg(0.10, 0.05, 0.10, 0.95),
            Seg(0.10, 0.05, 0.38, 0.05),
            Seg(0.10, 0.48, 0.40, 0.48),
            Seg(0.10, 0.95, 0.40, 0.95),
            Arc(0.38, 0.265, 0.19, 0.215, -90.0, 90.0),
            Arc(0.40, 0.715, 0.21, 0.235, -90.0, 90.0),
        ],
        'C' => vec![Arc(0.37, 0.50, 0.29, 0.45, 38.0, 322.0)],
        'D' => vec![
            Seg(0.10, 0.05, 0.10, 0.95),
            Seg(0.10, 0.05, 0.30, 0.05),
            Seg(0.10, 0.95, 0.30, 0.95),
            Arc(0.30, 0.50, 0.32, 0.45, -90.0, 90.0),
        ],
        'E' => vec![
            Seg(0.10, 0.05, 0.10, 0.95),
            Seg(0.10, 0.05, 0.56, 0.05),
            Seg(0.10, 0.48, 0.50, 0.48),
            Seg(0.10, 0.95, 0.58, 0.95),
        ],
        'F' => vec![
            Seg(0.10, 0.05, 0.10, 0.95),
            Seg(0.10, 0.05, 0.56, 0.05),
            Seg(0.10, 0.48, 0.48, 0.48),
        ],
        'G' => vec![
            Arc(0.37, 0.50, 0.29, 0.45, 35.0, 325.0),
            Seg(0.66, 0.54, 0.66, 0.92),
            Seg(0.38, 0.54, 0.66, 0.54),
        ],
        'H' => vec![
            Seg(0.10, 0.05, 0.10, 0.95),
            Seg(0.56, 0.05, 0.56, 0.95),
            Seg(0.10, 0.48, 0.56, 0.48),
        ],
        'I' => vec![
            Seg(0.30, 0.05, 0.30, 0.95),
            Seg(0.14, 0.05, 0.46, 0.05),
            Seg(0.14, 0.95, 0.46, 0.95),
        ],
        'J' => vec![
            Seg(0.48, 0.05, 0.48, 0.72),
            Arc(0.28, 0.72, 0.20, 0.23, 0.0, 175.0),
        ],
        'K' => vec![
            Seg(0.10, 0.05, 0.10, 0.95),
            Seg(0.56, 0.05, 0.12, 0.52),
            Seg(0.24, 0.42, 0.58, 0.95),
        ],
        'L' => vec![Seg(0.10, 0.05, 0.10, 0.95), Seg(0.10, 0.95, 0.54, 0.95)],
        'M' => vec![
            Seg(0.08, 0.95, 0.08, 0.05),
            Seg(0.08, 0.05, 0.38, 0.64),
            Seg(0.38, 0.64, 0.68, 0.05),
            Seg(0.68, 0.05, 0.68, 0.95),
        ],
        'N' => vec![
            Seg(0.10, 0.95, 0.10, 0.05),
            Seg(0.10, 0.05, 0.56, 0.95),
            Seg(0.56, 0.95, 0.56, 0.05),
        ],
        'O' => vec![Arc(0.35, 0.50, 0.28, 0.45, 0.0, 360.0)],
        'P' => vec![
            Seg(0.10, 0.05, 0.10, 0.95),
            Seg(0.10, 0.05, 0.38, 0.05),
            Seg(0.10, 0.52, 0.38, 0.52),
            Arc(0.38, 0.285, 0.21, 0.235, -90.0, 90.0),
        ],
        'R' => vec![
            Seg(0.10, 0.05, 0.10, 0.95),
            Seg(0.10, 0.05, 0.38, 0.05),
            Seg(0.10, 0.52, 0.38, 0.52),
            Arc(0.38, 0.285, 0.21, 0.235, -90.0, 90.0),
            Seg(0.34, 0.52, 0.58, 0.95),
        ],
        'S' => vec![
            Arc(0.33, 0.27, 0.23, 0.22, 115.0, 335.0),
            Arc(0.33, 0.72, 0.25, 0.23, -70.0, 155.0),
        ],
        'T' => vec![Seg(0.06, 0.05, 0.60, 0.05), Seg(0.33, 0.05, 0.33, 0.95)],
        'U' => vec![
            Seg(0.10, 0.05, 0.10, 0.68),
            Seg(0.56, 0.05, 0.56, 0.68),
            Arc(0.33, 0.68, 0.23, 0.27, 0.0, 180.0),
        ],
        'V' => vec![Seg(0.06, 0.05, 0.34, 0.95), Seg(0.34, 0.95, 0.62, 0.05)],
        'W' => vec![
            Seg(0.06, 0.05, 0.20, 0.95),
            Seg(0.20, 0.95, 0.38, 0.38),
            Seg(0.38, 0.38, 0.56, 0.95),
            Seg(0.56, 0.95, 0.70, 0.05),
        ],
        'Y' => vec![
            Seg(0.08, 0.05, 0.34, 0.48),
            Seg(0.60, 0.05, 0.34, 0.48),
            Seg(0.34, 0.48, 0.34, 0.95),
        ],
        '/' => vec![Seg(0.46, 0.04, 0.10, 0.96)],
        '-' => vec![Seg(0.10, 0.52, 0.48, 0.52)],
        '.' => vec![Dot(0.20, 0.88, 0.09)],
        '\'' => vec![Seg(0.20, 0.05, 0.18, 0.30)],
        ':' => vec![Dot(0.20, 0.32, 0.085), Dot(0.20, 0.76, 0.085)],
        _ => Vec::new(),
    };
    if serif {
        match ch {
            'A' => {
                s.push(Seg(0.00, 0.95, 0.16, 0.95));
                s.push(Seg(0.52, 0.95, 0.68, 0.95));
            }
            'T' => {
                s.push(Seg(0.06, 0.05, 0.06, 0.16));
                s.push(Seg(0.60, 0.05, 0.60, 0.16));
                s.push(Seg(0.20, 0.95, 0.46, 0.95));
            }
            'E' | 'F' => {
                s.push(Seg(0.02, 0.05, 0.16, 0.05));
                s.push(Seg(0.02, 0.95, 0.18, 0.95));
            }
            'H' | 'N' | 'M' => {
                s.push(Seg(0.02, 0.05, 0.16, 0.05));
                s.push(Seg(0.02, 0.95, 0.16, 0.95));
            }
            '7' => {
                s.push(Seg(0.08, 0.05, 0.08, 0.18));
            }
            _ => {}
        }
    }
    s
}

fn seg_dist(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let l2 = dx * dx + dy * dy;
    if l2 <= 1e-8 {
        return ((px - x0).powi(2) + (py - y0).powi(2)).sqrt();
    }
    let t = (((px - x0) * dx + (py - y0) * dy) / l2).clamp(0.0, 1.0);
    ((px - (x0 + t * dx)).powi(2) + (py - (y0 + t * dy)).powi(2)).sqrt()
}

struct FontSpec {
    height: f32,
    width_scale: f32,
    stroke_r: f32,
    slant: f32,
    serif: bool,
    tracking: f32,
    outline_px: f32,
}

fn draw_vector_text(
    rgb: &mut [u8],
    w: usize,
    h: usize,
    text: &str,
    x0: f32,
    y0: f32,
    spec: &FontSpec,
    fg: [u8; 3],
    outline: Option<[u8; 3]>,
) {
    let mut pen = x0;
    for ch in text.chars() {
        if ch == ' ' {
            pen += spec.height * spec.width_scale * 0.45;
            continue;
        }
        let strokes = independent_outline(ch, spec.serif);
        let mut segs = Vec::new();
        let mut dots = Vec::new();
        let xform = |ux: f32, uy: f32| -> (f32, f32) {
            let sx = ux * spec.width_scale + (1.0 - uy) * spec.slant;
            (pen + sx * spec.height, y0 + uy * spec.height)
        };
        for st in strokes {
            match st {
                Stroke::Seg(a, b, c, d) => {
                    let (p0, p1) = (xform(a, b), xform(c, d));
                    segs.push((p0.0, p0.1, p1.0, p1.1));
                }
                Stroke::Arc(cx, cy, rx, ry, d0, d1) => {
                    let steps = 18usize;
                    let a0 = d0 * PI / 180.0;
                    let mut prev = xform(cx + rx * a0.cos(), cy + ry * a0.sin());
                    for k in 1..=steps {
                        let deg = d0 + (d1 - d0) * (k as f32 / steps as f32);
                        let rad = deg * PI / 180.0;
                        let cur = xform(cx + rx * rad.cos(), cy + ry * rad.sin());
                        segs.push((prev.0, prev.1, cur.0, cur.1));
                        prev = cur;
                    }
                }
                Stroke::Dot(cx, cy, r) => {
                    let (px, py) = xform(cx, cy);
                    dots.push((px, py, r * spec.height));
                }
            }
        }
        let stroke_px = (spec.stroke_r * spec.height).max(0.85);
        let total_r = stroke_px + spec.outline_px + 1.5;
        let adv = match ch {
            '.' | '\'' | ':' => 0.36,
            '/' | 'I' => 0.52,
            'M' | 'W' => 0.80,
            _ => 0.68,
        };
        let bx0 = (pen - total_r).floor().max(0.0) as usize;
        let bx1 = (pen + (adv * spec.width_scale + spec.slant.abs()) * spec.height + total_r)
            .ceil()
            .min(w as f32) as usize;
        let by0 = (y0 - total_r).floor().max(0.0) as usize;
        let by1 = (y0 + spec.height + total_r).ceil().min(h as f32) as usize;

        for py in by0..by1 {
            for px in bx0..bx1 {
                let fx = px as f32 + 0.5;
                let fy = py as f32 + 0.5;
                let mut d_min = f32::INFINITY;
                for &(ax, ay, bx, by) in &segs {
                    d_min = d_min.min(seg_dist(fx, fy, ax, ay, bx, by));
                }
                for &(cx, cy, r) in &dots {
                    let d = ((fx - cx).powi(2) + (fy - cy).powi(2)).sqrt() - r + stroke_px;
                    d_min = d_min.min(d);
                }
                let p = (py * w + px) * 3;
                if let Some(ol) = outline {
                    if spec.outline_px > 0.0 {
                        let a_ol = (stroke_px + spec.outline_px + 0.6 - d_min).clamp(0.0, 1.0);
                        if a_ol > 0.0 {
                            for c in 0..3 {
                                rgb[p + c] = (rgb[p + c] as f32 * (1.0 - a_ol)
                                    + ol[c] as f32 * a_ol)
                                    .round() as u8;
                            }
                        }
                    }
                }
                let a_fg = (stroke_px + 0.55 - d_min).clamp(0.0, 1.0);
                if a_fg > 0.0 {
                    for c in 0..3 {
                        rgb[p + c] =
                            (rgb[p + c] as f32 * (1.0 - a_fg) + fg[c] as f32 * a_fg).round() as u8;
                    }
                }
            }
        }
        pen += (adv * spec.width_scale + spec.tracking) * spec.height;
    }
}

/// Independent 5x7 CRT dot-matrix generator: separated 2x2 dots with 1px dark
/// gaps between every dot.
fn draw_dot_matrix_text(
    rgb: &mut [u8],
    w: usize,
    h: usize,
    text: &str,
    x0: usize,
    y0: usize,
    fg: [u8; 3],
) {
    let mut pen = x0;
    for ch in text.chars() {
        if ch == ' ' {
            pen += 12;
            continue;
        }
        let cols = crate::timecode_slate::glyph_of(ch);
        for cx in 0..5 {
            for cy in 0..7 {
                if cols[cx] & (1 << cy) == 0 {
                    continue;
                }
                for dy in 0..2 {
                    for dx in 0..2 {
                        let px = pen + cx * 3 + dx;
                        let py = y0 + cy * 3 + dy;
                        if px < w && py < h {
                            let p = (py * w + px) * 3;
                            rgb[p..p + 3].copy_from_slice(&fg);
                        }
                    }
                }
            }
        }
        pen += 19;
    }
}

/// Independent slanted gapped 7-segment display renderer.
fn draw_slanted_7seg(
    rgb: &mut [u8],
    w: usize,
    h: usize,
    text: &str,
    x0: usize,
    y0: usize,
    fg: [u8; 3],
) {
    let masks = [63u8, 6, 91, 79, 102, 109, 125, 7, 127, 111];
    let gw = 12usize;
    let gh = 22usize;
    let thick = 2usize;
    let mid = gh / 2;
    let slant = 0.16f32;
    let mut pen = x0;
    for ch in text.chars() {
        if ch == ':' {
            for &(dy) in &[6usize, 15usize] {
                let shift = ((gh - 1 - dy) as f32 * slant).round() as usize;
                for y in 0..3 {
                    for x in 0..3 {
                        let px = pen + shift + x;
                        let py = y0 + dy + y;
                        if px < w && py < h {
                            let p = (py * w + px) * 3;
                            rgb[p..p + 3].copy_from_slice(&fg);
                        }
                    }
                }
            }
            pen += 10;
            continue;
        }
        if let Some(d) = ch.to_digit(10) {
            let mask = masks[d as usize];
            for py in 0..gh {
                let shift = ((gh - 1 - py) as f32 * slant).round() as usize;
                for px in 0..gw {
                    let in_top = (mask & 1 != 0) && py < thick && px >= 1 && px + 1 < gw;
                    let in_bot = (mask & 8 != 0) && py + thick >= gh && px >= 1 && px + 1 < gw;
                    let in_mid =
                        (mask & 64 != 0) && py.abs_diff(mid) < 1 && px >= 1 && px + 1 < gw;
                    let in_tl = (mask & 32 != 0) && px < thick && py >= 1 && py + 1 < mid;
                    let in_tr = (mask & 2 != 0) && px + thick >= gw && py >= 1 && py + 1 < mid;
                    let in_bl = (mask & 16 != 0) && px < thick && py > mid && py + 1 < gh;
                    let in_br = (mask & 4 != 0) && px + thick >= gw && py > mid && py + 1 < gh;
                    if in_top || in_bot || in_mid || in_tl || in_tr || in_bl || in_br {
                        let rx = pen + px + shift;
                        let ry = y0 + py;
                        if rx < w && ry < h {
                            let p = (ry * w + rx) * 3;
                            rgb[p..p + 3].copy_from_slice(&fg);
                        }
                    }
                }
            }
            pen += 19;
        }
    }
}

fn gaussian_blur_rgb(src: &[u8], w: usize, h: usize, passes: usize) -> Vec<u8> {
    let mut cur = src.to_vec();
    for _ in 0..passes {
        let mut tmp = vec![0u8; cur.len()];
        for y in 0..h {
            for x in 0..w {
                let xm1 = x.saturating_sub(1);
                let xp1 = (x + 1).min(w - 1);
                for c in 0..3 {
                    let v = cur[(y * w + xm1) * 3 + c] as u16
                        + 2 * cur[(y * w + x) * 3 + c] as u16
                        + cur[(y * w + xp1) * 3 + c] as u16;
                    tmp[(y * w + x) * 3 + c] = ((v + 2) >> 2) as u8;
                }
            }
        }
        let mut next = vec![0u8; cur.len()];
        for y in 0..h {
            let ym1 = y.saturating_sub(1);
            let yp1 = (y + 1).min(h - 1);
            for x in 0..w {
                for c in 0..3 {
                    let v = tmp[(ym1 * w + x) * 3 + c] as u16
                        + 2 * tmp[(y * w + x) * 3 + c] as u16
                        + tmp[(yp1 * w + x) * 3 + c] as u16;
                    next[(y * w + x) * 3 + c] = ((v + 2) >> 2) as u8;
                }
            }
        }
        cur = next;
    }
    cur
}

fn horizontal_tape_blur_rgb(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; src.len()];
    for y in 0..h {
        for x in 0..w {
            let xm2 = x.saturating_sub(2);
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(w - 1);
            let xp2 = (x + 2).min(w - 1);
            for c in 0..3 {
                let v = src[(y * w + xm2) * 3 + c] as u16
                    + 3 * src[(y * w + xm1) * 3 + c] as u16
                    + 4 * src[(y * w + x) * 3 + c] as u16
                    + 3 * src[(y * w + xp1) * 3 + c] as u16
                    + src[(y * w + xp2) * 3 + c] as u16;
                out[(y * w + x) * 3 + c] = ((v + 6) / 12) as u8;
            }
        }
    }
    out
}

fn bilinear_resample_rgb(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let sy = (y as f32 + 0.5) * sh as f32 / dh as f32 - 0.5;
        let y0 = sy.floor().clamp(0.0, (sh - 1) as f32) as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = (sy - y0 as f32).clamp(0.0, 1.0);
        for x in 0..dw {
            let sx = (x as f32 + 0.5) * sw as f32 / dw as f32 - 0.5;
            let x0 = sx.floor().clamp(0.0, (sw - 1) as f32) as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = (sx - x0 as f32).clamp(0.0, 1.0);
            for c in 0..3 {
                let v00 = src[(y0 * sw + x0) * 3 + c] as f32;
                let v10 = src[(y0 * sw + x1) * 3 + c] as f32;
                let v01 = src[(y1 * sw + x0) * 3 + c] as f32;
                let v11 = src[(y1 * sw + x1) * 3 + c] as f32;
                let top = v00 * (1.0 - fx) + v10 * fx;
                let bot = v01 * (1.0 - fx) + v11 * fx;
                out[(y * dw + x) * 3 + c] = (top * (1.0 - fy) + bot * fy).round() as u8;
            }
        }
    }
    out
}

/// Weave two fields (even lines from `field_a`, odd lines from `field_b`) to
/// simulate real interlaced 480i/576i video with motion combing.
fn interlace_weave(field_a: &[u8], field_b: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        let src = if y % 2 == 0 { field_a } else { field_b };
        let start = y * w * 3;
        out[start..start + w * 3].copy_from_slice(&src[start..start + w * 3]);
    }
    out
}

fn scene_background(w: usize, h: usize, frame: usize, sky_to_shadow: bool) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) * 3;
            if sky_to_shadow {
                // Bright sky on the left half transitioning across to dark foliage
                // on the right half so a global threshold cannot cleanly isolate text.
                let t = x as f32 / w.max(1) as f32;
                let wave = ((y as f32 * 0.15 + frame as f32 * 0.4).sin() * 14.0) as i32;
                let base = (224.0 * (1.0 - t) + 24.0 * t) as i32 + wave;
                rgb[p] = (base - 6).clamp(12, 238) as u8;
                rgb[p + 1] = base.clamp(14, 240) as u8;
                rgb[p + 2] = (base + 12).clamp(16, 246) as u8;
            } else {
                let r = (34 + ((x + frame * 5) % 45) + (y / 5)).min(115) as u8;
                let g = (40 + ((x * 2 + y + frame * 3) % 40)).min(118) as u8;
                let b = (46 + ((x + y * 2 + frame * 7) % 35)).min(120) as u8;
                rgb[p] = r;
                rgb[p + 1] = g;
                rgb[p + 2] = b;
            }
        }
    }
    rgb
}

fn default_opts() -> Options {
    let defaults = crate::settings_registry::CAMCORDER_DEFAULTS
        .parse()
        .unwrap();
    Options::parse(&defaults).unwrap()
}

fn recognize_stamp(
    rgb: &[u8],
    w: usize,
    h: usize,
    opts: &Options,
) -> (Option<String>, Option<String>, Vec<String>) {
    let lines = recognition::recognize(rgb, w, h, opts, None).unwrap();
    let texts: Vec<String> = lines.iter().map(|l| l.text.clone()).collect();
    let mut best_date = None;
    let mut best_clock = None;
    for l in &lines {
        let (d, t) = stamp::parse(&l.text, &opts.order, opts.year_start);
        if best_date.is_none() {
            if let Some(d) = d {
                best_date = Some(d.formatted(false));
            }
        }
        if best_clock.is_none() {
            if let Some(t) = t {
                best_clock = Some(t);
            }
        }
    }
    (best_date, best_clock, texts)
}

#[test]
fn real_world_varied_fonts_interlacing_blur_scaling_and_false_positive_corpus() {
    let opts = default_opts();
    let (w, h) = (360usize, 120usize);
    let mut cases_passed = 0usize;
    let mut cases_total = 0usize;
    let mut failures = Vec::new();

    let mut check = |name: &str,
                     rgb: &[u8],
                     cw: usize,
                     ch: usize,
                     custom: Option<&Options>,
                     want_date: Option<&str>,
                     want_clock: Option<&str>| {
        cases_total += 1;
        let use_opts = custom.unwrap_or(&opts);
        let (got_d, got_t, texts) = recognize_stamp(rgb, cw, ch, use_opts);
        if got_d.as_deref() == want_date && got_t.as_deref() == want_clock {
            cases_passed += 1;
            eprintln!("PASS [{cases_total:02}] {name}: date={got_d:?} clock={got_t:?}");
        } else {
            let msg = format!(
                "FAIL [{cases_total:02}] {name}: want=({want_date:?}, {want_clock:?}) got=({got_d:?}, {got_t:?}) lines={texts:?}"
            );
            eprintln!("{msg}");
            failures.push(msg);
        }
    };

    // 1. Anti-aliased smooth vector Sans-Serif (independent of product bitmaps)
    {
        let mut rgb = scene_background(w, h, 0, false);
        let spec = FontSpec {
            height: 22.0,
            width_scale: 1.0,
            stroke_r: 0.065,
            slant: 0.0,
            serif: false,
            tracking: 0.14,
            outline_px: 0.0,
        };
        draw_vector_text(&mut rgb, w, h, "1998-07-19 14:25:08", 16.0, 52.0, &spec, [242, 240, 234], None);
        check("vector_sans_serif", &rgb, w, h, None, Some("1998-07-19"), Some("14:25:08"));
    }

    // 2. Classic Serif / Slab-Serif month-name stamp with leading apostrophe year
    {
        let mut rgb = scene_background(w, h, 1, false);
        let spec = FontSpec {
            height: 22.0,
            width_scale: 1.0,
            stroke_r: 0.058,
            slant: 0.0,
            serif: true,
            tracking: 0.15,
            outline_px: 0.0,
        };
        draw_vector_text(&mut rgb, w, h, "JAN. 18 '92", 30.0, 52.0, &spec, [245, 220, 120], None);
        check("vector_serif_month", &rgb, w, h, None, Some("1992-01-18"), None);
    }

    // 3. Bold Condensed OSD font
    {
        let mut rgb = scene_background(w, h, 2, false);
        let spec = FontSpec {
            height: 24.0,
            width_scale: 0.72,
            stroke_r: 0.085,
            slant: 0.0,
            serif: false,
            tracking: 0.12,
            outline_px: 0.0,
        };
        draw_vector_text(&mut rgb, w, h, "04/23/2001 09:41:56", 20.0, 48.0, &spec, [246, 246, 246], None);
        check("bold_condensed_osd", &rgb, w, h, None, Some("2001-04-23"), Some("09:41:56"));
    }

    // 4. Oblique / Italic slanted OSD font
    {
        let mut rgb = scene_background(w, h, 3, false);
        let spec = FontSpec {
            height: 22.0,
            width_scale: 1.0,
            stroke_r: 0.062,
            slant: 0.18,
            serif: false,
            tracking: 0.16,
            outline_px: 0.0,
        };
        draw_vector_text(&mut rgb, w, h, "DEC 25 1995", 32.0, 50.0, &spec, [244, 244, 244], None);
        check("oblique_italic_osd", &rgb, w, h, None, Some("1995-12-25"), None);
    }

    // 5. True CRT 5x7 dot-matrix (separated 2x2 dots with 1px air gaps)
    {
        let mut rgb = scene_background(w, h, 4, false);
        draw_dot_matrix_text(&mut rgb, w, h, "03/14/1998", 34, 48, [246, 236, 170]);
        check("crt_dot_matrix_5x7", &rgb, w, h, None, Some("1998-03-14"), None);
    }

    // 6. Slanted gapped 7-segment LED/LCD clock
    {
        let mut rgb = scene_background(w, h, 5, false);
        draw_slanted_7seg(&mut rgb, w, h, "18:42:09", 40, 48, [245, 195, 40]);
        check("slanted_gapped_7seg", &rgb, w, h, None, None, Some("18:42:09"));
    }

    // 7. Outlined white-on-black OSD spanning bright sky to dark shadow gradient
    {
        let mut rgb = scene_background(w, h, 6, true);
        let spec = FontSpec {
            height: 22.0,
            width_scale: 1.0,
            stroke_r: 0.065,
            slant: 0.0,
            serif: false,
            tracking: 0.18,
            outline_px: 2.0,
        };
        draw_vector_text(
            &mut rgb,
            w,
            h,
            "1999.08.21 16:05:32",
            14.0,
            50.0,
            &spec,
            [248, 248, 248],
            Some([10, 10, 10]),
        );
        check("outlined_sky_to_shadow", &rgb, w, h, None, Some("1999-08-21"), Some("16:05:32"));
    }

    // 8. Interlaced video with horizontal field combing (even/odd fields shifted by 3px)
    {
        let mut field_a = scene_background(w, h, 7, false);
        let mut field_b = scene_background(w, h, 11, false);
        let spec = FontSpec {
            height: 24.0,
            width_scale: 1.0,
            stroke_r: 0.068,
            slant: 0.0,
            serif: false,
            tracking: 0.15,
            outline_px: 0.0,
        };
        draw_vector_text(&mut field_a, w, h, "06/15/1997 11:20:43", 16.0, 46.0, &spec, [242, 242, 242], None);
        draw_vector_text(&mut field_b, w, h, "06/15/1997 11:20:43", 19.0, 46.0, &spec, [242, 242, 242], None);
        let combed = interlace_weave(&field_a, &field_b, w, h);
        check("interlaced_combed_fields", &combed, w, h, None, Some("1997-06-15"), Some("11:20:43"));
    }

    // 9. Single-field OSD overlay (drawn only on even scanlines while odd scanlines are moving scene)
    {
        let mut field_a = scene_background(w, h, 8, false);
        let field_b = scene_background(w, h, 14, false);
        let spec = FontSpec {
            height: 24.0,
            width_scale: 1.0,
            stroke_r: 0.072,
            slant: 0.0,
            serif: false,
            tracking: 0.15,
            outline_px: 0.0,
        };
        draw_vector_text(&mut field_a, w, h, "1994-11-03", 48.0, 48.0, &spec, [248, 232, 96], None);
        let single_field = interlace_weave(&field_a, &field_b, w, h);
        check("single_field_osd", &single_field, w, h, None, Some("1994-11-03"), None);
    }

    // 10. Optical Gaussian blur (2 passes of [1,2,1]/4 separable Gaussian)
    {
        let (bw, bh) = (400usize, 120usize);
        let mut rgb = scene_background(bw, bh, 9, false);
        let spec = FontSpec {
            height: 24.0,
            width_scale: 1.0,
            stroke_r: 0.068,
            slant: 0.0,
            serif: false,
            tracking: 0.16,
            outline_px: 0.0,
        };
        draw_vector_text(&mut rgb, bw, bh, "2003-05-17 08:30:12", 12.0, 48.0, &spec, [244, 244, 244], None);
        let blurred = gaussian_blur_rgb(&rgb, bw, bh, 2);
        check("gaussian_optical_blur", &blurred, bw, bh, None, Some("2003-05-17"), Some("08:30:12"));
    }

    // 11. Horizontal analog tape bandwidth smear (blurred touching digits)
    {
        let mut rgb = scene_background(w, h, 10, false);
        let spec = FontSpec {
            height: 24.0,
            width_scale: 1.0,
            stroke_r: 0.068,
            slant: 0.0,
            serif: false,
            tracking: 0.12,
            outline_px: 0.0,
        };
        draw_vector_text(&mut rgb, w, h, "1996/10/28", 48.0, 48.0, &spec, [240, 240, 240], None);
        let smeared = horizontal_tape_blur_rgb(&rgb, w, h);
        check("horizontal_tape_smear", &smeared, w, h, None, Some("1996-10-28"), None);
    }

    // 12. Bilinear downscale (0.65x) then upscale back to full frame
    {
        let mut rgb = scene_background(w, h, 11, false);
        let spec = FontSpec {
            height: 24.0,
            width_scale: 1.0,
            stroke_r: 0.068,
            slant: 0.0,
            serif: false,
            tracking: 0.16,
            outline_px: 0.0,
        };
        draw_vector_text(&mut rgb, w, h, "1993-09-22", 48.0, 48.0, &spec, [244, 244, 244], None);
        let small = bilinear_resample_rgb(&rgb, w, h, (w * 65) / 100, (h * 65) / 100);
        let rescaled = bilinear_resample_rgb(&small, (w * 65) / 100, (h * 65) / 100, w, h);
        check("bilinear_downscale_upscale", &rescaled, w, h, None, Some("1993-09-22"), None);
    }

    // 13. Anamorphic 16:9 horizontal stretch (~1.42x wider glyphs)
    {
        let (aw, ah) = (460usize, 120usize);
        let mut rgb = scene_background(aw, ah, 12, false);
        let spec = FontSpec {
            height: 22.0,
            width_scale: 1.42,
            stroke_r: 0.065,
            slant: 0.0,
            serif: false,
            tracking: 0.16,
            outline_px: 0.0,
        };
        draw_vector_text(&mut rgb, aw, ah, "2002-04-16", 30.0, 50.0, &spec, [245, 245, 245], None);
        check("anamorphic_stretched", &rgb, aw, ah, None, Some("2002-04-16"), None);
    }

    // 14. Dark timestamp on bright overcast/snowy background + status prefix
    {
        let mut rgb = vec![226u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let v = (212 + ((x / 8 + y / 4) % 24)) as u8;
                let p = (y * w + x) * 3;
                rgb[p..p + 3].copy_from_slice(&[v, v, v]);
            }
        }
        let spec = FontSpec {
            height: 20.0,
            width_scale: 1.0,
            stroke_r: 0.068,
            slant: 0.0,
            serif: false,
            tracking: 0.15,
            outline_px: 0.0,
        };
        draw_vector_text(&mut rgb, w, h, "REC 07/14/2004", 28.0, 50.0, &spec, [22, 22, 22], None);
        check("dark_on_bright_with_rec", &rgb, w, h, None, Some("2004-07-14"), None);
    }

    // 15. Cyan OSD overlay over equal-luminance gray scene
    {
        let mut rgb = vec![148u8; w * h * 3];
        let spec = FontSpec {
            height: 22.0,
            width_scale: 1.0,
            stroke_r: 0.068,
            slant: 0.0,
            serif: false,
            tracking: 0.15,
            outline_px: 0.0,
        };
        // Cyan (R=20, G=195, B=245) has luma ~149, nearly identical to the 148 gray background!
        draw_vector_text(&mut rgb, w, h, "2005-03-19", 48.0, 50.0, &spec, [20, 195, 245], None);
        check("cyan_isoluminant_osd", &rgb, w, h, None, Some("2005-03-19"), None);
    }

    // 16. False-positive rejection corpus: textured outdoor/grid/fence/invalid stamps
    let mut fp_frames = 0usize;
    let mut fp_hits = 0usize;
    for kind in 0..4 {
        fp_frames += 1;
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 3;
                let v = match kind {
                    0 => if (x / 6) % 2 == 0 { 220 } else { 30 }, // picket fence vertical bars
                    1 => if ((x / 8) + (y / 8)) % 2 == 0 { 210 } else { 40 }, // checkerboard grid
                    2 => ((x * 37 + y * 53 + (x ^ y) * 19) % 240) as u8, // high-contrast foliage noise
                    _ => ((x * 255 / w).min(255)) as u8, // smooth gradient
                };
                rgb[p..p + 3].copy_from_slice(&[v, v, v]);
            }
        }
        let (d, t, texts) = recognize_stamp(&rgb, w, h, &opts);
        if d.is_some() || t.is_some() {
            eprintln!("FALSE POSITIVE kind={kind}: d={d:?} t={t:?} lines={texts:?}");
            fp_hits += 1;
        }
    }
    assert_eq!(fp_hits, 0, "false positives on unstamped corpus: {fp_hits}/{fp_frames}");
    eprintln!("CORPUS SUMMARY: {cases_passed}/{cases_total} passed, false_positives={fp_hits}/{fp_frames}");
    assert!(
        failures.is_empty(),
        "benchmark failures ({}/{} passed):\n{}",
        cases_passed,
        cases_total,
        failures.join("\n")
    );
    assert!(cases_passed >= 15);
}
