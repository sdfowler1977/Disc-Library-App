//! In-house multi-style vector bitmap OCR template bank and multi-feature
//! glyph classifier.
//!
//! Instead of fixed 6x9 UI pixel art, every character is defined by resolution-
//! independent proportional typographic vector strokes and curves and rendered
//! across multiple subtitle typeface styles (sans-serif regular, bold, light,
//! italic, serif, and structural typographic alternates such as single- and
//! double-story `a`/`g` and seriffed vs. plain `I`/`l`/`1`).
//!
//! Glyphs are matched using a combined multi-feature OCR descriptor:
//! normalized cross-correlation, bidirectional Chamfer distance transform,
//! 4x4 oriented gradient histograms (HOG), horizontal/vertical projection
//! profiles, enclosed-hole topology, connected-component count, aspect ratio,
//! and line-relative vertical placement. Every unique character candidate is
//! returned in ranked order without an arbitrary candidate cutoff.

use std::collections::HashMap;
use std::f32::consts::PI;
use std::sync::OnceLock;

/// The scripts the built-in template library covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Script {
    /// The Latin alphabet, common Western diacritics, digits, and punctuation.
    Latin,
    /// The Cyrillic alphabet (with Latin punctuation and digits).
    Cyrillic,
}

/// Where a character sits relative to the text line it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeightClass {
    /// The character reaches the cap height: capitals, digits and ascenders.
    Cap,
    /// The character sits at the x-height: lowercase letters without an
    /// ascender, and punctuation sitting within the x-band.
    X,
    /// The character drops below the baseline: descenders and hanging marks.
    Desc,
}

/// Canonical descriptor resolution (`GRID x GRID`).
const GRID: usize = 16;
const GRID_LEN: usize = GRID * GRID;
const HOG_CELLS: usize = 4;
const HOG_BINS: usize = 4;
const HOG_LEN: usize = HOG_CELLS * HOG_CELLS * HOG_BINS;

/// Precomputed multi-feature OCR descriptor for one normalized glyph bitmap.
#[derive(Clone, Debug)]
pub struct FeatureDescriptor {
    /// Normalized `16x16` coverage grid in `[0, 1]`.
    pub grid: [f32; GRID_LEN],
    /// Zero-mean, L2-normalized `16x16` coverage grid for NCC matching.
    pub norm_grid: [f32; GRID_LEN],
    /// Binary ink mask (`grid[i] > 0.35`).
    pub ink_mask: [bool; GRID_LEN],
    /// Normalized 2D Chamfer distance transform to nearest ink pixel.
    pub chamfer_dt: [f32; GRID_LEN],
    /// L2-normalized `4x4 x 4`-orientation gradient histogram (HOG).
    pub hog: [f32; HOG_LEN],
    /// L2-normalized horizontal projection profile (16 rows).
    pub proj_h: [f32; GRID],
    /// L2-normalized vertical projection profile (16 columns).
    pub proj_v: [f32; GRID],
    /// Number of enclosed background holes (`0`, `1`, `2+`).
    pub holes: u8,
    /// Mean normalized vertical centroid of enclosed holes (`-1.0` if none).
    pub hole_y: f32,
    /// Number of 8-connected ink components (capped at 4).
    pub components: u8,
    /// Fraction of `16x16` cells carrying ink.
    pub density: f32,
    /// Natural log of `width / height`.
    pub log_aspect: f32,
    /// Top edge relative to `(cap_top = 0.0, baseline = 1.0)`.
    pub rel_top: f32,
    /// Bottom edge relative to `(cap_top = 0.0, baseline = 1.0)`.
    pub rel_bottom: f32,
    /// Whether `rel_top` and `rel_bottom` came from measured line metrics.
    pub has_line_metrics: bool,
    /// Coarse height class fallback.
    pub class: HeightClass,
}

/// One precomputed typographic recognition template.
#[derive(Clone, Debug)]
pub struct Template {
    /// The character the template stands for.
    pub ch: char,
    /// Height class of this template.
    pub class: HeightClass,
    /// Precomputed multi-feature descriptor.
    pub features: FeatureDescriptor,
}

/// A glyph cut out of a subtitle frame, with the coverage and geometry it carries.
#[derive(Clone, Debug)]
pub struct ObservedGlyph {
    /// The coverage of the glyph, row by row, inside its own box.
    pub grid: Vec<f32>,
    /// The width of the glyph box, in pixels.
    pub width: usize,
    /// The height of the glyph box, in pixels.
    pub height: usize,
    /// The width of one stroke of the glyph, in pixels.
    pub stroke: f32,
    /// The height class the glyph reaches on the line.
    pub class: HeightClass,
    /// Optional line-relative vertical bounds `(rel_top, rel_bottom)` where
    /// `0.0` is the line's cap top and `1.0` is its baseline.
    pub line_vertical: Option<(f32, f32)>,
    /// Optional pre-measured connected-component count of the glyph.
    pub components: Option<u8>,
}

/// One candidate answer for a glyph.
#[derive(Clone, Debug)]
pub struct Candidate {
    /// The character the candidate stands for.
    pub ch: char,
    /// How well the candidate fits, from nothing to one.
    pub score: f32,
}

/// The answer the matcher gives for one glyph.
#[derive(Clone, Debug)]
pub struct GlyphMatch {
    /// The character that fits best.
    pub ch: char,
    /// How well the best candidate fits.
    pub score: f32,
    /// How far the best candidate stands from the runner-up character.
    pub margin: f32,
    /// All unique candidate characters in descending order of fit.
    pub candidates: Vec<Candidate>,
}

// ---------------------------------------------------------------------------
// Vector typographic glyph primitives & rasterizer
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum Prim {
    Line(f32, f32, f32, f32),
    Quad(f32, f32, f32, f32, f32, f32),
    Arc {
        cx: f32,
        cy: f32,
        rx: f32,
        ry: f32,
        start_deg: f32,
        end_deg: f32,
    },
    Dot(f32, f32, f32),
}

#[derive(Clone, Copy, Debug)]
struct RenderStyle {
    stroke_r: f32,
    slant: f32,
}

const STYLE_REGULAR: RenderStyle = RenderStyle {
    stroke_r: 0.052,
    slant: 0.0,
};
const STYLE_BOLD: RenderStyle = RenderStyle {
    stroke_r: 0.082,
    slant: 0.0,
};
const STYLE_LIGHT: RenderStyle = RenderStyle {
    stroke_r: 0.036,
    slant: 0.0,
};
const STYLE_ITALIC: RenderStyle = RenderStyle {
    stroke_r: 0.054,
    slant: 0.21,
};

fn flatten_primitives(
    prims: &[Prim],
    style: RenderStyle,
) -> (Vec<(f32, f32, f32, f32)>, Vec<(f32, f32, f32)>) {
    let mut segs = Vec::new();
    let mut dots = Vec::new();
    let shear = |x: f32, y: f32| -> (f32, f32) { (x + (1.0 - y) * style.slant, y) };

    for &prim in prims {
        match prim {
            Prim::Line(x0, y0, x1, y1) => {
                let (a, b) = shear(x0, y0);
                let (c, d) = shear(x1, y1);
                segs.push((a, b, c, d));
            }
            Prim::Quad(x0, y0, cx, cy, x1, y1) => {
                let steps = 8usize;
                let mut prev = shear(x0, y0);
                for s in 1..=steps {
                    let t = s as f32 / steps as f32;
                    let inv = 1.0 - t;
                    let px = inv * inv * x0 + 2.0 * inv * t * cx + t * t * x1;
                    let py = inv * inv * y0 + 2.0 * inv * t * cy + t * t * y1;
                    let cur = shear(px, py);
                    segs.push((prev.0, prev.1, cur.0, cur.1));
                    prev = cur;
                }
            }
            Prim::Arc {
                cx,
                cy,
                rx,
                ry,
                start_deg,
                end_deg,
            } => {
                let span = (end_deg - start_deg).abs();
                let steps = ((span / 20.0).ceil() as usize).clamp(4, 24);
                let a0 = start_deg * PI / 180.0;
                let mut prev = shear(cx + rx * a0.cos(), cy + ry * a0.sin());
                for s in 1..=steps {
                    let deg = start_deg + (end_deg - start_deg) * (s as f32 / steps as f32);
                    let rad = deg * PI / 180.0;
                    let cur = shear(cx + rx * rad.cos(), cy + ry * rad.sin());
                    segs.push((prev.0, prev.1, cur.0, cur.1));
                    prev = cur;
                }
            }
            Prim::Dot(cx, cy, r) => {
                let (sx, sy) = shear(cx, cy);
                dots.push((sx, sy, r.max(style.stroke_r * 1.15)));
            }
        }
    }
    (segs, dots)
}

fn dist_to_segment(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len2 = dx * dx + dy * dy;
    if len2 <= 1e-8 {
        return ((px - x0).powi(2) + (py - y0).powi(2)).sqrt();
    }
    let t = (((px - x0) * dx + (py - y0) * dy) / len2).clamp(0.0, 1.0);
    let proj_x = x0 + t * dx;
    let proj_y = y0 + t * dy;
    ((px - proj_x).powi(2) + (py - proj_y).powi(2)).sqrt()
}

/// Rasterize vector primitives into a tight bitmap and compute its `Template`.
fn build_template(ch: char, prims: &[Prim], style: RenderStyle) -> Option<Template> {
    let (segs, dots) = flatten_primitives(prims, style);
    if segs.is_empty() && dots.is_empty() {
        return None;
    }
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &(x0, y0, x1, y1) in &segs {
        min_x = min_x.min(x0 - style.stroke_r).min(x1 - style.stroke_r);
        max_x = max_x.max(x0 + style.stroke_r).max(x1 + style.stroke_r);
        min_y = min_y.min(y0 - style.stroke_r).min(y1 - style.stroke_r);
        max_y = max_y.max(y0 + style.stroke_r).max(y1 + style.stroke_r);
    }
    for &(cx, cy, r) in &dots {
        min_x = min_x.min(cx - r);
        max_x = max_x.max(cx + r);
        min_y = min_y.min(cy - r);
        max_y = max_y.max(cy + r);
    }
    let span_x = (max_x - min_x).max(0.05);
    let span_y = (max_y - min_y).max(0.05);

    // Rasterize at ~24px cap-height resolution with exact aspect ratio.
    let ppu = 24.0f32;
    let width = ((span_x * ppu).ceil() as usize).clamp(3, 36);
    let height = ((span_y * ppu).ceil() as usize).clamp(3, 40);
    let aa = (1.0 / ppu).max(0.025);
    let mut bitmap = vec![0f32; width * height];
    for row in 0..height {
        let py = min_y + (row as f32 + 0.5) * span_y / height as f32;
        for col in 0..width {
            let px = min_x + (col as f32 + 0.5) * span_x / width as f32;
            let mut best = 0f32;
            for &(x0, y0, x1, y1) in &segs {
                let d = dist_to_segment(px, py, x0, y0, x1, y1);
                let cov = ((style.stroke_r + aa - d) / (2.0 * aa)).clamp(0.0, 1.0);
                if cov > best {
                    best = cov;
                }
            }
            for &(cx, cy, r) in &dots {
                let d = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
                let cov = ((r + aa - d) / (2.0 * aa)).clamp(0.0, 1.0);
                if cov > best {
                    best = cov;
                }
            }
            bitmap[row * width + col] = best;
        }
    }

    // Tight crop to ink rows/cols.
    let mut c_left = width;
    let mut c_right = 0usize;
    let mut c_top = height;
    let mut c_bottom = 0usize;
    for y in 0..height {
        for x in 0..width {
            if bitmap[y * width + x] > 0.25 {
                c_left = c_left.min(x);
                c_right = c_right.max(x);
                c_top = c_top.min(y);
                c_bottom = c_bottom.max(y);
            }
        }
    }
    if c_left > c_right || c_top > c_bottom {
        return None;
    }
    let cw = c_right - c_left + 1;
    let ch_px = c_bottom - c_top + 1;
    let mut cropped = vec![0f32; cw * ch_px];
    for y in 0..ch_px {
        for x in 0..cw {
            cropped[y * cw + x] = bitmap[(c_top + y) * width + (c_left + x)];
        }
    }

    let rel_top = min_y + (c_top as f32 / height as f32) * span_y;
    let rel_bottom = min_y + ((c_bottom + 1) as f32 / height as f32) * span_y;
    let class = if rel_bottom > 1.12 {
        HeightClass::Desc
    } else if rel_top < 0.16 {
        HeightClass::Cap
    } else {
        HeightClass::X
    };

    let features = extract_features(&cropped, cw, ch_px, class, Some((rel_top, rel_bottom)), None);
    Some(Template {
        ch,
        class,
        features,
    })
}

// ---------------------------------------------------------------------------
// Typographic vector glyph library (Latin, Diacritics, Punctuation, Cyrillic)
// ---------------------------------------------------------------------------

fn arc(cx: f32, cy: f32, rx: f32, ry: f32, start_deg: f32, end_deg: f32) -> Prim {
    Prim::Arc {
        cx,
        cy,
        rx,
        ry,
        start_deg,
        end_deg,
    }
}

/// Primary sans-serif proportional vector primitives for a Latin/ASCII character.
/// Vertical coordinate: `0.0` = cap top, `0.30` = x-height top, `1.00` = baseline, `1.30` = descender.
fn latin_primary(ch: char) -> Vec<Prim> {
    use Prim::{Dot, Line, Quad};
    match ch {
        // Uppercase Latin
        'A' => vec![
            Line(0.35, 0.02, 0.04, 0.98),
            Line(0.35, 0.02, 0.66, 0.98),
            Line(0.16, 0.66, 0.54, 0.66),
        ],
        'B' => vec![
            Line(0.08, 0.02, 0.08, 0.98),
            Line(0.08, 0.02, 0.40, 0.02),
            Line(0.08, 0.48, 0.42, 0.48),
            Line(0.08, 0.98, 0.42, 0.98),
            arc(0.40, 0.25, 0.20, 0.23, -90.0, 90.0),
            arc(0.42, 0.73, 0.22, 0.25, -90.0, 90.0),
        ],
        'C' => vec![arc(0.39, 0.50, 0.31, 0.48, 35.0, 325.0)],
        'D' => vec![
            Line(0.08, 0.02, 0.08, 0.98),
            Line(0.08, 0.02, 0.32, 0.02),
            Line(0.08, 0.98, 0.32, 0.98),
            arc(0.32, 0.50, 0.36, 0.48, -90.0, 90.0),
        ],
        'E' => vec![
            Line(0.08, 0.02, 0.08, 0.98),
            Line(0.08, 0.02, 0.60, 0.02),
            Line(0.08, 0.48, 0.54, 0.48),
            Line(0.08, 0.98, 0.62, 0.98),
        ],
        'F' => vec![
            Line(0.08, 0.02, 0.08, 0.98),
            Line(0.08, 0.02, 0.58, 0.02),
            Line(0.08, 0.48, 0.50, 0.48),
        ],
        'G' => vec![
            arc(0.40, 0.50, 0.33, 0.48, 20.0, 328.0),
            Line(0.73, 0.52, 0.73, 0.96),
            Line(0.44, 0.52, 0.73, 0.52),
        ],
        'H' => vec![
            Line(0.08, 0.02, 0.08, 0.98),
            Line(0.62, 0.02, 0.62, 0.98),
            Line(0.08, 0.49, 0.62, 0.49),
        ],
        'I' => vec![Line(0.10, 0.02, 0.10, 0.98)],
        'J' => vec![
            Line(0.42, 0.02, 0.42, 0.74),
            arc(0.24, 0.74, 0.18, 0.24, 0.0, 170.0),
        ],
        'K' => vec![
            Line(0.08, 0.02, 0.08, 0.98),
            Line(0.60, 0.02, 0.10, 0.54),
            Line(0.24, 0.40, 0.62, 0.98),
        ],
        'L' => vec![
            Line(0.08, 0.02, 0.08, 0.98),
            Line(0.08, 0.98, 0.56, 0.98),
        ],
        'M' => vec![
            Line(0.08, 0.98, 0.08, 0.02),
            Line(0.08, 0.02, 0.44, 0.88),
            Line(0.44, 0.88, 0.80, 0.02),
            Line(0.80, 0.02, 0.80, 0.98),
        ],
        'N' => vec![
            Line(0.08, 0.98, 0.08, 0.02),
            Line(0.08, 0.02, 0.64, 0.98),
            Line(0.64, 0.98, 0.64, 0.02),
        ],
        'O' => vec![arc(0.39, 0.50, 0.33, 0.48, 0.0, 360.0)],
        'P' => vec![
            Line(0.08, 0.02, 0.08, 0.98),
            Line(0.08, 0.02, 0.38, 0.02),
            Line(0.08, 0.52, 0.38, 0.52),
            arc(0.38, 0.27, 0.23, 0.25, -90.0, 90.0),
        ],
        'Q' => vec![
            arc(0.39, 0.49, 0.33, 0.47, 0.0, 360.0),
            Line(0.46, 0.76, 0.74, 1.03),
        ],
        'R' => vec![
            Line(0.08, 0.02, 0.08, 0.98),
            Line(0.08, 0.02, 0.38, 0.02),
            Line(0.08, 0.50, 0.38, 0.50),
            arc(0.38, 0.26, 0.23, 0.24, -90.0, 90.0),
            Line(0.36, 0.50, 0.63, 0.98),
        ],
        'S' => vec![
            arc(0.34, 0.25, 0.24, 0.23, 130.0, 345.0),
            Quad(0.18, 0.41, 0.34, 0.49, 0.52, 0.57),
            arc(0.34, 0.74, 0.26, 0.24, -50.0, 165.0),
        ],
        'T' => vec![
            Line(0.04, 0.02, 0.64, 0.02),
            Line(0.34, 0.02, 0.34, 0.98),
        ],
        'U' => vec![
            Line(0.08, 0.02, 0.08, 0.66),
            Line(0.64, 0.02, 0.64, 0.66),
            arc(0.36, 0.66, 0.28, 0.32, 0.0, 180.0),
        ],
        'V' => vec![
            Line(0.04, 0.02, 0.35, 0.98),
            Line(0.66, 0.02, 0.35, 0.98),
        ],
        'W' => vec![
            Line(0.04, 0.02, 0.24, 0.98),
            Line(0.24, 0.98, 0.48, 0.14),
            Line(0.48, 0.14, 0.72, 0.98),
            Line(0.72, 0.98, 0.92, 0.02),
        ],
        'X' => vec![
            Line(0.06, 0.02, 0.62, 0.98),
            Line(0.62, 0.02, 0.06, 0.98),
        ],
        'Y' => vec![
            Line(0.04, 0.02, 0.35, 0.52),
            Line(0.66, 0.02, 0.35, 0.52),
            Line(0.35, 0.52, 0.35, 0.98),
        ],
        'Z' => vec![
            Line(0.06, 0.02, 0.60, 0.02),
            Line(0.60, 0.02, 0.06, 0.98),
            Line(0.06, 0.98, 0.62, 0.98),
        ],

        // Lowercase Latin (double-story 'a' & single-story 'g' as primary sans-serif)
        'a' => vec![
            arc(0.28, 0.46, 0.21, 0.16, 200.0, 360.0),
            Line(0.49, 0.46, 0.49, 0.98),
            Quad(0.49, 0.60, 0.10, 0.62, 0.08, 0.80),
            Quad(0.08, 0.80, 0.08, 0.99, 0.28, 0.98),
            Quad(0.28, 0.98, 0.44, 0.98, 0.49, 0.86),
        ],
        'b' => vec![
            Line(0.08, 0.02, 0.08, 0.98),
            arc(0.31, 0.64, 0.23, 0.34, -125.0, 125.0),
        ],
        'c' => vec![arc(0.32, 0.64, 0.24, 0.34, 38.0, 322.0)],
        'd' => vec![
            Line(0.54, 0.02, 0.54, 0.98),
            arc(0.31, 0.64, 0.23, 0.34, 55.0, 305.0),
        ],
        'e' => vec![
            Line(0.08, 0.63, 0.54, 0.63),
            arc(0.31, 0.64, 0.23, 0.34, 38.0, 360.0),
        ],
        'f' => vec![
            Line(0.18, 0.22, 0.18, 0.98),
            arc(0.29, 0.22, 0.11, 0.20, 180.0, 295.0),
            Line(0.04, 0.34, 0.38, 0.34),
        ],
        'g' => vec![
            arc(0.30, 0.63, 0.22, 0.32, 0.0, 360.0),
            Line(0.52, 0.31, 0.52, 1.06),
            arc(0.30, 1.06, 0.22, 0.22, 0.0, 165.0),
        ],
        'h' => vec![
            Line(0.08, 0.02, 0.08, 0.98),
            arc(0.31, 0.54, 0.23, 0.24, 180.0, 360.0),
            Line(0.54, 0.54, 0.54, 0.98),
        ],
        'i' => vec![Dot(0.10, 0.08, 0.065), Line(0.10, 0.32, 0.10, 0.98)],
        'j' => vec![
            Dot(0.22, 0.08, 0.065),
            Line(0.22, 0.32, 0.22, 1.08),
            arc(0.10, 1.08, 0.12, 0.19, 0.0, 145.0),
        ],
        'k' => vec![
            Line(0.08, 0.02, 0.08, 0.98),
            Line(0.50, 0.32, 0.10, 0.68),
            Line(0.22, 0.57, 0.52, 0.98),
        ],
        'l' => vec![Line(0.10, 0.02, 0.10, 0.98)],
        'm' => vec![
            Line(0.08, 0.30, 0.08, 0.98),
            arc(0.26, 0.52, 0.18, 0.22, 180.0, 360.0),
            Line(0.44, 0.52, 0.44, 0.98),
            arc(0.62, 0.52, 0.18, 0.22, 180.0, 360.0),
            Line(0.80, 0.52, 0.80, 0.98),
        ],
        'n' => vec![
            Line(0.08, 0.30, 0.08, 0.98),
            arc(0.30, 0.54, 0.22, 0.24, 180.0, 360.0),
            Line(0.52, 0.54, 0.52, 0.98),
        ],
        'o' => vec![arc(0.31, 0.64, 0.24, 0.34, 0.0, 360.0)],
        'p' => vec![
            Line(0.08, 0.30, 0.08, 1.28),
            arc(0.31, 0.64, 0.23, 0.34, -125.0, 125.0),
        ],
        'q' => vec![
            Line(0.54, 0.30, 0.54, 1.28),
            arc(0.31, 0.64, 0.23, 0.34, 55.0, 305.0),
        ],
        'r' => vec![
            Line(0.08, 0.30, 0.08, 0.98),
            arc(0.24, 0.52, 0.16, 0.22, 180.0, 300.0),
        ],
        's' => vec![
            arc(0.28, 0.47, 0.20, 0.17, 130.0, 345.0),
            Quad(0.14, 0.59, 0.28, 0.64, 0.42, 0.69),
            arc(0.28, 0.81, 0.21, 0.17, -50.0, 165.0),
        ],
        't' => vec![
            Line(0.20, 0.10, 0.20, 0.84),
            arc(0.30, 0.84, 0.10, 0.14, 80.0, 180.0),
            Line(0.05, 0.32, 0.38, 0.32),
        ],
        'u' => vec![
            Line(0.08, 0.30, 0.08, 0.74),
            arc(0.30, 0.74, 0.22, 0.24, 0.0, 180.0),
            Line(0.52, 0.30, 0.52, 0.98),
        ],
        'v' => vec![
            Line(0.05, 0.30, 0.29, 0.98),
            Line(0.53, 0.30, 0.29, 0.98),
        ],
        'w' => vec![
            Line(0.04, 0.30, 0.20, 0.98),
            Line(0.20, 0.98, 0.38, 0.38),
            Line(0.38, 0.38, 0.56, 0.98),
            Line(0.56, 0.98, 0.72, 0.30),
        ],
        'x' => vec![
            Line(0.06, 0.30, 0.48, 0.98),
            Line(0.48, 0.30, 0.06, 0.98),
        ],
        'y' => vec![
            Line(0.05, 0.30, 0.29, 0.96),
            Line(0.53, 0.30, 0.16, 1.28),
        ],
        'z' => vec![
            Line(0.06, 0.30, 0.48, 0.30),
            Line(0.48, 0.30, 0.06, 0.98),
            Line(0.06, 0.98, 0.50, 0.98),
        ],

        // Digits
        '0' => vec![arc(0.31, 0.50, 0.25, 0.48, 0.0, 360.0)],
        '1' => vec![
            Line(0.10, 0.22, 0.28, 0.02),
            Line(0.28, 0.02, 0.28, 0.98),
        ],
        '2' => vec![
            arc(0.30, 0.26, 0.23, 0.24, 190.0, 390.0),
            Quad(0.50, 0.38, 0.36, 0.62, 0.07, 0.98),
            Line(0.07, 0.98, 0.56, 0.98),
        ],
        '3' => vec![
            arc(0.29, 0.25, 0.22, 0.23, 210.0, 450.0),
            arc(0.30, 0.73, 0.24, 0.25, -90.0, 165.0),
        ],
        '4' => vec![
            Line(0.44, 0.98, 0.44, 0.02),
            Line(0.44, 0.02, 0.05, 0.68),
            Line(0.05, 0.68, 0.58, 0.68),
        ],
        '5' => vec![
            Line(0.52, 0.02, 0.14, 0.02),
            Line(0.14, 0.02, 0.10, 0.46),
            arc(0.30, 0.70, 0.24, 0.28, -135.0, 165.0),
        ],
        '6' => vec![
            arc(0.32, 0.46, 0.24, 0.44, 150.0, 330.0),
            arc(0.32, 0.70, 0.24, 0.28, 0.0, 360.0),
        ],
        '7' => vec![
            Line(0.06, 0.02, 0.56, 0.02),
            Quad(0.56, 0.02, 0.32, 0.48, 0.20, 0.98),
        ],
        '8' => vec![
            arc(0.31, 0.25, 0.21, 0.23, 0.0, 360.0),
            arc(0.31, 0.73, 0.25, 0.25, 0.0, 360.0),
        ],
        '9' => vec![
            arc(0.30, 0.30, 0.24, 0.28, 0.0, 360.0),
            arc(0.30, 0.54, 0.24, 0.44, -30.0, 150.0),
        ],

        // Punctuation & symbols
        '!' => vec![Line(0.10, 0.02, 0.10, 0.68), Dot(0.10, 0.92, 0.068)],
        '?' => vec![
            arc(0.28, 0.24, 0.21, 0.22, 185.0, 410.0),
            Quad(0.45, 0.38, 0.28, 0.50, 0.28, 0.69),
            Dot(0.28, 0.92, 0.068),
        ],
        '.' => vec![Dot(0.10, 0.92, 0.072)],
        ',' => vec![Dot(0.12, 0.90, 0.068), Quad(0.16, 0.92, 0.16, 1.06, 0.07, 1.15)],
        ':' => vec![Dot(0.10, 0.40, 0.068), Dot(0.10, 0.90, 0.068)],
        ';' => vec![
            Dot(0.12, 0.40, 0.068),
            Dot(0.12, 0.90, 0.068),
            Quad(0.16, 0.92, 0.16, 1.06, 0.07, 1.15),
        ],
        '-' => vec![Line(0.04, 0.58, 0.38, 0.58)],
        '\'' => vec![Line(0.10, 0.02, 0.08, 0.28)],
        '"' => vec![
            Line(0.08, 0.02, 0.07, 0.28),
            Line(0.26, 0.02, 0.25, 0.28),
        ],
        '(' => vec![arc(0.40, 0.54, 0.30, 0.56, 120.0, 240.0)],
        ')' => vec![arc(0.00, 0.54, 0.30, 0.56, -60.0, 60.0)],
        '[' => vec![
            Line(0.26, 0.00, 0.10, 0.00),
            Line(0.10, 0.00, 0.10, 1.12),
            Line(0.10, 1.12, 0.26, 1.12),
        ],
        ']' => vec![
            Line(0.06, 0.00, 0.22, 0.00),
            Line(0.22, 0.00, 0.22, 1.12),
            Line(0.22, 1.12, 0.06, 1.12),
        ],
        '/' => vec![Line(0.42, 0.00, 0.06, 1.06)],
        '\\' => vec![Line(0.06, 0.00, 0.42, 1.06)],
        '+' => vec![
            Line(0.06, 0.54, 0.56, 0.54),
            Line(0.31, 0.28, 0.31, 0.80),
        ],
        '=' => vec![
            Line(0.06, 0.42, 0.56, 0.42),
            Line(0.06, 0.68, 0.56, 0.68),
        ],
        '#' => vec![
            Line(0.22, 0.06, 0.14, 0.96),
            Line(0.48, 0.06, 0.40, 0.96),
            Line(0.06, 0.36, 0.58, 0.36),
            Line(0.02, 0.66, 0.54, 0.66),
        ],
        '$' => vec![
            Line(0.32, -0.06, 0.32, 1.08),
            arc(0.32, 0.27, 0.22, 0.20, 130.0, 345.0),
            Quad(0.18, 0.42, 0.32, 0.49, 0.48, 0.56),
            arc(0.32, 0.72, 0.24, 0.22, -50.0, 165.0),
        ],
        '%' => vec![
            arc(0.18, 0.24, 0.12, 0.18, 0.0, 360.0),
            arc(0.62, 0.78, 0.12, 0.18, 0.0, 360.0),
            Line(0.66, 0.04, 0.14, 0.98),
        ],
        '&' => vec![
            arc(0.30, 0.23, 0.16, 0.20, 0.0, 360.0),
            arc(0.28, 0.74, 0.22, 0.24, 25.0, 290.0),
            Line(0.18, 0.36, 0.62, 0.98),
            Line(0.58, 0.52, 0.38, 0.92),
        ],
        '*' => vec![
            Line(0.24, 0.04, 0.24, 0.44),
            Line(0.08, 0.14, 0.40, 0.34),
            Line(0.40, 0.14, 0.08, 0.34),
        ],
        '<' => vec![
            Line(0.52, 0.24, 0.08, 0.54),
            Line(0.08, 0.54, 0.52, 0.84),
        ],
        '>' => vec![
            Line(0.08, 0.24, 0.52, 0.54),
            Line(0.52, 0.54, 0.08, 0.84),
        ],
        '@' => vec![
            arc(0.46, 0.54, 0.38, 0.44, 35.0, 360.0),
            arc(0.44, 0.54, 0.16, 0.20, 0.0, 360.0),
            Line(0.60, 0.36, 0.60, 0.72),
        ],
        '_' => vec![Line(0.04, 1.06, 0.56, 1.06)],
        '|' => vec![Line(0.10, -0.04, 0.10, 1.12)],
        '{' => vec![
            Quad(0.28, 0.00, 0.14, 0.02, 0.16, 0.28),
            Quad(0.16, 0.28, 0.18, 0.50, 0.06, 0.54),
            Quad(0.06, 0.54, 0.18, 0.58, 0.16, 0.80),
            Quad(0.16, 0.80, 0.14, 1.08, 0.28, 1.10),
        ],
        '}' => vec![
            Quad(0.06, 0.00, 0.20, 0.02, 0.18, 0.28),
            Quad(0.18, 0.28, 0.16, 0.50, 0.28, 0.54),
            Quad(0.28, 0.54, 0.16, 0.58, 0.18, 0.80),
            Quad(0.18, 0.80, 0.20, 1.08, 0.06, 1.10),
        ],
        '~' => vec![
            Quad(0.04, 0.56, 0.18, 0.42, 0.30, 0.54),
            Quad(0.30, 0.54, 0.42, 0.66, 0.56, 0.52),
        ],
        '^' => vec![
            Line(0.08, 0.36, 0.26, 0.04),
            Line(0.26, 0.04, 0.44, 0.36),
        ],

        // Common Western accented Latin letters
        'é' | 'è' | 'ê' | 'ë' => {
            let mut p = latin_primary('e');
            match ch {
                'é' => p.push(Line(0.28, 0.16, 0.40, 0.04)),
                'è' => p.push(Line(0.22, 0.04, 0.34, 0.16)),
                'ê' => {
                    p.push(Line(0.18, 0.16, 0.31, 0.04));
                    p.push(Line(0.31, 0.04, 0.44, 0.16));
                }
                _ => {
                    p.push(Dot(0.20, 0.10, 0.055));
                    p.push(Dot(0.42, 0.10, 0.055));
                }
            }
            p
        }
        'á' | 'à' | 'â' | 'ä' => {
            let mut p = latin_primary('a');
            match ch {
                'á' => p.push(Line(0.26, 0.16, 0.38, 0.04)),
                'à' => p.push(Line(0.20, 0.04, 0.32, 0.16)),
                'â' => {
                    p.push(Line(0.16, 0.16, 0.29, 0.04));
                    p.push(Line(0.29, 0.04, 0.42, 0.16));
                }
                _ => {
                    p.push(Dot(0.18, 0.10, 0.055));
                    p.push(Dot(0.40, 0.10, 0.055));
                }
            }
            p
        }
        'ó' | 'ò' | 'ô' | 'ö' => {
            let mut p = latin_primary('o');
            match ch {
                'ó' => p.push(Line(0.28, 0.16, 0.40, 0.04)),
                'ò' => p.push(Line(0.22, 0.04, 0.34, 0.16)),
                'ô' => {
                    p.push(Line(0.18, 0.16, 0.31, 0.04));
                    p.push(Line(0.31, 0.04, 0.44, 0.16));
                }
                _ => {
                    p.push(Dot(0.20, 0.10, 0.055));
                    p.push(Dot(0.42, 0.10, 0.055));
                }
            }
            p
        }
        'ú' | 'ù' | 'û' | 'ü' => {
            let mut p = latin_primary('u');
            match ch {
                'ú' => p.push(Line(0.28, 0.16, 0.40, 0.04)),
                'ù' => p.push(Line(0.22, 0.04, 0.34, 0.16)),
                'û' => {
                    p.push(Line(0.18, 0.16, 0.31, 0.04));
                    p.push(Line(0.31, 0.04, 0.44, 0.16));
                }
                _ => {
                    p.push(Dot(0.19, 0.10, 0.055));
                    p.push(Dot(0.41, 0.10, 0.055));
                }
            }
            p
        }
        'ñ' => {
            let mut p = latin_primary('n');
            p.push(Quad(0.14, 0.14, 0.24, 0.06, 0.30, 0.12));
            p.push(Quad(0.30, 0.12, 0.36, 0.18, 0.46, 0.10));
            p
        }
        'ç' => {
            let mut p = latin_primary('c');
            p.push(arc(0.30, 1.10, 0.08, 0.10, -70.0, 140.0));
            p
        }
        'ß' => vec![
            Line(0.10, 0.22, 0.10, 0.98),
            arc(0.28, 0.24, 0.18, 0.22, 180.0, 420.0),
            arc(0.32, 0.72, 0.22, 0.26, -80.0, 140.0),
        ],
        _ => Vec::new(),
    }
}

/// Structural typographic alternates across common real subtitle typefaces
/// (single-story `a`, double-story `g`, seriffed `I`/`J`/`1`, tailed `l`/`y`,
/// open `4`, slashed `0`, serif stems for Georgia/Times New Roman).
fn latin_alternates(ch: char) -> Vec<Vec<Prim>> {
    use Prim::{Dot, Line, Quad};
    match ch {
        'a' => vec![
            // Single-story 'a' (common in italic fonts & geometric sans).
            vec![
                arc(0.29, 0.64, 0.22, 0.34, 0.0, 360.0),
                Line(0.51, 0.30, 0.51, 0.98),
            ],
        ],
        'g' => vec![
            // Double-story 'g' (Georgia, Times New Roman, Cambria).
            vec![
                arc(0.28, 0.50, 0.18, 0.20, 0.0, 360.0),
                Line(0.44, 0.32, 0.56, 0.32),
                Quad(0.16, 0.68, 0.08, 0.80, 0.22, 0.86),
                arc(0.30, 1.06, 0.24, 0.20, 0.0, 360.0),
            ],
        ],
        'I' => vec![
            // Seriffed uppercase 'I' (Verdana, Georgia, Times, Consolas).
            vec![
                Line(0.22, 0.02, 0.22, 0.98),
                Line(0.06, 0.02, 0.38, 0.02),
                Line(0.06, 0.98, 0.38, 0.98),
            ],
        ],
        'l' => vec![
            // Curved-foot 'l' (Verdana, Segoe UI, Consolas, Georgia).
            vec![
                Line(0.12, 0.02, 0.12, 0.86),
                arc(0.22, 0.86, 0.10, 0.12, 85.0, 180.0),
            ],
            // Seriffed 'l' (Times, Georgia).
            vec![
                Line(0.18, 0.02, 0.18, 0.98),
                Line(0.08, 0.04, 0.18, 0.02),
                Line(0.06, 0.98, 0.30, 0.98),
            ],
        ],
        '1' => vec![
            // Footed '1' (Times, Georgia, Verdana, Consolas).
            vec![
                Line(0.10, 0.22, 0.28, 0.02),
                Line(0.28, 0.02, 0.28, 0.98),
                Line(0.08, 0.98, 0.48, 0.98),
            ],
        ],
        '0' => vec![
            // Slashed '0' (Consolas / monospace).
            vec![
                arc(0.31, 0.50, 0.25, 0.48, 0.0, 360.0),
                Line(0.48, 0.14, 0.14, 0.86),
            ],
        ],
        '4' => vec![
            // Open-top '4'.
            vec![
                Line(0.10, 0.04, 0.10, 0.66),
                Line(0.10, 0.66, 0.56, 0.66),
                Line(0.44, 0.04, 0.44, 0.98),
            ],
        ],
        'J' => vec![
            // Top-barred 'J' (Verdana, Georgia, Consolas).
            vec![
                Line(0.18, 0.02, 0.54, 0.02),
                Line(0.40, 0.02, 0.40, 0.74),
                arc(0.22, 0.74, 0.18, 0.24, 0.0, 170.0),
            ],
        ],
        'y' => vec![
            // Curved-tail 'y' (Times, Georgia, Calibri).
            vec![
                Line(0.05, 0.30, 0.29, 0.94),
                Line(0.53, 0.30, 0.26, 1.12),
                arc(0.14, 1.12, 0.12, 0.16, 0.0, 145.0),
            ],
        ],
        't' => vec![
            // Straight-base 't' (Arial/Helvetica).
            vec![
                Line(0.18, 0.10, 0.18, 0.98),
                Line(0.04, 0.32, 0.34, 0.32),
                Line(0.18, 0.98, 0.34, 0.98),
            ],
        ],
        'f' => vec![
            // Italic-tail 'f' (Georgia/Times italic).
            vec![
                Line(0.22, 0.20, 0.22, 1.12),
                arc(0.32, 0.20, 0.10, 0.18, 180.0, 300.0),
                arc(0.12, 1.12, 0.10, 0.16, 0.0, 120.0),
                Line(0.06, 0.34, 0.38, 0.34),
            ],
        ],
        'H' => vec![vec![
            Line(0.10, 0.02, 0.10, 0.98),
            Line(0.62, 0.02, 0.62, 0.98),
            Line(0.10, 0.49, 0.62, 0.49),
            Line(0.02, 0.02, 0.18, 0.02),
            Line(0.54, 0.02, 0.70, 0.02),
            Line(0.02, 0.98, 0.18, 0.98),
            Line(0.54, 0.98, 0.70, 0.98),
        ]],
        'T' => vec![vec![
            Line(0.04, 0.02, 0.64, 0.02),
            Line(0.04, 0.02, 0.04, 0.16),
            Line(0.64, 0.02, 0.64, 0.16),
            Line(0.34, 0.02, 0.34, 0.98),
            Line(0.22, 0.98, 0.46, 0.98),
        ]],
        'E' => vec![vec![
            Line(0.10, 0.02, 0.10, 0.98),
            Line(0.04, 0.02, 0.60, 0.02),
            Line(0.60, 0.02, 0.60, 0.14),
            Line(0.10, 0.48, 0.52, 0.48),
            Line(0.04, 0.98, 0.62, 0.98),
            Line(0.62, 0.98, 0.62, 0.86),
        ]],
        'L' => vec![vec![
            Line(0.10, 0.02, 0.10, 0.98),
            Line(0.04, 0.02, 0.18, 0.02),
            Line(0.04, 0.98, 0.58, 0.98),
            Line(0.58, 0.98, 0.58, 0.84),
        ]],
        'A' => vec![vec![
            Line(0.36, 0.02, 0.06, 0.98),
            Line(0.36, 0.02, 0.66, 0.98),
            Line(0.18, 0.66, 0.54, 0.66),
            Line(0.00, 0.98, 0.16, 0.98),
            Line(0.56, 0.98, 0.72, 0.98),
        ]],
        'r' => vec![vec![
            // Serif 'r' with foot & top ball terminal.
            Line(0.12, 0.30, 0.12, 0.98),
            Line(0.04, 0.98, 0.24, 0.98),
            arc(0.26, 0.50, 0.14, 0.20, 180.0, 320.0),
            Dot(0.38, 0.36, 0.055),
        ]],
        'i' => vec![vec![
            // Serif 'i' with top left flag and bottom serif.
            Dot(0.16, 0.08, 0.065),
            Line(0.08, 0.32, 0.16, 0.32),
            Line(0.16, 0.32, 0.16, 0.98),
            Line(0.06, 0.98, 0.26, 0.98),
        ]],
        'n' => vec![vec![
            // Serif 'n' with feet.
            Line(0.10, 0.30, 0.10, 0.98),
            arc(0.32, 0.54, 0.22, 0.24, 180.0, 360.0),
            Line(0.54, 0.54, 0.54, 0.98),
            Line(0.02, 0.98, 0.18, 0.98),
            Line(0.46, 0.98, 0.62, 0.98),
        ]],
        'h' => vec![vec![
            // Serif 'h' with feet.
            Line(0.10, 0.02, 0.10, 0.98),
            arc(0.32, 0.54, 0.22, 0.24, 180.0, 360.0),
            Line(0.54, 0.54, 0.54, 0.98),
            Line(0.02, 0.98, 0.18, 0.98),
            Line(0.46, 0.98, 0.62, 0.98),
        ]],
        'M' => vec![vec![
            // Splayed outer legs 'M' (Verdana, Futura).
            Line(0.04, 0.98, 0.14, 0.02),
            Line(0.14, 0.02, 0.44, 0.88),
            Line(0.44, 0.88, 0.74, 0.02),
            Line(0.74, 0.02, 0.84, 0.98),
        ]],
        'Q' => vec![vec![
            arc(0.39, 0.49, 0.33, 0.47, 0.0, 360.0),
            Quad(0.42, 0.84, 0.56, 1.04, 0.76, 1.04),
        ]],
        '7' => vec![vec![
            Line(0.06, 0.02, 0.56, 0.02),
            Line(0.56, 0.02, 0.20, 0.98),
        ]],
        _ => Vec::new(),
    }
}

/// Vector primitives for Cyrillic letters (uppercase and lowercase).
fn cyrillic_primary(ch: char) -> Vec<Prim> {
    use Prim::{Dot, Line, Quad};
    let lower_scale = |prims: Vec<Prim>| -> Vec<Prim> {
        prims
            .into_iter()
            .map(|p| match p {
                Prim::Line(x0, y0, x1, y1) => {
                    Line(x0 * 0.86, 0.30 + y0 * 0.70, x1 * 0.86, 0.30 + y1 * 0.70)
                }
                Prim::Quad(x0, y0, cx, cy, x1, y1) => Quad(
                    x0 * 0.86,
                    0.30 + y0 * 0.70,
                    cx * 0.86,
                    0.30 + cy * 0.70,
                    x1 * 0.86,
                    0.30 + y1 * 0.70,
                ),
                Prim::Arc {
                    cx,
                    cy,
                    rx,
                    ry,
                    start_deg,
                    end_deg,
                } => arc(
                    cx * 0.86,
                    0.30 + cy * 0.70,
                    rx * 0.86,
                    ry * 0.70,
                    start_deg,
                    end_deg,
                ),
                Prim::Dot(cx, cy, r) => Dot(cx * 0.86, 0.30 + cy * 0.70, r * 0.85),
            })
            .collect()
    };
    match ch {
        'А' => latin_primary('A'),
        'Б' => vec![
            Line(0.08, 0.02, 0.56, 0.02),
            Line(0.08, 0.02, 0.08, 0.98),
            Line(0.08, 0.46, 0.38, 0.46),
            Line(0.08, 0.98, 0.38, 0.98),
            arc(0.38, 0.72, 0.22, 0.26, -90.0, 90.0),
        ],
        'В' => latin_primary('B'),
        'Г' => vec![
            Line(0.08, 0.02, 0.58, 0.02),
            Line(0.08, 0.02, 0.08, 0.98),
        ],
        'Д' => vec![
            Line(0.20, 0.02, 0.58, 0.02),
            Quad(0.20, 0.02, 0.20, 0.56, 0.12, 0.88),
            Line(0.58, 0.02, 0.58, 0.88),
            Line(0.04, 0.88, 0.68, 0.88),
            Line(0.04, 0.88, 0.04, 1.06),
            Line(0.68, 0.88, 0.68, 1.06),
        ],
        'Е' => latin_primary('E'),
        'Ё' => {
            let mut p = latin_primary('E');
            p.push(Dot(0.22, -0.14, 0.055));
            p.push(Dot(0.46, -0.14, 0.055));
            p
        }
        'Ж' => vec![
            Line(0.40, 0.02, 0.40, 0.98),
            Line(0.06, 0.02, 0.40, 0.50),
            Line(0.74, 0.02, 0.40, 0.50),
            Line(0.06, 0.98, 0.40, 0.50),
            Line(0.74, 0.98, 0.40, 0.50),
        ],
        'З' => latin_primary('3'),
        'И' => vec![
            Line(0.08, 0.02, 0.08, 0.98),
            Line(0.08, 0.98, 0.64, 0.02),
            Line(0.64, 0.02, 0.64, 0.98),
        ],
        'Й' => {
            let mut p = cyrillic_primary('И');
            p.push(arc(0.36, -0.16, 0.14, 0.10, 15.0, 165.0));
            p
        }
        'К' => latin_primary('K'),
        'Л' => vec![
            Line(0.20, 0.02, 0.62, 0.02),
            Quad(0.20, 0.02, 0.20, 0.72, 0.06, 0.98),
            Line(0.62, 0.02, 0.62, 0.98),
        ],
        'М' => latin_primary('M'),
        'Н' => latin_primary('H'),
        'О' => latin_primary('O'),
        'П' => vec![
            Line(0.08, 0.98, 0.08, 0.02),
            Line(0.08, 0.02, 0.62, 0.02),
            Line(0.62, 0.02, 0.62, 0.98),
        ],
        'Р' => latin_primary('P'),
        'С' => latin_primary('C'),
        'Т' => latin_primary('T'),
        'У' => vec![
            Line(0.06, 0.02, 0.36, 0.60),
            Line(0.64, 0.02, 0.26, 0.90),
            Quad(0.26, 0.90, 0.18, 0.98, 0.06, 0.98),
        ],
        'Ф' => vec![
            Line(0.42, 0.02, 0.42, 0.98),
            arc(0.42, 0.48, 0.34, 0.30, 0.0, 360.0),
        ],
        'Х' => latin_primary('X'),
        'Ц' => vec![
            Line(0.08, 0.02, 0.08, 0.92),
            Line(0.60, 0.02, 0.60, 0.92),
            Line(0.08, 0.92, 0.68, 0.92),
            Line(0.68, 0.92, 0.68, 1.08),
        ],
        'Ч' => vec![
            Line(0.08, 0.02, 0.08, 0.36),
            Quad(0.08, 0.36, 0.10, 0.60, 0.34, 0.60),
            Line(0.34, 0.60, 0.60, 0.60),
            Line(0.60, 0.02, 0.60, 0.98),
        ],
        'Ш' => vec![
            Line(0.08, 0.02, 0.08, 0.98),
            Line(0.44, 0.02, 0.44, 0.98),
            Line(0.80, 0.02, 0.80, 0.98),
            Line(0.08, 0.98, 0.80, 0.98),
        ],
        'Щ' => {
            let mut p = cyrillic_primary('Ш');
            p.push(Line(0.80, 0.98, 0.88, 0.98));
            p.push(Line(0.88, 0.98, 0.88, 1.12));
            p
        }
        'Ъ' => vec![
            Line(0.04, 0.02, 0.24, 0.02),
            Line(0.24, 0.02, 0.24, 0.98),
            Line(0.24, 0.48, 0.50, 0.48),
            Line(0.24, 0.98, 0.50, 0.98),
            arc(0.50, 0.73, 0.20, 0.25, -90.0, 90.0),
        ],
        'Ы' => vec![
            Line(0.08, 0.02, 0.08, 0.98),
            Line(0.08, 0.48, 0.34, 0.48),
            Line(0.08, 0.98, 0.34, 0.98),
            arc(0.34, 0.73, 0.18, 0.25, -90.0, 90.0),
            Line(0.70, 0.02, 0.70, 0.98),
        ],
        'Ь' => vec![
            Line(0.08, 0.02, 0.08, 0.98),
            Line(0.08, 0.48, 0.38, 0.48),
            Line(0.08, 0.98, 0.38, 0.98),
            arc(0.38, 0.73, 0.22, 0.25, -90.0, 90.0),
        ],
        'Э' => vec![
            arc(0.30, 0.50, 0.28, 0.48, -145.0, 145.0),
            Line(0.18, 0.50, 0.58, 0.50),
        ],
        'Ю' => vec![
            Line(0.08, 0.02, 0.08, 0.98),
            Line(0.08, 0.50, 0.30, 0.50),
            arc(0.56, 0.50, 0.26, 0.48, 0.0, 360.0),
        ],
        'Я' => vec![
            Line(0.58, 0.02, 0.58, 0.98),
            Line(0.58, 0.02, 0.30, 0.02),
            Line(0.58, 0.50, 0.30, 0.50),
            arc(0.30, 0.26, 0.22, 0.24, 90.0, 270.0),
            Line(0.34, 0.50, 0.06, 0.98),
        ],
        // Lowercase Cyrillic
        'а' => latin_primary('a'),
        'б' => vec![
            arc(0.30, 0.66, 0.22, 0.32, 0.0, 360.0),
            Quad(0.08, 0.62, 0.06, 0.14, 0.52, 0.06),
        ],
        'в' => lower_scale(cyrillic_primary('В')),
        'г' => lower_scale(cyrillic_primary('Г')),
        'д' => lower_scale(cyrillic_primary('Д')),
        'е' => latin_primary('e'),
        'ё' => {
            let mut p = latin_primary('e');
            p.push(Dot(0.20, 0.10, 0.055));
            p.push(Dot(0.42, 0.10, 0.055));
            p
        }
        'ж' => lower_scale(cyrillic_primary('Ж')),
        'з' => lower_scale(cyrillic_primary('З')),
        'и' => lower_scale(cyrillic_primary('И')),
        'й' => {
            let mut p = lower_scale(cyrillic_primary('И'));
            p.push(arc(0.31, 0.12, 0.12, 0.08, 15.0, 165.0));
            p
        }
        'к' => lower_scale(cyrillic_primary('К')),
        'л' => lower_scale(cyrillic_primary('Л')),
        'м' => lower_scale(cyrillic_primary('М')),
        'н' => lower_scale(cyrillic_primary('Н')),
        'о' => latin_primary('o'),
        'п' => lower_scale(cyrillic_primary('П')),
        'р' => latin_primary('p'),
        'с' => latin_primary('c'),
        'т' => lower_scale(cyrillic_primary('Т')),
        'у' => latin_primary('y'),
        'ф' => vec![
            Line(0.36, 0.12, 0.36, 1.24),
            arc(0.36, 0.64, 0.28, 0.30, 0.0, 360.0),
        ],
        'х' => latin_primary('x'),
        'ц' => lower_scale(cyrillic_primary('Ц')),
        'ч' => lower_scale(cyrillic_primary('Ч')),
        'ш' => lower_scale(cyrillic_primary('Ш')),
        'щ' => lower_scale(cyrillic_primary('Щ')),
        'ъ' => lower_scale(cyrillic_primary('Ъ')),
        'ы' => lower_scale(cyrillic_primary('Ы')),
        'ь' => lower_scale(cyrillic_primary('Ь')),
        'э' => lower_scale(cyrillic_primary('Э')),
        'ю' => lower_scale(cyrillic_primary('Ю')),
        'я' => lower_scale(cyrillic_primary('Я')),
        _ => Vec::new(),
    }
}

const LATIN_ALPHABET: &[char] = &[
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S',
    'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l',
    'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', '0', '1', '2', '3', '4',
    '5', '6', '7', '8', '9', '!', '"', '#', '$', '%', '&', '\'', '(', ')', '*', '+', ',', '-', '.',
    '/', ':', ';', '<', '=', '>', '?', '@', '[', '\\', ']', '^', '_', '{', '|', '}', '~', 'á', 'à',
    'â', 'ä', 'ç', 'é', 'è', 'ê', 'ë', 'ñ', 'ó', 'ò', 'ô', 'ö', 'ú', 'ù', 'û', 'ü', 'ß',
];

const CYRILLIC_ALPHABET: &[char] = &[
    'А', 'Б', 'В', 'Г', 'Д', 'Е', 'Ё', 'Ж', 'З', 'И', 'Й', 'К', 'Л', 'М', 'Н', 'О', 'П', 'Р', 'С',
    'Т', 'У', 'Ф', 'Х', 'Ц', 'Ч', 'Ш', 'Щ', 'Ъ', 'Ы', 'Ь', 'Э', 'Ю', 'Я', 'а', 'б', 'в', 'г', 'д',
    'е', 'ё', 'ж', 'з', 'и', 'й', 'к', 'л', 'м', 'н', 'о', 'п', 'р', 'с', 'т', 'у', 'ф', 'х', 'ц',
    'ч', 'ш', 'щ', 'ъ', 'ы', 'ь', 'э', 'ю', 'я',
];

fn latin_templates() -> &'static Vec<Template> {
    static LATIN: OnceLock<Vec<Template>> = OnceLock::new();
    LATIN.get_or_init(|| {
        let mut out = Vec::with_capacity(LATIN_ALPHABET.len() * 5);
        for &ch in LATIN_ALPHABET {
            let prims = latin_primary(ch);
            if prims.is_empty() {
                continue;
            }
            for style in [STYLE_REGULAR, STYLE_BOLD, STYLE_ITALIC, STYLE_LIGHT] {
                if let Some(t) = build_template(ch, &prims, style) {
                    out.push(t);
                }
            }
            for alt in latin_alternates(ch) {
                for style in [STYLE_REGULAR, STYLE_BOLD, STYLE_ITALIC] {
                    if let Some(t) = build_template(ch, &alt, style) {
                        out.push(t);
                    }
                }
            }
        }
        out
    })
}

fn cyrillic_templates() -> &'static Vec<Template> {
    static CYR: OnceLock<Vec<Template>> = OnceLock::new();
    CYR.get_or_init(|| {
        let mut out = Vec::with_capacity(CYRILLIC_ALPHABET.len() * 4);
        for &ch in CYRILLIC_ALPHABET {
            let prims = cyrillic_primary(ch);
            if prims.is_empty() {
                continue;
            }
            for style in [STYLE_REGULAR, STYLE_BOLD, STYLE_ITALIC, STYLE_LIGHT] {
                if let Some(t) = build_template(ch, &prims, style) {
                    out.push(t);
                }
            }
        }
        out
    })
}

/// The templates the recognizer chooses from for a script.
pub fn templates_for(script: Script) -> Vec<Template> {
    match script {
        Script::Latin => latin_templates().clone(),
        Script::Cyrillic => {
            // Cyrillic letters come first so homoglyphs resolve to the target script.
            let mut all = cyrillic_templates().clone();
            all.extend(latin_templates().iter().cloned());
            all
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-feature OCR extraction & scoring
// ---------------------------------------------------------------------------

/// Resize a coverage grid using area averaging.
fn resize(
    source: &[f32],
    source_width: usize,
    source_height: usize,
    width: usize,
    height: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; width * height];
    if source_width == 0 || source_height == 0 {
        return out;
    }
    for y in 0..height {
        let top = y as f32 * source_height as f32 / height as f32;
        let bottom = (y as f32 + 1.0) * source_height as f32 / height as f32;
        for x in 0..width {
            let left = x as f32 * source_width as f32 / width as f32;
            let right = (x as f32 + 1.0) * source_width as f32 / width as f32;
            let mut sum = 0f32;
            let mut area = 0f32;
            let first_row = top.floor() as usize;
            let last_row = (bottom.ceil() as usize).min(source_height);
            for source_y in first_row..last_row {
                let overlap_y = ((source_y as f32 + 1.0).min(bottom) - (source_y as f32).max(top))
                    .max(0.0);
                if overlap_y <= 0.0 {
                    continue;
                }
                let first_column = left.floor() as usize;
                let last_column = (right.ceil() as usize).min(source_width);
                for source_x in first_column..last_column {
                    let overlap_x = ((source_x as f32 + 1.0).min(right)
                        - (source_x as f32).max(left))
                    .max(0.0);
                    if overlap_x <= 0.0 {
                        continue;
                    }
                    let cell = overlap_x * overlap_y;
                    sum += source[source_y * source_width + source_x] * cell;
                    area += cell;
                }
            }
            out[y * width + x] = if area > 0.0 { sum / area } else { 0.0 };
        }
    }
    out
}

/// 2-pass Chamfer (3-4) distance transform on a `GRID x GRID` binary mask,
/// normalized by `GRID`.
fn compute_chamfer_dt(ink: &[bool; GRID_LEN]) -> [f32; GRID_LEN] {
    const INF: f32 = 1_000.0;
    let mut dt = [INF; GRID_LEN];
    for i in 0..GRID_LEN {
        if ink[i] {
            dt[i] = 0.0;
        }
    }
    // Forward pass
    for y in 0..GRID {
        for x in 0..GRID {
            let idx = y * GRID + x;
            let mut v = dt[idx];
            if x > 0 {
                v = v.min(dt[idx - 1] + 1.0);
            }
            if y > 0 {
                v = v.min(dt[idx - GRID] + 1.0);
                if x > 0 {
                    v = v.min(dt[idx - GRID - 1] + 1.414);
                }
                if x + 1 < GRID {
                    v = v.min(dt[idx - GRID + 1] + 1.414);
                }
            }
            dt[idx] = v;
        }
    }
    // Backward pass
    for y in (0..GRID).rev() {
        for x in (0..GRID).rev() {
            let idx = y * GRID + x;
            let mut v = dt[idx];
            if x + 1 < GRID {
                v = v.min(dt[idx + 1] + 1.0);
            }
            if y + 1 < GRID {
                v = v.min(dt[idx + GRID] + 1.0);
                if x + 1 < GRID {
                    v = v.min(dt[idx + GRID + 1] + 1.414);
                }
                if x > 0 {
                    v = v.min(dt[idx + GRID - 1] + 1.414);
                }
            }
            dt[idx] = v;
        }
    }
    for v in &mut dt {
        *v = (*v / GRID as f32).min(1.0);
    }
    dt
}

/// Compute L2-normalized `4x4 x 4`-orientation unsigned gradient histogram (HOG).
fn compute_hog(grid: &[f32; GRID_LEN]) -> [f32; HOG_LEN] {
    let mut hog = [0f32; HOG_LEN];
    let cell_size = GRID / HOG_CELLS;
    for y in 0..GRID {
        let cy = (y / cell_size).min(HOG_CELLS - 1);
        for x in 0..GRID {
            let cx = (x / cell_size).min(HOG_CELLS - 1);
            let left = if x > 0 { grid[y * GRID + (x - 1)] } else { 0.0 };
            let right = if x + 1 < GRID {
                grid[y * GRID + (x + 1)]
            } else {
                0.0
            };
            let up = if y > 0 { grid[(y - 1) * GRID + x] } else { 0.0 };
            let down = if y + 1 < GRID {
                grid[(y + 1) * GRID + x]
            } else {
                0.0
            };
            let gx = right - left;
            let gy = down - up;
            let mag = (gx * gx + gy * gy).sqrt();
            if mag <= 1e-5 {
                continue;
            }
            let mut angle = gy.atan2(gx);
            if angle < 0.0 {
                angle += PI;
            }
            let pos = (angle / PI) * HOG_BINS as f32;
            let b0 = (pos.floor() as usize) % HOG_BINS;
            let b1 = (b0 + 1) % HOG_BINS;
            let frac = pos - pos.floor();
            let base = (cy * HOG_CELLS + cx) * HOG_BINS;
            hog[base + b0] += mag * (1.0 - frac);
            hog[base + b1] += mag * frac;
        }
    }
    let norm = hog.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for v in &mut hog {
            *v /= norm;
        }
    }
    hog
}

/// Count enclosed background holes and connected ink components on the raw bitmap.
fn analyze_topology(bitmap: &[f32], width: usize, height: usize) -> (u8, f32, u8) {
    if width == 0 || height == 0 {
        return (0, -1.0, 0);
    }
    let ink_at = |x: usize, y: usize| -> bool { bitmap[y * width + x] > 0.38 };

    // 1. Count 8-connected ink components (ignoring 1-pixel dust when larger ink exists).
    let mut seen_ink = vec![false; width * height];
    let mut comp_sizes = Vec::new();
    let mut stack = Vec::new();
    for y in 0..height {
        for x in 0..width {
            if seen_ink[y * width + x] || !ink_at(x, y) {
                continue;
            }
            let mut count = 0usize;
            seen_ink[y * width + x] = true;
            stack.push((x, y));
            while let Some((cx, cy)) = stack.pop() {
                count += 1;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let nx = cx as i32 + dx;
                        let ny = cy as i32 + dy;
                        if nx < 0 || ny < 0 || nx as usize >= width || ny as usize >= height {
                            continue;
                        }
                        let (nx, ny) = (nx as usize, ny as usize);
                        if !seen_ink[ny * width + nx] && ink_at(nx, ny) {
                            seen_ink[ny * width + nx] = true;
                            stack.push((nx, ny));
                        }
                    }
                }
            }
            comp_sizes.push(count);
        }
    }
    let total_ink: usize = comp_sizes.iter().sum();
    let min_comp = (total_ink / 40).max(1);
    let components = comp_sizes
        .iter()
        .filter(|&&sz| sz >= min_comp)
        .count()
        .min(4) as u8;

    // 2. Flood-fill 4-connected exterior background on a 1-pixel padded canvas.
    let pw = width + 2;
    let ph = height + 2;
    let mut bg = vec![false; pw * ph];
    let is_padded_ink = |px: usize, py: usize| -> bool {
        if px == 0 || py == 0 || px > width || py > height {
            false
        } else {
            ink_at(px - 1, py - 1)
        }
    };
    bg[0] = true;
    stack.clear();
    stack.push((0, 0));
    while let Some((cx, cy)) = stack.pop() {
        for (dx, dy) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
            let nx = cx as i32 + dx;
            let ny = cy as i32 + dy;
            if nx < 0 || ny < 0 || nx as usize >= pw || ny as usize >= ph {
                continue;
            }
            let (nx, ny) = (nx as usize, ny as usize);
            if !bg[ny * pw + nx] && !is_padded_ink(nx, ny) {
                bg[ny * pw + nx] = true;
                stack.push((nx, ny));
            }
        }
    }

    // Any remaining unvisited non-ink pixel inside the bitmap is an enclosed hole.
    let mut holes = 0u8;
    let mut hole_y_sum = 0f32;
    let mut hole_pixels_total = 0usize;
    let min_hole_px = ((width * height) / 140).max(1);
    for y in 0..height {
        for x in 0..width {
            let px = x + 1;
            let py = y + 1;
            if bg[py * pw + px] || is_padded_ink(px, py) {
                continue;
            }
            let mut h_count = 0usize;
            let mut h_y = 0f32;
            bg[py * pw + px] = true;
            stack.push((px, py));
            while let Some((cx, cy)) = stack.pop() {
                h_count += 1;
                h_y += (cy - 1) as f32;
                for (dx, dy) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as i32 + dx;
                    let ny = cy as i32 + dy;
                    if nx < 0 || ny < 0 || nx as usize >= pw || ny as usize >= ph {
                        continue;
                    }
                    let (nx, ny) = (nx as usize, ny as usize);
                    if !bg[ny * pw + nx] && !is_padded_ink(nx, ny) {
                        bg[ny * pw + nx] = true;
                        stack.push((nx, ny));
                    }
                }
            }
            if h_count >= min_hole_px {
                holes = holes.saturating_add(1).min(3);
                hole_y_sum += h_y;
                hole_pixels_total += h_count;
            }
        }
    }
    let hole_y = if hole_pixels_total > 0 {
        (hole_y_sum / hole_pixels_total as f32) / height.max(1) as f32
    } else {
        -1.0
    };
    (holes, hole_y, components)
}

/// Extract the full multi-feature OCR descriptor from a glyph bitmap.
pub fn extract_features(
    bitmap: &[f32],
    width: usize,
    height: usize,
    class: HeightClass,
    line_vertical: Option<(f32, f32)>,
    override_components: Option<u8>,
) -> FeatureDescriptor {
    let resized = resize(bitmap, width, height, GRID, GRID);
    let mut grid = [0f32; GRID_LEN];
    let mut ink_mask = [false; GRID_LEN];
    let mut mean = 0f32;
    let mut ink_count = 0usize;
    for i in 0..GRID_LEN {
        let v = resized[i].clamp(0.0, 1.0);
        grid[i] = v;
        mean += v;
        if v > 0.35 {
            ink_mask[i] = true;
            ink_count += 1;
        }
    }
    mean /= GRID_LEN as f32;

    let mut norm_grid = [0f32; GRID_LEN];
    let mut var = 0f32;
    for i in 0..GRID_LEN {
        let d = grid[i] - mean;
        norm_grid[i] = d;
        var += d * d;
    }
    let norm = var.sqrt();
    if norm > 1e-6 {
        for v in &mut norm_grid {
            *v /= norm;
        }
    }

    let chamfer_dt = compute_chamfer_dt(&ink_mask);
    let hog = compute_hog(&grid);

    let mut proj_h = [0f32; GRID];
    let mut proj_v = [0f32; GRID];
    for y in 0..GRID {
        for x in 0..GRID {
            let v = grid[y * GRID + x];
            proj_h[y] += v;
            proj_v[x] += v;
        }
    }
    let h_norm = proj_h.iter().map(|v| v * v).sum::<f32>().sqrt();
    if h_norm > 1e-6 {
        for v in &mut proj_h {
            *v /= h_norm;
        }
    }
    let v_norm = proj_v.iter().map(|v| v * v).sum::<f32>().sqrt();
    if v_norm > 1e-6 {
        for v in &mut proj_v {
            *v /= v_norm;
        }
    }

    let (holes, hole_y, measured_components) = analyze_topology(bitmap, width, height);
    let components = override_components.unwrap_or(measured_components).min(4);
    let density = ink_count as f32 / GRID_LEN as f32;
    let log_aspect = (width.max(1) as f32 / height.max(1) as f32).ln();
    let (rel_top, rel_bottom, has_line_metrics) = match line_vertical {
        Some((t, b)) => (t, b, true),
        None => match class {
            HeightClass::Cap => (0.0, 1.0, false),
            HeightClass::X => (0.30, 1.0, false),
            HeightClass::Desc => (0.30, 1.28, false),
        },
    };

    FeatureDescriptor {
        grid,
        norm_grid,
        ink_mask,
        chamfer_dt,
        hog,
        proj_h,
        proj_v,
        holes,
        hole_y,
        components,
        density,
        log_aspect,
        rel_top,
        rel_bottom,
        has_line_metrics,
        class,
    }
}

/// Score an observed glyph descriptor against a precomputed template descriptor.
fn score_descriptors(obs: &FeatureDescriptor, tmpl: &FeatureDescriptor) -> f32 {
    // 1. Normalized Cross-Correlation on 16x16 grid
    let mut ncc = 0f32;
    for i in 0..GRID_LEN {
        ncc += obs.norm_grid[i] * tmpl.norm_grid[i];
    }
    let ncc_sim = ncc.clamp(0.0, 1.0);

    // 2. Bidirectional Chamfer distance similarity
    let mut d_o2t = 0f32;
    let mut o_cnt = 0usize;
    let mut d_t2o = 0f32;
    let mut t_cnt = 0usize;
    for i in 0..GRID_LEN {
        if obs.ink_mask[i] {
            d_o2t += tmpl.chamfer_dt[i];
            o_cnt += 1;
        }
        if tmpl.ink_mask[i] {
            d_t2o += obs.chamfer_dt[i];
            t_cnt += 1;
        }
    }
    let chamfer_dist = if o_cnt > 0 && t_cnt > 0 {
        0.5 * (d_o2t / o_cnt as f32 + d_t2o / t_cnt as f32)
    } else {
        1.0
    };
    let chamfer_sim = (-chamfer_dist * 6.5).exp().clamp(0.0, 1.0);

    // 3. HOG directional gradient cosine similarity
    let mut hog_sim = 0f32;
    for i in 0..HOG_LEN {
        hog_sim += obs.hog[i] * tmpl.hog[i];
    }
    hog_sim = hog_sim.clamp(0.0, 1.0);

    // 4. Horizontal & vertical projection profile similarity
    let mut ph = 0f32;
    let mut pv = 0f32;
    for i in 0..GRID {
        ph += obs.proj_h[i] * tmpl.proj_h[i];
        pv += obs.proj_v[i] * tmpl.proj_v[i];
    }
    let proj_sim = (0.5 * (ph + pv)).clamp(0.0, 1.0);

    // 5. Aspect ratio similarity
    let aspect_sim = (1.0 - (obs.log_aspect - tmpl.log_aspect).abs() / 0.85).clamp(0.0, 1.0);

    // 6. Line-relative vertical geometry similarity
    let vert_sim = if obs.has_line_metrics && tmpl.has_line_metrics {
        let err = (obs.rel_top - tmpl.rel_top).abs() + (obs.rel_bottom - tmpl.rel_bottom).abs();
        (1.0 - err / 0.65).clamp(0.0, 1.0)
    } else if obs.class == tmpl.class {
        1.0
    } else {
        0.35
    };

    // 7. Topological similarity: enclosed holes & hole centroid
    let hole_sim = if obs.holes == tmpl.holes {
        if obs.holes > 0 {
            (1.0 - 0.35 * (obs.hole_y - tmpl.hole_y).abs()).clamp(0.65, 1.0)
        } else {
            1.0
        }
    } else if obs.holes.abs_diff(tmpl.holes) == 1 {
        0.45
    } else {
        0.15
    };

    // 8. Connected-component similarity (separates i/!/:/;/? from l/I/1/.)
    let comp_sim = if obs.components == tmpl.components {
        1.0
    } else if obs.components.abs_diff(tmpl.components) == 1 {
        0.45
    } else {
        0.20
    };

    // 9. Density sanity (penalizes solid noise blocks matching thin letters)
    let density_sim = (1.0 - (obs.density - tmpl.density).abs() / 0.45).clamp(0.0, 1.0);

    (0.24 * ncc_sim
        + 0.23 * chamfer_sim
        + 0.16 * hog_sim
        + 0.08 * proj_sim
        + 0.08 * aspect_sim
        + 0.10 * vert_sim
        + 0.05 * hole_sim
        + 0.03 * comp_sim
        + 0.03 * density_sim)
        .clamp(0.0, 1.0)
}

/// Match one observed glyph against all templates in `templates`.
///
/// Each character's best-scoring typographic style variant is kept, and ALL
/// unique candidates are returned in descending score order with no arbitrary
/// candidate truncation.
pub fn match_glyph(observed: &ObservedGlyph, templates: &[Template]) -> GlyphMatch {
    if observed.width == 0 || observed.height == 0 || observed.grid.is_empty() {
        return GlyphMatch {
            ch: '?',
            score: 0.0,
            margin: 0.0,
            candidates: Vec::new(),
        };
    }
    let obs_features = extract_features(
        &observed.grid,
        observed.width,
        observed.height,
        observed.class,
        observed.line_vertical,
        observed.components,
    );

    // Track the best score per unique character, preserving script template priority on ties.
    let mut best_per_char: HashMap<char, (f32, usize)> = HashMap::with_capacity(128);
    for (order, template) in templates.iter().enumerate() {
        let score = score_descriptors(&obs_features, &template.features);
        best_per_char
            .entry(template.ch)
            .and_modify(|existing| {
                if score > existing.0 {
                    existing.0 = score;
                }
            })
            .or_insert((score, order));
    }

    let mut ranked: Vec<(Candidate, usize)> = best_per_char
        .into_iter()
        .map(|(ch, (score, order))| (Candidate { ch, score }, order))
        .collect();
    ranked.sort_by(|left, right| {
        right
            .0
            .score
            .total_cmp(&left.0.score)
            .then_with(|| left.1.cmp(&right.1))
    });
    let candidates: Vec<Candidate> = ranked.into_iter().map(|(c, _)| c).collect();
    let best = candidates.first().map(|c| c.ch).unwrap_or('?');
    let best_score = candidates.first().map(|c| c.score).unwrap_or(0.0);
    let runner_up = candidates.get(1).map(|c| c.score).unwrap_or(0.0);

    GlyphMatch {
        ch: best,
        score: best_score.clamp(0.0, 1.0),
        margin: (best_score - runner_up).max(0.0),
        candidates,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observed_from_template(template: &Template) -> ObservedGlyph {
        let height = GRID;
        let width = ((height as f32 * template.features.log_aspect.exp()).round() as usize).max(2);
        let grid = resize(&template.features.grid, GRID, GRID, width, height);
        ObservedGlyph {
            grid,
            width,
            height,
            stroke: 1.5,
            class: template.class,
            line_vertical: Some((template.features.rel_top, template.features.rel_bottom)),
            components: Some(template.features.components),
        }
    }

    #[test]
    fn candidates_are_not_truncated_to_four() {
        let templates = templates_for(Script::Latin);
        let sample = templates.iter().find(|t| t.ch == 'A').unwrap();
        let observed = observed_from_template(sample);
        let matched = match_glyph(&observed, &templates);
        assert_eq!(matched.ch, 'A');
        assert!(
            matched.candidates.len() > 50,
            "all unique Latin candidates should be retained, got {}",
            matched.candidates.len()
        );
    }

    #[test]
    fn capitals_digits_and_lowercase_match_their_own_vector_templates() {
        let templates = templates_for(Script::Latin);
        for ch in ('A'..='Z').chain('a'..='z').chain('0'..='9') {
            if matches!(ch, 'I' | 'l') {
                // Plain sans-serif 'I' and 'l' are intentionally identical bars
                // resolved at word level; check they rank in the top 2.
                let sample = templates.iter().find(|t| t.ch == ch).unwrap();
                let matched = match_glyph(&observed_from_template(sample), &templates);
                let top2: Vec<char> = matched.candidates.iter().take(2).map(|c| c.ch).collect();
                assert!(top2.contains(&ch), "{ch} should be in top 2, got {top2:?}");
                continue;
            }
            let sample = templates.iter().find(|t| t.ch == ch).unwrap();
            let matched = match_glyph(&observed_from_template(sample), &templates);
            assert_eq!(
                matched.ch, ch,
                "character {ch} read as {} (score {:.3})",
                matched.ch, matched.score
            );
        }
    }

    #[test]
    fn cyrillic_templates_match_themselves() {
        let templates = templates_for(Script::Cyrillic);
        for &ch in CYRILLIC_ALPHABET.iter().take(34) {
            let sample = templates.iter().find(|t| t.ch == ch).unwrap();
            let matched = match_glyph(&observed_from_template(sample), &templates);
            assert_eq!(
                matched.ch, ch,
                "Cyrillic {ch} read as {} (score {:.3})",
                matched.ch, matched.score
            );
        }
    }

    #[test]
    fn height_classes_follow_typographic_vertical_metrics() {
        let templates = templates_for(Script::Latin);
        let cap_a = templates.iter().find(|t| t.ch == 'A').unwrap();
        let lower_a = templates.iter().find(|t| t.ch == 'a').unwrap();
        let desc_g = templates.iter().find(|t| t.ch == 'g').unwrap();
        assert_eq!(cap_a.class, HeightClass::Cap);
        assert_eq!(lower_a.class, HeightClass::X);
        assert_eq!(desc_g.class, HeightClass::Desc);
    }

    #[test]
    fn bold_and_italic_styles_are_represented_for_normal_fonts() {
        let templates = templates_for(Script::Latin);
        let a_variants = templates.iter().filter(|t| t.ch == 'a').count();
        assert!(
            a_variants >= 6,
            "expected multi-style + alternate variants for 'a', got {a_variants}"
        );
    }
}
