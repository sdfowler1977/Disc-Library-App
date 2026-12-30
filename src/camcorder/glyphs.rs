//! Multi-family glyph template bank and multi-feature classifier for camcorder
//! date/time overlays and title cards.
//!
//! Combines the multi-style proportional vector typography library (regular,
//! bold, light, italic, serif, and structural alternates) with dedicated
//! camcorder character-generator families: straight and slanted seven-segment
//! displays, blocky digital LCD faces, dot-matrix CRT character generators,
//! condensed/wide OSD block faces, monospace slab faces, and the product
//! bitmap faces.
//!
//! Matching uses a two-stage coarse-to-fine multi-feature pipeline:
//! 1. Fast `8x8` normalized correlation + aspect/projection pre-filter.
//! 2. Full `16x16` NCC, bidirectional 2D Chamfer distance transform, `4x4x4`
//!    oriented gradient histograms (HOG), horizontal/vertical projection
//!    profiles, enclosed-hole topology, connected-component count, aspect
//!    ratio (with optional line-aspect adaptation for anamorphic video), and
//!    line-relative vertical metrics.
use crate::subtitle_image_recognition::font::{
    extract_features, templates_for, FeatureDescriptor, HeightClass, Script,
};
use disc_library::motion_graphics::{FontBook, GlyphCoverage};
use std::collections::HashMap;
use std::sync::OnceLock;

const GRID: usize = 16;
const GRID_LEN: usize = GRID * GRID;
const HOG_LEN: usize = 64;
const COARSE: usize = 8;
const COARSE_LEN: usize = COARSE * COARSE;

/// One ranked character candidate (`0..=100`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Candidate {
    pub ch: char,
    pub score: usize,
}

/// Top-K classification result for one segmented glyph box.
#[derive(Clone, Debug)]
pub(super) struct GlyphCandidates {
    pub best: Candidate,
    pub top: Vec<Candidate>,
}

impl GlyphCandidates {
    pub fn single(ch: char, score: usize) -> Self {
        let best = Candidate { ch, score };
        Self {
            best,
            top: vec![best],
        }
    }
}

struct Entry {
    ch: char,
    features: FeatureDescriptor,
    coarse_norm: [f32; COARSE_LEN],
    is_bitmap_family: bool,
    bits_126: Option<u128>,
    exact_aspect: usize,
}

fn coarse_from_grid(grid: &[f32; GRID_LEN]) -> [f32; COARSE_LEN] {
    let mut c = [0f32; COARSE_LEN];
    let mut mean = 0f32;
    for y in 0..COARSE {
        for x in 0..COARSE {
            let sy = y * 2;
            let sx = x * 2;
            let v = 0.25
                * (grid[sy * GRID + sx]
                    + grid[sy * GRID + sx + 1]
                    + grid[(sy + 1) * GRID + sx]
                    + grid[(sy + 1) * GRID + sx + 1]);
            c[y * COARSE + x] = v;
            mean += v;
        }
    }
    mean /= COARSE_LEN as f32;
    let mut var = 0f32;
    for v in &mut c {
        *v -= mean;
        var += *v * *v;
    }
    let norm = var.sqrt();
    if norm > 1e-6 {
        for v in &mut c {
            *v /= norm;
        }
    }
    c
}

fn bits_9x14(bitmap: &[f32], w: usize, h: usize) -> u128 {
    let mut bits = 0u128;
    for row in 0..14 {
        let sy = ((2 * row + 1) * h / 28).min(h - 1);
        for col in 0..9 {
            let sx = ((2 * col + 1) * w / 18).min(w - 1);
            bits = (bits << 1) | u128::from(bitmap[sy * w + sx] > 0.35);
        }
    }
    bits
}

fn height_class_for(ch: char) -> (HeightClass, (f32, f32)) {
    match ch {
        'g' | 'j' | 'p' | 'q' | 'y' => (HeightClass::Desc, (0.30, 1.26)),
        'a' | 'c' | 'e' | 'm' | 'n' | 'o' | 'r' | 's' | 'u' | 'v' | 'w' | 'x' | 'z' => {
            (HeightClass::X, (0.30, 1.0))
        }
        '.' | ',' => (HeightClass::X, (0.76, 1.02)),
        '\'' => (HeightClass::Cap, (0.0, 0.34)),
        '-' => (HeightClass::X, (0.44, 0.60)),
        ':' => (HeightClass::X, (0.24, 0.96)),
        _ => (HeightClass::Cap, (0.0, 1.0)),
    }
}

fn push_bitmap(
    bank: &mut Vec<Entry>,
    ch: char,
    w: usize,
    h: usize,
    ink: &dyn Fn(usize, usize) -> f32,
    is_bitmap_family: bool,
) {
    let mut min_x = w;
    let mut max_x = 0usize;
    let mut min_y = h;
    let mut max_y = 0usize;
    for y in 0..h {
        for x in 0..w {
            if ink(x, y) > 0.25 {
                min_x = min_x.min(x);
                max_x = max_x.max(x + 1);
                min_y = min_y.min(y);
                max_y = max_y.max(y + 1);
            }
        }
    }
    if max_x <= min_x || max_y <= min_y {
        return;
    }
    let cw = max_x - min_x;
    let ch_px = max_y - min_y;
    let mut buf = Vec::with_capacity(cw * ch_px);
    for y in min_y..max_y {
        for x in min_x..max_x {
            buf.push(ink(x, y).clamp(0.0, 1.0));
        }
    }
    let (class, vert) = height_class_for(ch);
    let features = extract_features(&buf, cw, ch_px, class, Some(vert), None);
    let coarse_norm = coarse_from_grid(&features.grid);
    let bits_126 = is_bitmap_family.then(|| bits_9x14(&buf, cw, ch_px));
    bank.push(Entry {
        ch,
        features,
        coarse_norm,
        is_bitmap_family,
        bits_126,
        exact_aspect: 100 * cw / ch_px.max(1),
    });
}

fn render_seven_segment(
    bank: &mut Vec<Entry>,
    digit: char,
    mask: u8,
    w: usize,
    h: usize,
    thick: usize,
    slant: f32,
    gapped: bool,
) {
    // Segment bits: 1=top, 2=top-right, 4=bot-right, 8=bottom, 16=bot-left, 32=top-left, 64=mid
    let pad = (slant.abs() * h as f32).ceil() as usize;
    let total_w = w + pad;
    let mid = h / 2;
    let gap = usize::from(gapped);
    push_bitmap(
        bank,
        digit,
        total_w,
        h,
        &|px, py| {
            let shift = ((h - 1 - py) as f32 * slant).round() as isize;
            let x = px as isize - shift;
            if x < 0 || x as usize >= w {
                return 0.0;
            }
            let x = x as usize;
            let y = py;
            let in_top = (mask & 1 != 0) && y < thick && x >= gap && x + gap < w;
            let in_bot = (mask & 8 != 0) && y + thick >= h && x >= gap && x + gap < w;
            let in_mid = (mask & 64 != 0)
                && y.abs_diff(mid) * 2 < thick.max(1)
                && x >= gap
                && x + gap < w;
            let in_tl = (mask & 32 != 0) && x < thick && y >= gap && y + gap <= mid;
            let in_tr = (mask & 2 != 0) && x + thick >= w && y >= gap && y + gap <= mid;
            let in_bl = (mask & 16 != 0) && x < thick && y >= mid + gap && y + gap < h;
            let in_br = (mask & 4 != 0) && x + thick >= w && y >= mid + gap && y + gap < h;
            if in_top || in_bot || in_mid || in_tl || in_tr || in_bl || in_br {
                1.0
            } else {
                0.0
            }
        },
        !gapped && slant == 0.0 && thick == 1,
    );
}

fn render_dot_matrix_5x7(bank: &mut Vec<Entry>, ch: char, cols: [u8; 5]) {
    // 1. Crisp dot-matrix (2x2 dots on 3px pitch, 1px air gap)
    let (w, h) = (14usize, 20usize);
    push_bitmap(
        bank,
        ch,
        w,
        h,
        &|x, y| {
            let cx = x / 3;
            let cy = y / 3;
            if cx < 5 && cy < 7 && x % 3 < 2 && y % 3 < 2 && (cols[cx] & (1 << cy) != 0) {
                1.0
            } else {
                0.0
            }
        },
        false,
    );
    // 2. Vertically bridged dot-matrix (typical after vertical dot-closing or
    // CRT scanline bloom)
    push_bitmap(
        bank,
        ch,
        w,
        h,
        &|x, y| {
            let cx = x / 3;
            let cy = y / 3;
            if cx >= 5 || cy >= 7 || x % 3 >= 2 {
                return 0.0;
            }
            if cols[cx] & (1 << cy) != 0 {
                return 1.0;
            }
            if y % 3 == 2
                && cy + 1 < 7
                && (cols[cx] & (1 << cy) != 0)
                && (cols[cx] & (1 << (cy + 1)) != 0)
            {
                return 0.85;
            }
            0.0
        },
        false,
    );
}

fn bank() -> &'static [Entry] {
    static BANK: OnceLock<Vec<Entry>> = OnceLock::new();
    BANK.get_or_init(|| {
        let mut entries = Vec::with_capacity(900);

        // 1. Multi-style proportional vector typography (sans regular/bold/light/
        // italic, serif, and typographic alternates) for ASCII alphanumerics and
        // common timestamp/title punctuation.
        let allowed = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz/\\&!?+().,:'-";
        for tmpl in templates_for(Script::Latin) {
            if !allowed.contains(tmpl.ch) {
                continue;
            }
            let coarse_norm = coarse_from_grid(&tmpl.features.grid);
            let exact_aspect = (tmpl.features.log_aspect.exp() * 100.0).round() as usize;
            entries.push(Entry {
                ch: tmpl.ch,
                features: tmpl.features,
                coarse_norm,
                is_bitmap_family: false,
                bits_126: None,
                exact_aspect,
            });
        }

        // 2. Product bitmap faces (keeps 100% compatibility and exact scores on
        // existing slate/title/UI bitmap glyphs) plus dot-matrix CRT variants.
        let book = FontBook::new();
        let face = book.font("default").unwrap();
        for ch in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/\\&!?+()".chars() {
            let cols = crate::timecode_slate::glyph_of(ch);
            push_bitmap(
                &mut entries,
                ch,
                5,
                7,
                &|x, y| if cols[x] & (1 << y) != 0 { 1.0 } else { 0.0 },
                true,
            );
            if ch.is_ascii_alphanumeric() {
                render_dot_matrix_5x7(&mut entries, ch, cols);
            }
            let (rows, _) = disc_library::ui_font::glyph_6x9(ch);
            push_bitmap(
                &mut entries,
                ch,
                6,
                9,
                &|x, y| if rows[y] & (32 >> x) != 0 { 1.0 } else { 0.0 },
                true,
            );
            if let Some(glyph) = face.glyphs.get(&ch) {
                if let GlyphCoverage::Bitmap {
                    width,
                    height,
                    data,
                } = &glyph.coverage
                {
                    push_bitmap(
                        &mut entries,
                        ch,
                        *width as usize,
                        *height as usize,
                        &|x, y| if data[y * *width as usize + x] > 0.5 { 1.0 } else { 0.0 },
                        true,
                    );
                }
            }
        }
        for ch in 'a'..='z' {
            let (rows, _) = disc_library::ui_font::glyph_6x9(ch);
            push_bitmap(
                &mut entries,
                ch,
                6,
                9,
                &|x, y| if rows[y] & (32 >> x) != 0 { 1.0 } else { 0.0 },
                true,
            );
        }

        // 3. Seven-segment LED/LCD camcorder displays: straight, thick, gapped,
        // and oblique/slanted variants.
        for (d, mask) in [63u8, 6, 91, 79, 102, 109, 125, 7, 127, 111]
            .into_iter()
            .enumerate()
        {
            let digit = char::from(b'0' + d as u8);
            // Compact rectangular 7-segment (matches slate timecode & classic LED)
            render_seven_segment(&mut entries, digit, mask, 5, 7, 1, 0.0, false);
            render_seven_segment(&mut entries, digit, mask, 5, 9, 1, 0.0, false);
            // High-res gapped & thick straight 7-segment
            render_seven_segment(&mut entries, digit, mask, 12, 20, 2, 0.0, true);
            render_seven_segment(&mut entries, digit, mask, 14, 22, 3, 0.0, false);
            // Slanted (oblique ~11 deg) 7-segment camcorder/VCR LCD
            render_seven_segment(&mut entries, digit, mask, 12, 20, 2, 0.18, true);
            render_seven_segment(&mut entries, digit, mask, 12, 20, 3, 0.18, false);
        }
        // Alternate 7-segment '7' with top-left hook and '6'/'9' with tail bars
        render_seven_segment(&mut entries, '7', 39, 12, 20, 2, 0.0, false);
        render_seven_segment(&mut entries, '7', 39, 12, 20, 2, 0.18, true);
        render_seven_segment(&mut entries, '6', 124, 12, 20, 2, 0.0, false);
        render_seven_segment(&mut entries, '9', 103, 12, 20, 2, 0.0, false);

        // Condensed and bold slash variants so narrow condensed `/` is
        // separated cleanly from vertical `I` / `1`.
        for (sw, stroke) in [(8usize, 2.2f32), (10, 2.6), (12, 2.2)] {
            let sh = 24usize;
            push_bitmap(
                &mut entries,
                '/',
                sw,
                sh,
                &|x, y| {
                    let t = y as f32 / (sh - 1) as f32;
                    let cx = (sw as f32 - 1.5) * (1.0 - t) + 0.5;
                    let d = (x as f32 - cx).abs();
                    ((stroke - d) / 1.0).clamp(0.0, 1.0)
                },
                false,
            );
        }

        entries
    })
}

fn score_pair(obs: &FeatureDescriptor, tmpl: &FeatureDescriptor, aspect_scale: f32) -> f32 {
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
    let chamfer_sim = (-chamfer_dist * 6.0).exp().clamp(0.0, 1.0);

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

    // 5. Aspect ratio similarity (with optional line-level anamorphic scaling)
    let adj_log_aspect = obs.log_aspect - aspect_scale.ln();
    let raw_diff = (obs.log_aspect - tmpl.log_aspect).abs();
    let adj_diff = (adj_log_aspect - tmpl.log_aspect).abs();
    let best_aspect_diff = raw_diff.min(adj_diff);
    let aspect_sim = (1.0 - best_aspect_diff / 0.85).clamp(0.0, 1.0);

    // 6. Line-relative vertical geometry
    let vert_sim = if obs.has_line_metrics && tmpl.has_line_metrics {
        let err = (obs.rel_top - tmpl.rel_top).abs() + (obs.rel_bottom - tmpl.rel_bottom).abs();
        (1.0 - err / 0.72).clamp(0.0, 1.0)
    } else if obs.class == tmpl.class {
        1.0
    } else {
        0.55
    };

    // 7. Enclosed hole topology (soft penalty so slight blur filling a tiny hole
    // does not destroy an otherwise clear glyph)
    let hole_sim = if obs.holes == tmpl.holes {
        if obs.holes > 0 {
            (1.0 - 0.35 * (obs.hole_y - tmpl.hole_y).abs()).clamp(0.65, 1.0)
        } else {
            1.0
        }
    } else if obs.holes.abs_diff(tmpl.holes) == 1 {
        0.55
    } else {
        0.20
    };

    // 8. Connected-component similarity
    let comp_sim = if obs.components == tmpl.components {
        1.0
    } else if obs.components.abs_diff(tmpl.components) == 1 {
        0.65
    } else {
        0.35
    };

    // 9. Ink density sanity
    let density_sim = (1.0 - (obs.density - tmpl.density).abs() / 0.50).clamp(0.0, 1.0);

    (0.25 * ncc_sim
        + 0.25 * chamfer_sim
        + 0.16 * hog_sim
        + 0.08 * proj_sim
        + 0.08 * aspect_sim
        + 0.07 * vert_sim
        + 0.05 * hole_sim
        + 0.03 * comp_sim
        + 0.03 * density_sim)
        .clamp(0.0, 1.0)
}

/// Classify one segmented glyph bitmap (soft continuous coverage in `[0, 1]`)
/// and return ranked top-K unique character candidates (`0..=100`).
pub(super) fn classify(
    coverage: &[f32],
    w: usize,
    h: usize,
    rel_top: f32,
    rel_bottom: f32,
    aspect_scale: f32,
) -> GlyphCandidates {
    if w == 0 || h == 0 || coverage.len() != w * h {
        return GlyphCandidates::single('?', 0);
    }
    let class = if rel_bottom > 1.12 {
        HeightClass::Desc
    } else if rel_top < 0.22 {
        HeightClass::Cap
    } else {
        HeightClass::X
    };
    let obs = extract_features(coverage, w, h, class, Some((rel_top, rel_bottom)), None);
    let obs_coarse = coarse_from_grid(&obs.grid);
    let obs_bits = bits_9x14(coverage, w, h);
    let obs_aspect = 100 * w / h.max(1);
    let templates = bank();

    // Stage 1: fast coarse score on 8x8 normalized grid + aspect to prune
    // clearly incompatible templates before full 16x16 + Chamfer + HOG.
    let mut shortlist: Vec<(f32, usize)> = Vec::with_capacity(templates.len());
    let log_scale = aspect_scale.ln();
    for (idx, entry) in templates.iter().enumerate() {
        let mut c_ncc = 0f32;
        for i in 0..COARSE_LEN {
            c_ncc += obs_coarse[i] * entry.coarse_norm[i];
        }
        let a_diff = (obs.log_aspect - entry.features.log_aspect)
            .abs()
            .min((obs.log_aspect - log_scale - entry.features.log_aspect).abs());
        let a_sim = (1.0 - a_diff / 1.1).clamp(0.0, 1.0);
        let coarse = 0.78 * c_ncc.clamp(-0.2, 1.0) + 0.22 * a_sim;
        shortlist.push((coarse, idx));
    }
    let keep = 48usize.min(shortlist.len());
    shortlist.select_nth_unstable_by(keep.saturating_sub(1), |a, b| b.0.total_cmp(&a.0));
    shortlist.truncate(keep);

    // Stage 2: full multi-feature evaluation on the shortlisted candidates,
    // retaining the best score per unique character.
    let mut best_per_char: HashMap<char, f32> = HashMap::with_capacity(64);
    for &(_, idx) in &shortlist {
        let entry = &templates[idx];
        let mut score = score_pair(&obs, &entry.features, aspect_scale);
        // Preserve exact-match confidence for crisp product bitmap & 7-segment
        // templates (where 9x14 mismatch is 0..2 bits) without inflating wrong
        // shapes.
        if entry.is_bitmap_family {
            if let Some(tbits) = entry.bits_126 {
                let mismatch = (obs_bits ^ tbits).count_ones() as usize;
                let a_loss = entry.exact_aspect.abs_diff(obs_aspect) * 20
                    / entry.exact_aspect.max(obs_aspect).max(1);
                let exact_score =
                    100usize.saturating_sub((100 * mismatch + 63) / 126 + a_loss) as f32 / 100.0;
                if exact_score >= 0.92 && score >= 0.78 {
                    score = score.max(exact_score);
                }
            }
        }
        best_per_char
            .entry(entry.ch)
            .and_modify(|s| {
                if score > *s {
                    *s = score;
                }
            })
            .or_insert(score);
    }

    let mut ranked: Vec<Candidate> = best_per_char
        .into_iter()
        .map(|(ch, s)| Candidate {
            ch,
            score: (s * 100.0).round().clamp(0.0, 100.0) as usize,
        })
        .collect();
    ranked.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.ch.cmp(&b.ch)));
    let best = ranked.first().copied().unwrap_or(Candidate { ch: '?', score: 0 });
    let floor = best.score.saturating_sub(14).max(45);
    ranked.retain(|c| c.score >= floor);
    ranked.truncate(6);
    if ranked.is_empty() {
        ranked.push(best);
    }
    GlyphCandidates { best, top: ranked }
}
