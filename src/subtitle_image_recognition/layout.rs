//! Turning a subtitle bitmap into the lines, words and glyphs the recognizer
//! reads.
//!
//! A subtitle frame arrives as a grid of coverage values and colour indices.
//! The frame is segmented into text lines, connected glyph components (keeping
//! exact component pixel masks so kerned or italic neighbours never bleed into
//! adjacent glyphs), diacritic/dot merges, touching-glyph splits, words, and
//! typographic line metrics.

use std::collections::HashMap;

use super::font::HeightClass;

/// Ink threshold for binarizing anti-aliased subtitle bitmaps during layout.
const INK_THRESHOLD: f32 = 0.35;

/// A subtitle frame reduced to the coverage of its ink.
#[derive(Clone, Debug)]
pub struct Mask {
    /// The width of the frame, in pixels.
    pub width: usize,
    /// The height of the frame, in pixels.
    pub height: usize,
    /// The coverage of each pixel, row by row.
    pub coverage: Vec<f32>,
    /// The colour code of each pixel, row by row.
    pub codes: Vec<u8>,
}

impl Mask {
    /// The coverage of one pixel.
    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.coverage[y * self.width + x]
    }

    /// Whether a pixel carries ink.
    pub fn is_ink(&self, x: usize, y: usize) -> bool {
        self.at(x, y) > INK_THRESHOLD
    }

    /// The colour code of one pixel.
    pub fn code_at(&self, x: usize, y: usize) -> u8 {
        self.codes[y * self.width + x]
    }
}

/// The ink of a frame of colour indices, with the colour code of every pixel.
///
/// The colour the frame shows most of the time is the background; every other
/// colour is ink. When the frame carries a palette map, the colour codes are
/// read through it first, so that two codes that share one palette entry are
/// treated as the same colour.
pub fn ink_from_codes(
    codes: &[u8],
    width: usize,
    height: usize,
    palette_map: Option<&[u8; 4]>,
) -> (Vec<f32>, Vec<u8>) {
    let total = width * height;
    let mut mapped = vec![0u8; total];
    if width == 0 || height == 0 || codes.len() < total {
        return (vec![0f32; total], mapped);
    }
    let index_of = |code: u8| -> u8 {
        match palette_map {
            Some(map) => map[code as usize & 3],
            None => code,
        }
    };
    for pixel in 0..total {
        mapped[pixel] = index_of(codes[pixel]);
    }
    let mut counts = [0usize; 256];
    for code in &mapped {
        counts[*code as usize] += 1;
    }
    let mut background = 0usize;
    for (index, count) in counts.iter().enumerate() {
        if *count > counts[background] {
            background = index;
        }
    }
    let coverage = mapped
        .iter()
        .map(|code| if *code as usize == background { 0.0 } else { 1.0 })
        .collect();
    (coverage, mapped)
}

/// A frame of ink that already carries its own coverage.
pub fn mask_from_ink(ink: Vec<f32>, codes: Vec<u8>, width: usize, height: usize) -> Mask {
    Mask {
        width,
        height,
        coverage: ink,
        codes,
    }
}

/// One glyph cut out of a line.
#[derive(Clone, Debug)]
pub struct Glyph {
    /// The left column of the glyph, in the frame.
    pub left: usize,
    /// The top row of the glyph, in the frame.
    pub top: usize,
    /// The right column of the glyph, in the frame.
    pub right: usize,
    /// The bottom row of the glyph, in the frame.
    pub bottom: usize,
    /// The coverage of the glyph inside its own box.
    pub grid: Vec<f32>,
    /// The colour code of every pixel of the glyph.
    pub codes: Vec<u8>,
    /// The width of one stroke of the glyph, in pixels.
    pub stroke: f32,
    /// Number of connected ink components merged into this glyph.
    pub component_count: u8,
}

impl Glyph {
    /// The width of the glyph, in pixels.
    pub fn width(&self) -> usize {
        self.right.saturating_sub(self.left) + 1
    }

    /// The height of the glyph, in pixels.
    pub fn height(&self) -> usize {
        self.bottom.saturating_sub(self.top)
    }
}

/// One word on a line.
#[derive(Clone, Debug)]
pub struct Word {
    /// The glyphs of the word, from left to right.
    pub glyphs: Vec<Glyph>,
}

/// One line of text.
#[derive(Clone, Debug)]
pub struct Line {
    /// The top row of the line, in the frame.
    pub top: usize,
    /// The bottom row of the line, in the frame.
    pub bottom: usize,
    /// The words on the line, from left to right.
    pub words: Vec<Word>,
}

/// One connected ink component (or merged multi-part glyph such as `i`, `!`, `?`).
#[derive(Clone, Debug)]
struct Component {
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
    pixels: Vec<(usize, usize)>,
    piece_count: u8,
}

impl Component {
    fn width(&self) -> usize {
        self.right.saturating_sub(self.left) + 1
    }

    fn height(&self) -> usize {
        self.bottom.saturating_sub(self.top)
    }

    fn center_x(&self) -> f32 {
        (self.left as f32 + self.right as f32) * 0.5
    }
}

/// The rows of the frame that carry ink, grouped into text lines.
fn line_bands(mask: &Mask) -> Vec<(usize, usize)> {
    let mut rows = vec![0usize; mask.height];
    for y in 0..mask.height {
        for x in 0..mask.width {
            if mask.is_ink(x, y) {
                rows[y] += 1;
            }
        }
    }
    let mut bands: Vec<(usize, usize)> = Vec::new();
    let mut start = None;
    for (y, count) in rows.iter().enumerate() {
        if *count > 0 {
            if start.is_none() {
                start = Some(y);
            }
        } else if let Some(begin) = start.take() {
            bands.push((begin, y));
        }
    }
    if let Some(begin) = start {
        bands.push((begin, mask.height));
    }

    // Merge small diacritic/dot/punctuation bands into adjacent full text lines,
    // without merging two full-height lines separated by normal line spacing.
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for band in bands {
        let h = band.1 - band.0;
        let should_merge = match merged.last() {
            Some(last) => {
                let last_h = last.1 - last.0;
                let gap = band.0.saturating_sub(last.1);
                let taller = last_h.max(h);
                let shorter = last_h.min(h);
                let max_diacritic_gap = (taller / 3).max(2);
                shorter.saturating_mul(100) <= taller.saturating_mul(42)
                    && gap <= max_diacritic_gap
            }
            None => false,
        };
        if should_merge {
            if let Some(last) = merged.last_mut() {
                last.1 = band.1;
            }
        } else {
            merged.push(band);
        }
    }
    merged
}

/// Extract 8-connected ink components inside one horizontal band of rows,
/// retaining exact pixel coordinates per component.
fn components(mask: &Mask, top: usize, bottom: usize) -> Vec<Component> {
    let mut seen = vec![false; mask.width * mask.height];
    let mut found = Vec::new();
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for y in top..bottom {
        for x in 0..mask.width {
            if seen[y * mask.width + x] || !mask.is_ink(x, y) {
                continue;
            }
            let mut left = x;
            let mut right = x;
            let mut high = y;
            let mut low = y;
            let mut pixels = Vec::new();
            stack.push((x, y));
            seen[y * mask.width + x] = true;
            while let Some((cx, cy)) = stack.pop() {
                left = left.min(cx);
                right = right.max(cx);
                high = high.min(cy);
                low = low.max(cy);
                pixels.push((cx, cy));
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let nx = cx as i32 + dx;
                        let ny = cy as i32 + dy;
                        if nx < 0
                            || ny < 0
                            || nx as usize >= mask.width
                            || ny as usize >= mask.height
                        {
                            continue;
                        }
                        let (nx, ny) = (nx as usize, ny as usize);
                        if ny < top
                            || ny >= bottom
                            || seen[ny * mask.width + nx]
                            || !mask.is_ink(nx, ny)
                        {
                            continue;
                        }
                        seen[ny * mask.width + nx] = true;
                        stack.push((nx, ny));
                    }
                }
            }
            found.push(Component {
                left,
                top: high,
                right,
                bottom: low + 1,
                pixels,
                piece_count: 1,
            });
        }
    }
    found.sort_by_key(|c| (c.left, c.top));
    found
}

/// Join vertically stacked pieces of one glyph (such as `i`, `j`, `!`, `?`,
/// `:`, `;`, `=`, and accented characters like `é`, `ö`).
fn merge_pieces(pieces: Vec<Component>, line_height: usize) -> Vec<Component> {
    let mut merged: Vec<Component> = Vec::new();
    let max_vgap = (line_height / 2).max(2);
    let max_center_dx = (line_height as f32 * 0.24).max(2.0);
    for piece in pieces {
        let mut target_idx = None;
        for (idx, held) in merged.iter().enumerate() {
            // Two pieces of one glyph must be vertically stacked (not overlapping
            // across most of their vertical span like two side-by-side letters).
            let v_overlap = held.bottom.min(piece.bottom).saturating_sub(held.top.max(piece.top));
            let min_h = held.height().min(piece.height()).max(1);
            if v_overlap * 100 > min_h * 25 {
                continue;
            }
            let v_gap = if held.bottom <= piece.top {
                piece.top - held.bottom
            } else if piece.bottom <= held.top {
                held.top - piece.bottom
            } else {
                0
            };
            if v_gap > max_vgap {
                continue;
            }
            let h_overlap = if held.left.max(piece.left) <= held.right.min(piece.right) {
                held.right.min(piece.right) - held.left.max(piece.left) + 1
            } else {
                0
            };
            let narrower = held.width().min(piece.width()).max(1);
            let center_dx = (held.center_x() - piece.center_x()).abs();
            let combined_w = held.right.max(piece.right) - held.left.min(piece.left) + 1;
            let small_mark = held.height().min(piece.height()) * 100 <= line_height.max(1) * 45;

            let overlaps_well = h_overlap * 100 >= narrower * 45;
            let slanted_dot_match =
                small_mark && center_dx <= max_center_dx && combined_w <= (line_height * 4 / 5).max(4);

            if overlaps_well || slanted_dot_match {
                target_idx = Some(idx);
                break;
            }
        }
        if let Some(idx) = target_idx {
            let held = &mut merged[idx];
            held.left = held.left.min(piece.left);
            held.top = held.top.min(piece.top);
            held.right = held.right.max(piece.right);
            held.bottom = held.bottom.max(piece.bottom);
            held.pixels.extend(piece.pixels);
            held.piece_count = held.piece_count.saturating_add(piece.piece_count).min(4);
        } else {
            merged.push(piece);
        }
    }
    merged.sort_by_key(|c| (c.left, c.top));
    merged
}

/// If a wide multi-color component represents outlined letters whose outlines
/// fused together, strip the outline color and re-segment the interior fill.
fn try_split_outlined_component(mask: &Mask, comp: &Component) -> Option<Vec<Component>> {
    let mut code_counts: HashMap<u8, usize> = HashMap::new();
    let mut border_counts: HashMap<u8, usize> = HashMap::new();
    let mut total = 0usize;
    for &(x, y) in &comp.pixels {
        let code = mask.code_at(x, y);
        *code_counts.entry(code).or_insert(0) += 1;
        total += 1;
        let touches_bg = (x == 0 || !mask.is_ink(x - 1, y))
            || (x + 1 >= mask.width || !mask.is_ink(x + 1, y))
            || (y == 0 || !mask.is_ink(x, y - 1))
            || (y + 1 >= mask.height || !mask.is_ink(x, y + 1));
        if touches_bg {
            *border_counts.entry(code).or_insert(0) += 1;
        }
    }
    if code_counts.len() < 2 || total < 16 {
        return None;
    }
    // The outline colour has the highest ratio of background-touching pixels.
    let mut outline_code = None;
    let mut best_ratio = 0.0f32;
    for (&code, &cnt) in &code_counts {
        let b = *border_counts.get(&code).unwrap_or(&0);
        let ratio = b as f32 / cnt.max(1) as f32;
        if ratio > best_ratio {
            best_ratio = ratio;
            outline_code = Some(code);
        }
    }
    let outline = outline_code?;
    // Only strip if the remaining interior ink is a meaningful fraction (>= 20%)
    // and the outline genuinely sits on the exterior (>= 55% border-touching).
    let remaining = total.saturating_sub(*code_counts.get(&outline).unwrap_or(&0));
    if best_ratio < 0.55 || remaining * 100 < total * 20 {
        return None;
    }

    let w = comp.width();
    let h = comp.height();
    let mut local_cov = vec![0f32; w * h];
    let mut local_codes = vec![0u8; w * h];
    for &(x, y) in &comp.pixels {
        let code = mask.code_at(x, y);
        if code != outline {
            let lx = x - comp.left;
            let ly = y - comp.top;
            local_cov[ly * w + lx] = mask.at(x, y);
            local_codes[ly * w + lx] = code;
        }
    }
    let sub_mask = Mask {
        width: w,
        height: h,
        coverage: local_cov,
        codes: local_codes,
    };
    let mut sub = components(&sub_mask, 0, h);
    if sub.len() < 2 {
        return None;
    }
    for c in &mut sub {
        c.left += comp.left;
        c.right += comp.left;
        c.top += comp.top;
        c.bottom += comp.top;
        for (px, py) in &mut c.pixels {
            *px += comp.left;
            *py += comp.top;
        }
    }
    Some(sub)
}

/// Split an overly wide touching-glyph component at a deep vertical projection valley.
fn split_touching_component(
    mask: &Mask,
    comp: Component,
    cap_height: usize,
    depth: usize,
) -> Vec<Component> {
    if depth >= 4 || comp.width() <= ((cap_height as f32 * 1.28).ceil() as usize).max(6) {
        return vec![comp];
    }
    // First attempt outline separation for multi-color VobSub blobs.
    if let Some(split) = try_split_outlined_component(mask, &comp) {
        let mut out = Vec::new();
        for c in split {
            out.extend(split_touching_component(mask, c, cap_height, depth + 1));
        }
        return out;
    }
    let w = comp.width();
    let h = comp.height().max(1);
    let mut col_counts = vec![0usize; w];
    for &(x, _y) in &comp.pixels {
        col_counts[x - comp.left] += 1;
    }
    let min_col = (w * 20) / 100;
    let max_col = (w * 80) / 100;
    if min_col >= max_col {
        return vec![comp];
    }
    let mut best_x = None;
    let mut best_count = usize::MAX;
    let valley_limit = (h / 9).max(1);
    for col in min_col..max_col {
        if col_counts[col] <= valley_limit && col_counts[col] < best_count {
            best_count = col_counts[col];
            best_x = Some(col);
        }
    }
    let Some(split_col) = best_x else {
        return vec![comp];
    };
    let split_abs_x = comp.left + split_col;
    let mut left_px = Vec::new();
    let mut right_px = Vec::new();
    for &(x, y) in &comp.pixels {
        if x < split_abs_x {
            left_px.push((x, y));
        } else if x > split_abs_x {
            right_px.push((x, y));
        }
    }
    let make_comp = |pixels: Vec<(usize, usize)>| -> Option<Component> {
        if pixels.is_empty() {
            return None;
        }
        let mut l = usize::MAX;
        let mut r = 0usize;
        let mut t = usize::MAX;
        let mut b = 0usize;
        for &(x, y) in &pixels {
            l = l.min(x);
            r = r.max(x);
            t = t.min(y);
            b = b.max(y);
        }
        Some(Component {
            left: l,
            top: t,
            right: r,
            bottom: b + 1,
            pixels,
            piece_count: 1,
        })
    };
    let (Some(lc), Some(rc)) = (make_comp(left_px), make_comp(right_px)) else {
        return vec![comp];
    };
    let min_part_w = (cap_height / 6).max(2);
    if lc.width() < min_part_w || rc.width() < min_part_w {
        return vec![comp];
    }
    let mut out = split_touching_component(mask, lc, cap_height, depth + 1);
    out.extend(split_touching_component(mask, rc, cap_height, depth + 1));
    out
}

/// Extract the coverage grid and colour codes for one component using its exact
/// pixel ownership mask so neighbouring kerned/italic letters never bleed in.
fn glyph_grid(
    mask: &Mask,
    comp: &Component,
    owner: &[i32],
    comp_id: i32,
) -> (Vec<f32>, Vec<u8>, usize, usize) {
    let width = comp.width();
    let height = comp.height();
    let mut grid = vec![0f32; width * height];
    let mut codes = vec![0u8; width * height];
    for &(x, y) in &comp.pixels {
        let lx = x - comp.left;
        let ly = y - comp.top;
        grid[ly * width + lx] = mask.at(x, y);
        codes[ly * width + lx] = mask.code_at(x, y);
        // Include immediate unowned anti-aliased edge pixels around this component.
        for (dx, dy) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
            let nx = x as i32 + dx;
            let ny = y as i32 + dy;
            if nx < comp.left as i32
                || nx > comp.right as i32
                || ny < comp.top as i32
                || ny >= comp.bottom as i32
            {
                continue;
            }
            let (nx, ny) = (nx as usize, ny as usize);
            let idx = ny * mask.width + nx;
            if owner[idx] == -1 || owner[idx] == comp_id {
                let cov = mask.at(nx, ny);
                if cov > 0.05 && cov <= INK_THRESHOLD {
                    let nlx = nx - comp.left;
                    let nly = ny - comp.top;
                    if grid[nly * width + nlx] == 0.0 {
                        grid[nly * width + nlx] = cov;
                        codes[nly * width + nlx] = mask.code_at(nx, ny);
                    }
                }
            }
        }
    }
    (grid, codes, width, height)
}

/// The width of one stroke of a glyph, from the median length of its ink runs.
fn stroke_width(grid: &[f32], width: usize, height: usize) -> f32 {
    let mut lengths: Vec<usize> = Vec::new();
    for y in 0..height {
        let mut run = 0usize;
        for x in 0..=width {
            let ink = x < width && grid[y * width + x] > INK_THRESHOLD;
            if ink {
                run += 1;
            } else if run > 0 {
                lengths.push(run);
                run = 0;
            }
        }
    }
    if lengths.is_empty() {
        return 1.0;
    }
    lengths.sort_unstable();
    lengths[lengths.len() / 2] as f32
}

/// Mode-based baseline from glyph bottom coordinates, ignoring raised
/// punctuation (apostrophes, quotes, hyphens) sitting in the top half of a line.
fn baseline_from_bounds(bounds: &[(usize, usize)], line_top: usize, line_bottom: usize) -> usize {
    if bounds.is_empty() {
        return line_bottom;
    }
    let mid_y = line_top + (line_bottom.saturating_sub(line_top)) * 45 / 100;
    let mut bottoms: Vec<usize> = bounds
        .iter()
        .filter(|&&(_t, b)| b > mid_y)
        .map(|&(_t, b)| b)
        .collect();
    if bottoms.is_empty() {
        bottoms = bounds.iter().map(|&(_t, b)| b).collect();
    }
    bottoms.sort_unstable();
    let tol = ((line_bottom.saturating_sub(line_top)) / 14).max(1);
    let mut best = bottoms[0];
    let mut best_count = 0usize;
    for &candidate in &bottoms {
        let count = bottoms
            .iter()
            .filter(|&&b| b.abs_diff(candidate) <= tol)
            .count();
        if count > best_count || (count == best_count && candidate < best) {
            best_count = count;
            best = candidate;
        }
    }
    best
}

/// Compute adaptive word-gap threshold from horizontal inter-glyph gaps.
fn adaptive_space_gap(gaps: &[usize], cap_height: usize) -> usize {
    let default_gap = ((cap_height as f32) * 0.30).round() as usize;
    if gaps.len() < 3 {
        return default_gap.max(1);
    }
    let mut sorted = gaps.to_vec();
    sorted.sort_unstable();
    let min_word_gap = ((cap_height as f32) * 0.22).round() as usize;
    let max_word_gap = ((cap_height as f32) * 0.48).round() as usize;

    // Look for a clear gap cluster separation between letter spacing and word spacing.
    let mut best_jump = 0usize;
    let mut best_thresh = None;
    for pair in sorted.windows(2) {
        let lo = pair[0];
        let hi = pair[1];
        if hi >= min_word_gap && hi >= lo.saturating_mul(2).max(lo + 2) {
            let jump = hi - lo;
            if jump > best_jump {
                best_jump = jump;
                best_thresh = Some((lo + hi + 1) / 2);
            }
        }
    }
    if let Some(thresh) = best_thresh {
        return thresh.clamp(min_word_gap.max(1), max_word_gap.max(1));
    }
    let letter_gap = sorted[sorted.len() / 5];
    default_gap.max(letter_gap + 1).max(1)
}

/// Cut a frame into its lines, words and glyphs.
///
/// A gap that is wider than `space_gap` starts a new word. A gap of zero lets
/// the line measure the gap itself, which is the way a subtitle of any size is
/// cut into words.
pub fn segment(mask: &Mask, space_gap: usize) -> Vec<Line> {
    let mut lines = Vec::new();
    for (top, bottom) in line_bands(mask) {
        let raw_pieces = components(mask, top, bottom);
        let line_height = bottom.saturating_sub(top).max(1);
        let mut comps = merge_pieces(raw_pieces, line_height);
        if comps.is_empty() {
            continue;
        }
        let bounds: Vec<(usize, usize)> = comps.iter().map(|c| (c.top, c.bottom)).collect();
        let baseline = baseline_from_bounds(&bounds, top, bottom);
        let cap_height = comps
            .iter()
            .filter(|c| c.bottom.abs_diff(baseline) <= (line_height / 10).max(1))
            .map(Component::height)
            .max()
            .unwrap_or(line_height)
            .max(1);

        // Separate any multi-color components whose exterior outlines fused
        // adjacent letters (e.g. outlined `rn`, `fi`, `li`), plus split overly
        // wide touching components, then re-merge any vertically stacked dots.
        let mut split_all = Vec::with_capacity(comps.len());
        let mut changed = false;
        for c in comps {
            if let Some(outlined_parts) = try_split_outlined_component(mask, &c) {
                changed = true;
                for part in outlined_parts {
                    split_all.extend(split_touching_component(mask, part, cap_height, 0));
                }
            } else if c.width() > ((cap_height as f32 * 1.28).ceil() as usize).max(6) {
                let parts = split_touching_component(mask, c, cap_height, 0);
                if parts.len() > 1 {
                    changed = true;
                }
                split_all.extend(parts);
            } else {
                split_all.push(c);
            }
        }
        comps = if changed {
            merge_pieces(split_all, line_height)
        } else {
            split_all
        };

        // Build per-pixel component ownership map for bleed-free glyph extraction.
        let mut owner = vec![-1i32; mask.width * mask.height];
        for (idx, comp) in comps.iter().enumerate() {
            let id = idx as i32;
            for &(x, y) in &comp.pixels {
                owner[y * mask.width + x] = id;
            }
        }

        let gaps: Vec<usize> = comps
            .windows(2)
            .map(|pair| pair[1].left.saturating_sub(pair[0].right + 1))
            .collect();
        let gap_threshold = if space_gap > 0 {
            space_gap
        } else {
            adaptive_space_gap(&gaps, cap_height)
        };

        let mut words: Vec<Word> = Vec::new();
        let mut current: Vec<Glyph> = Vec::new();
        let mut current_right = 0usize;
        for (idx, comp) in comps.iter().enumerate() {
            let (grid, codes, width, height) = glyph_grid(mask, comp, &owner, idx as i32);
            let glyph = Glyph {
                left: comp.left,
                top: comp.top,
                right: comp.right,
                bottom: comp.bottom,
                stroke: stroke_width(&grid, width, height),
                grid,
                codes,
                component_count: comp.piece_count,
            };
            if current.is_empty() {
                current_right = comp.right;
                current.push(glyph);
                continue;
            }
            let gap = comp.left.saturating_sub(current_right + 1);
            if gap >= gap_threshold {
                words.push(Word {
                    glyphs: std::mem::take(&mut current),
                });
            }
            current_right = current_right.max(comp.right);
            current.push(glyph);
        }
        if !current.is_empty() {
            words.push(Word { glyphs: current });
        }
        if words.is_empty() {
            continue;
        }
        lines.push(Line { top, bottom, words });
    }
    lines
}

/// The solid part of a glyph.
///
/// A subtitle letter often carries an outline drawn around it. Even on thin
/// letters such as `i`, `l`, or `1` where the outline perimeter has more
/// pixels than the interior fill, the outline sits on the exterior boundary
/// touching background pixels while the interior fill is enclosed by it.
pub fn glyph_fill(glyph: &Glyph) -> Glyph {
    let w = glyph.width();
    let h = glyph.height();
    let mut counts: HashMap<u8, usize> = HashMap::new();
    let mut border_counts: HashMap<u8, usize> = HashMap::new();
    let mut ink = 0usize;
    for y in 0..h {
        for x in 0..w {
            let index = y * w + x;
            if glyph.grid[index] > INK_THRESHOLD {
                let code = glyph.codes[index];
                *counts.entry(code).or_insert(0) += 1;
                ink += 1;
                let touches_bg = x == 0
                    || x + 1 >= w
                    || y == 0
                    || y + 1 >= h
                    || glyph.grid[y * w + (x - 1)] <= INK_THRESHOLD
                    || glyph.grid[y * w + (x + 1)] <= INK_THRESHOLD
                    || glyph.grid[(y - 1) * w + x] <= INK_THRESHOLD
                    || glyph.grid[(y + 1) * w + x] <= INK_THRESHOLD;
                if touches_bg {
                    *border_counts.entry(code).or_insert(0) += 1;
                }
            }
        }
    }
    if ink == 0 || counts.len() < 2 {
        return glyph.clone();
    }

    // Identify the most exterior (background-touching) colour vs. the most
    // interior (enclosed) colour.
    let mut most_exterior: Option<(u8, f32)> = None;
    let mut most_interior: Option<(u8, f32)> = None;
    for (&code, &count) in &counts {
        let ratio = *border_counts.get(&code).unwrap_or(&0) as f32 / count.max(1) as f32;
        if most_exterior.map_or(true, |(_, r)| ratio > r) {
            most_exterior = Some((code, ratio));
        }
        if most_interior.map_or(true, |(_, r)| ratio < r) {
            most_interior = Some((code, ratio));
        }
    }

    let mut grid = glyph.grid.clone();
    let mut stripped = false;
    if let (Some((ext_code, ext_ratio)), Some((_int_code, int_ratio))) =
        (most_exterior, most_interior)
    {
        let remaining = ink.saturating_sub(*counts.get(&ext_code).unwrap_or(&0));
        if ext_ratio >= 0.55 && ext_ratio - int_ratio >= 0.25 && remaining * 100 >= ink * 15 {
            for index in 0..grid.len() {
                if grid[index] > INK_THRESHOLD && glyph.codes[index] == ext_code {
                    grid[index] = 0.0;
                }
            }
            stripped = true;
        }
    }
    if !stripped {
        let mut best = (0u8, 0usize);
        for (code, count) in &counts {
            if *count > best.1 || (*count == best.1 && *code < best.0) {
                best = (*code, *count);
            }
        }
        if best.1 * 100 < ink * 50 {
            return glyph.clone();
        }
        for index in 0..grid.len() {
            if grid[index] > INK_THRESHOLD && glyph.codes[index] != best.0 {
                grid[index] = 0.0;
            }
        }
    }

    // Crop tightly if outline removal shrank the glyph box.
    let mut min_x = w;
    let mut max_x = 0usize;
    let mut min_y = h;
    let mut max_y = 0usize;
    for y in 0..h {
        for x in 0..w {
            if grid[y * w + x] > INK_THRESHOLD {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    if min_x > max_x || min_y > max_y {
        return glyph.clone();
    }
    let nw = max_x - min_x + 1;
    let nh = max_y - min_y + 1;
    let mut cropped_grid = vec![0f32; nw * nh];
    let mut cropped_codes = vec![0u8; nw * nh];
    for y in 0..nh {
        for x in 0..nw {
            let src = (min_y + y) * w + (min_x + x);
            cropped_grid[y * nw + x] = grid[src];
            cropped_codes[y * nw + x] = glyph.codes[src];
        }
    }
    Glyph {
        left: glyph.left + min_x,
        top: glyph.top + min_y,
        right: glyph.left + max_x,
        bottom: glyph.top + max_y + 1,
        stroke: stroke_width(&cropped_grid, nw, nh),
        grid: cropped_grid,
        codes: cropped_codes,
        component_count: glyph.component_count,
    }
}

/// The height a glyph of a line reaches, from the line's own metrics.
pub fn classify(glyph: &Glyph, cap_height: usize, x_height: usize, baseline: usize) -> HeightClass {
    let desc_tol = (cap_height / 7).max(1);
    if glyph.bottom > baseline + desc_tol {
        return HeightClass::Desc;
    }
    let height = glyph.bottom.saturating_sub(glyph.top);
    let to_cap = height.abs_diff(cap_height);
    let to_x = height.abs_diff(x_height);
    if to_cap <= to_x {
        HeightClass::Cap
    } else {
        HeightClass::X
    }
}

/// Normalized vertical bounds `(rel_top, rel_bottom)` of a glyph relative to
/// `cap_top = baseline - cap_height` (`0.0`) and `baseline` (`1.0`).
pub fn glyph_line_vertical(glyph: &Glyph, cap_height: usize, baseline: usize) -> (f32, f32) {
    let cap = cap_height.max(1) as f32;
    let cap_top = baseline as f32 - cap;
    let rel_top = (glyph.top as f32 - cap_top) / cap;
    let rel_bottom = (glyph.bottom as f32 - cap_top) / cap;
    (rel_top, rel_bottom)
}

/// The cap height, x-height, and baseline of a line, from the glyphs it holds.
pub fn line_metrics(line: &Line) -> (usize, usize, usize) {
    let bounds: Vec<(usize, usize)> = line
        .words
        .iter()
        .flat_map(|word| word.glyphs.iter())
        .map(|glyph| (glyph.top, glyph.bottom))
        .collect();
    let baseline = baseline_from_bounds(&bounds, line.top, line.bottom);
    let line_h = line.bottom.saturating_sub(line.top).max(1);
    let base_tol = (line_h / 10).max(1);
    let heights: Vec<usize> = line
        .words
        .iter()
        .flat_map(|word| word.glyphs.iter())
        .filter(|glyph| glyph.bottom.abs_diff(baseline) <= base_tol)
        .map(|glyph| glyph.bottom.saturating_sub(glyph.top))
        .filter(|&h| h * 100 >= line_h * 35)
        .collect();
    let cap_height = heights.iter().copied().max().unwrap_or(line_h).max(1);
    let mut sorted = heights;
    sorted.sort_unstable();
    let median = sorted.get(sorted.len() / 2).copied().unwrap_or(cap_height);
    let x_height = if median * 100 >= cap_height * 88 {
        ((cap_height as f32) * 0.70).round() as usize
    } else {
        median
    };
    (cap_height, x_height.max(1), baseline)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(rows: &[&str], ink: char) -> Mask {
        let height = rows.len();
        let width = rows[0].chars().count();
        let mut coverage = vec![0f32; width * height];
        let mut codes = vec![0u8; width * height];
        for (y, row) in rows.iter().enumerate() {
            for (x, cell) in row.chars().enumerate() {
                if cell == ink {
                    coverage[y * width + x] = 1.0;
                    codes[y * width + x] = 1;
                }
            }
        }
        Mask {
            width,
            height,
            coverage,
            codes,
        }
    }

    fn coloured_frame(rows: &[&str]) -> Mask {
        let height = rows.len();
        let width = rows[0].chars().count();
        let mut coverage = vec![0f32; width * height];
        let mut codes = vec![0u8; width * height];
        for (y, row) in rows.iter().enumerate() {
            for (x, cell) in row.chars().enumerate() {
                if cell == '.' {
                    continue;
                }
                coverage[y * width + x] = 1.0;
                codes[y * width + x] = cell.to_digit(10).unwrap_or(1) as u8;
            }
        }
        Mask {
            width,
            height,
            coverage,
            codes,
        }
    }

    #[test]
    fn the_colour_the_frame_shows_most_is_the_background() {
        let codes = vec![0u8, 0, 0, 0, 1, 1, 0, 0];
        let (ink, _) = ink_from_codes(&codes, 4, 2, None);
        assert_eq!(ink.iter().filter(|v| **v > 0.5).count(), 2);
    }

    #[test]
    fn a_palette_map_joins_two_codes_that_share_one_entry() {
        let codes = vec![0u8, 1, 1, 1];
        let map = [0u8, 0, 1, 2];
        let (ink, mapped) = ink_from_codes(&codes, 4, 1, Some(&map));
        assert_eq!(mapped[0], mapped[1], "the two codes should read as one colour");
        assert_eq!(
            ink.iter().filter(|v| **v > 0.5).count(),
            0,
            "a frame of one colour holds no ink"
        );
        let (ink, _) = ink_from_codes(&codes, 4, 1, None);
        assert_eq!(ink.iter().filter(|v| **v > 0.5).count(), 1);
    }

    #[test]
    fn one_line_of_ink_becomes_one_line() {
        let mask = frame(&["....", "..#.", "..#.", "...."], '#');
        let lines = segment(&mask, 0);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].words.len(), 1);
        assert_eq!(lines[0].words[0].glyphs.len(), 1);
    }

    #[test]
    fn a_wide_gap_makes_two_words() {
        let mask = frame(&["##.##", "##.##"], '#');
        let lines = segment(&mask, 0);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].words.len(), 2);
    }

    #[test]
    fn two_bands_make_two_lines() {
        let mask = frame(&["##", "##", "..", "##", "##"], '#');
        let lines = segment(&mask, 0);
        assert_eq!(lines.len(), 2);
    }

    #[test]
    fn the_dot_of_an_i_joins_its_stem() {
        let mask = frame(&["..#.", "..#.", "..#.", "..#."], '#');
        let lines = segment(&mask, 0);
        assert_eq!(lines[0].words[0].glyphs.len(), 1);
    }

    #[test]
    fn a_dot_standing_apart_from_its_stem_is_one_letter() {
        let mask = frame(&["..#.", "....", "..#.", "..#.", "..#."], '#');
        let lines = segment(&mask, 0);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].words[0].glyphs.len(), 1);
        assert_eq!(lines[0].words[0].glyphs[0].component_count, 2);
    }

    #[test]
    fn a_dot_standing_apart_at_large_x_offset_still_merges() {
        let mask = frame(
            &[
                "........................##..",
                "........................##..",
                "............................",
                "........................##..",
                "........................##..",
                "........................##..",
                "........................##..",
                "........................##..",
            ],
            '#',
        );
        let lines = segment(&mask, 0);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].words[0].glyphs.len(), 1);
        assert_eq!(lines[0].words[0].glyphs[0].component_count, 2);
    }

    #[test]
    fn two_letters_standing_apart_stay_two_letters() {
        let mask = frame(&["..#...#", "..#...#", "..#...#", "..#...#"], '#');
        let lines = segment(&mask, 0);
        assert_eq!(lines.len(), 1);
        let glyphs: usize = lines[0].words.iter().map(|word| word.glyphs.len()).sum();
        assert_eq!(glyphs, 2);
    }

    #[test]
    fn an_apostrophe_does_not_corrupt_the_line_baseline() {
        let mask = frame(
            &[
                "##..##..#..##..##",
                "##..##..#..##..##",
                "######.....######",
                "##..##.....##..##",
                "##..##.....##..##",
                "##..##.....##..##",
            ],
            '#',
        );
        let lines = segment(&mask, 0);
        assert_eq!(lines.len(), 1);
        let (cap_h, _x_h, baseline) = line_metrics(&lines[0]);
        assert_eq!(baseline, 6);
        assert_eq!(cap_h, 6);
    }

    #[test]
    fn the_outline_around_a_letter_is_dropped() {
        let mask = coloured_frame(&[
            ".1111111.",
            "112222221",
            "112222221",
            "112222221",
            "112222221",
            "112222221",
            "112222221",
            "112222221",
            ".1111111.",
        ]);
        let lines = segment(&mask, 0);
        let glyph = lines[0].words[0].glyphs[0].clone();
        let filled = glyph_fill(&glyph);
        let ink = |g: &Glyph| g.grid.iter().filter(|v| **v > 0.5).count();
        assert!(ink(&filled) < ink(&glyph));
    }
}
