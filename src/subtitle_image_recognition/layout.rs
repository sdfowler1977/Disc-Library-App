//! Turning a subtitle bitmap into the lines, words and glyphs the recognizer
//! reads.
//!
//! A subtitle frame arrives as a grid of colour indices. The colour the frame
//! shows most of the time is the background, and every other colour is ink.
//! The ink is then cut into the lines of text, the words on each line, and
//! the glyphs inside each word.

use std::collections::HashMap;

use super::font::HeightClass;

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
        self.at(x, y) > 0.5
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

/// The rows of the frame that carry ink, grouped into lines.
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
    // A mark that sits just above a letter, such as an accent or a quote, is
    // part of the line it belongs to. A band that is as tall as the line
    // below it is a line of its own.
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for band in bands {
        match merged.last_mut() {
            Some(last)
                if band.0 - last.1 <= 1
                    && (last.1 - last.0).saturating_mul(2) <= band.1 - band.0 =>
            {
                last.1 = band.1
            }
            _ => merged.push(band),
        }
    }
    merged
}

/// The connected groups of ink inside one band of rows.
fn components(mask: &Mask, top: usize, bottom: usize) -> Vec<(usize, usize, usize, usize)> {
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
            stack.push((x, y));
            seen[y * mask.width + x] = true;
            while let Some((cx, cy)) = stack.pop() {
                left = left.min(cx);
                right = right.max(cx);
                high = high.min(cy);
                low = low.max(cy);
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let nx = cx as i32 + dx;
                        let ny = cy as i32 + dy;
                        if nx < 0 || ny < 0 || nx as usize >= mask.width || ny as usize >= mask.height {
                            continue;
                        }
                        let (nx, ny) = (nx as usize, ny as usize);
                        if ny < top || ny >= bottom || seen[ny * mask.width + nx] || !mask.is_ink(nx, ny) {
                            continue;
                        }
                        seen[ny * mask.width + nx] = true;
                        stack.push((nx, ny));
                    }
                }
            }
            found.push((left, high, right, low + 1));
        }
    }
    found.sort_by_key(|box_| (box_.0, box_.1));
    found
}

/// Join the pieces of one letter that stand apart, such as the dot of an `i`.
///
/// Two pieces belong to one letter when they stand in the same columns and
/// are not far apart from each other.
fn merge_pieces(pieces: &[(usize, usize, usize, usize)], line_height: usize) -> Vec<(usize, usize, usize, usize)> {
    let mut merged: Vec<(usize, usize, usize, usize)> = Vec::new();
    for piece in pieces {
        let mut placed = false;
        for held in merged.iter_mut() {
            let shared = held.0.max(piece.0) <= held.2.min(piece.2);
            let overlap = if shared {
                held.2.min(piece.2) - held.0.max(piece.0) + 1
            } else {
                0
            };
            let narrower = (held.2 - held.0)
                .min(piece.2 - piece.0)
                .saturating_add(1)
                .max(1);
            let gap = if held.3 <= piece.0 {
                piece.0 - held.3
            } else if piece.3 <= held.0 {
                held.0 - piece.3
            } else {
                0
            };
            if overlap * 100 >= narrower * 60 && gap <= line_height / 3 {
                held.0 = held.0.min(piece.0);
                held.1 = held.1.min(piece.1);
                held.2 = held.2.max(piece.2);
                held.3 = held.3.max(piece.3);
                placed = true;
                break;
            }
        }
        if !placed {
            merged.push(*piece);
        }
    }
    merged.sort_by_key(|box_| (box_.0, box_.1));
    merged
}

/// The coverage of one glyph inside its own box.
///
/// The right column of the box is the last column of the glyph, so the box
/// holds one column more than the distance between its two sides.
fn glyph_grid(mask: &Mask, box_: (usize, usize, usize, usize)) -> (Vec<f32>, Vec<u8>, usize, usize) {
    let (left, top, right, bottom) = box_;
    let width = right - left + 1;
    let height = bottom - top;
    let mut grid = vec![0f32; width * height];
    let mut codes = vec![0u8; width * height];
    for y in top..bottom {
        for x in left..=right {
            grid[(y - top) * width + (x - left)] = mask.at(x, y);
            codes[(y - top) * width + (x - left)] = mask.code_at(x, y);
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
            let ink = x < width && grid[y * width + x] > 0.5;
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

/// The row the letters of a line stand on.
fn baseline_of(glyphs: &[(usize, usize, usize, usize)]) -> usize {
    let mut bottoms: Vec<usize> = glyphs.iter().map(|box_| box_.3).collect();
    bottoms.sort_unstable();
    let mut best = bottoms[0];
    let mut best_count = 0usize;
    for candidate in bottoms.iter().copied() {
        let count = bottoms.iter().filter(|bottom| bottom.abs_diff(candidate) <= 1).count();
        if count > best_count {
            best_count = count;
            best = candidate;
        }
    }
    best
}

/// Cut a frame into its lines, words and glyphs.
///
/// A gap that is wider than `space_gap` starts a new word. A gap of zero lets
/// the line measure the gap itself, which is the way a subtitle of any size is
/// cut into words.
pub fn segment(mask: &Mask, space_gap: usize) -> Vec<Line> {
    let mut lines = Vec::new();
    for (top, bottom) in line_bands(mask) {
        let pieces = components(mask, top, bottom);
        let line_height = bottom - top;
        let boxes = merge_pieces(&pieces, line_height);
        if boxes.is_empty() {
            continue;
        }
        let baseline = baseline_of(&boxes);
        let cap_height = boxes
            .iter()
            .filter(|box_| box_.3.abs_diff(baseline) <= 1)
            .map(|box_| box_.3 - box_.1)
            .max()
            .unwrap_or(line_height)
            .max(1);

        // The gap between two letters is the smallest gap the line shows; a
        // space is wider than that. A line with only a few gaps cannot tell a
        // letter gap from a space, so the height of the line decides alone.
        let gaps: Vec<usize> = boxes
            .windows(2)
            .map(|pair| pair[1].0.saturating_sub(pair[0].2 + 1))
            .collect();
        let mut ordered = gaps.clone();
        ordered.sort_unstable();
        let mut measured = ((cap_height as f32) * 0.3).round() as usize;
        if ordered.len() >= 4 {
            let letter_gap = ordered[ordered.len() / 5];
            measured = measured.max(letter_gap + 1);
        }
        let space_gap = if space_gap > 0 {
            space_gap
        } else {
            measured.max(1)
        };

        let mut words: Vec<Word> = Vec::new();
        let mut current: Vec<Glyph> = Vec::new();
        let mut current_right = 0usize;
        for box_ in &boxes {
            let (left, glyph_top, right, glyph_bottom) = *box_;
            let (grid, codes, width, height) = glyph_grid(mask, *box_);
            let glyph = Glyph {
                left,
                top: glyph_top,
                right,
                bottom: glyph_bottom,
                stroke: stroke_width(&grid, width, height),
                grid,
                codes,
            };
            if current.is_empty() {
                current_right = right;
                current.push(glyph);
                continue;
            }
            let gap = left.saturating_sub(current_right + 1);
            if gap >= space_gap {
                words.push(Word {
                    glyphs: std::mem::take(&mut current),
                });
            }
            current_right = right;
            current.push(glyph);
        }
        if !current.is_empty() {
            words.push(Word { glyphs: current });
        }
        if words.is_empty() {
            continue;
        }
        lines.push(Line {
            top,
            bottom,
            words,
        });
    }
    lines
}

/// The solid part of a glyph.
///
/// A subtitle letter often carries an outline drawn around it. The outline
/// covers fewer pixels than the letter itself, so when the letter is the
/// larger of the two the outline is dropped and the letter is read on its own.
pub fn glyph_fill(glyph: &Glyph) -> Glyph {
    let mut counts: HashMap<u8, usize> = HashMap::new();
    let mut ink = 0usize;
    for (index, coverage) in glyph.grid.iter().enumerate() {
        if *coverage > 0.5 {
            *counts.entry(glyph.codes[index]).or_insert(0) += 1;
            ink += 1;
        }
    }
    if ink == 0 || counts.len() < 2 {
        return glyph.clone();
    }
    let mut best = (0u8, 0usize);
    for (code, count) in &counts {
        if *count > best.1 || (*count == best.1 && *code < best.0) {
            best = (*code, *count);
        }
    }
    if best.1 * 100 < ink * 50 {
        return glyph.clone();
    }
    let mut grid = glyph.grid.clone();
    for index in 0..grid.len() {
        if grid[index] > 0.5 && glyph.codes[index] != best.0 {
            grid[index] = 0.0;
        }
    }
    Glyph {
        grid,
        ..glyph.clone()
    }
}

/// The height a glyph of a line reaches, from the line's own metrics.
pub fn classify(glyph: &Glyph, cap_height: usize, x_height: usize, baseline: usize) -> HeightClass {
    if glyph.bottom > baseline + cap_height / 6 {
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

/// The cap height and the x-height of a line, from the glyphs it holds.
pub fn line_metrics(line: &Line) -> (usize, usize, usize) {
    let baseline = line
        .words
        .iter()
        .flat_map(|word| word.glyphs.iter())
        .map(|glyph| glyph.bottom)
        .min()
        .unwrap_or(line.bottom)
        .max(line.top);
    let heights: Vec<usize> = line
        .words
        .iter()
        .flat_map(|word| word.glyphs.iter())
        .filter(|glyph| glyph.bottom.abs_diff(baseline) <= 1)
        .map(|glyph| glyph.bottom - glyph.top)
        .collect();
    let cap_height = heights.iter().copied().max().unwrap_or(1).max(1);
    let mut sorted = heights.clone();
    sorted.sort_unstable();
    let x_height = sorted.get(sorted.len() / 2).copied().unwrap_or(cap_height);
    (cap_height, x_height.max(1), baseline)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame with one band of ink in the middle.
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

    /// A frame where each ink colour is a colour code of its own: the digit
    /// in the row names the colour the cell carries.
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
        // Without the map the two codes are colours of their own, and the one
        // the frame shows most of is the background.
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
    fn the_outline_around_a_letter_is_dropped() {
        // A block of ink with an outline drawn around it: the outline covers
        // less of the glyph than the letter does.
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
