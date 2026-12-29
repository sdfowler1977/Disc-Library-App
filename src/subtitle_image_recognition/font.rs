//! The in-house glyph template library and the matcher that reads a subtitle
//! bitmap against it.
//!
//! The library holds one template per character: a small bitmap cell, the
//! height the character reaches on the line, and the width it advances. The
//! matcher takes a glyph cut out of a subtitle frame, resizes the template
//! into the same box, matches the stroke weight the frame uses, and scores
//! the pair. No external optical character recognition is involved: every
//! template and every comparison lives in this file.

use crate::ui_font::glyph_6x9;
use std::sync::OnceLock;

/// The scripts the built-in template library covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Script {
    /// The Latin alphabet and the punctuation that goes with it.
    Latin,
    /// The Cyrillic alphabet.
    Cyrillic,
}

/// Where a character sits relative to the text line it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeightClass {
    /// The character reaches the cap height: capitals, digits and ascenders.
    Cap,
    /// The character sits at the x-height: the lowercase letters without an
    /// ascender, and the punctuation that sits on the baseline.
    X,
    /// The character drops below the baseline: descenders and the punctuation
    /// that hangs below it.
    Desc,
}

/// One recognition template.
#[derive(Clone, Copy, Debug)]
pub struct Template {
    /// The character the template stands for.
    pub ch: char,
    /// The bitmap cell the template was drawn in.
    rows: &'static [u8; 9],
    /// The height the character reaches on the line.
    pub class: HeightClass,
    /// The first row of the cell that carries ink.
    pub top: u8,
    /// The last row of the cell that carries ink.
    pub bottom: u8,
    /// The first column of the cell that carries ink.
    pub left: u8,
    /// The last column of the cell that carries ink.
    pub right: u8,
}

impl Template {
    /// The ink box of the template as a coverage grid, cropped to the rows and
    /// columns that carry ink.
    pub fn coverage(&self) -> (Vec<f32>, usize, usize) {
        let width = (self.right - self.left + 1) as usize;
        let height = (self.bottom - self.top + 1) as usize;
        let mut grid = vec![0f32; width * height];
        for row in self.top..=self.bottom {
            let bits = self.rows[row as usize];
            for column in self.left..=self.right {
                if bits & (1u8 << (5 - column)) != 0 {
                    let x = (column - self.left) as usize;
                    let y = (row - self.top) as usize;
                    grid[y * width + x] = 1.0;
                }
            }
        }
        (grid, width, height)
    }
}

/// The Cyrillic templates, drawn in the same six-column, nine-row cell the
/// Latin ones use. Row zero is the ascender, row six the baseline and rows
/// seven and eight the descender.
const CYRILLIC: &[(char, [u8; 9])] = &[
    ('А', [0x1C, 0x22, 0x22, 0x3E, 0x22, 0x22, 0x22, 0, 0]),
    ('Б', [0x3E, 0x20, 0x20, 0x3C, 0x22, 0x22, 0x1C, 0, 0]),
    ('В', [0x3C, 0x22, 0x22, 0x3C, 0x22, 0x22, 0x3C, 0, 0]),
    ('Г', [0x3E, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0, 0]),
    ('Д', [0x0E, 0x12, 0x12, 0x12, 0x12, 0x22, 0x3E, 0, 0]),
    ('Е', [0x3E, 0x20, 0x20, 0x3C, 0x20, 0x20, 0x3E, 0, 0]),
    ('Ж', [0x2A, 0x2A, 0x2A, 0x1C, 0x2A, 0x2A, 0x2A, 0, 0]),
    ('З', [0x1E, 0x02, 0x02, 0x1C, 0x02, 0x02, 0x1E, 0, 0]),
    ('И', [0x22, 0x26, 0x2A, 0x32, 0x22, 0x22, 0x22, 0, 0]),
    ('Й', [0x2A, 0x26, 0x22, 0x26, 0x2A, 0x22, 0x22, 0, 0]),
    ('К', [0x22, 0x24, 0x28, 0x30, 0x28, 0x24, 0x22, 0, 0]),
    ('Л', [0x0E, 0x12, 0x22, 0x22, 0x22, 0x22, 0x22, 0, 0]),
    ('М', [0x22, 0x36, 0x2A, 0x2A, 0x22, 0x22, 0x22, 0, 0]),
    ('Н', [0x22, 0x22, 0x22, 0x3E, 0x22, 0x22, 0x22, 0, 0]),
    ('О', [0x1C, 0x22, 0x22, 0x22, 0x22, 0x22, 0x1C, 0, 0]),
    ('П', [0x3E, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0, 0]),
    ('Р', [0x3C, 0x22, 0x22, 0x3C, 0x20, 0x20, 0x20, 0, 0]),
    ('С', [0x1C, 0x22, 0x20, 0x20, 0x20, 0x22, 0x1C, 0, 0]),
    ('Т', [0x3E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0, 0]),
    ('У', [0x22, 0x22, 0x12, 0x0C, 0x08, 0x08, 0x08, 0, 0]),
    ('Ф', [0x10, 0x10, 0x1E, 0x11, 0x11, 0x1E, 0x10, 0, 0]),
    ('Х', [0x22, 0x22, 0x14, 0x08, 0x14, 0x22, 0x22, 0, 0]),
    ('Ц', [0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x3E, 0, 0]),
    ('Ч', [0x22, 0x22, 0x22, 0x1E, 0x02, 0x02, 0x02, 0, 0]),
    ('Ш', [0x15, 0x15, 0x15, 0x15, 0x15, 0x15, 0x3F, 0, 0]),
    ('Щ', [0x15, 0x15, 0x15, 0x15, 0x15, 0x15, 0x3F, 0x01, 0]),
    ('Ъ', [0x0C, 0x12, 0x10, 0x1C, 0x12, 0x12, 0x0E, 0, 0]),
    ('Ы', [0x26, 0x26, 0x26, 0x26, 0x26, 0x26, 0x3E, 0, 0]),
    ('Ь', [0x20, 0x20, 0x20, 0x3C, 0x22, 0x22, 0x3C, 0, 0]),
    ('Э', [0x1E, 0x02, 0x02, 0x1E, 0x02, 0x02, 0x1E, 0, 0]),
    ('Ю', [0x3A, 0x26, 0x22, 0x3E, 0x22, 0x26, 0x3A, 0, 0]),
    ('Я', [0x1E, 0x22, 0x22, 0x1E, 0x0A, 0x12, 0x22, 0, 0]),
    ('а', [0, 0, 0x1C, 0x02, 0x1E, 0x22, 0x1E, 0, 0]),
    ('б', [0x0C, 0x12, 0x10, 0x1C, 0x12, 0x12, 0x1E, 0, 0]),
    ('в', [0, 0, 0x1C, 0x12, 0x1C, 0x12, 0x1C, 0, 0]),
    ('г', [0, 0, 0x1E, 0x10, 0x10, 0x10, 0x10, 0, 0]),
    ('д', [0, 0, 0x0E, 0x12, 0x12, 0x12, 0x1E, 0, 0]),
    ('е', [0, 0, 0x1C, 0x22, 0x3E, 0x20, 0x1E, 0, 0]),
    ('ж', [0, 0, 0x2A, 0x2A, 0x1C, 0x2A, 0x2A, 0, 0]),
    ('з', [0, 0, 0x1E, 0x02, 0x1C, 0x02, 0x1E, 0, 0]),
    ('и', [0, 0, 0x22, 0x26, 0x2A, 0x22, 0x22, 0, 0]),
    ('й', [0, 0x2A, 0x26, 0x22, 0x26, 0x2A, 0x22, 0, 0]),
    ('к', [0, 0, 0x22, 0x24, 0x28, 0x24, 0x22, 0, 0]),
    ('л', [0, 0, 0x0E, 0x12, 0x22, 0x22, 0x22, 0, 0]),
    ('м', [0, 0, 0x36, 0x2A, 0x2A, 0x22, 0x22, 0, 0]),
    ('н', [0, 0, 0x22, 0x22, 0x3E, 0x22, 0x22, 0, 0]),
    ('о', [0, 0, 0x1C, 0x22, 0x22, 0x22, 0x1C, 0, 0]),
    ('п', [0, 0, 0x3E, 0x22, 0x22, 0x22, 0x22, 0, 0]),
    ('р', [0, 0, 0x3C, 0x22, 0x22, 0x3C, 0x20, 0x20, 0x20]),
    ('с', [0, 0, 0x1E, 0x20, 0x20, 0x20, 0x1E, 0, 0]),
    ('т', [0, 0, 0x3C, 0x10, 0x10, 0x10, 0x10, 0, 0]),
    ('у', [0, 0, 0x22, 0x22, 0x1E, 0x02, 0x22, 0x1C, 0]),
    ('ф', [0, 0x10, 0x10, 0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10]),
    ('х', [0, 0, 0x22, 0x14, 0x08, 0x14, 0x22, 0, 0]),
    ('ц', [0, 0, 0x22, 0x22, 0x22, 0x22, 0x3E, 0, 0]),
    ('ч', [0, 0, 0x22, 0x22, 0x1E, 0x02, 0x02, 0, 0]),
    ('ш', [0, 0, 0x15, 0x15, 0x15, 0x15, 0x15, 0x3F, 0]),
    ('щ', [0, 0, 0x15, 0x15, 0x15, 0x15, 0x15, 0x3F, 0x01]),
    ('ъ', [0, 0x0C, 0x12, 0x1C, 0x12, 0x12, 0x0E, 0, 0]),
    ('ы', [0, 0, 0x26, 0x26, 0x26, 0x26, 0x26, 0x3E, 0]),
    ('ь', [0, 0, 0x20, 0x3C, 0x22, 0x22, 0x3C, 0, 0]),
    ('э', [0, 0, 0x1E, 0x02, 0x1C, 0x02, 0x1E, 0, 0]),
    ('ю', [0, 0, 0x3A, 0x26, 0x3E, 0x26, 0x3A, 0, 0]),
    ('я', [0, 0, 0x1E, 0x22, 0x1E, 0x0A, 0x12, 0x22, 0]),
];

/// The characters the Latin templates cover, in the order they are matched.
const LATIN_CHARS: &[char] = &[
    ' ', '!', '"', '#', '$', '%', '&', '\'', '(', ')', '*', '+', ',', '-', '.', '/', '0', '1', '2', '3', '4',
    '5', '6', '7', '8', '9', ':', ';', '<', '=', '>', '?', '@', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H',
    'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', '[', '\\',
    ']', '^', '_', '`', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p',
    'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', '{', '|', '}', '~',
];

/// The first row of a cell that carries ink, the last, and the columns.
fn ink_box(rows: &[u8; 9]) -> Option<(u8, u8, u8, u8)> {
    let mut top = u8::MAX;
    let mut bottom = 0u8;
    let mut left = u8::MAX;
    let mut right = 0u8;
    for (row, bits) in rows.iter().enumerate() {
        if *bits == 0 {
            continue;
        }
        for column in 0..6u8 {
            if bits & (1u8 << (5 - column)) != 0 {
                if (row as u8) < top {
                    top = row as u8;
                }
                if (row as u8) > bottom {
                    bottom = row as u8;
                }
                if column < left {
                    left = column;
                }
                if column > right {
                    right = column;
                }
            }
        }
    }
    if top == u8::MAX {
        None
    } else {
        Some((top, bottom, left, right))
    }
}

/// The height a character reaches on the line, from the rows it covers.
fn height_class(top: u8, bottom: u8) -> HeightClass {
    if bottom > 6 {
        HeightClass::Desc
    } else if top == 0 {
        HeightClass::Cap
    } else {
        HeightClass::X
    }
}

/// Build a template from a cell.
fn template_of(ch: char, rows: &'static [u8; 9]) -> Option<Template> {
    let (top, bottom, left, right) = ink_box(rows)?;
    Some(Template {
        ch,
        rows,
        class: height_class(top, bottom),
        top,
        bottom,
        left,
        right,
    })
}

/// The Latin templates.
fn latin_templates() -> &'static Vec<Template> {
    static LATIN: OnceLock<Vec<Template>> = OnceLock::new();
    LATIN.get_or_init(|| {
        LATIN_CHARS
            .iter()
            .filter_map(|ch| {
                let (rows, _cols) = glyph_6x9(*ch);
                template_of(*ch, rows)
            })
            .collect()
    })
}

/// The Cyrillic templates.
fn cyrillic_templates() -> &'static Vec<Template> {
    static CYRILLIC_TEMPLATES: OnceLock<Vec<Template>> = OnceLock::new();
    CYRILLIC_TEMPLATES.get_or_init(|| {
        CYRILLIC
            .iter()
            .filter_map(|(ch, rows)| template_of(*ch, rows))
            .collect()
    })
}

/// The templates the recognizer may choose from for a script.
pub fn templates_for(script: Script) -> Vec<Template> {
    match script {
        Script::Latin => latin_templates().clone(),
        Script::Cyrillic => {
            // The Cyrillic letters come first: where a letter is drawn the
            // same way in both alphabets, the one of the language at hand is
            // the one that is read.
            let mut all = cyrillic_templates().clone();
            all.extend(latin_templates().iter().copied());
            all
        }
    }
}

/// A glyph cut out of a subtitle frame, with the coverage it carries.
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
    /// The height the glyph reaches on the line.
    pub class: HeightClass,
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
    /// How far the best candidate stands from the one behind it.
    pub margin: f32,
    /// The candidates in the order they fit, best first.
    pub candidates: Vec<Candidate>,
}

/// Resize a coverage grid, averaging the source pixels that fall in each
/// destination pixel.
fn resize(source: &[f32], source_width: usize, source_height: usize, width: usize, height: usize) -> Vec<f32> {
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
                    let overlap_x =
                        ((source_x as f32 + 1.0).min(right) - (source_x as f32).max(left)).max(0.0);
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

/// Grow a coverage grid by one cell in every direction, so a thin template
/// stands for a heavier stroke.
fn grow(grid: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    let mut out = vec![0f32; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut best = 0f32;
            let low_y = y.saturating_sub(radius);
            let high_y = (y + radius + 1).min(height);
            let low_x = x.saturating_sub(radius);
            let high_x = (x + radius + 1).min(width);
            for source_y in low_y..high_y {
                for source_x in low_x..high_x {
                    let value = grid[source_y * width + source_x];
                    if value > best {
                        best = value;
                    }
                }
            }
            out[y * width + x] = best;
        }
    }
    out
}

/// Soften a coverage grid so that a small move of a stroke edge does not
/// change the match.
fn soften(grid: &[f32], width: usize, height: usize) -> Vec<f32> {
    let mut out = vec![0f32; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut total = 0f32;
            let mut count = 0f32;
            let low_y = y.saturating_sub(1);
            let high_y = (y + 2).min(height);
            let low_x = x.saturating_sub(1);
            let high_x = (x + 2).min(width);
            for source_y in low_y..high_y {
                for source_x in low_x..high_x {
                    let weight = if source_y == y && source_x == x { 4.0 } else { 1.0 };
                    total += grid[source_y * width + source_x] * weight;
                    count += weight;
                }
            }
            out[y * width + x] = total / count;
        }
    }
    out
}

/// How much of the glyph box carries ink.
fn density(grid: &[f32]) -> f32 {
    if grid.is_empty() {
        return 0.0;
    }
    let ink: f32 = grid.iter().filter(|value| **value > 0.5).count() as f32;
    ink / grid.len() as f32
}

/// Score one template against one glyph.
fn score_template(observed: &ObservedGlyph, template: &Template) -> f32 {
    let (cells, cell_width, cell_height) = template.coverage();
    if cell_width == 0 || cell_height == 0 {
        return 0.0;
    }
    let observed_aspect = observed.width as f32 / observed.height as f32;
    let cell_aspect = cell_width as f32 / cell_height as f32;
    let aspect = 1.0 - (observed_aspect / cell_aspect).ln().abs().min(1.0);
    let class = if observed.class == template.class {
        1.0
    } else {
        0.3
    };

    let scale = (observed.width as f32 / cell_width as f32).min(observed.height as f32 / cell_height as f32);
    let fitted_width = ((cell_width as f32 * scale).round() as usize).max(1).min(observed.width);
    let fitted_height = ((cell_height as f32 * scale).round() as usize).max(1).min(observed.height);
    let resized = resize(&cells, cell_width, cell_height, fitted_width, fitted_height);

    let mut placed = vec![0f32; observed.width * observed.height];
    let offset_x = (observed.width - fitted_width) / 2;
    let offset_y = (observed.height - fitted_height) / 2;
    for y in 0..fitted_height {
        for x in 0..fitted_width {
            placed[(offset_y + y) * observed.width + offset_x + x] = resized[y * fitted_width + x];
        }
    }

    let template_stroke = scale.max(1.0);
    let extra = ((observed.stroke - template_stroke) / 2.0).round();
    let grown = if extra >= 1.0 {
        grow(&placed, observed.width, observed.height, extra as usize)
    } else {
        placed
    };

    let soft_observed = soften(&observed.grid, observed.width, observed.height);
    let soft_template = soften(&grown, observed.width, observed.height);
    let mut difference = 0f32;
    for (left, right) in soft_observed.iter().zip(soft_template.iter()) {
        difference += (left - right).abs();
    }
    let shape = (1.0 - difference / soft_observed.len() as f32).clamp(0.0, 1.0);

    let observed_density = density(&observed.grid);
    let template_density = density(&resized);
    let ink = (1.0 - (observed_density - template_density).abs() / 0.3).clamp(0.0, 1.0);

    0.62 * shape + 0.20 * aspect + 0.12 * class + 0.06 * ink
}

/// Match one glyph against the templates.
pub fn match_glyph(observed: &ObservedGlyph, templates: &[Template]) -> GlyphMatch {
    let mut scored: Vec<Candidate> = templates
        .iter()
        .map(|template| Candidate {
            ch: template.ch,
            score: score_template(observed, template),
        })
        .collect();
    scored.sort_by(|left, right| right.score.total_cmp(&left.score));
    let best = scored.first().map(|candidate| candidate.ch).unwrap_or('?');
    let best_score = scored.first().map(|candidate| candidate.score).unwrap_or(0.0);
    let runner_up = scored
        .iter()
        .skip(1)
        .find(|candidate| candidate.ch != best)
        .map(|candidate| candidate.score)
        .unwrap_or(0.0);
    scored.truncate(4);
    GlyphMatch {
        ch: best,
        score: best_score.clamp(0.0, 1.0),
        margin: (best_score - runner_up).max(0.0),
        candidates: scored,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observed_from(rows: &[u8; 9]) -> ObservedGlyph {
        let (top, bottom, left, right) = ink_box(rows).expect("the cell carries ink");
        let width = (right - left + 1) as usize;
        let height = (bottom - top + 1) as usize;
        let mut grid = vec![0f32; width * height];
        for row in top..=bottom {
            for column in left..=right {
                if rows[row as usize] & (1u8 << (5 - column)) != 0 {
                    grid[((row - top) as usize) * width + (column - left) as usize] = 1.0;
                }
            }
        }
        ObservedGlyph {
            grid,
            width,
            height,
            stroke: 1.0,
            class: height_class(top, bottom),
        }
    }

    #[test]
    fn a_capital_reads_back_as_itself() {
        let templates = templates_for(Script::Latin);
        for ch in ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z'] {
            let (rows, _) = glyph_6x9(ch);
            let observed = observed_from(rows);
            let matched = match_glyph(&observed, &templates);
            assert_eq!(matched.ch, ch, "the capital {ch} read as {}", matched.ch);
        }
    }

    #[test]
    fn a_lower_case_letter_reads_back_as_itself() {
        let templates = templates_for(Script::Latin);
        for ch in ['a', 'c', 'e', 'm', 'n', 'o', 's', 'u', 'w', 'z'] {
            let (rows, _) = glyph_6x9(ch);
            let observed = observed_from(rows);
            let matched = match_glyph(&observed, &templates);
            assert_eq!(matched.ch, ch, "the letter {ch} read as {}", matched.ch);
        }
    }

    #[test]
    fn a_digit_reads_back_as_itself() {
        let templates = templates_for(Script::Latin);
        for ch in ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'] {
            let (rows, _) = glyph_6x9(ch);
            let observed = observed_from(rows);
            let matched = match_glyph(&observed, &templates);
            assert_eq!(matched.ch, ch, "the digit {ch} read as {}", matched.ch);
        }
    }

    #[test]
    fn a_cyrillic_letter_reads_back_as_itself() {
        let templates = templates_for(Script::Cyrillic);
        for (ch, rows) in CYRILLIC.iter().take(33) {
            let observed = observed_from(rows);
            let matched = match_glyph(&observed, &templates);
            assert_eq!(matched.ch, *ch, "the letter {ch} read as {}", matched.ch);
        }
    }

    #[test]
    fn a_heavier_stroke_still_reads_back_as_itself() {
        let templates = templates_for(Script::Latin);
        let (rows, _) = glyph_6x9('A');
        let mut observed = observed_from(rows);
        observed.grid = grow(&observed.grid, observed.width, observed.height, 1);
        observed.stroke = 2.0;
        let matched = match_glyph(&observed, &templates);
        assert_eq!(matched.ch, 'A');
    }

    #[test]
    fn the_templates_carry_their_height_class() {
        let (rows, _) = glyph_6x9('A');
        let (top, bottom, _, _) = ink_box(&rows).unwrap();
        assert_eq!(height_class(top, bottom), HeightClass::Cap);
        let (rows, _) = glyph_6x9('a');
        let (top, bottom, _, _) = ink_box(&rows).unwrap();
        assert_eq!(height_class(top, bottom), HeightClass::X);
        let (rows, _) = glyph_6x9('g');
        let (top, bottom, _, _) = ink_box(&rows).unwrap();
        assert_eq!(height_class(top, bottom), HeightClass::Desc);
    }
}
