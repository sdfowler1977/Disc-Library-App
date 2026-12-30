//! Owned pure-Rust proportional sans-serif text rasterizer for the native UI.
//!
//! Renders single-line UI labels directly into a 32-bit `0x00RRGGBB` pixel
//! framebuffer with bilinear supersampling, bold weight synthesis, ellipsis
//! truncation, alignment, and vertical centering — zero Cairo, zero Pango, and
//! zero external font-rendering libraries.

/// Base bitmap glyph cell: 6 columns x 9 rows (bit 5 = leftmost column, bit 0 = rightmost).
/// Row 0 is top ascender, row 6 is baseline, rows 7..=8 are descenders.
const fn base_glyph(ch: char) -> (&'static [u8; 9], u8) {
    match ch {
        ' ' => (&[0, 0, 0, 0, 0, 0, 0, 0, 0], 4),
        '!' => (&[0x10, 0x10, 0x10, 0x10, 0x10, 0x00, 0x10, 0, 0], 3),
        '"' => (&[0x28, 0x28, 0x00, 0, 0, 0, 0, 0, 0], 5),
        '#' => (&[0x14, 0x3E, 0x14, 0x14, 0x3E, 0x14, 0x00, 0, 0], 6),
        '$' => (&[0x10, 0x1E, 0x20, 0x1C, 0x02, 0x3C, 0x10, 0, 0], 6),
        '%' => (&[0x22, 0x24, 0x08, 0x10, 0x22, 0x00, 0, 0, 0], 6),
        '&' => (&[0x18, 0x24, 0x18, 0x2A, 0x24, 0x1A, 0, 0, 0], 6),
        '\'' => (&[0x10, 0x10, 0, 0, 0, 0, 0, 0, 0], 3),
        '(' => (&[0x08, 0x10, 0x10, 0x10, 0x10, 0x10, 0x08, 0, 0], 4),
        ')' => (&[0x10, 0x08, 0x08, 0x08, 0x08, 0x08, 0x10, 0, 0], 4),
        '*' => (&[0x00, 0x2A, 0x1C, 0x2A, 0x00, 0, 0, 0, 0], 6),
        '+' => (&[0x00, 0x08, 0x08, 0x3E, 0x08, 0x08, 0, 0, 0], 6),
        ',' => (&[0, 0, 0, 0, 0, 0x10, 0x10, 0x20, 0], 3),
        '-' | '–' => (&[0, 0, 0, 0x3C, 0, 0, 0, 0, 0], 5),
        '—' => (&[0, 0, 0, 0x3F, 0, 0, 0, 0, 0], 6),
        '.' => (&[0, 0, 0, 0, 0, 0x10, 0x10, 0, 0], 3),
        '/' => (&[0x02, 0x04, 0x08, 0x10, 0x20, 0x20, 0, 0, 0], 6),
        '0' => (&[0x1C, 0x22, 0x26, 0x2A, 0x32, 0x22, 0x1C, 0, 0], 6),
        '1' => (&[0x08, 0x18, 0x08, 0x08, 0x08, 0x08, 0x1C, 0, 0], 5),
        '2' => (&[0x1C, 0x22, 0x02, 0x0C, 0x10, 0x20, 0x3E, 0, 0], 6),
        '3' => (&[0x1C, 0x22, 0x02, 0x0C, 0x02, 0x22, 0x1C, 0, 0], 6),
        '4' => (&[0x04, 0x0C, 0x14, 0x24, 0x3E, 0x04, 0x04, 0, 0], 6),
        '5' => (&[0x3E, 0x20, 0x3C, 0x02, 0x02, 0x22, 0x1C, 0, 0], 6),
        '6' => (&[0x1C, 0x20, 0x3C, 0x22, 0x22, 0x22, 0x1C, 0, 0], 6),
        '7' => (&[0x3E, 0x02, 0x04, 0x08, 0x10, 0x10, 0x10, 0, 0], 6),
        '8' => (&[0x1C, 0x22, 0x22, 0x1C, 0x22, 0x22, 0x1C, 0, 0], 6),
        '9' => (&[0x1C, 0x22, 0x22, 0x1E, 0x02, 0x04, 0x18, 0, 0], 6),
        ':' => (&[0, 0x10, 0x10, 0, 0x10, 0x10, 0, 0, 0], 3),
        ';' => (&[0, 0x10, 0x10, 0, 0x10, 0x10, 0x20, 0, 0], 3),
        '<' | '‹' => (&[0x04, 0x08, 0x10, 0x20, 0x10, 0x08, 0x04, 0, 0], 5),
        '=' => (&[0, 0, 0x3E, 0, 0x3E, 0, 0, 0, 0], 6),
        '>' | '›' => (&[0x20, 0x10, 0x08, 0x04, 0x08, 0x10, 0x20, 0, 0], 5),
        '?' => (&[0x1C, 0x22, 0x02, 0x0C, 0x08, 0x00, 0x08, 0, 0], 6),
        '@' => (&[0x1C, 0x22, 0x2E, 0x2A, 0x2E, 0x20, 0x1C, 0, 0], 6),
        'A' => (&[0x1C, 0x22, 0x22, 0x3E, 0x22, 0x22, 0x22, 0, 0], 6),
        'B' => (&[0x3C, 0x22, 0x22, 0x3C, 0x22, 0x22, 0x3C, 0, 0], 6),
        'C' => (&[0x1C, 0x22, 0x20, 0x20, 0x20, 0x22, 0x1C, 0, 0], 6),
        'D' => (&[0x38, 0x24, 0x22, 0x22, 0x22, 0x24, 0x38, 0, 0], 6),
        'E' => (&[0x3E, 0x20, 0x20, 0x3C, 0x20, 0x20, 0x3E, 0, 0], 6),
        'F' => (&[0x3E, 0x20, 0x20, 0x3C, 0x20, 0x20, 0x20, 0, 0], 6),
        'G' => (&[0x1C, 0x22, 0x20, 0x2E, 0x22, 0x22, 0x1E, 0, 0], 6),
        'H' => (&[0x22, 0x22, 0x22, 0x3E, 0x22, 0x22, 0x22, 0, 0], 6),
        'I' => (&[0x1C, 0x08, 0x08, 0x08, 0x08, 0x08, 0x1C, 0, 0], 4),
        'J' => (&[0x0E, 0x04, 0x04, 0x04, 0x24, 0x24, 0x18, 0, 0], 5),
        'K' => (&[0x22, 0x24, 0x28, 0x30, 0x28, 0x24, 0x22, 0, 0], 6),
        'L' => (&[0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x3E, 0, 0], 6),
        'M' => (&[0x22, 0x36, 0x2A, 0x2A, 0x22, 0x22, 0x22, 0, 0], 6),
        'N' => (&[0x22, 0x32, 0x2A, 0x26, 0x22, 0x22, 0x22, 0, 0], 6),
        'O' => (&[0x1C, 0x22, 0x22, 0x22, 0x22, 0x22, 0x1C, 0, 0], 6),
        'P' => (&[0x3C, 0x22, 0x22, 0x3C, 0x20, 0x20, 0x20, 0, 0], 6),
        'Q' => (&[0x1C, 0x22, 0x22, 0x22, 0x2A, 0x24, 0x1A, 0, 0], 6),
        'R' => (&[0x3C, 0x22, 0x22, 0x3C, 0x28, 0x24, 0x22, 0, 0], 6),
        'S' => (&[0x1E, 0x20, 0x20, 0x1C, 0x02, 0x02, 0x3C, 0, 0], 6),
        'T' => (&[0x3E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0, 0], 6),
        'U' => (&[0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x1C, 0, 0], 6),
        'V' => (&[0x22, 0x22, 0x22, 0x22, 0x14, 0x14, 0x08, 0, 0], 6),
        'W' => (&[0x22, 0x22, 0x22, 0x2A, 0x2A, 0x36, 0x22, 0, 0], 6),
        'X' => (&[0x22, 0x22, 0x14, 0x08, 0x14, 0x22, 0x22, 0, 0], 6),
        'Y' => (&[0x22, 0x22, 0x14, 0x08, 0x08, 0x08, 0x08, 0, 0], 6),
        'Z' => (&[0x3E, 0x02, 0x04, 0x08, 0x10, 0x20, 0x3E, 0, 0], 6),
        '[' => (&[0x1C, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1C, 0, 0], 4),
        '\\' => (&[0x20, 0x10, 0x08, 0x04, 0x02, 0x02, 0, 0, 0], 6),
        ']' => (&[0x1C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x1C, 0, 0], 4),
        '^' => (&[0x08, 0x14, 0x22, 0, 0, 0, 0, 0, 0], 6),
        '_' => (&[0, 0, 0, 0, 0, 0, 0, 0x3E, 0], 6),
        '`' => (&[0x10, 0x08, 0, 0, 0, 0, 0, 0, 0], 4),
        'a' => (&[0, 0, 0x1C, 0x02, 0x1E, 0x22, 0x1E, 0, 0], 6),
        'b' => (&[0x20, 0x20, 0x3C, 0x22, 0x22, 0x22, 0x3C, 0, 0], 6),
        'c' => (&[0, 0, 0x1E, 0x20, 0x20, 0x20, 0x1E, 0, 0], 6),
        'd' => (&[0x02, 0x02, 0x1E, 0x22, 0x22, 0x22, 0x1E, 0, 0], 6),
        'e' => (&[0, 0, 0x1C, 0x22, 0x3E, 0x20, 0x1E, 0, 0], 6),
        'f' => (&[0x0C, 0x10, 0x3C, 0x10, 0x10, 0x10, 0x10, 0, 0], 5),
        'g' => (&[0, 0, 0x1E, 0x22, 0x22, 0x1E, 0x02, 0x22, 0x1C], 6),
        'h' => (&[0x20, 0x20, 0x3C, 0x22, 0x22, 0x22, 0x22, 0, 0], 6),
        'i' => (&[0x10, 0x00, 0x10, 0x10, 0x10, 0x10, 0x10, 0, 0], 3),
        'j' => (&[0x08, 0x00, 0x08, 0x08, 0x08, 0x08, 0x08, 0x28, 0x10], 4),
        'k' => (&[0x20, 0x20, 0x24, 0x28, 0x30, 0x28, 0x24, 0, 0], 6),
        'l' => (&[0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x08, 0, 0], 3),
        'm' => (&[0, 0, 0x36, 0x2A, 0x2A, 0x2A, 0x22, 0, 0], 6),
        'n' => (&[0, 0, 0x3C, 0x22, 0x22, 0x22, 0x22, 0, 0], 6),
        'o' => (&[0, 0, 0x1C, 0x22, 0x22, 0x22, 0x1C, 0, 0], 6),
        'p' => (&[0, 0, 0x3C, 0x22, 0x22, 0x3C, 0x20, 0x20, 0x20], 6),
        'q' => (&[0, 0, 0x1E, 0x22, 0x22, 0x1E, 0x02, 0x02, 0x02], 6),
        'r' => (&[0, 0, 0x2C, 0x32, 0x20, 0x20, 0x20, 0, 0], 5),
        's' => (&[0, 0, 0x1E, 0x20, 0x1C, 0x02, 0x3C, 0, 0], 6),
        't' => (&[0x10, 0x10, 0x3C, 0x10, 0x10, 0x10, 0x0C, 0, 0], 5),
        'u' => (&[0, 0, 0x22, 0x22, 0x22, 0x26, 0x1A, 0, 0], 6),
        'v' => (&[0, 0, 0x22, 0x22, 0x22, 0x14, 0x08, 0, 0], 6),
        'w' => (&[0, 0, 0x22, 0x2A, 0x2A, 0x36, 0x22, 0, 0], 6),
        'x' => (&[0, 0, 0x22, 0x14, 0x08, 0x14, 0x22, 0, 0], 6),
        'y' => (&[0, 0, 0x22, 0x22, 0x22, 0x1E, 0x02, 0x22, 0x1C], 6),
        'z' => (&[0, 0, 0x3E, 0x04, 0x08, 0x10, 0x3E, 0, 0], 6),
        '{' => (&[0x0C, 0x10, 0x10, 0x20, 0x10, 0x10, 0x0C, 0, 0], 5),
        '|' => (&[0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0, 0], 3),
        '}' => (&[0x30, 0x08, 0x08, 0x04, 0x08, 0x08, 0x30, 0, 0], 5),
        '~' => (&[0, 0, 0x14, 0x2A, 0, 0, 0, 0, 0], 6),
        '·' | '•' => (&[0, 0, 0, 0x18, 0x18, 0, 0, 0, 0], 4),
        '…' => (&[0, 0, 0, 0, 0, 0x2A, 0x2A, 0, 0], 6),
        '→' => (&[0, 0x04, 0x02, 0x3F, 0x02, 0x04, 0, 0, 0], 6),
        '←' => (&[0, 0x08, 0x10, 0x3F, 0x10, 0x08, 0, 0, 0], 6),
        '↑' => (&[0x08, 0x1C, 0x2A, 0x08, 0x08, 0x08, 0, 0, 0], 6),
        '↓' => (&[0x08, 0x08, 0x08, 0x2A, 0x1C, 0x08, 0, 0, 0], 6),
        '×' | '✕' => (&[0, 0x22, 0x14, 0x08, 0x14, 0x22, 0, 0, 0], 6),
        '✓' => (&[0, 0x02, 0x04, 0x28, 0x18, 0x10, 0, 0, 0], 6),
        '°' => (&[0x18, 0x24, 0x18, 0, 0, 0, 0, 0, 0], 5),
        '±' => (&[0x08, 0x3E, 0x08, 0, 0x3E, 0, 0, 0, 0], 6),
        _ => (&[0x1E, 0x22, 0x22, 0x22, 0x22, 0x22, 0x1E, 0, 0], 6),
    }
}

pub fn glyph_6x9(ch: char) -> (&'static [u8; 9], u8) {
    // Lowercase letters leave the first two rows free for national accents.
    macro_rules! accented {
        ($base:literal, $first:expr, $second:expr) => {{
            const BITMAP: [u8; 9] = {
                let mut rows = *base_glyph($base).0;
                rows[0] = $first;
                rows[1] = $second;
                rows
            };
            (&BITMAP, 6)
        }};
    }
    match ch {
        'ä' => accented!('a', 0x14, 0),
        'ë' => accented!('e', 0x14, 0),
        'ö' => accented!('o', 0x14, 0),
        'ü' => accented!('u', 0x14, 0),
        'á' => accented!('a', 0x04, 0x08),
        'é' => accented!('e', 0x04, 0x08),
        'ó' => accented!('o', 0x04, 0x08),
        'ú' => accented!('u', 0x04, 0x08),
        'à' => accented!('a', 0x10, 0x08),
        'è' => accented!('e', 0x10, 0x08),
        'ò' => accented!('o', 0x10, 0x08),
        'ù' => accented!('u', 0x10, 0x08),
        'â' => accented!('a', 0x08, 0x14),
        'ê' => accented!('e', 0x08, 0x14),
        'ô' => accented!('o', 0x08, 0x14),
        'û' => accented!('u', 0x08, 0x14),
        'ñ' => accented!('n', 0x12, 0x2c),
        'š' => accented!('s', 0x14, 0x08),
        'č' => accented!('c', 0x14, 0x08),
        'ž' => accented!('z', 0x14, 0x08),
        'Ä' => (&[0x14, 0, 0x1c, 0x22, 0x3e, 0x22, 0x22, 0, 0], 6),
        'Ö' => (&[0x14, 0, 0x1c, 0x22, 0x22, 0x22, 0x1c, 0, 0], 6),
        'Ü' => (&[0x14, 0, 0x22, 0x22, 0x22, 0x22, 0x1c, 0, 0], 6),
        'ß' => (&[0x1c, 0x22, 0x24, 0x28, 0x24, 0x22, 0x2c, 0x20, 0], 6),
        'ç' => (&[0, 0, 0x1e, 0x20, 0x20, 0x20, 0x1e, 0x04, 0x18], 6),
        'ï' => (&[0x28, 0, 0x10, 0x10, 0x10, 0x10, 0x10, 0, 0], 5),
        'í' => (&[0x08, 0x10, 0, 0x10, 0x10, 0x10, 0x10, 0, 0], 4),
        'ì' => (&[0x20, 0x10, 0, 0x10, 0x10, 0x10, 0x10, 0, 0], 4),
        'î' => (&[0x10, 0x28, 0, 0x10, 0x10, 0x10, 0x10, 0, 0], 5),
        _ => base_glyph(ch),
    }
}

/// Sample bilinear coverage of a 6x9 glyph bitmap at normalized glyph coordinates.
fn sample_glyph(bitmap: &[u8; 9], gx: f32, gy: f32, bold: bool) -> f32 {
    if gy < -0.5 || gy > 8.5 || gx < -0.5 || gx > 6.5 {
        return 0.0;
    }
    let bit = |ix: i32, iy: i32| -> f32 {
        if !(0..6).contains(&ix) || !(0..9).contains(&iy) {
            return 0.0;
        }
        let row = bitmap[iy as usize];
        let hit = (row & (1u8 << (5 - ix))) != 0;
        if hit {
            1.0
        } else if bold && ix > 0 && (row & (1u8 << (5 - (ix - 1)))) != 0 {
            0.85
        } else {
            0.0
        }
    };
    let x0 = gx.floor() as i32;
    let y0 = gy.floor() as i32;
    let fx = gx - x0 as f32;
    let fy = gy - y0 as f32;
    let v00 = bit(x0, y0);
    let v10 = bit(x0 + 1, y0);
    let v01 = bit(x0, y0 + 1);
    let v11 = bit(x0 + 1, y0 + 1);
    let top = v00 + (v10 - v00) * fx;
    let bot = v01 + (v11 - v01) * fx;
    (top + (bot - top) * fy).clamp(0.0, 1.0)
}

/// Pixel advance of one character at `px_height`.
fn char_advance(ch: char, px_height: f32, bold: bool) -> f32 {
    let (_, cols) = glyph_6x9(ch);
    let scale = px_height / 9.0;
    (f32::from(cols) + if bold { 0.35 } else { 0.0 }) * scale + (scale * 0.7).max(1.0)
}

/// Measure pixel width of a single line of text.
pub fn measure_width(text: &str, px_height: i32, bold: bool) -> i32 {
    let h = px_height.max(9) as f32;
    text.chars()
        .map(|ch| char_advance(ch, h, bold))
        .sum::<f32>()
        .ceil() as i32
}

/// Truncate `text` to fit within `max_width` pixels, appending `…` when clipped.
pub fn fit_text(text: &str, max_width: i32, px_height: i32, bold: bool) -> String {
    if max_width <= 0 || text.is_empty() {
        return String::new();
    }
    let h = px_height.max(9) as f32;
    let limit = max_width as f32;
    let total: f32 = text.chars().map(|ch| char_advance(ch, h, bold)).sum();
    if total <= limit {
        return text.to_owned();
    }
    let ell_w = char_advance('…', h, bold);
    if ell_w > limit {
        return String::new();
    }
    let mut out = String::new();
    let mut used = 0.0f32;
    for ch in text.chars() {
        let adv = char_advance(ch, h, bold);
        if used + adv + ell_w > limit {
            break;
        }
        out.push(ch);
        used += adv;
    }
    out.push('…');
    out
}

/// Draw single-line antialiased text directly into a `0x00RRGGBB` pixel buffer.
///
/// `align`: `0` = left, `1` = center, `2` = right.
#[allow(clippy::too_many_arguments)]
pub fn draw_text(
    buf: &mut [u32],
    buf_w: i32,
    buf_h: i32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    s: &str,
    px_size: i32,
    bold: bool,
    color: u32,
    align: u32,
) {
    if buf_w <= 0 || buf_h <= 0 || w <= 0 || h <= 0 || s.is_empty() {
        return;
    }
    let clean = s.replace(['\r', '\n'], " ");
    let px_h = px_size.max(9);
    let fitted = fit_text(&clean, w, px_h, bold);
    if fitted.is_empty() {
        return;
    }
    let text_w = measure_width(&fitted, px_h, bold);
    let start_x = match align {
        1 => x + (w - text_w) / 2,
        2 => x + (w - text_w),
        _ => x,
    };
    let start_y = y + (h - px_h) / 2;

    let sr = ((color >> 16) & 0xff) as f32;
    let sg = ((color >> 8) & 0xff) as f32;
    let sb = (color & 0xff) as f32;

    let scale = px_h as f32 / 9.0;
    let mut pen_x = start_x as f32;
    let clip_x0 = x.max(0);
    let clip_x1 = (x + w).min(buf_w);
    let clip_y0 = y.max(0);
    let clip_y1 = (y + h).min(buf_h);

    for ch in fitted.chars() {
        let (bitmap, cols) = glyph_6x9(ch);
        let adv = char_advance(ch, px_h as f32, bold);
        if ch != ' ' {
            let gx0 = (pen_x.floor() as i32).max(clip_x0);
            let gx1 = ((pen_x + (f32::from(cols) + 1.0) * scale).ceil() as i32).min(clip_x1);
            let gy0 = start_y.max(clip_y0);
            let gy1 = (start_y + px_h + 1).min(clip_y1);
            for py in gy0..gy1 {
                let row_off = (py as usize) * (buf_w as usize);
                let gy = (py as f32 - start_y as f32 + 0.5) / scale - 0.5;
                for px in gx0..gx1 {
                    let gx = (px as f32 - pen_x + 0.5) / scale - 0.5;
                    let cov = sample_glyph(bitmap, gx, gy, bold);
                    if cov <= 0.01 {
                        continue;
                    }
                    let idx = row_off + (px as usize);
                    if let Some(dst) = buf.get_mut(idx) {
                        let dr = ((*dst >> 16) & 0xff) as f32;
                        let dg = ((*dst >> 8) & 0xff) as f32;
                        let db = (*dst & 0xff) as f32;
                        let inv = 1.0 - cov;
                        let r = (dr * inv + sr * cov).round().clamp(0.0, 255.0) as u32;
                        let g = (dg * inv + sg * cov).round().clamp(0.0, 255.0) as u32;
                        let b = (db * inv + sb * cov).round().clamp(0.0, 255.0) as u32;
                        *dst = (r << 16) | (g << 8) | b;
                    }
                }
            }
        }
        pen_x += adv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teletext_subtitles_national_letters_have_distinct_glyphs() {
        for ch in "ÄÖÜäöüßéçèêóáúíñ".chars() {
            assert_ne!(glyph_6x9(ch), glyph_6x9('�'), "{ch}");
        }
        assert_ne!(glyph_6x9('u'), glyph_6x9('ü'));
        assert_ne!(glyph_6x9('è'), glyph_6x9('é'));
    }

    #[test]
    fn renders_visible_antialiased_pixels_and_respects_alignment_and_truncation() {
        let mut buf = vec![0x0010_1820u32; 240 * 48];
        draw_text(&mut buf, 240, 48, 8, 8, 224, 32, "Autopilot · Plan → Run", 14, true, 0x00ff_ffff, 0);
        let lit = buf.iter().filter(|&&p| p != 0x0010_1820).count();
        assert!(lit > 100, "expected crisp rasterized text pixels, got {lit}");

        let clipped = fit_text("Very long media title that must truncate", 60, 14, false);
        assert!(clipped.ends_with('…'), "expected ellipsis truncation: {clipped:?}");
        assert!(measure_width(&clipped, 14, false) <= 60);

        let mut right_buf = vec![0u32; 200 * 32];
        draw_text(&mut right_buf, 200, 32, 0, 0, 200, 32, "OK", 14, false, 0x00ff_ffff, 2);
        let buf_ref = &right_buf;
        let left_half: usize = (0..32)
            .flat_map(|y| (0..100).map(move |x| buf_ref[y * 200 + x]))
            .filter(|&p| p != 0)
            .count();
        let right_half: usize = (0..32)
            .flat_map(|y| (100..200).map(move |x| buf_ref[y * 200 + x]))
            .filter(|&p| p != 0)
            .count();
        assert_eq!(left_half, 0);
        assert!(right_half > 10);
    }
}
