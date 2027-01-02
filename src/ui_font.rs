//! Owned pure-Rust proportional sans-serif text rasterizer for the UI.
//!
//! Parses standard OpenType/TrueType (`glyf`/`loca`/`cmap`/`hmtx`/`head`/`hhea`/`maxp`)
//! font outlines directly in Rust and rasterizes quadratic Bezier contours with
//! exact analytic scanline area coverage into a 32-bit `0x00RRGGBB` pixel buffer —
//! zero external font-rendering libraries and zero external crates. Falls back to
//! the embedded proportional glyph set only when no system TrueType sans-serif
//! font file is present on disk.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

// ---------------------------------------------------------------------------
// Embedded 6x9 glyph fallback (also kept public for teletext glyph checks)
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Pure-Rust OpenType / TrueType (`glyf`) outline parser & analytic rasterizer
// ---------------------------------------------------------------------------

struct TtfFace {
    data: Vec<u8>,
    units_per_em: u16,
    ascender: i16,
    descender: i16,
    num_glyphs: u16,
    num_hmetrics: u16,
    index_to_loc_format: i16,
    cmap_subtable: usize,
    cmap_format: u16,
    hmtx_off: usize,
    loca_off: usize,
    glyf_off: usize,
    glyf_len: usize,
}

fn be_u16(b: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_be_bytes(b.get(off..off + 2)?.try_into().ok()?))
}

fn be_i16(b: &[u8], off: usize) -> Option<i16> {
    Some(i16::from_be_bytes(b.get(off..off + 2)?.try_into().ok()?))
}

fn be_u32(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(off..off + 4)?.try_into().ok()?))
}

impl TtfFace {
    fn parse(data: Vec<u8>) -> Option<Self> {
        let sfnt = be_u32(&data, 0)?;
        // OpenType 1.9 sfntVersion for TrueType outlines: 0x00010000 or 'true'.
        if sfnt != 0x0001_0000 && sfnt != 0x7472_7565 {
            return None;
        }
        let num_tables = be_u16(&data, 4)? as usize;
        let mut head = None;
        let mut hhea = None;
        let mut maxp = None;
        let mut cmap = None;
        let mut hmtx = None;
        let mut loca = None;
        let mut glyf = None;
        for i in 0..num_tables {
            let rec = 12 + i * 16;
            let tag = data.get(rec..rec + 4)?;
            let off = be_u32(&data, rec + 8)? as usize;
            let len = be_u32(&data, rec + 12)? as usize;
            if off.checked_add(len)? > data.len() {
                return None;
            }
            match tag {
                b"head" => head = Some((off, len)),
                b"hhea" => hhea = Some((off, len)),
                b"maxp" => maxp = Some((off, len)),
                b"cmap" => cmap = Some((off, len)),
                b"hmtx" => hmtx = Some((off, len)),
                b"loca" => loca = Some((off, len)),
                b"glyf" => glyf = Some((off, len)),
                _ => {}
            }
        }
        let (head_off, _) = head?;
        let (hhea_off, _) = hhea?;
        let (maxp_off, _) = maxp?;
        let (cmap_off, _) = cmap?;
        let (hmtx_off, _) = hmtx?;
        let (loca_off, _) = loca?;
        let (glyf_off, glyf_len) = glyf?;

        let units_per_em = be_u16(&data, head_off + 18)?;
        if units_per_em == 0 {
            return None;
        }
        let index_to_loc_format = be_i16(&data, head_off + 50)?;
        let ascender = be_i16(&data, hhea_off + 4)?;
        let descender = be_i16(&data, hhea_off + 6)?;
        let num_hmetrics = be_u16(&data, hhea_off + 34)?;
        let num_glyphs = be_u16(&data, maxp_off + 4)?;
        if num_hmetrics == 0 || num_glyphs == 0 {
            return None;
        }

        // Choose best Unicode cmap subtable (prefer format 12, then format 4).
        let num_sub = be_u16(&data, cmap_off + 2)? as usize;
        let mut best: Option<(u8, usize, u16)> = None;
        for i in 0..num_sub {
            let r = cmap_off + 4 + i * 8;
            let platform = be_u16(&data, r)?;
            let encoding = be_u16(&data, r + 2)?;
            let rel = be_u32(&data, r + 4)? as usize;
            let sub = cmap_off.checked_add(rel)?;
            let fmt = be_u16(&data, sub)?;
            let rank = match (platform, encoding, fmt) {
                (3, 10, 12) | (0, 4, 12) => 4,
                (3, 1, 4) => 3,
                (0, 3, 4) | (0, _, 4) => 2,
                _ => 0,
            };
            if rank > 0 && best.map_or(true, |b| rank > b.0) {
                best = Some((rank, sub, fmt));
            }
        }
        let (_, cmap_subtable, cmap_format) = best?;

        Some(Self {
            data,
            units_per_em,
            ascender,
            descender,
            num_glyphs,
            num_hmetrics,
            index_to_loc_format,
            cmap_subtable,
            cmap_format,
            hmtx_off,
            loca_off,
            glyf_off,
            glyf_len,
        })
    }

    fn glyph_index(&self, ch: char) -> Option<u16> {
        let cp = ch as u32;
        if self.cmap_format == 12 {
            let num_groups = be_u32(&self.data, self.cmap_subtable + 12)? as usize;
            let base = self.cmap_subtable + 16;
            let mut lo = 0usize;
            let mut hi = num_groups;
            while lo < hi {
                let mid = (lo + hi) / 2;
                let g = base + mid * 12;
                let start = be_u32(&self.data, g)?;
                let end = be_u32(&self.data, g + 4)?;
                if cp < start {
                    hi = mid;
                } else if cp > end {
                    lo = mid + 1;
                } else {
                    let start_gid = be_u32(&self.data, g + 8)?;
                    let gid = start_gid + (cp - start);
                    return (gid > 0 && gid < u32::from(self.num_glyphs)).then_some(gid as u16);
                }
            }
            return None;
        }
        if self.cmap_format == 4 {
            if cp > 0xFFFF {
                return None;
            }
            let c = cp as u16;
            let seg_count = (be_u16(&self.data, self.cmap_subtable + 6)? / 2) as usize;
            let end_arr = self.cmap_subtable + 14;
            let start_arr = end_arr + seg_count * 2 + 2;
            let delta_arr = start_arr + seg_count * 2;
            let range_arr = delta_arr + seg_count * 2;
            for i in 0..seg_count {
                let end = be_u16(&self.data, end_arr + i * 2)?;
                if c > end {
                    continue;
                }
                let start = be_u16(&self.data, start_arr + i * 2)?;
                if c < start {
                    return None;
                }
                let delta = be_i16(&self.data, delta_arr + i * 2)?;
                let range_off_pos = range_arr + i * 2;
                let range_off = be_u16(&self.data, range_off_pos)?;
                let gid = if range_off == 0 {
                    c.wrapping_add(delta as u16)
                } else {
                    let idx_pos = range_off_pos + range_off as usize + usize::from(c - start) * 2;
                    let raw = be_u16(&self.data, idx_pos)?;
                    if raw == 0 {
                        0
                    } else {
                        raw.wrapping_add(delta as u16)
                    }
                };
                return (gid > 0 && gid < self.num_glyphs).then_some(gid);
            }
        }
        None
    }

    fn advance_width(&self, gid: u16) -> u16 {
        let idx = usize::from(gid).min(usize::from(self.num_hmetrics) - 1);
        be_u16(&self.data, self.hmtx_off + idx * 4).unwrap_or(self.units_per_em / 2)
    }

    fn glyph_range(&self, gid: u16) -> Option<(usize, usize)> {
        if gid >= self.num_glyphs {
            return None;
        }
        let (start, end) = if self.index_to_loc_format == 0 {
            let p = self.loca_off + usize::from(gid) * 2;
            (
                usize::from(be_u16(&self.data, p)?) * 2,
                usize::from(be_u16(&self.data, p + 2)?) * 2,
            )
        } else {
            let p = self.loca_off + usize::from(gid) * 4;
            (
                be_u32(&self.data, p)? as usize,
                be_u32(&self.data, p + 4)? as usize,
            )
        };
        if end > self.glyf_len || start > end {
            return None;
        }
        Some((self.glyf_off + start, self.glyf_off + end))
    }

    fn collect_contours(
        &self,
        gid: u16,
        matrix: [f32; 6],
        visited: &mut Vec<u16>,
        out: &mut Vec<Vec<(f32, f32, bool)>>,
    ) {
        // Prevent infinite recursion on cyclic composite glyph references.
        if visited.contains(&gid) {
            return;
        }
        let Some((start, end)) = self.glyph_range(gid) else {
            return;
        };
        if start == end || end - start < 10 {
            return;
        }
        let Some(num_contours) = be_i16(&self.data, start) else {
            return;
        };
        visited.push(gid);
        if num_contours >= 0 {
            self.collect_simple(start, end, num_contours as usize, matrix, out);
        } else {
            self.collect_composite(start + 10, end, matrix, visited, out);
        }
        visited.pop();
    }

    fn collect_simple(
        &self,
        start: usize,
        end: usize,
        num_contours: usize,
        m: [f32; 6],
        out: &mut Vec<Vec<(f32, f32, bool)>>,
    ) {
        if num_contours == 0 {
            return;
        }
        let mut pos = start + 10;
        let mut contour_ends = Vec::with_capacity(num_contours);
        for _ in 0..num_contours {
            let Some(e) = be_u16(&self.data, pos) else {
                return;
            };
            contour_ends.push(usize::from(e));
            pos += 2;
        }
        let num_points = contour_ends.last().copied().unwrap_or(0) + 1;
        let Some(instr_len) = be_u16(&self.data, pos) else {
            return;
        };
        pos = pos + 2 + usize::from(instr_len);
        if pos > end {
            return;
        }
        let mut flags = Vec::with_capacity(num_points);
        while flags.len() < num_points && pos < end {
            let f = self.data[pos];
            pos += 1;
            flags.push(f);
            if f & 0x08 != 0 && pos < end {
                let repeat = usize::from(self.data[pos]);
                pos += 1;
                for _ in 0..repeat {
                    if flags.len() < num_points {
                        flags.push(f);
                    }
                }
            }
        }
        if flags.len() != num_points {
            return;
        }
        let mut xs = Vec::with_capacity(num_points);
        let mut x = 0i32;
        for &f in &flags {
            if f & 0x02 != 0 {
                if pos >= end {
                    return;
                }
                let dx = i32::from(self.data[pos]);
                pos += 1;
                x += if f & 0x10 != 0 { dx } else { -dx };
            } else if f & 0x10 == 0 {
                let Some(dx) = be_i16(&self.data, pos) else {
                    return;
                };
                pos += 2;
                x += i32::from(dx);
            }
            xs.push(x as f32);
        }
        let mut ys = Vec::with_capacity(num_points);
        let mut y = 0i32;
        for &f in &flags {
            if f & 0x04 != 0 {
                if pos >= end {
                    return;
                }
                let dy = i32::from(self.data[pos]);
                pos += 1;
                y += if f & 0x20 != 0 { dy } else { -dy };
            } else if f & 0x20 == 0 {
                let Some(dy) = be_i16(&self.data, pos) else {
                    return;
                };
                pos += 2;
                y += i32::from(dy);
            }
            ys.push(y as f32);
        }
        let mut first = 0usize;
        for last in contour_ends {
            if last < first || last >= num_points {
                break;
            }
            let mut pts = Vec::with_capacity(last - first + 1);
            for i in first..=last {
                let px = m[0] * xs[i] + m[2] * ys[i] + m[4];
                let py = m[1] * xs[i] + m[3] * ys[i] + m[5];
                pts.push((px, py, flags[i] & 0x01 != 0));
            }
            if pts.len() >= 2 {
                out.push(pts);
            }
            first = last + 1;
        }
    }

    fn collect_composite(
        &self,
        mut pos: usize,
        end: usize,
        parent: [f32; 6],
        visited: &mut Vec<u16>,
        out: &mut Vec<Vec<(f32, f32, bool)>>,
    ) {
        // OpenType 1.9 F2DOT14 fixed-point scale divisor (2^14 = 16384).
        const F2DOT14_SCALE: f32 = 16384.0;
        while pos + 4 <= end {
            let Some(flags) = be_u16(&self.data, pos) else {
                break;
            };
            let Some(sub_gid) = be_u16(&self.data, pos + 2) else {
                break;
            };
            pos += 4;
            let (dx, dy) = if flags & 0x0001 != 0 {
                let (Some(a), Some(b)) = (be_i16(&self.data, pos), be_i16(&self.data, pos + 2))
                else {
                    break;
                };
                pos += 4;
                (f32::from(a), f32::from(b))
            } else {
                if pos + 2 > end {
                    break;
                }
                let a = self.data[pos] as i8;
                let b = self.data[pos + 1] as i8;
                pos += 2;
                (f32::from(a), f32::from(b))
            };
            let (tx, ty) = if flags & 0x0002 != 0 {
                (dx, dy)
            } else {
                (0.0, 0.0)
            };
            let mut local = [1.0f32, 0.0, 0.0, 1.0, tx, ty];
            if flags & 0x0008 != 0 {
                let Some(s) = be_i16(&self.data, pos) else {
                    break;
                };
                pos += 2;
                let sf = f32::from(s) / F2DOT14_SCALE;
                local[0] = sf;
                local[3] = sf;
            } else if flags & 0x0040 != 0 {
                let (Some(sx), Some(sy)) = (be_i16(&self.data, pos), be_i16(&self.data, pos + 2))
                else {
                    break;
                };
                pos += 4;
                local[0] = f32::from(sx) / F2DOT14_SCALE;
                local[3] = f32::from(sy) / F2DOT14_SCALE;
            } else if flags & 0x0080 != 0 {
                let (Some(a), Some(b), Some(c), Some(d)) = (
                    be_i16(&self.data, pos),
                    be_i16(&self.data, pos + 2),
                    be_i16(&self.data, pos + 4),
                    be_i16(&self.data, pos + 6),
                ) else {
                    break;
                };
                pos += 8;
                local[0] = f32::from(a) / F2DOT14_SCALE;
                local[1] = f32::from(b) / F2DOT14_SCALE;
                local[2] = f32::from(c) / F2DOT14_SCALE;
                local[3] = f32::from(d) / F2DOT14_SCALE;
            }
            let combined = [
                parent[0] * local[0] + parent[2] * local[1],
                parent[1] * local[0] + parent[3] * local[1],
                parent[0] * local[2] + parent[2] * local[3],
                parent[1] * local[2] + parent[3] * local[3],
                parent[0] * local[4] + parent[2] * local[5] + parent[4],
                parent[1] * local[4] + parent[3] * local[5] + parent[5],
            ];
            self.collect_contours(sub_gid, combined, visited, out);
            if flags & 0x0020 == 0 {
                break;
            }
        }
    }
}

fn flatten_quad(
    x0: f32,
    y0: f32,
    cx: f32,
    cy: f32,
    x1: f32,
    y1: f32,
    depth: u32,
    edges: &mut Vec<(f32, f32, f32, f32)>,
) {
    let mx = 0.5 * (x0 + x1);
    let my = 0.5 * (y0 + y1);
    let dx = cx - mx;
    let dy = cy - my;
    // Maximum quadratic Bezier distance from chord P0-P1 is |C - M| / 2.
    // Stop when curve error is at most 1 LSB of 8-bit alpha coverage (1 / u8::MAX),
    // i.e. |C - M| <= 2 / u8::MAX, or when depth reaches IEEE 754 binary32
    // significand precision (f32::MANTISSA_DIGITS = 24).
    let tol = 2.0 / f32::from(u8::MAX);
    if depth >= f32::MANTISSA_DIGITS || dx * dx + dy * dy <= tol * tol {
        edges.push((x0, y0, x1, y1));
        return;
    }
    let ax = 0.5 * (x0 + cx);
    let ay = 0.5 * (y0 + cy);
    let bx = 0.5 * (cx + x1);
    let by = 0.5 * (cy + y1);
    let px = 0.5 * (ax + bx);
    let py = 0.5 * (ay + by);
    flatten_quad(x0, y0, ax, ay, px, py, depth + 1, edges);
    flatten_quad(px, py, bx, by, x1, y1, depth + 1, edges);
}

#[derive(Clone)]
struct RasterGlyph {
    advance: f32,
    offset_x: i32,
    offset_y: i32,
    width: usize,
    height: usize,
    alpha: Vec<u8>,
}

fn rasterize_ttf_glyph(face: &TtfFace, gid: u16, px_h: i32) -> RasterGlyph {
    let scale = px_h as f32 / f32::from(face.units_per_em);
    let advance = f32::from(face.advance_width(gid)) * scale;
    let mut contours = Vec::new();
    let mut visited = Vec::new();
    face.collect_contours(
        gid,
        [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        &mut visited,
        &mut contours,
    );
    if contours.is_empty() {
        return RasterGlyph {
            advance,
            offset_x: 0,
            offset_y: 0,
            width: 0,
            height: 0,
            alpha: Vec::new(),
        };
    }

    // Build flattened line edges in pixel space (+x right, +y down, baseline = 0).
    let mut edges: Vec<(f32, f32, f32, f32)> = Vec::new();
    for pts in &contours {
        let n = pts.len();
        let first_on = pts.iter().position(|p| p.2);
        let (mut cur_x, mut cur_y, start_idx) = match first_on {
            Some(idx) => (pts[idx].0 * scale, -pts[idx].1 * scale, idx),
            None => (
                0.5 * (pts[0].0 + pts[n - 1].0) * scale,
                -0.5 * (pts[0].1 + pts[n - 1].1) * scale,
                0,
            ),
        };
        let mut i = 0usize;
        let step_start = if first_on.is_some() {
            (start_idx + 1) % n
        } else {
            0
        };
        let count = n;
        let mut pending_ctrl: Option<(f32, f32)> = None;
        while i < count {
            let idx = (step_start + i) % n;
            let px = pts[idx].0 * scale;
            let py = -pts[idx].1 * scale;
            let on = pts[idx].2;
            if on {
                if let Some((cx, cy)) = pending_ctrl.take() {
                    flatten_quad(cur_x, cur_y, cx, cy, px, py, 0, &mut edges);
                } else {
                    edges.push((cur_x, cur_y, px, py));
                }
                cur_x = px;
                cur_y = py;
            } else if let Some((cx, cy)) = pending_ctrl {
                let mx = 0.5 * (cx + px);
                let my = 0.5 * (cy + py);
                flatten_quad(cur_x, cur_y, cx, cy, mx, my, 0, &mut edges);
                cur_x = mx;
                cur_y = my;
                pending_ctrl = Some((px, py));
            } else {
                pending_ctrl = Some((px, py));
            }
            i += 1;
        }
        if let Some((cx, cy)) = pending_ctrl {
            let (ex, ey) = match first_on {
                Some(idx) => (pts[idx].0 * scale, -pts[idx].1 * scale),
                None => (
                    0.5 * (pts[0].0 + pts[n - 1].0) * scale,
                    -0.5 * (pts[0].1 + pts[n - 1].1) * scale,
                ),
            };
            flatten_quad(cur_x, cur_y, cx, cy, ex, ey, 0, &mut edges);
        }
    }

    if edges.is_empty() {
        return RasterGlyph {
            advance,
            offset_x: 0,
            offset_y: 0,
            width: 0,
            height: 0,
            alpha: Vec::new(),
        };
    }

    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &(ax, ay, bx, by) in &edges {
        min_x = min_x.min(ax).min(bx);
        max_x = max_x.max(ax).max(bx);
        min_y = min_y.min(ay).min(by);
        max_y = max_y.max(ay).max(by);
    }
    if !min_x.is_finite() || !min_y.is_finite() {
        return RasterGlyph {
            advance,
            offset_x: 0,
            offset_y: 0,
            width: 0,
            height: 0,
            alpha: Vec::new(),
        };
    }

    let x0 = min_x.floor() as i32 - 1;
    let y0 = min_y.floor() as i32 - 1;
    let x1 = max_x.ceil() as i32 + 1;
    let y1 = max_y.ceil() as i32 + 1;
    let w = (x1 - x0).max(0) as usize;
    let h = (y1 - y0).max(0) as usize;
    if w == 0 || h == 0 {
        return RasterGlyph {
            advance,
            offset_x: 0,
            offset_y: 0,
            width: 0,
            height: 0,
            alpha: Vec::new(),
        };
    }

    let ox = x0 as f32;
    let oy = y0 as f32;
    let mut area = vec![0.0f32; w * h];
    let mut cover = vec![0.0f32; (w + 1) * h];

    for (ax, ay, bx, by) in edges {
        let (ax, ay, bx, by) = (ax - ox, ay - oy, bx - ox, by - oy);
        // Skip horizontal edges within IEEE 754 binary32 machine epsilon.
        if (by - ay).abs() <= f32::EPSILON {
            continue;
        }
        let (dir, xt, yt, xb, yb) = if by > ay {
            (1.0f32, ax, ay, bx, by)
        } else {
            (-1.0f32, bx, by, ax, ay)
        };
        let dx_dy = (xb - xt) / (yb - yt);
        let row_start = (yt.floor() as i32).max(0);
        let row_end = ((yb.ceil() as i32) - 1).min(h as i32 - 1);
        for py in row_start..=row_end {
            let sy0 = yt.max(py as f32);
            let sy1 = yb.min((py + 1) as f32);
            if sy1 <= sy0 {
                continue;
            }
            let sx0 = xt + (sy0 - yt) * dx_dy;
            let sx1 = xt + (sy1 - yt) * dx_dy;
            let row = (py as usize) * w;
            let row_c = (py as usize) * (w + 1);
            let col0 = sx0.floor() as i32;
            let col1 = sx1.floor() as i32;
            if col0 == col1 {
                if col0 >= 0 && (col0 as usize) < w {
                    let dh = (sy1 - sy0) * dir;
                    let mid = 0.5 * (sx0 + sx1) - col0 as f32;
                    area[row + col0 as usize] += dh * (1.0 - mid);
                    cover[row_c + col0 as usize + 1] += dh;
                }
            } else {
                let (lx, rx) = if sx0 < sx1 { (sx0, sx1) } else { (sx1, sx0) };
                let dy_dx = (sy1 - sy0) / (rx - lx);
                let c_lo = (lx.floor() as i32).max(0);
                let c_hi = (rx.floor() as i32).min(w as i32 - 1);
                for px in c_lo..=c_hi {
                    let cx0 = lx.max(px as f32);
                    let cx1 = rx.min((px + 1) as f32);
                    if cx1 <= cx0 {
                        continue;
                    }
                    let dh = (cx1 - cx0) * dy_dx * dir;
                    let mid = 0.5 * (cx0 + cx1) - px as f32;
                    area[row + px as usize] += dh * (1.0 - mid);
                    cover[row_c + px as usize + 1] += dh;
                }
            }
        }
    }

    let mut alpha = vec![0u8; w * h];
    for py in 0..h {
        let row = py * w;
        let row_c = py * (w + 1);
        let mut winding = 0.0f32;
        for px in 0..w {
            winding += cover[row_c + px];
            // Pixel area coverage lies in unit interval [0, 1], encoded into 8-bit u8 alpha [0, 255].
            let cov = (winding + area[row + px]).abs().min(1.0);
            alpha[row + px] = (cov * f32::from(u8::MAX)).round() as u8;
        }
    }

    RasterGlyph {
        advance,
        offset_x: x0,
        offset_y: y0,
        width: w,
        height: h,
        alpha,
    }
}

struct FontBank {
    regular: Vec<TtfFace>,
    bold: Vec<TtfFace>,
    cache: Mutex<HashMap<(char, i32, bool), RasterGlyph>>,
}

impl FontBank {
    fn load() -> Self {
        let regular_paths = [
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        ];
        let bold_paths = [
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
        ];
        let load_faces = |paths: &[&str]| -> Vec<TtfFace> {
            let mut faces = Vec::new();
            for p in paths {
                if let Ok(bytes) = std::fs::read(p) {
                    if let Some(face) = TtfFace::parse(bytes) {
                        faces.push(face);
                    }
                }
            }
            faces
        };
        let regular = load_faces(&regular_paths);
        let bold = load_faces(&bold_paths);
        Self {
            regular,
            bold,
            cache: Mutex::new(HashMap::new()),
        }
    }

    fn faces(&self, bold: bool) -> &[TtfFace] {
        if bold && !self.bold.is_empty() {
            &self.bold
        } else {
            &self.regular
        }
    }

    fn has_ttf(&self) -> bool {
        !self.regular.is_empty() || !self.bold.is_empty()
    }

    fn line_metrics(&self, px_h: i32, bold: bool) -> Option<(f32, f32)> {
        let face = self.faces(bold).first()?;
        let scale = px_h as f32 / f32::from(face.units_per_em);
        Some((
            f32::from(face.ascender) * scale,
            f32::from(-face.descender) * scale,
        ))
    }

    fn lookup_glyph(&self, ch: char, px_h: i32, bold: bool) -> Option<RasterGlyph> {
        let key = (ch, px_h, bold);
        if let Ok(guard) = self.cache.lock() {
            if let Some(hit) = guard.get(&key) {
                return Some(hit.clone());
            }
        }
        let faces = self.faces(bold);
        let found = faces
            .iter()
            .find_map(|f| f.glyph_index(ch).map(|gid| (f, gid)))
            .or_else(|| {
                self.regular
                    .iter()
                    .find_map(|f| f.glyph_index(ch).map(|gid| (f, gid)))
            })
            .or_else(|| faces.first().map(|f| (f, 0u16)))?;
        let glyph = rasterize_ttf_glyph(found.0, found.1, px_h);
        if let Ok(mut guard) = self.cache.lock() {
            guard.insert(key, glyph.clone());
        }
        Some(glyph)
    }

    fn advance(&self, ch: char, px_h: i32, bold: bool) -> Option<f32> {
        let faces = self.faces(bold);
        let (face, gid) = faces
            .iter()
            .find_map(|f| f.glyph_index(ch).map(|gid| (f, gid)))
            .or_else(|| {
                self.regular
                    .iter()
                    .find_map(|f| f.glyph_index(ch).map(|gid| (f, gid)))
            })
            .or_else(|| faces.first().map(|f| (f, 0u16)))?;
        let scale = px_h as f32 / f32::from(face.units_per_em);
        Some(f32::from(face.advance_width(gid)) * scale)
    }
}

fn bank() -> &'static FontBank {
    static BANK: OnceLock<FontBank> = OnceLock::new();
    BANK.get_or_init(FontBank::load)
}

/// Sample bilinear coverage of the fallback 6x9 glyph bitmap when no TrueType font is installed.
fn sample_glyph_fallback(bitmap: &[u8; 9], gx: f32, gy: f32, bold: bool) -> f32 {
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
fn char_advance(ch: char, px_height: i32, bold: bool) -> f32 {
    let b = bank();
    if b.has_ttf() {
        if let Some(adv) = b.advance(ch, px_height.max(1), bold) {
            return adv;
        }
    }
    // Embedded fallback glyph cell is 6 columns x 9 rows (minimum 1:1 height = 9 px).
    let px_h = px_height.max(9);
    let (_, cols) = glyph_6x9(ch);
    let scale = px_h as f32 / 9.0;
    (f32::from(cols) + if bold { 0.35 } else { 0.0 }) * scale + (scale * 0.7).max(1.0)
}

/// Measure pixel width of a single line of text.
pub fn measure_width(text: &str, px_height: i32, bold: bool) -> i32 {
    let h = px_height.max(1);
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
    let h = px_height.max(1);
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
    let b = bank();
    // TrueType outlines scale to any positive pixel height (>= 1 px);
    // the embedded 6x9 bitmap fallback cell has minimum 1:1 height 9 px.
    let px_h = if b.has_ttf() {
        px_size.max(1)
    } else {
        px_size.max(9)
    };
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

    let sr = ((color >> 16) & 0xff) as f32;
    let sg = ((color >> 8) & 0xff) as f32;
    let sb = (color & 0xff) as f32;

    let clip_x0 = x.max(0);
    let clip_x1 = (x + w).min(buf_w);
    let clip_y0 = y.max(0);
    let clip_y1 = (y + h).min(buf_h);

    if let Some((ascent, descent)) = b.line_metrics(px_h, bold) {
        let baseline = (y as f32 + (h as f32 + ascent - descent) * 0.5).round() as i32;
        let mut pen_x = start_x as f32;
        for ch in fitted.chars() {
            let Some(glyph) = b.lookup_glyph(ch, px_h, bold) else {
                continue;
            };
            if glyph.width > 0 && glyph.height > 0 {
                let gx0 = pen_x.round() as i32 + glyph.offset_x;
                let gy0 = baseline + glyph.offset_y;
                let row_lo = (clip_y0 - gy0).max(0) as usize;
                let row_hi = (clip_y1 - gy0).min(glyph.height as i32).max(0) as usize;
                let col_lo = (clip_x0 - gx0).max(0) as usize;
                let col_hi = (clip_x1 - gx0).min(glyph.width as i32).max(0) as usize;
                for gy in row_lo..row_hi {
                    let py = (gy0 + gy as i32) as usize;
                    let dst_row = py * (buf_w as usize);
                    let src_row = gy * glyph.width;
                    for gx in col_lo..col_hi {
                        let a = glyph.alpha[src_row + gx];
                        if a == 0 {
                            continue;
                        }
                        let cov = f32::from(a) / f32::from(u8::MAX);
                        let px = (gx0 + gx as i32) as usize;
                        if let Some(dst) = buf.get_mut(dst_row + px) {
                            let dr = ((*dst >> 16) & 0xff) as f32;
                            let dg = ((*dst >> 8) & 0xff) as f32;
                            let db = (*dst & 0xff) as f32;
                            let inv = 1.0 - cov;
                            // 8-bit sRGB channel range u8::MIN..=u8::MAX (0..=255).
                            let max_c = f32::from(u8::MAX);
                            let r = (dr * inv + sr * cov).round().clamp(0.0, max_c) as u32;
                            let g = (dg * inv + sg * cov).round().clamp(0.0, max_c) as u32;
                            let bl = (db * inv + sb * cov).round().clamp(0.0, max_c) as u32;
                            *dst = (r << 16) | (g << 8) | bl;
                        }
                    }
                }
            }
            pen_x += glyph.advance;
        }
        return;
    }

    // Fallback when no TrueType font file is present on disk.
    let start_y = y + (h - px_h) / 2;
    let scale = px_h as f32 / 9.0;
    let mut pen_x = start_x as f32;
    for ch in fitted.chars() {
        let (bitmap, cols) = glyph_6x9(ch);
        let adv = char_advance(ch, px_h, bold);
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
                    let cov = sample_glyph_fallback(bitmap, gx, gy, bold);
                    if cov <= 0.01 {
                        continue;
                    }
                    let idx = row_off + (px as usize);
                    if let Some(dst) = buf.get_mut(idx) {
                        let dr = ((*dst >> 16) & 0xff) as f32;
                        let dg = ((*dst >> 8) & 0xff) as f32;
                        let db = (*dst & 0xff) as f32;
                        let inv = 1.0 - cov;
                        // 8-bit sRGB channel range u8::MIN..=u8::MAX (0..=255).
                        let max_c = f32::from(u8::MAX);
                        let r = (dr * inv + sr * cov).round().clamp(0.0, max_c) as u32;
                        let g = (dg * inv + sg * cov).round().clamp(0.0, max_c) as u32;
                        let bl = (db * inv + sb * cov).round().clamp(0.0, max_c) as u32;
                        *dst = (r << 16) | (g << 8) | bl;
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
            assert_ne!(glyph_6x9(ch), glyph_6x9('\u{FFFD}'), "{ch}");
        }
        assert_ne!(glyph_6x9('u'), glyph_6x9('ü'));
        assert_ne!(glyph_6x9('è'), glyph_6x9('é'));
    }

    #[test]
    fn renders_visible_antialiased_pixels_and_respects_alignment_and_truncation() {
        let mut buf = vec![0x0010_1820u32; 240 * 48];
        draw_text(
            &mut buf,
            240,
            48,
            8,
            8,
            224,
            32,
            "Autopilot · Plan → Run",
            14,
            true,
            0x00ff_ffff,
            0,
        );
        let lit = buf.iter().filter(|&&p| p != 0x0010_1820).count();
        assert!(
            lit > 100,
            "expected crisp rasterized text pixels, got {lit}"
        );
        // Verify genuine intermediate antialiased shades (not blocky 1-bit pixel art).
        let intermediate = buf
            .iter()
            .filter(|&&p| p != 0x0010_1820 && p != 0x00ff_ffff)
            .count();
        assert!(
            intermediate > 50,
            "expected smooth antialiased edge pixels, got {intermediate}"
        );

        let clipped = fit_text("Very long media title that must truncate", 60, 14, false);
        assert!(
            clipped.ends_with('…'),
            "expected ellipsis truncation: {clipped:?}"
        );
        assert!(measure_width(&clipped, 14, false) <= 60);

        let mut right_buf = vec![0u32; 200 * 32];
        draw_text(
            &mut right_buf,
            200,
            32,
            0,
            0,
            200,
            32,
            "OK",
            14,
            false,
            0x00ff_ffff,
            2,
        );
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

    #[test]
    fn loads_truetype_outline_font_when_system_fonts_are_present() {
        if std::path::Path::new("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")
            .exists()
            || std::path::Path::new("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf").exists()
        {
            assert!(
                bank().has_ttf(),
                "expected pure-Rust TrueType outline font to load on Linux"
            );
            let g = bank().lookup_glyph('A', 24, true).unwrap();
            assert!(g.width >= 10 && g.height >= 14);
            assert!(g.alpha.iter().any(|&a| a > 20 && a < 235));
        }
    }
}
