//! Pure in-house Rust TrueType (`.ttf` / `sfnt`) font binary loader for
//! `@font-face` rules in the web-page renderer.
//!
//! Parses `head`, `hhea`, `maxp`, `hmtx`, `cmap` (format 4 and format 12),
//! `loca` (short and long offsets), and `glyf` (simple and composite outlines),
//! converting TrueType quadratic Bézier contours directly into
//! [`motion_graphics::Font`](crate::motion_graphics::Font) glyphs without any
//! external font library.

use std::collections::{BTreeMap, BTreeSet};

use crate::motion_graphics::{
    Contour, FillRule, Font, FontBook, Glyph, GlyphCoverage, Path as GraphicsPath, Point,
};

use super::{Declaration, R};

const RASTER_EM: f64 = 28.0;

/// One parsed `@font-face` declaration referencing a family name and source URL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FontFaceRule {
    pub family: String,
    pub src_url: String,
}

/// Extract `(font-family, first url(...))` from a parsed CSS `@font-face`
/// declaration list.
pub fn parse_font_face_rule(decls: &[Declaration]) -> Option<FontFaceRule> {
    let mut family = None;
    let mut src_url = None;
    for decl in decls {
        match decl.property.as_str() {
            "font-family" => {
                let cleaned = clean_family_name(&decl.value);
                if !cleaned.is_empty() {
                    family = Some(cleaned);
                }
            }
            "src" => {
                if let Some(url) = extract_first_css_url(&decl.value) {
                    src_url = Some(url);
                }
            }
            _ => {}
        }
    }
    Some(FontFaceRule {
        family: family?,
        src_url: src_url?,
    })
}

/// Normalize a CSS `font-family` token (strip quotes, lowercase for lookup).
pub fn clean_family_name(raw: &str) -> String {
    raw.trim()
        .trim_matches(|c| c == '"' || c == '\'')
        .trim()
        .to_ascii_lowercase()
}

/// Resolve the active `Font` for a CSS `font-family` stack from `FontBook`,
/// falling back to the built-in `"default"` font.
pub fn resolve_font<'a>(book: &'a FontBook, font_family: &str, fallback: &'a Font) -> &'a Font {
    for part in font_family.split(',') {
        let name = clean_family_name(part);
        if name.is_empty() {
            continue;
        }
        if let Some(font) = book.font(&name) {
            return font;
        }
    }
    fallback
}

/// Effective design em-height of a `Font` so `TextLayout::scale = font_size / em`.
pub fn font_em_height(font: &Font) -> f64 {
    let mut best = 0.0f64;
    for glyph in font.glyphs.values() {
        let h = glyph.ascent + glyph.descent;
        if h > best {
            best = h;
        }
    }
    if best > 0.5 {
        best
    } else {
        7.0
    }
}

fn extract_first_css_url(value: &str) -> Option<String> {
    let lower = value.to_ascii_lowercase();
    let idx = lower.find("url(")?;
    let rest = &value[idx + 4..];
    let end = rest.find(')')?;
    let inner = rest[..end]
        .trim()
        .trim_matches(|c| c == '"' || c == '\'')
        .trim();
    if inner.is_empty() {
        None
    } else {
        Some(inner.to_string())
    }
}

fn be_u16(data: &[u8], off: usize) -> Option<u16> {
    let b = data.get(off..off + 2)?;
    Some(u16::from_be_bytes([b[0], b[1]]))
}

fn be_i16(data: &[u8], off: usize) -> Option<i16> {
    let b = data.get(off..off + 2)?;
    Some(i16::from_be_bytes([b[0], b[1]]))
}

fn be_u32(data: &[u8], off: usize) -> Option<u32> {
    let b = data.get(off..off + 4)?;
    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

/// Decode a TrueType (`.ttf` / `sfnt`) binary font into a `motion_graphics::Font`,
/// copying fallback glyphs from `fallback` for any ASCII characters not mapped
/// by the font so mixed text never drops letters.
pub fn decode_truetype_font(bytes: &[u8], fallback: &Font) -> R<Font> {
    decode_face(bytes, fallback, None)
}

pub(super) fn decode_face(
    bytes: &[u8],
    fallback: &Font,
    needed: Option<&BTreeSet<char>>,
) -> R<Font> {
    if bytes.starts_with(b"wOFF") || bytes.starts_with(b"wOF2") {
        let unpacked = super::woff::unpack(bytes)?;
        let tables = unpacked.iter().map(|(&k, v)| (k, v.as_slice())).collect();
        return decode_tables(tables, fallback, needed);
    }
    if bytes.len() < 12 {
        return Err("font binary is too short for sfnt header".into());
    }
    let sfnt = &bytes[0..4];
    if sfnt != [0x00, 0x01, 0x00, 0x00] && sfnt != b"true" {
        return Err("font binary is not a TrueType (sfnt) outline font".into());
    }
    let num_tables = be_u16(bytes, 4).ok_or("truncated sfnt numTables")? as usize;
    if 12 + num_tables * 16 > bytes.len() {
        return Err("truncated sfnt table directory".into());
    }
    let mut tables: BTreeMap<[u8; 4], &[u8]> = BTreeMap::new();
    for i in 0..num_tables {
        let base = 12 + i * 16;
        let tag = [
            bytes[base],
            bytes[base + 1],
            bytes[base + 2],
            bytes[base + 3],
        ];
        let offset = be_u32(bytes, base + 8).ok_or("truncated table offset")? as usize;
        let length = be_u32(bytes, base + 12).ok_or("truncated table length")? as usize;
        if let Some(slice) = bytes.get(offset..offset.saturating_add(length)) {
            tables.insert(tag, slice);
        }
    }

    decode_tables(tables, fallback, needed)
}

fn decode_tables(
    tables: BTreeMap<[u8; 4], &[u8]>,
    fallback: &Font,
    needed: Option<&BTreeSet<char>>,
) -> R<Font> {
    let head = *tables
        .get(b"head")
        .ok_or("TrueType font missing head table")?;
    let maxp = *tables
        .get(b"maxp")
        .ok_or("TrueType font missing maxp table")?;
    let hhea = *tables
        .get(b"hhea")
        .ok_or("TrueType font missing hhea table")?;
    let hmtx = *tables
        .get(b"hmtx")
        .ok_or("TrueType font missing hmtx table")?;
    let cmap = *tables
        .get(b"cmap")
        .ok_or("TrueType font missing cmap table")?;
    let loca = *tables
        .get(b"loca")
        .ok_or("TrueType font missing loca table")?;
    let glyf = *tables
        .get(b"glyf")
        .ok_or("TrueType font missing glyf table")?;

    let units_per_em = be_u16(head, 18).ok_or("truncated head.unitsPerEm")? as f64;
    if units_per_em < 16.0 {
        return Err("invalid TrueType unitsPerEm".into());
    }
    let index_to_loc_format = be_i16(head, 50).ok_or("truncated head.indexToLocFormat")?;
    let ascender = f64::from(be_i16(hhea, 4).ok_or("truncated hhea.ascender")?).max(1.0);
    let descender = f64::from(be_i16(hhea, 6).ok_or("truncated hhea.descender")?).min(0.0);
    let num_h_metrics = be_u16(hhea, 34).ok_or("truncated hhea.numberOfHMetrics")? as usize;
    let num_glyphs = be_u16(maxp, 4).ok_or("truncated maxp.numGlyphs")? as usize;
    if num_glyphs == 0 {
        return Err("TrueType font contains zero glyphs".into());
    }

    let char_to_gid = parse_cmap(cmap)?;
    if !char_to_gid.iter().any(|(_, gid)| *gid < num_glyphs) {
        return Err("TrueType font cmap mapped no decodable characters".into());
    }
    let scale = RASTER_EM / units_per_em;
    let total_v = (ascender - descender).max(units_per_em);
    let ascent_px = (ascender * scale).max(1.0);
    let descent_px = ((-descender) * scale).max(0.0);
    let cell_h = ((total_v * scale).ceil() as u32).clamp(8, 64);

    let mut font = Font::new();
    // Pre-populate fallback glyphs scaled to this font's em-height so any
    // unmapped characters remain legible at consistent size.
    let fb_scale = (ascent_px + descent_px) / font_em_height(fallback);
    for (&ch, fb_glyph) in &fallback.glyphs {
        if let GlyphCoverage::Bitmap {
            width,
            height,
            data,
        } = &fb_glyph.coverage
        {
            let nw = ((*width as f64 * fb_scale).round() as u32).max(1);
            let nh = ((*height as f64 * fb_scale).round() as u32).max(1);
            let mut resampled = vec![0.0f64; (nw * nh) as usize];
            for r in 0..nh {
                let sr = ((r as f64 / nh as f64) * (*height as f64)).floor() as u32;
                let sr = sr.min(height.saturating_sub(1));
                for c in 0..nw {
                    let sc = ((c as f64 / nw as f64) * (*width as f64)).floor() as u32;
                    let sc = sc.min(width.saturating_sub(1));
                    resampled[(r * nw + c) as usize] = data[(sr * *width + sc) as usize];
                }
            }
            font.insert(
                ch,
                Glyph::new(
                    fb_glyph.advance * fb_scale,
                    ascent_px,
                    descent_px,
                    GlyphCoverage::Bitmap {
                        width: nw,
                        height: nh,
                        data: resampled,
                    },
                ),
            );
        }
    }

    // A page needs only the current document's glyphs, regardless of their
    // position in the character map.
    for (ch, gid) in char_to_gid {
        if gid >= num_glyphs || needed.is_some_and(|set| !set.contains(&ch)) {
            continue;
        }
        let adv_units = read_advance_width(hmtx, num_h_metrics, gid) as f64;
        let advance_px = (adv_units * scale).max(1.0);
        let contours = extract_glyph_contours(glyf, loca, index_to_loc_format, num_glyphs, gid, 0);
        if contours.is_empty() {
            let w = (advance_px.ceil() as u32).clamp(1, 64);
            font.insert(
                ch,
                Glyph::new(
                    advance_px,
                    ascent_px,
                    descent_px,
                    GlyphCoverage::Bitmap {
                        width: w,
                        height: cell_h,
                        data: vec![0.0; (w * cell_h) as usize],
                    },
                ),
            );
            continue;
        }

        let mut max_x = advance_px;
        let mut path_contours = Vec::with_capacity(contours.len());
        for pts in contours {
            let mut poly = Vec::new();
            let n = pts.len();
            if n < 2 {
                continue;
            }
            for i in 0..n {
                let (x0, y0, on0) = pts[i];
                let (x1, y1, on1) = pts[(i + 1) % n];
                let to_pt = |x: f64, y: f64| {
                    let px = x * scale;
                    let py = (ascender - y) * scale;
                    Point::new(px, py)
                };
                if on0 && on1 {
                    let p0 = to_pt(x0, y0);
                    max_x = max_x.max(p0.x + 1.0);
                    poly.push(p0);
                } else if !on0 {
                    let prev = pts[(i + n - 1) % n];
                    let start = if prev.2 {
                        to_pt(prev.0, prev.1)
                    } else {
                        to_pt((prev.0 + x0) * 0.5, (prev.1 + y0) * 0.5)
                    };
                    let ctrl = to_pt(x0, y0);
                    let end = if on1 {
                        to_pt(x1, y1)
                    } else {
                        to_pt((x0 + x1) * 0.5, (y0 + y1) * 0.5)
                    };
                    for step in 0..6 {
                        let t = step as f64 / 6.0;
                        let inv = 1.0 - t;
                        let px = inv * inv * start.x + 2.0 * inv * t * ctrl.x + t * t * end.x;
                        let py = inv * inv * start.y + 2.0 * inv * t * ctrl.y + t * t * end.y;
                        max_x = max_x.max(px + 1.0);
                        poly.push(Point::new(px, py));
                    }
                }
            }
            if poly.len() >= 3 {
                path_contours.push(Contour::new(poly, true));
            }
        }

        let cell_w = (max_x.ceil() as u32).clamp(2, 64);
        let path = GraphicsPath::new(path_contours);
        let cov = path.rasterize(cell_w, cell_h, FillRule::NonZero);
        let mut data = Vec::with_capacity((cell_w * cell_h) as usize);
        for row in 0..cell_h {
            for col in 0..cell_w {
                data.push(cov.value(col, row).clamp(0.0, 1.0));
            }
        }
        font.insert(
            ch,
            Glyph::new(
                advance_px,
                ascent_px,
                descent_px,
                GlyphCoverage::Bitmap {
                    width: cell_w,
                    height: cell_h,
                    data,
                },
            ),
        );
    }
    Ok(font)
}

fn read_advance_width(hmtx: &[u8], num_h_metrics: usize, gid: usize) -> u16 {
    if num_h_metrics == 0 {
        return 500;
    }
    let idx = gid.min(num_h_metrics - 1);
    be_u16(hmtx, idx * 4).unwrap_or(500)
}

fn parse_cmap(cmap: &[u8]) -> R<Vec<(char, usize)>> {
    let num_tables = be_u16(cmap, 2).ok_or("truncated cmap header")? as usize;
    let mut best_offset = None;
    let mut best_priority = 0u8;
    for i in 0..num_tables {
        let base = 4 + i * 8;
        let Some(platform) = be_u16(cmap, base) else {
            break;
        };
        let Some(encoding) = be_u16(cmap, base + 2) else {
            break;
        };
        let Some(offset) = be_u32(cmap, base + 4) else {
            break;
        };
        let priority = match (platform, encoding) {
            (3, 10) | (0, 4) => 4,
            (3, 1) | (0, 3) => 3,
            (0, _) => 2,
            _ => 1,
        };
        if priority > best_priority {
            best_priority = priority;
            best_offset = Some(offset as usize);
        }
    }
    let sub_off = best_offset.ok_or("TrueType cmap contains no supported encoding subtable")?;
    let sub = cmap
        .get(sub_off..)
        .ok_or("TrueType cmap subtable out of bounds")?;
    let format = be_u16(sub, 0).ok_or("truncated cmap subtable format")?;
    let mut map = Vec::new();
    let mut previous_end = None;
    match format {
        4 => {
            let seg_count = (be_u16(sub, 6).ok_or("truncated cmap4 segCount")? / 2) as usize;
            let end_base = 14usize;
            let start_base = end_base + seg_count * 2 + 2;
            let delta_base = start_base + seg_count * 2;
            let range_base = delta_base + seg_count * 2;
            for seg in 0..seg_count {
                let Some(end_code) = be_u16(sub, end_base + seg * 2) else {
                    break;
                };
                let Some(start_code) = be_u16(sub, start_base + seg * 2) else {
                    break;
                };
                if start_code == 0xffff && end_code == 0xffff {
                    break;
                }
                if start_code > end_code
                    || previous_end.is_some_and(|end| end >= u32::from(start_code))
                {
                    return Err("Invalid cmap segment range".into());
                }
                previous_end = Some(u32::from(end_code));
                let delta = be_i16(sub, delta_base + seg * 2).unwrap_or(0);
                let range_off_pos = range_base + seg * 2;
                let range_off = be_u16(sub, range_off_pos).unwrap_or(0) as usize;
                for code in start_code..=end_code {
                    let Some(ch) = char::from_u32(u32::from(code)) else {
                        continue;
                    };
                    let gid = if range_off == 0 {
                        code.wrapping_add_signed(delta) as usize
                    } else {
                        let idx_pos =
                            range_off_pos + range_off + usize::from(code - start_code) * 2;
                        let raw = be_u16(sub, idx_pos).unwrap_or(0);
                        if raw == 0 {
                            0
                        } else {
                            raw.wrapping_add_signed(delta) as usize
                        }
                    };
                    if gid != 0 || code == 32 {
                        map.push((ch, gid));
                    }
                }
            }
        }
        12 => {
            let num_groups = be_u32(sub, 12).ok_or("truncated cmap12 numGroups")? as usize;
            for g in 0..num_groups {
                let base = 16 + g * 12;
                let Some(start_code) = be_u32(sub, base) else {
                    break;
                };
                let Some(end_code) = be_u32(sub, base + 4) else {
                    break;
                };
                let Some(start_gid) = be_u32(sub, base + 8) else {
                    break;
                };
                if start_code > end_code
                    || end_code > char::MAX as u32
                    || previous_end.is_some_and(|end| end >= start_code)
                {
                    return Err("Invalid cmap group range".into());
                }
                previous_end = Some(end_code);
                for code in start_code..=end_code {
                    if let Some(ch) = char::from_u32(code) {
                        let gid = start_gid
                            .checked_add(code - start_code)
                            .ok_or("cmap glyph overflow")?
                            as usize;
                        map.push((ch, gid));
                    }
                }
            }
        }
        other => return Err(format!("unsupported TrueType cmap format {other}")),
    }
    Ok(map)
}

fn glyph_slice<'a>(
    glyf: &'a [u8],
    loca: &[u8],
    index_to_loc_format: i16,
    num_glyphs: usize,
    gid: usize,
) -> Option<&'a [u8]> {
    if gid >= num_glyphs {
        return None;
    }
    let (start, end) = if index_to_loc_format == 0 {
        let s = usize::from(be_u16(loca, gid * 2)?) * 2;
        let e = usize::from(be_u16(loca, (gid + 1) * 2)?) * 2;
        (s, e)
    } else {
        let s = be_u32(loca, gid * 4)? as usize;
        let e = be_u32(loca, (gid + 1) * 4)? as usize;
        (s, e)
    };
    if end <= start || end > glyf.len() {
        return None;
    }
    Some(&glyf[start..end])
}

fn extract_glyph_contours(
    glyf: &[u8],
    loca: &[u8],
    index_to_loc_format: i16,
    num_glyphs: usize,
    gid: usize,
    depth: usize,
) -> Vec<Vec<(f64, f64, bool)>> {
    if depth > 4 {
        return Vec::new();
    }
    let Some(data) = glyph_slice(glyf, loca, index_to_loc_format, num_glyphs, gid) else {
        return Vec::new();
    };
    let Some(num_contours) = be_i16(data, 0) else {
        return Vec::new();
    };
    if num_contours == 0 {
        return Vec::new();
    }
    if num_contours < 0 {
        // Composite glyph.
        let mut out = Vec::new();
        let mut pos = 10usize;
        loop {
            let Some(flags) = be_u16(data, pos) else {
                break;
            };
            let Some(sub_gid) = be_u16(data, pos + 2) else {
                break;
            };
            pos += 4;
            let (dx, dy) = if (flags & 0x0001) != 0 {
                let x = be_i16(data, pos).unwrap_or(0) as f64;
                let y = be_i16(data, pos + 2).unwrap_or(0) as f64;
                pos += 4;
                (x, y)
            } else {
                let x = data.get(pos).copied().unwrap_or(0) as i8 as f64;
                let y = data.get(pos + 1).copied().unwrap_or(0) as i8 as f64;
                pos += 2;
                (x, y)
            };
            let mut sx = 1.0f64;
            let mut sy = 1.0f64;
            if (flags & 0x0008) != 0 {
                let s = f64::from(be_i16(data, pos).unwrap_or(16384)) / 16384.0;
                sx = s;
                sy = s;
                pos += 2;
            } else if (flags & 0x0040) != 0 {
                sx = f64::from(be_i16(data, pos).unwrap_or(16384)) / 16384.0;
                sy = f64::from(be_i16(data, pos + 2).unwrap_or(16384)) / 16384.0;
                pos += 4;
            } else if (flags & 0x0080) != 0 {
                sx = f64::from(be_i16(data, pos).unwrap_or(16384)) / 16384.0;
                sy = f64::from(be_i16(data, pos + 6).unwrap_or(16384)) / 16384.0;
                pos += 8;
            }
            for mut contour in extract_glyph_contours(
                glyf,
                loca,
                index_to_loc_format,
                num_glyphs,
                usize::from(sub_gid),
                depth + 1,
            ) {
                for pt in &mut contour {
                    pt.0 = pt.0 * sx + dx;
                    pt.1 = pt.1 * sy + dy;
                }
                out.push(contour);
            }
            if (flags & 0x0020) == 0 {
                break;
            }
        }
        return out;
    }

    let nc = num_contours as usize;
    let mut end_pts = Vec::with_capacity(nc);
    for i in 0..nc {
        let Some(ep) = be_u16(data, 10 + i * 2) else {
            return Vec::new();
        };
        end_pts.push(ep as usize);
    }
    let Some(&last_pt) = end_pts.last() else {
        return Vec::new();
    };
    let n_pts = last_pt + 1;
    let instr_pos = 10 + nc * 2;
    let Some(instr_len) = be_u16(data, instr_pos) else {
        return Vec::new();
    };
    let mut pos = instr_pos + 2 + usize::from(instr_len);

    // Read point flags.
    let mut flags = Vec::with_capacity(n_pts);
    while flags.len() < n_pts {
        let Some(&f) = data.get(pos) else {
            return Vec::new();
        };
        pos += 1;
        flags.push(f);
        if (f & 0x08) != 0 {
            let Some(&repeat) = data.get(pos) else {
                return Vec::new();
            };
            pos += 1;
            for _ in 0..repeat {
                if flags.len() < n_pts {
                    flags.push(f);
                }
            }
        }
    }

    // Read x coordinates.
    let mut xs = Vec::with_capacity(n_pts);
    let mut cur_x = 0i32;
    for &f in &flags {
        if (f & 0x02) != 0 {
            let Some(&d) = data.get(pos) else {
                return Vec::new();
            };
            pos += 1;
            if (f & 0x10) != 0 {
                cur_x += i32::from(d);
            } else {
                cur_x -= i32::from(d);
            }
        } else if (f & 0x10) == 0 {
            let Some(d) = be_i16(data, pos) else {
                return Vec::new();
            };
            pos += 2;
            cur_x += i32::from(d);
        }
        xs.push(f64::from(cur_x));
    }

    // Read y coordinates.
    let mut ys = Vec::with_capacity(n_pts);
    let mut cur_y = 0i32;
    for &f in &flags {
        if (f & 0x04) != 0 {
            let Some(&d) = data.get(pos) else {
                return Vec::new();
            };
            pos += 1;
            if (f & 0x20) != 0 {
                cur_y += i32::from(d);
            } else {
                cur_y -= i32::from(d);
            }
        } else if (f & 0x20) == 0 {
            let Some(d) = be_i16(data, pos) else {
                return Vec::new();
            };
            pos += 2;
            cur_y += i32::from(d);
        }
        ys.push(f64::from(cur_y));
    }

    let mut contours = Vec::with_capacity(nc);
    let mut start = 0usize;
    for end in end_pts {
        if end < start || end >= n_pts {
            break;
        }
        let mut pts = Vec::with_capacity(end - start + 1);
        for i in start..=end {
            pts.push((xs[i], ys[i], (flags[i] & 0x01) != 0));
        }
        contours.push(pts);
        start = end + 1;
    }
    contours
}
