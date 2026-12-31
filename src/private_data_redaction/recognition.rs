//! Local-contrast segmentation, connected ink runs and scale-normalized
//! glyph matching. Work stays in memory. Only category and geometry escape.
//! Exact fixed thresholds and their references are listed in
//! docs/private-data-redaction.md under "Detector numeric references".
use super::{
    mask::{stripes, Raster},
    reserve, Kind, Policy, Rect, R,
};
use crate::screen_capture::studio::{scene_sources::glyph_8x8, sources::glyph_5x7};
use std::sync::OnceLock;

const LIGHT: u8 = 1;
const DARK: u8 = 2;
const VISITED: u8 = 4;

pub(super) fn detect(policy: &Policy, picture: &impl Raster) -> R<Vec<(Rect, Kind)>> {
    let (w, h) = picture.size();
    if w == 0 || h == 0 {
        return Err("Empty redaction picture".into());
    }
    if h < policy.min_height {
        return Ok(Vec::new());
    }
    let bytes = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(12))
        .ok_or("Picture size overflow")?;
    let _lease = reserve(bytes)?;
    let mut ink = vec![0; w * h];
    // Estimate a local black and white point on each side of each cell.
    // The overlap keeps thin strokes on cell boundaries connected.
    // Sample width is min(4 * min_height, frame width), as documented.
    let cell = policy.min_height.saturating_mul(4).min(w);
    stripes(&mut ink, w, policy.workers, |base, stripe| {
        let mut luma = vec![0u8; w];
        for (row, mask) in stripe.chunks_mut(w).enumerate() {
            // ITU-R BT.709-6 item 3.5 gives 0.2126/0.7152/0.0722 luma
            // weights. [54, 183, 19] / 256 is the documented fixed-point
            // approximation used here; it maps 16-bit RGB to full-range 8-bit
            // luma, whose exact delta range is 0 through 255.
            let mut lo = 255;
            let mut hi = 0;
            for (x, out) in luma.iter_mut().enumerate() {
                let [r, g, b] = picture.rgb((base + row) * w + x).map(u32::from);
                *out = ((54 * r + 183 * g + 19 * b) >> 16) as u8;
                lo = lo.min(*out);
                hi = hi.max(*out);
            }
            if usize::from(hi - lo) < policy.contrast {
                continue;
            }
            // Each partition spans `cell`; its luma window spans the current
            // partition plus up to one `cell` on either side, clipped to frame.
            for (index, chunk) in mask.chunks_mut(cell).enumerate() {
                let x = index * cell;
                let sample_end = x.saturating_add(cell.saturating_mul(2)).min(w);
                let samples = &luma[x.saturating_sub(cell)..sample_end];
                let low = *samples.iter().min().unwrap();
                let high = *samples.iter().max().unwrap();
                if usize::from(high - low) < policy.contrast {
                    continue;
                }
                let pivot = low + (high - low) / 2;
                for (i, p) in chunk.iter_mut().enumerate() {
                    *p = if luma[x + i] > pivot { LIGHT } else { DARK };
                }
            }
        }
    })?;

    let mut pieces = [Vec::new(), Vec::new()];
    let mut stack = Vec::new();
    for i in 0..ink.len() {
        let polarity = ink[i];
        if !matches!(polarity, LIGHT | DARK) {
            continue;
        }
        let area = component(&mut ink, w, h, i, polarity, &mut stack);
        if area.width() <= area.height() * 2 || area.height() < policy.min_height {
            pieces[polarity as usize - 1].push(area);
        }
    }
    let mut found = Vec::new();
    for (polarity, parts) in pieces.iter_mut().enumerate() {
        lines(parts, policy.min_height, |rects| {
            let glyphs: Vec<_> = rects
                .iter()
                .map(|&r| classify(r, &ink, w, polarity as u8 + 1))
                .collect();
            recognize(&glyphs, policy, &mut found);
        });
    }
    found.sort_by_key(|(r, _)| (r.y, r.x));
    Ok(found)
}

// Span flood fill avoids storing a stack entry for every pixel and joins
// diagonals, including one-pixel stems on small raster fonts.
fn component(
    ink: &mut [u8],
    w: usize,
    h: usize,
    i: usize,
    polarity: u8,
    stack: &mut Vec<usize>,
) -> Rect {
    let mut bounds = Rect {
        x: i % w,
        y: i / w,
        end_x: i % w + 1,
        end_y: i / w + 1,
    };
    stack.push(i);
    while let Some(at) = stack.pop() {
        if ink[at] != polarity {
            continue;
        }
        let y = at / w;
        let base = y * w;
        let (mut left, mut right) = (at - base, at - base + 1);
        while left > 0 && ink[base + left - 1] == polarity {
            left -= 1;
        }
        while right < w && ink[base + right] == polarity {
            right += 1;
        }
        ink[base + left..base + right].fill(polarity | VISITED);
        bounds = bounds.union(Rect {
            x: left,
            y,
            end_x: right,
            end_y: y + 1,
        });
        let neighbors = [y.checked_sub(1), y.checked_add(1).filter(|row| *row < h)];
        for row in neighbors.into_iter().flatten() {
            let mut inside = false;
            for x in left.saturating_sub(1)..right.saturating_add(1).min(w) {
                let val = ink[row * w + x] == polarity;
                if val && !inside {
                    stack.push(row * w + x);
                }
                inside = val;
            }
        }
    }
    bounds
}

fn center(r: Rect) -> usize {
    (r.y + r.end_y) / 2
}

// Group by text height and baseline rather than a projection across the
// entire desktop. Separate panels may have unrelated text on the same rows.
fn lines(pieces: &mut [Rect], min_height: usize, mut consume: impl FnMut(&[Rect])) {
    pieces.sort_unstable_by_key(|&r| (center(r), r.x));
    let mut used = vec![false; pieces.len()];
    let mut line = Vec::new();
    for (index, &seed) in pieces.iter().enumerate() {
        if used[index] || seed.height() < min_height {
            continue;
        }
        let h = seed.height();
        let top = seed.y.saturating_sub(h / 4);
        let bottom = seed.end_y + h / 4;
        let start = pieces.partition_point(|&r| center(r) < top);
        line.clear();
        for (j, &r) in pieces.iter().enumerate().skip(start) {
            if center(r) > bottom {
                break;
            }
            if used[j] || r.height() * 2 > h * 3 || r.width() > h * 2 {
                continue;
            }
            if r.height() * 2 >= h && center(r).abs_diff(center(seed)) * 5 > h * 2 {
                continue;
            }
            used[j] = true;
            line.push(r);
        }
        // The h/4 search band, 1.5h join gap, 1.5h/2h/0.4h geometry filters,
        // and 5/3 component criteria are listed in the feature docs.
        if line.len() < 5 {
            continue;
        }
        line.sort_unstable_by_key(|r| r.x);
        let mut merged: Vec<Rect> = Vec::new();
        for &r in &line {
            if let Some(last) = merged.last_mut() {
                if r.x < last.end_x {
                    *last = last.union(r);
                    continue;
                }
            }
            merged.push(r);
        }
        // Punctuation can seed a line. Derive spacing from the actual glyphs
        // so a short plus sign cannot split off a telephone country code.
        let height = merged.iter().map(|r| r.height()).max().unwrap_or(h);
        for group in merged.chunk_by(|a, b| b.x.saturating_sub(a.end_x) * 2 <= height * 3) {
            if group.len() >= 5 && group.iter().filter(|r| r.height() >= min_height).count() >= 3 {
                consume(group);
            }
        }
    }
}

// Sample ink at the centres of a 9 by 14 grid. 126 bits fit in one word,
// independent of the physical size of the type on the display. See the
// documented detector grid in docs/private-data-redaction.md.
fn signature(w: usize, h: usize, mut pixel: impl FnMut(usize, usize) -> bool) -> u128 {
    let mut bits = 0;
    for y in 0..14 {
        for x in 0..9 {
            bits = bits << 1 | u128::from(pixel((2 * x + 1) * w / 18, (2 * y + 1) * h / 28));
        }
    }
    bits
}

struct Template {
    ch: u8,
    shape: u128,
    ratio: f64,
}

fn templates() -> &'static [Template] {
    static FACES: OnceLock<Vec<Template>> = OnceLock::new();
    FACES.get_or_init(|| {
        let mut result = Vec::new();
        let mut insert = |ch: u8, rows: &[u8]| {
            let Some(top) = rows.iter().position(|&b| b != 0) else {
                return;
            };
            let bottom = rows.iter().rposition(|&b| b != 0).unwrap() + 1;
            let bits = rows.iter().fold(0u8, |a, b| a | b);
            let left = bits.leading_zeros() as usize;
            let w = 8 - left - bits.trailing_zeros() as usize;
            let h = bottom - top;
            let shape = signature(w, h, |x, y| rows[top + y] & (128 >> (left + x)) != 0);
            result.push(Template {
                ch,
                shape,
                ratio: w as f64 / h as f64,
            });
        };
        for ch in b'!'..=b'~' {
            insert(ch, &glyph_5x7(ch as char));
            insert(ch, &glyph_8x8(ch as char));
            insert(ch, disc_library::ui_font::glyph_6x9(ch as char).0);
        }
        // Alternate unslashed zero, open four, stem and round at-sign forms.
        insert(b'0', &[14, 17, 17, 17, 17, 17, 14]);
        insert(b'1', &[2, 6, 2, 2, 2, 2, 2]);
        insert(b'1', &[1, 1, 1, 1, 1, 1, 1]);
        insert(b'2', &[14, 17, 1, 2, 4, 8, 31]);
        insert(b'3', &[30, 1, 1, 14, 1, 1, 30]);
        insert(b'4', &[2, 6, 10, 18, 31, 2, 2]);
        insert(b'4', &[2, 4, 8, 18, 31, 2, 2]);
        insert(b'7', &[31, 1, 2, 4, 8, 8, 8]);
        insert(b'@', &[60, 66, 157, 165, 165, 158, 64, 62]);
        insert(b'@', &[62, 65, 93, 85, 95, 64, 62]);
        result
    })
}

#[derive(Debug)]
struct Glyph {
    area: Rect,
    best: u8,
    best_distance: f64,
    digit: u8,
    distance: f64,
    at: f64,
}

fn classify(area: Rect, pixels: &[u8], stride: usize, polarity: u8) -> Glyph {
    let shape = signature(area.width(), area.height(), |x, y| {
        pixels[(area.y + y) * stride + area.x + x] & 3 == polarity
    });
    let ratio = area.width() as f64 / area.height() as f64;
    let mut glyph = Glyph {
        area,
        best: 0,
        best_distance: f64::INFINITY,
        digit: 0,
        distance: f64::INFINITY,
        at: f64::INFINITY,
    };
    for t in templates() {
        // The docs record the 126-bit normalization and 0.16 aspect-ratio weight.
        let difference =
            (shape ^ t.shape).count_ones() as f64 / 126.0 + (ratio - t.ratio).abs() * 0.16;
        if difference < glyph.best_distance {
            glyph.best = t.ch;
            glyph.best_distance = difference;
        }
        if t.ch.is_ascii_digit() && difference < glyph.distance {
            glyph.digit = t.ch - b'0';
            glyph.distance = difference;
        }
        if t.ch == b'@' {
            glyph.at = glyph.at.min(difference);
        }
    }
    glyph
}

fn luhn(digits: &[u8]) -> bool {
    let sum: u32 = digits
        .iter()
        .rev()
        .enumerate()
        .map(|(i, &digit)| {
            let v = u32::from(digit);
            if i % 2 == 0 {
                v
            } else if v > 4 {
                2 * v - 9
            } else {
                2 * v
            }
        })
        .sum();
    sum % 10 == 0
}

fn bounds(group: &[Glyph]) -> Rect {
    group.iter().map(|g| g.area).reduce(Rect::union).unwrap()
}

fn recognize(line: &[Glyph], policy: &Policy, out: &mut Vec<(Rect, Kind)>) {
    let mut heights: Vec<_> = line.iter().map(|g| g.area.height()).collect();
    heights.sort_unstable();
    // Use the documented floor(2N/3) height order statistic as line scale.
    let h = heights[heights.len() * 2 / 3];
    if h < policy.min_height {
        return;
    }
    let gap = |i: usize| line[i].area.x.saturating_sub(line[i - 1].area.end_x);
    // The documented baseline is two thirds of the chosen glyph-row height.
    let baseline = bounds(line).y + h * 2 / 3;
    // Punctuation dots are under half the reference height and width, and
    // their lower edge reaches the two-thirds baseline (see the docs table).
    let dot =
        |g: &Glyph| g.area.height() * 2 < h && g.area.width() * 2 <= h && g.area.end_y >= baseline;
    if policy.emails {
        // Email glyph shape, width, height, look-ahead and gap thresholds are
        // listed in the "Detector numeric references" documentation table.
        for (i, g) in line.iter().enumerate().skip(1) {
            let likely_at =
                g.best == b'@' || (g.at <= policy.tolerance && g.area.width() * 10 >= h * 9);
            if !likely_at || g.area.height() * 5 < h * 4 || i + 3 >= line.len() {
                continue;
            }
            let mut start = i;
            while start > 0
                && (gap(start) * 4 <= h * 3 || dot(&line[start - 1]) || dot(&line[start]))
            {
                if line[start - 1].best == b':' && !dot(&line[start - 1]) {
                    break;
                }
                start -= 1;
            }
            let mut end = i + 1;
            let mut last_dot = None;
            while end < line.len()
                && (gap(end) * 4 <= h * 3 || dot(&line[end]) || dot(&line[end - 1]))
            {
                if dot(&line[end]) && end > i + 1 {
                    last_dot = Some(end);
                }
                end += 1;
            }
            if start < i && last_dot.is_some_and(|d| d + 1 < end) {
                let area = bounds(&line[start..end]);
                if !out.iter().any(|&(r, k)| k == Kind::Email && r == area) {
                    out.push((area, Kind::Email));
                }
            }
        }
    }
    if !(policy.phones || policy.cards) {
        return;
    }
    let narrow_one =
        |g: &Glyph| g.digit == 1 && matches!(g.best, b'l' | b'I' | b'|') && g.area.width() * 2 <= h;
    let numeric = |g: &Glyph| {
        // The 0.75h/1.0h geometry tests and 1.35/0.45/0.65 tolerance factors
        // are documented. Edge smoothing permits only close competing glyphs.
        g.area.height() * 4 >= h * 3
            && g.area.width() <= h
            && g.distance <= policy.tolerance * 1.35
            && (narrow_one(g) || g.distance <= g.best_distance + policy.tolerance * 0.45)
    };
    let separator =
        |g: &Glyph| g.area.height() * 2 <= h || matches!(g.best, b'(' | b')' | b'+' | b'-');
    let mut i = 0;
    while i < line.len() {
        if !numeric(&line[i]) {
            i += 1;
            continue;
        }
        let mut start = i;
        let mut digits = Vec::new();
        let mut certain = 0;
        let mut end = i;
        while i < line.len() {
            let g = &line[i];
            if i > start && gap(i) * 2 > h * 3 {
                break;
            }
            if separator(g) {
                if g.best == b'+' && !digits.is_empty() {
                    break;
                }
            } else if numeric(g) {
                digits.push(g.digit);
                if g.best.is_ascii_digit()
                    || g.distance <= policy.tolerance * 0.65
                    || (narrow_one(g) && g.distance <= policy.tolerance)
                {
                    certain += 1;
                }
                end = i + 1;
            } else {
                break;
            }
            i += 1;
        }
        // The 7-digit detector floor, 50% certainty threshold, 15-digit phone
        // limit (ITU-T E.164), and 12–19 card range are documented above.
        if digits.len() < 7 || certain * 2 < digits.len() {
            continue;
        }
        while start > 0 && matches!(line[start - 1].best, b'+' | b'(') {
            start -= 1;
        }
        let international = line[start].best == b'+';
        // The documented PAN range is 12–19: twelve requires Luhn, while
        // thirteen through nineteen are conservatively covered without it.
        let payment = (12..=19).contains(&digits.len())
            && !international
            && (luhn(&digits) || digits.len() >= 13);
        let kind = if payment && policy.cards {
            Kind::Card
        } else if !payment && digits.len() <= 15 && policy.phones {
            Kind::Phone
        } else {
            continue;
        };
        out.push((bounds(&line[start..end]), kind));
    }
}
