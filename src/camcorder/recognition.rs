//! Segment text in the source raster, then compare normalized ink patterns.
//! Templates come from the same bitmap faces as the title and slate tools,
//! plus rectangular seven-segment displays. No font files or models are read.
use super::{check_cancel, Options, R};
use disc_library::motion_graphics::{FontBook, GlyphCoverage};
use std::sync::{atomic::AtomicBool, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Region([f64; 4]);

pub(super) fn regions(spec: &str) -> R<Vec<Region>> {
    if spec.trim() == "off" {
        return Ok(Vec::new());
    }
    let mut result = Vec::new();
    for token in spec.split(';').map(str::trim) {
        let [x, y, w, h] = match token {
            "full" => [0., 0., 100., 100.],
            "center" => [0., 15., 100., 70.],
            "top" => [0., 0., 100., 50.],
            "bottom" => [0., 50., 100., 50.],
            "top_left" => [0., 0., 50., 50.],
            "top_right" => [50., 0., 50., 50.],
            "bottom_left" => [0., 50., 50., 50.],
            "bottom_right" => [50., 50., 50., 50.],
            rect => rect.split(',').map(|n| n.trim().parse::<f64>())
                .collect::<Result<Vec<_>,_>>().ok().and_then(|v| v.try_into().ok())
                .ok_or_else(|| format!("Invalid region {token:?}. Use full, center, top, bottom, a corner, off, or x,y,width,height in percent."))?,
        };
        if !(x >= 0. && y >= 0. && w > 0. && h > 0. && x + w <= 100. && y + h <= 100.) {
            return Err(format!("Region {token:?} must lie inside the picture"));
        }
        let region = Region([x, y, w, h]);
        if !result.contains(&region) {
            result.push(region);
        }
    }
    Ok(result)
}

#[derive(Clone, Copy, Debug)]
struct Rect {
    x: usize,
    y: usize,
    right: usize,
    bottom: usize,
}

impl Rect {
    fn w(self) -> usize {
        self.right - self.x
    }
    fn h(self) -> usize {
        self.bottom - self.y
    }
    fn join(self, b: Self) -> Self {
        Self {
            x: self.x.min(b.x),
            y: self.y.min(b.y),
            right: self.right.max(b.right),
            bottom: self.bottom.max(b.bottom),
        }
    }
}

impl Region {
    fn bounds(self, width: usize, height: usize) -> Rect {
        let [x, y, w, h] = self.0;
        Rect {
            x: (x * width as f64 / 100.) as usize,
            y: (y * height as f64 / 100.) as usize,
            right: (((x + w) * width as f64 / 100.).ceil() as usize).min(width),
            bottom: (((y + h) * height as f64 / 100.).ceil() as usize).min(height),
        }
    }
}

// A normalized sample fits one integer. Compare whole masks with XOR and
// population count, retaining the original aspect to separate 1 from I.
fn normalized(r: Rect, ink: impl Fn(usize, usize) -> bool) -> u128 {
    let mut bits = 0;
    for row in 0..14 {
        for col in 0..9 {
            bits = bits << 1
                | u128::from(ink(
                    r.x + (2 * col + 1) * r.w() / 18,
                    r.y + (2 * row + 1) * r.h() / 28,
                ));
        }
    }
    bits
}

struct Template {
    ch: char,
    bits: u128,
    aspect: usize,
}

fn templates() -> &'static [Template] {
    static TEMPLATES: OnceLock<Vec<Template>> = OnceLock::new();
    TEMPLATES.get_or_init(|| {
        let mut bank = Vec::new();
        let mut add = |ch, w, h, ink: &dyn Fn(usize, usize) -> bool| {
            let mut bounds = Rect {
                x: w,
                y: h,
                right: 0,
                bottom: 0,
            };
            for y in 0..h {
                for x in 0..w {
                    if ink(x, y) {
                        bounds = bounds.join(Rect {
                            x,
                            y,
                            right: x + 1,
                            bottom: y + 1,
                        });
                    }
                }
            }
            if bounds.right != 0 {
                let bits = normalized(bounds, ink);
                bank.push(Template {
                    ch,
                    bits,
                    aspect: 100 * bounds.w() / bounds.h(),
                });
            }
        };
        let book = FontBook::new();
        let face = book.font("default").unwrap();
        for ch in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/\\&!?+()".chars() {
            let cols = crate::timecode_slate::glyph_of(ch);
            add(ch, 5, 7, &|x, y| cols[x] & (1 << y) != 0);
            let (rows, _) = disc_library::ui_font::glyph_6x9(ch);
            add(ch, 6, 9, &|x, y| rows[y] & (32 >> x) != 0);
            if let Some(glyph) = face.glyphs.get(&ch) {
                if let GlyphCoverage::Bitmap {
                    width,
                    height,
                    data,
                } = &glyph.coverage
                {
                    add(ch, *width as usize, *height as usize, &|x, y| {
                        data[y * *width as usize + x] > 0.5
                    });
                }
            }
        }
        for ch in 'a'..='z' {
            let (rows, _) = disc_library::ui_font::glyph_6x9(ch);
            add(ch, 6, 9, &|x, y| rows[y] & (32 >> x) != 0);
        }
        // Bits in clockwise order from the top, then the centre bar.
        for (d, mask) in [63, 6, 91, 79, 102, 109, 125, 7, 127, 111]
            .into_iter()
            .enumerate()
        {
            for height in [7, 9] {
                add(char::from(b'0' + d as u8), 5, height, &|x, y| {
                    let bar = if x == 0 {
                        if y < height / 2 {
                            32
                        } else if y > height / 2 {
                            16
                        } else {
                            0
                        }
                    } else if x == 4 {
                        if y < height / 2 {
                            2
                        } else if y > height / 2 {
                            4
                        } else {
                            0
                        }
                    } else if y == 0 {
                        1
                    } else if y == height - 1 {
                        8
                    } else if y == height / 2 {
                        64
                    } else {
                        0
                    };
                    mask & bar != 0
                });
            }
        }
        bank
    })
}

fn glyph(mask: &[u8], stride: usize, r: Rect, line: Rect) -> (char, usize) {
    let h = line.h();
    if r.h() * 2 < h {
        let ch = if r.w() > 2 * r.h() {
            '-'
        } else if (r.y - line.y) * 2 > h {
            if r.h() > r.w() && (r.y..r.bottom).any(|y| mask[y * stride + r.right - 1] == 0) {
                ','
            } else {
                '.'
            }
        } else {
            '\''
        };
        return (ch, 100);
    }
    let ink = |x: usize, y: usize| mask[y * stride + x] != 0;
    if r.w() * 2 < r.h() {
        let blank = (r.y..r.bottom)
            .filter(|&y| (r.x..r.right).all(|x| !ink(x, y)))
            .count();
        if blank * 5 >= r.h() && r.h() < h {
            return (':', 100);
        }
    }
    let bits = normalized(r, ink);
    let aspect = 100 * r.w() / r.h();
    let mut best = ('?', 0);
    for t in templates() {
        let mismatch = (bits ^ t.bits).count_ones() as usize;
        let aspect_loss = t.aspect.abs_diff(aspect) * 20 / t.aspect.max(aspect).max(1);
        let score = 100usize.saturating_sub((100 * mismatch + 63) / 126 + aspect_loss);
        if score > best.1 {
            best = (t.ch, score);
        }
    }
    best
}

#[derive(Debug)]
pub(super) struct Line {
    pub text: String,
    pub confidence: usize,
    pub timestamp: bool,
    pub title: bool,
    bounds: Rect,
}

// Flood horizontal runs, looking one pixel past both ends on adjacent
// scanlines to keep diagonal strokes connected. This visits large solid
// backgrounds without pushing an entry per pixel onto the work stack.
fn components(mask: &mut [u8], w: usize, cancel: Option<&AtomicBool>) -> R<Vec<Rect>> {
    let mut result = Vec::new();
    let mut queue = Vec::new();
    let h = mask.len() / w;
    let add_run = |mask: &mut [u8], x: usize, y: usize| {
        let line = &mut mask[y * w..(y + 1) * w];
        let mut left = x;
        let mut right = x + 1;
        while left > 0 && line[left - 1] == 1 {
            left -= 1;
        }
        while right < w && line[right] == 1 {
            right += 1;
        }
        line[left..right].fill(2);
        Rect {
            x: left,
            right,
            y,
            bottom: y + 1,
        }
    };
    for pos in 0..mask.len() {
        if pos % w == 0 {
            check_cancel(cancel)?;
        }
        if mask[pos] != 1 {
            continue;
        }
        let mut r = add_run(mask, pos % w, pos / w);
        queue.push(r);
        while let Some(run) = queue.pop() {
            check_cancel(cancel)?;
            for y in [run.y.wrapping_sub(1), run.bottom] {
                if y >= h {
                    continue;
                }
                let mut x = run.x.saturating_sub(1);
                while x < w && x <= run.right {
                    if mask[y * w + x] == 1 {
                        let neighbour = add_run(mask, x, y);
                        x = neighbour.right;
                        r = r.join(neighbour);
                        queue.push(neighbour);
                    } else {
                        x += 1;
                    }
                }
            }
        }
        if r.w() < w {
            result.push(r);
        }
    }
    result.sort_unstable_by_key(|r| (r.y, r.x));
    Ok(result)
}

// Compression and proportional spacing can close the last column of air
// between two characters. Accept a seam only when both resulting characters
// fit better individually than the single wide shape.
fn split_pair(
    mask: &[u8],
    stride: usize,
    r: Rect,
    row: Rect,
    single: usize,
) -> Option<[(char, usize); 2]> {
    if r.w() < row.h() || r.w() * 2 > row.h() * 3 || r.h() * 4 < row.h() * 3 {
        return None;
    }
    let mut best = None;
    let mut score = single * 2;
    let margin = (r.w() / 5).max(1);
    for seam in r.x + margin..=r.right - margin {
        let cross = (r.y..r.bottom)
            .filter(|y| {
                let pos = y * stride + seam;
                mask[pos - 1] != 0 && mask[pos] != 0
            })
            .count();
        if cross * 2 > r.h() {
            continue;
        }
        let first = glyph(mask, stride, Rect { right: seam, ..r }, row);
        let second = glyph(mask, stride, Rect { x: seam, ..r }, row);
        if first.1.min(second.1) > single && first.1 + second.1 > score {
            best = Some([first, second]);
            score = first.1 + second.1;
        }
    }
    best
}

fn read_line(
    mask: &[u8],
    area: Rect,
    row: Rect,
    boxes: &[Rect],
    options: &Options,
) -> Option<Line> {
    let mut text = String::new();
    let mut sum = 0;
    let mut count = 0;
    let mut min = 100;
    let mut right = boxes.first()?.x;
    for &r in boxes {
        let (ch, score) = glyph(mask, area.w(), r, row);
        // A right-aligned segmented 1 leaves an empty left half-cell.
        let space = if ch == '1' && r.w() * 4 < r.h() {
            row.h() * 3 / 4
        } else {
            row.h() / 2
        };
        if r.x.saturating_sub(right) > space && !text.is_empty() {
            text.push(' ');
        }
        let pair = split_pair(mask, area.w(), r, row, score);
        let single = [(ch, score)];
        let letters = pair.as_ref().map_or(single.as_slice(), |p| p.as_slice());
        for &(ch, score) in letters {
            text.push(ch);
            sum += score;
            min = min.min(score);
            count += 1;
        }
        right = r.right;
    }
    let confidence = sum / count;
    if confidence < options.confidence || min * 4 < options.confidence * 3 {
        return None;
    }
    Some(Line {
        text,
        confidence,
        timestamp: false,
        title: false,
        bounds: Rect {
            x: row.x + area.x,
            y: row.y + area.y,
            right: row.right + area.x,
            bottom: row.bottom + area.y,
        },
    })
}

fn lines(
    mask: &mut [u8],
    area: Rect,
    options: &Options,
    cancel: Option<&AtomicBool>,
) -> R<Vec<Line>> {
    let parts = components(mask, area.w(), cancel)?;
    let mut result = Vec::new();
    let mut anchors = parts
        .iter()
        .copied()
        .filter(|r| r.h() >= options.height && r.w() * 2 <= r.h() * 3)
        .collect::<Vec<_>>();
    // A segmented 0 or 1 has two halves separated by the unlit centre
    // bar. A whole row of these has no full-height component to anchor it.
    let mut above = std::collections::BTreeMap::new();
    for &part in &parts {
        if part.h() * 3 < options.height || part.w() * 2 > part.h() * 3 {
            continue;
        }
        if let Some(prev) = above.insert((part.x, part.right), part) {
            if prev.h() == part.h()
                && part.y >= prev.bottom
                && (part.y - prev.bottom) * 2 <= part.h()
                && part.bottom - prev.y >= options.height
            {
                let combined = prev.join(part);
                let (ch, score) = glyph(mask, area.w(), combined, combined);
                if matches!(ch, '0' | '1') && score >= options.confidence {
                    anchors.push(combined);
                }
            }
        }
    }
    anchors.sort_unstable_by_key(|r| std::cmp::Reverse(r.h()));
    let mut seen = Vec::<Rect>::new();
    for a in anchors {
        if seen
            .iter()
            .any(|b| b.x <= a.x && a.right <= b.right && b.y <= a.y && a.bottom <= b.bottom)
        {
            continue;
        }
        check_cancel(cancel)?;
        let tol = a.h() / 5;
        let top = a.y.saturating_sub(tol);
        let bottom = a.bottom + tol;
        let nearby =
            &parts[parts.partition_point(|r| r.y < top)..parts.partition_point(|r| r.y < bottom)];
        let mut aligned = nearby
            .iter()
            .copied()
            .filter(|r| {
                r.bottom <= bottom
                    && r.w() * 2 <= a.h() * 3
                    && (r.bottom.abs_diff(a.bottom) <= tol || (r.y >= a.y && r.bottom <= a.bottom))
                    && (r.h() >= a.h() / 7 || r.w() >= a.h() / 7)
            })
            .collect::<Vec<_>>();
        aligned.sort_unstable_by_key(|r| r.x);
        // Join the components of colons, dotted letters and broken strokes.
        let mut boxes: Vec<Rect> = Vec::new();
        for part in aligned {
            if let Some(last) = boxes.last_mut().filter(|b| b.right > part.x) {
                *last = last.join(part);
            } else {
                boxes.push(part);
            }
        }
        let mut start = 0;
        for end in 1..=boxes.len() {
            if end < boxes.len() && boxes[end].x - boxes[end - 1].right <= 2 * a.h() {
                continue;
            }
            let chunk = &boxes[start..end];
            start = end;
            if !chunk.iter().any(|b| b.x <= a.x && a.right <= b.right) {
                continue;
            }
            let row = chunk.iter().copied().fold(a, Rect::join);
            seen.push(row);
            if let Some(line) = read_line(mask, area, row, chunk, options) {
                result.push(line);
            }
            break;
        }
    }
    Ok(result)
}

// Maximize between-class variance. Also isolate high and low peaks so a
// moving mid-tone background cannot set the only decision boundary.
fn thresholds(plane: &[u8], options: &Options) -> Vec<(u8, bool)> {
    let mut bins = [0usize; 256];
    for &v in plane {
        bins[v as usize] += 1;
    }
    let lo = bins.iter().position(|n| *n > 0).unwrap_or(0);
    let hi = bins.iter().rposition(|n| *n > 0).unwrap_or(0);
    if hi - lo < options.contrast {
        return vec![];
    }
    let total: usize = bins.iter().enumerate().map(|(v, n)| v * n).sum();
    let (mut n, mut sum, mut best, mut level) = (0, 0, 0., lo);
    for (v, count) in bins.iter().enumerate().take(hi) {
        n += count;
        sum += count * v;
        if n == 0 {
            continue;
        }
        let diff = total as f64 * n as f64 - sum as f64 * plane.len() as f64;
        let variance = diff * diff / (n as f64 * (plane.len() - n) as f64);
        if variance > best {
            best = variance;
            level = v;
        }
    }
    let mut cuts = Vec::new();
    for light in [true, false] {
        if (light && options.polarity == "dark") || (!light && options.polarity == "light") {
            continue;
        }
        if options.threshold != 0 {
            cuts.push((options.threshold as u8, light));
            continue;
        }
        let edge = if light {
            hi - options.contrast / 2
        } else {
            lo + options.contrast / 2
        };
        let mid = if light { level + 1 } else { level };
        cuts.push((edge as u8, light));
        if bins[mid.min(edge)..=mid.max(edge)].iter().sum::<usize>() > 0 && mid != edge {
            cuts.push((mid as u8, light));
        }
    }
    cuts
}

pub(super) fn recognize(
    pixels: &[u8],
    width: usize,
    height: usize,
    options: &Options,
    cancel: Option<&AtomicBool>,
) -> R<Vec<Line>> {
    let mut found: Vec<Line> = Vec::new();
    let mut areas = options.stamps.clone();
    for r in &options.titles {
        if !areas.contains(r) {
            areas.push(*r);
        }
    }
    for region in areas {
        let area = region.bounds(width, height);
        if area.w() == 0 || area.h() == 0 {
            continue;
        }
        let mut luma = Vec::with_capacity(area.w() * area.h());
        let mut chroma = Vec::with_capacity(luma.capacity());
        let mut colored = false;
        for y in area.y..area.bottom {
            check_cancel(cancel)?;
            for x in area.x..area.right {
                let pos = (y * width + x) * 3;
                let (r, g, b) = (pixels[pos], pixels[pos + 1], pixels[pos + 2]);
                luma.push(((77 * r as u32 + 150 * g as u32 + 29 * b as u32) >> 8) as u8);
                // Yellow, orange and green stamps often have much higher
                // saturation than the picture behind them.
                let value = r.max(g).saturating_sub(b);
                colored |= value as usize >= options.contrast;
                chroma.push(value);
            }
        }
        for plane in std::iter::once(&luma).chain(colored.then_some(&chroma)) {
            let mut previous = None;
            for (cut, light) in thresholds(plane, options) {
                let mut mask: Vec<_> = plane
                    .iter()
                    .map(|&v| u8::from(if light { v >= cut } else { v <= cut }))
                    .collect();
                let count = mask.iter().map(|n| *n as usize).sum::<usize>();
                if previous == Some((light, count)) {
                    continue;
                }
                previous = Some((light, count));
                if count == 0 || count == mask.len() {
                    continue;
                }
                for mut line in lines(&mut mask, area, options, cancel)? {
                    line.timestamp = options.stamps.contains(&region);
                    line.title = options.titles.contains(&region);
                    let b = line.bounds;
                    if let Some(old) = found.iter_mut().find(|old| {
                        let a = old.bounds;
                        a.y.max(b.y) < a.bottom.min(b.bottom) && a.x.max(b.x) < a.right.min(b.right)
                    }) {
                        // A crop, a colour channel and a second threshold
                        // are alternative observations of the SAME frame.
                        let same = old.text == line.text;
                        if (line.confidence, line.text.len()) > (old.confidence, old.text.len()) {
                            std::mem::swap(old, &mut line);
                        }
                        if same {
                            old.title |= line.title;
                            old.timestamp |= line.timestamp;
                        }
                    } else {
                        found.push(line);
                    }
                }
            }
        }
    }
    found.sort_by_key(|l| (l.bounds.y, l.bounds.x));
    Ok(found)
}
