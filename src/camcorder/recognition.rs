//! Segment text in the source raster using multi-channel preprocessing,
//! interlace field reconstruction, adaptive thresholding, valley-guided DP
//! character splitting, multi-feature glyph classification, and grammar-guided
//! lattice decoding.
use super::glyphs::{self, GlyphCandidates};
use super::preprocess::{self, Rect};
use super::stamp::{self, LatticeSlot};
use super::{check_cancel, Options, R};
use std::collections::HashSet;
use std::sync::atomic::AtomicBool;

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
            rect => rect
                .split(',')
                .map(|n| n.trim().parse::<f64>())
                .collect::<Result<Vec<_>, _>>()
                .ok()
                .and_then(|v| v.try_into().ok())
                .ok_or_else(|| {
                    format!("Invalid region {token:?}. Use full, center, top, bottom, a corner, off, or x,y,width,height in percent.")
                })?,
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

#[derive(Debug)]
pub(super) struct Line {
    pub text: String,
    pub confidence: usize,
    pub timestamp: bool,
    pub title: bool,
    bounds: Rect,
}

/// Extract continuous soft ink coverage `[0, 1]` for a glyph bounding box `r`
/// from the source plane and binary foreground mask. Preserves anti-aliased
/// edges and blurred gradients while rejecting unrelated neighbour ink.
fn extract_soft_coverage(
    plane: &[u8],
    mask: &[u8],
    stride: usize,
    plane_h: usize,
    r: Rect,
    light: bool,
) -> Vec<f32> {
    let w = r.w();
    let h = r.h();
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let mut fg_sum = 0u64;
    let mut fg_cnt = 0u64;
    let mut bg_sum = 0u64;
    let mut bg_cnt = 0u64;

    let y0 = r.y.saturating_sub(1);
    let y1 = (r.bottom + 1).min(plane_h);
    let x0 = r.x.saturating_sub(1);
    let x1 = (r.right + 1).min(stride);
    for y in y0..y1 {
        let row = y * stride;
        for x in x0..x1 {
            let v = plane[row + x] as u64;
            if mask[row + x] != 0 {
                if x >= r.x && x < r.right && y >= r.y && y < r.bottom {
                    fg_sum += v;
                    fg_cnt += 1;
                }
            } else {
                bg_sum += v;
                bg_cnt += 1;
            }
        }
    }

    let use_soft = fg_cnt > 0 && bg_cnt > 0;
    let fg = if fg_cnt > 0 {
        fg_sum as f32 / fg_cnt as f32
    } else if light {
        255.0
    } else {
        0.0
    };
    let bg = if bg_cnt > 0 {
        bg_sum as f32 / bg_cnt as f32
    } else if light {
        0.0
    } else {
        255.0
    };
    let span = if light { fg - bg } else { bg - fg };

    let mut out = vec![0f32; w * h];
    for dy in 0..h {
        let y = r.y + dy;
        let row = y * stride;
        for dx in 0..w {
            let x = r.x + dx;
            let on_mask = mask[row + x] != 0;
            if !use_soft || span < 12.0 {
                out[dy * w + dx] = if on_mask { 1.0 } else { 0.0 };
                continue;
            }
            if on_mask {
                let raw = if light {
                    (plane[row + x] as f32 - bg) / span
                } else {
                    (bg - plane[row + x] as f32) / span
                };
                out[dy * w + dx] = raw.clamp(0.65, 1.0);
            } else {
                // Keep soft anti-aliased halo on pixels directly adjacent to
                // foreground ink inside this box.
                let adj = (dx > 0 && mask[row + x - 1] != 0)
                    || (dx + 1 < w && mask[row + x + 1] != 0)
                    || (dy > 0 && mask[row - stride + x] != 0)
                    || (dy + 1 < h && mask[row + stride + x] != 0);
                if adj {
                    let raw = if light {
                        (plane[row + x] as f32 - bg) / span
                    } else {
                        (bg - plane[row + x] as f32) / span
                    };
                    out[dy * w + dx] = (raw * 0.75).clamp(0.0, 0.55);
                }
            }
        }
    }
    out
}

fn classify_box(
    plane: &[u8],
    mask: &[u8],
    stride: usize,
    plane_h: usize,
    r: Rect,
    line: Rect,
    light: bool,
    aspect_scale: f32,
) -> GlyphCandidates {
    let h = line.h().max(1);
    if r.h() * 2 < h {
        let ch = if r.w() > 2 * r.h() {
            '-'
        } else if (r.y.saturating_sub(line.y)) * 2 > h {
            if r.h() > r.w()
                && (r.y..r.bottom).any(|y| mask[y * stride + r.right - 1] == 0)
            {
                ','
            } else {
                '.'
            }
        } else {
            '\''
        };
        return GlyphCandidates::single(ch, 100);
    }
    let ink = |x: usize, y: usize| mask[y * stride + x] != 0;
    if r.w() * 2 < r.h() && r.h() < h {
        let blank = (r.y..r.bottom)
            .filter(|&y| (r.x..r.right).all(|x| !ink(x, y)))
            .count();
        let mid_y0 = r.y + r.h() / 4;
        let mid_y1 = r.bottom.saturating_sub(r.h() / 4);
        let has_mid_gap = (mid_y0..mid_y1).any(|y| (r.x..r.right).all(|x| !ink(x, y)));
        if blank * 5 >= r.h() && has_mid_gap {
            return GlyphCandidates::single(':', 100);
        }
    }
    let cov = extract_soft_coverage(plane, mask, stride, plane_h, r, light);
    let rel_top = (r.y as f32 - line.y as f32) / h as f32;
    let rel_bottom = (r.bottom as f32 - line.y as f32) / h as f32;
    glyphs::classify(&cov, r.w(), r.h(), rel_top, rel_bottom, aspect_scale)
}

/// Flood horizontal runs, looking one pixel past both ends on adjacent
/// scanlines to keep diagonal strokes connected.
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
        if r.w() < w && r.h() < h {
            result.push(r);
        }
    }
    result.sort_unstable_by_key(|r| (r.y, r.x));
    Ok(result)
}

/// Trim empty top/bottom rows after splitting a wide touching-character blob
/// vertically so each separated glyph keeps tight bounds.
fn trim_vertical(mask: &[u8], stride: usize, r: Rect) -> Option<Rect> {
    let mut top = r.bottom;
    let mut bottom = r.y;
    for y in r.y..r.bottom {
        let row = y * stride;
        if (r.x..r.right).any(|x| mask[row + x] != 0) {
            top = top.min(y);
            bottom = bottom.max(y + 1);
        }
    }
    (top < bottom).then_some(Rect {
        x: r.x,
        right: r.right,
        y: top,
        bottom,
    })
}

/// Valley-guided dynamic programming splitter for 2..=8 touching characters
/// merged by blur, bold strokes, tight proportional kerning, or compression.
///
/// Uses continuous grayscale column intensity valleys (which still dip between
/// blurred glyphs even when the binary mask bridges across the gap) plus
/// multi-feature glyph scoring to avoid splitting genuine wide letters like `M`
/// or `W`.
#[allow(clippy::too_many_arguments)]
fn split_blob(
    plane: &[u8],
    mask: &[u8],
    stride: usize,
    plane_h: usize,
    r: Rect,
    row: Rect,
    light: bool,
    aspect_scale: f32,
    single: &GlyphCandidates,
    expected_w: usize,
) -> Option<Vec<GlyphCandidates>> {
    let rh = row.h().max(1);
    if r.h() * 4 < rh * 3 {
        return None;
    }
    let min_trigger = (expected_w * 5 / 4).max(rh * 8 / 10);
    let max_blob = rh * 8;
    if r.w() < min_trigger || r.w() > max_blob {
        return None;
    }
    // Never split a crisp single-width character that already matches strongly
    // unless it is unmistakably multi-character wide.
    if single.best.score >= 90 && r.w() * 10 < rh * 12 {
        return None;
    }

    let w = r.w();
    let min_cw = (rh / 5).max(2);
    let max_cw = ((expected_w * 15 / 10).max(rh * 13 / 10)).min(w.saturating_sub(min_cw));
    if max_cw < min_cw {
        return None;
    }

    // Build continuous column ink energy profile + binary crossing profile.
    let mut col_energy = vec![0f32; w];
    let mut col_bin = vec![0usize; w];
    for dx in 0..w {
        let x = r.x + dx;
        let mut e = 0f32;
        let mut b = 0usize;
        for y in r.y..r.bottom {
            let p = y * stride + x;
            let v = plane[p] as f32;
            e += if light { v } else { 255.0 - v };
            if mask[p] != 0 {
                b += 1;
            }
        }
        col_energy[dx] = e / r.h() as f32;
        col_bin[dx] = b;
    }

    // Collect candidate cut offsets inside `(0, w)`: local valleys in grayscale
    // energy, thin binary bridges, and uniform pitch fallbacks.
    let mut cuts: Vec<usize> = vec![0, w];
    for dx in min_cw..=w.saturating_sub(min_cw) {
        let left = col_energy[dx - 1];
        let cur = col_energy[dx];
        let right = col_energy[(dx + 1).min(w - 1)];
        let is_valley = cur <= left && cur <= right && (cur < left || cur < right);
        let cross = (r.y..r.bottom)
            .filter(|&y| {
                let p = y * stride + r.x + dx;
                mask[p - 1] != 0 && mask[p] != 0
            })
            .count();
        let is_thin = cross * 2 <= r.h() || col_bin[dx] * 3 <= r.h();
        if is_valley || is_thin {
            cuts.push(dx);
        }
    }
    // Add evenly spaced pitch hints if the blob is very wide and uniform.
    let est_k = ((w as f32 / expected_w.max(min_cw) as f32).round() as usize).clamp(2, 8);
    for k in 1..est_k {
        let pos = (k * w) / est_k;
        if pos >= min_cw && pos + min_cw <= w {
            cuts.push(pos);
        }
    }
    cuts.sort_unstable();
    cuts.dedup();
    // Thin out dense adjacent cuts to keep DP bounded and fast.
    if cuts.len() > 18 {
        let mut ranked: Vec<(f32, usize)> = cuts[1..cuts.len() - 1]
            .iter()
            .map(|&dx| (col_energy[dx] + col_bin[dx] as f32 * 4.0, dx))
            .collect();
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        ranked.truncate(14);
        let mut thinned: Vec<usize> = ranked.into_iter().map(|(_, dx)| dx).collect();
        thinned.push(0);
        thinned.push(w);
        thinned.sort_unstable();
        cuts = thinned;
    }

    let m = cuts.len();
    // Memoized DP: best[j] = (total_score, count, min_score, chosen_glyphs)
    // reaching cut index `j` using at least 2 segments when `j == m - 1`.
    let mut dp: Vec<Option<(usize, usize, usize, Vec<GlyphCandidates>)>> = vec![None; m];
    dp[0] = Some((0, 0, 100, Vec::new()));

    for i in 0..m {
        let Some((base_sum, base_cnt, base_min, base_seq)) = dp[i].clone() else {
            continue;
        };
        if base_cnt >= 8 {
            continue;
        }
        for j in (i + 1)..m {
            if i == 0 && j == m - 1 {
                continue; // Must split into >= 2 pieces.
            }
            let seg_w = cuts[j] - cuts[i];
            if seg_w < min_cw || seg_w > max_cw {
                continue;
            }
            let sub = Rect {
                x: r.x + cuts[i],
                right: r.x + cuts[j],
                y: r.y,
                bottom: r.bottom,
            };
            let Some(trimmed) = trim_vertical(mask, stride, sub) else {
                continue;
            };
            let cand = classify_box(
                plane,
                mask,
                stride,
                plane_h,
                trimmed,
                row,
                light,
                aspect_scale,
            );
            let sc = cand.best.score;
            if sc < 52 {
                continue;
            }
            let new_sum = base_sum + sc;
            let new_cnt = base_cnt + 1;
            let new_min = base_min.min(sc);
            let better = match &dp[j] {
                None => true,
                Some((old_sum, old_cnt, old_min, _)) => {
                    // Compare mean score with a mild preference for higher
                    // minimum character score and fewer over-splits.
                    let new_mean = new_sum * 100 / new_cnt;
                    let old_mean = old_sum * 100 / old_cnt;
                    (new_mean + new_min / 4) > (old_mean + old_min / 4)
                }
            };
            if better {
                let mut seq = base_seq.clone();
                seq.push(cand);
                dp[j] = Some((new_sum, new_cnt, new_min, seq));
            }
        }
    }

    let (sum, cnt, min_sc, seq) = dp[m - 1].take()?;
    if cnt < 2 {
        return None;
    }
    let mean = sum / cnt;
    let wide_multi = r.w() * 10 >= row.h() * 13;
    if (wide_multi && mean >= 70 && min_sc >= 58)
        || (min_sc > single.best.score && mean > single.best.score + 1)
    {
        Some(seq)
    } else {
        None
    }
}

/// Estimate horizontal aspect stretch factor (`1.0` = standard aspect) for a
/// text line so anamorphic or condensed/wide OSD overlays still match cleanly.
fn estimate_aspect_scale(boxes: &[Rect], row_h: usize) -> (f32, usize) {
    let mut aspects: Vec<f32> = Vec::new();
    let mut widths: Vec<usize> = Vec::new();
    for &b in boxes {
        if b.h() * 4 >= row_h * 3 {
            let a = b.w() as f32 / b.h().max(1) as f32;
            if (0.30..=1.45).contains(&a) {
                aspects.push(a);
                widths.push(b.w());
            }
        }
    }
    let expected_w = if widths.is_empty() {
        (row_h * 6 / 10).max(3)
    } else {
        widths.sort_unstable();
        widths[widths.len() / 2].max(3)
    };
    if aspects.len() < 3 {
        return (1.0, expected_w);
    }
    aspects.sort_by(|a, b| a.total_cmp(b));
    let median = aspects[aspects.len() / 2];
    let ratio = median / 0.62;
    let scale = if !(0.76..=1.28).contains(&ratio) {
        ratio.clamp(0.55, 1.95)
    } else {
        1.0
    };
    (scale, expected_w)
}

#[allow(clippy::too_many_arguments)]
fn read_line(
    plane: &[u8],
    mask: &[u8],
    area: Rect,
    row: Rect,
    boxes: &[Rect],
    light: bool,
    timestamp_region: bool,
    title_region: bool,
    options: &Options,
) -> Option<Line> {
    let stride = area.w();
    let plane_h = area.h();
    let (aspect_scale, expected_w) = estimate_aspect_scale(boxes, row.h());
    let mut slots: Vec<LatticeSlot> = Vec::with_capacity(boxes.len() + 4);
    let mut is_punct_slot: Vec<bool> = Vec::with_capacity(boxes.len() + 4);
    let mut right = boxes.first()?.x;
    let mut prev_ch = '\0';
    let mut prev_w = expected_w;

    for &r in boxes {
        let cand = classify_box(plane, mask, stride, plane_h, r, row, light, aspect_scale);
        let ch = cand.best.ch;
        let small_punct = r.h() * 2 < row.h();
        let prev_narrow = !matches!(prev_ch, '.' | ',' | '\0')
            && (prev_w * 5 < row.h() * 2 || matches!(prev_ch, '1' | 'I' | '/'));
        let cur_narrow = !matches!(ch, '.' | ',' | '\'' | '-')
            && (r.w() * 5 < row.h() * 2 || matches!(ch, '1' | 'I' | '/'));
        let space_scale = (expected_w as f32 / (row.h() as f32 * 0.62)).clamp(0.60, 1.0);
        let mut space = ((row.h() as f32 * 0.50 * space_scale).round() as usize)
            .max(expected_w * 65 / 100)
            .max(2);
        if prev_narrow || cur_narrow {
            let narrow_w = if prev_narrow && cur_narrow {
                prev_w.min(r.w())
            } else if prev_narrow {
                prev_w
            } else {
                r.w()
            };
            let pad = expected_w.saturating_sub(narrow_w) / 2 + 1;
            space = (space + pad).min((row.h() * 82 / 100).max(expected_w));
        }
        if r.x.saturating_sub(right) > space && !slots.is_empty() {
            slots.push(LatticeSlot::Space);
            is_punct_slot.push(true);
        }
        if let Some(split) = split_blob(
            plane,
            mask,
            stride,
            plane_h,
            r,
            row,
            light,
            aspect_scale,
            &cand,
            expected_w,
        ) {
            if let Some(last) = split.last() {
                prev_ch = last.best.ch;
            }
            prev_w = (r.w() / split.len().max(1)).max(2);
            for item in split {
                slots.push(LatticeSlot::Glyph(item));
                is_punct_slot.push(false);
            }
        } else {
            prev_ch = ch;
            prev_w = r.w();
            slots.push(LatticeSlot::Glyph(cand));
            is_punct_slot.push(small_punct);
        }
        right = r.right;
    }

    let mut greedy = String::with_capacity(slots.len());
    let mut main_sum = 0usize;
    let mut main_count = 0usize;
    let mut non_space_count = 0usize;
    let mut main_min = 100usize;
    for (idx, slot) in slots.iter().enumerate() {
        match slot {
            LatticeSlot::Space => greedy.push(' '),
            LatticeSlot::Glyph(g) => {
                greedy.push(g.best.ch);
                non_space_count += 1;
                if !is_punct_slot[idx] && g.best.ch != ':' {
                    main_sum += g.best.score;
                    main_min = main_min.min(g.best.score);
                    main_count += 1;
                }
            }
        }
    }
    // Reject speckle/foliage noise lines dominated by tiny dots or colons.
    if main_count == 0 || main_count * 2 < non_space_count {
        return None;
    }
    let mut text = greedy;
    let mut confidence = main_sum / main_count;
    let mut min_score = main_min;

    // Grammar-guided lattice decoding for timestamp lines (only alters genuinely
    // ambiguous low-margin positions; crisp invalid dates remain untouched).
    let mut parsed_timestamp = false;
    if timestamp_region {
        let (d0, t0) = stamp::parse(&text, &options.order, options.year_start);
        if d0.is_some() || t0.is_some() {
            parsed_timestamp = true;
        } else if let Some((decoded, dec_conf)) =
            stamp::decode_timestamp_lattice(&slots, &options.order, options.year_start, options.confidence)
        {
            text = decoded;
            confidence = dec_conf;
            min_score = min_score.max(options.confidence * 3 / 4);
            parsed_timestamp = true;
        }
    }
    if !parsed_timestamp && title_region {
        let (refined, ref_conf, ref_min) = stamp::refine_title_lattice(&slots);
        if main_count >= 2 && ref_conf >= options.confidence {
            text = refined;
            confidence = confidence.min(ref_conf);
            min_score = min_score.min(ref_min);
        }
    }

    if confidence < options.confidence || min_score * 4 < options.confidence * 3 {
        return None;
    }
    Some(Line {
        text,
        confidence,
        timestamp: timestamp_region,
        title: title_region,
        bounds: Rect {
            x: row.x + area.x,
            y: row.y + area.y,
            right: row.right + area.x,
            bottom: row.bottom + area.y,
        },
    })
}

/// Merge vertically stacked segments of separated/slanted 7-segment digits
/// (`0`, `1`, `2`..`9`) so gapped displays anchor text lines cleanly.
fn stacked_segment_anchors(
    plane: &[u8],
    mask: &[u8],
    area: Rect,
    parts: &[Rect],
    light: bool,
    options: &Options,
) -> Vec<Rect> {
    let mut extra = Vec::new();
    let candidates: Vec<Rect> = parts
        .iter()
        .copied()
        .filter(|r| r.h() * 3 >= options.height && r.w() * 2 <= r.h() * 4)
        .collect();
    if candidates.len() > 200 {
        return extra;
    }
    for (i, &top) in candidates.iter().enumerate() {
        for &bot in candidates.iter().skip(i + 1) {
            if bot.y < top.bottom {
                continue;
            }
            let gap = bot.y - top.bottom;
            if gap * 2 > top.h().max(bot.h()) + 2 {
                if bot.y > top.bottom + top.h() * 2 + 4 {
                    break;
                }
                continue;
            }
            let slant_tol = (top.h().max(bot.h()) / 2).max(2);
            let x_close = top.x.abs_diff(bot.x) <= slant_tol
                && top.right.abs_diff(bot.right) <= slant_tol;
            if !x_close {
                continue;
            }
            let combined = top.join(bot);
            if combined.h() < options.height || combined.w() * 2 > combined.h() * 3 {
                continue;
            }
            let cand = classify_box(plane, mask, area.w(), area.h(), combined, combined, light, 1.0);
            if cand.best.ch.is_ascii_digit() && cand.best.score >= options.confidence.saturating_sub(4) {
                extra.push(combined);
            }
        }
    }
    extra
}

/// True when a candidate line touches an interior crop boundary of `area`
/// (`area.y > 0` or `area.bottom < frame_h`) and its ink strokes continue
/// directly across that cut edge in the full frame (meaning the region sliced
/// a text line in half rather than framing a complete line).
fn truncated_by_crop(
    pixels: &[u8],
    frame_w: usize,
    frame_h: usize,
    area: Rect,
    row: Rect,
    mask: &[u8],
    contrast: usize,
) -> bool {
    let luma_px = |x: usize, y: usize| -> i32 {
        let p = (y * frame_w + x) * 3;
        (77 * pixels[p] as i32 + 150 * pixels[p + 1] as i32 + 29 * pixels[p + 2] as i32) >> 8
    };
    let max_diff = (contrast as i32 / 2).max(16);
    if row.bottom == area.h() && area.bottom < frame_h {
        let mut ink_cols = 0usize;
        let mut continuing = 0usize;
        let last_y = row.bottom - 1;
        for x in row.x..row.right {
            if mask[last_y * area.w() + x] != 0 {
                ink_cols += 1;
                let inside = luma_px(area.x + x, area.bottom - 1);
                let outside = luma_px(area.x + x, area.bottom);
                if (inside - outside).abs() <= max_diff {
                    continuing += 1;
                }
            }
        }
        if ink_cols >= 3 && continuing * 5 >= ink_cols * 2 {
            return true;
        }
    }
    if row.y == 0 && area.y > 0 {
        let mut ink_cols = 0usize;
        let mut continuing = 0usize;
        for x in row.x..row.right {
            if mask[x] != 0 {
                ink_cols += 1;
                let inside = luma_px(area.x + x, area.y);
                let outside = luma_px(area.x + x, area.y - 1);
                if (inside - outside).abs() <= max_diff {
                    continuing += 1;
                }
            }
        }
        if ink_cols >= 3 && continuing * 5 >= ink_cols * 2 {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn lines_from_mask(
    pixels: &[u8],
    frame_w: usize,
    frame_h: usize,
    plane: &[u8],
    mask: &mut [u8],
    area: Rect,
    light: bool,
    timestamp_region: bool,
    title_region: bool,
    options: &Options,
    cancel: Option<&AtomicBool>,
) -> R<Vec<Line>> {
    let raw_mask = mask.to_vec();
    let mut parts = components(mask, area.w(), cancel)?;
    let mut working_mask = mask;
    let mut bridged_storage;
    if let Some(mut bridged) =
        preprocess::bridge_dot_matrix_mask(&raw_mask, area.w(), area.h(), &parts, options.height)
    {
        let bridged_parts = components(&mut bridged, area.w(), cancel)?;
        let bridged_tall = bridged_parts
            .iter()
            .filter(|r| r.h() >= options.height && r.w() * 2 <= r.h() * 4)
            .count();
        let raw_tall = parts
            .iter()
            .filter(|r| r.h() >= options.height && r.w() * 2 <= r.h() * 4)
            .count();
        if bridged_tall > raw_tall {
            parts = bridged_parts;
            bridged_storage = bridged;
            working_mask = &mut bridged_storage;
        }
    }

    let mut result = Vec::new();
    let mut anchors = parts
        .iter()
        .copied()
        .filter(|r| r.h() >= options.height && r.w() <= r.h() * 5)
        .collect::<Vec<_>>();
    anchors.extend(stacked_segment_anchors(
        plane,
        working_mask,
        area,
        &parts,
        light,
        options,
    ));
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
        let tol = (a.h() / 4).max(2);
        let top = a.y.saturating_sub(tol);
        let bottom = a.bottom + tol;
        let nearby =
            &parts[parts.partition_point(|r| r.y < top)..parts.partition_point(|r| r.y < bottom)];
        let mut aligned = nearby
            .iter()
            .copied()
            .filter(|r| {
                r.bottom <= bottom
                    && r.w() <= a.h() * 8
                    && (r.bottom.abs_diff(a.bottom) <= tol
                        || (r.y >= a.y.saturating_sub(1) && r.bottom <= a.bottom + 1))
                    && (r.h() >= a.h() / 7 || r.w() >= a.h() / 7)
            })
            .collect::<Vec<_>>();
        aligned.sort_unstable_by_key(|r| r.x);

        // Join vertically overlapping components (colons, dotted letters,
        // gapped 7-segment bars, and broken strokes).
        let mut boxes: Vec<Rect> = Vec::new();
        for part in aligned {
            let merge = boxes.last().is_some_and(|b| {
                let overlap = b.right > part.x;
                let stacked_bar = b.h() * 3 < a.h() * 2
                    && part.h() * 3 < a.h() * 2
                    && part.x <= b.right + (a.h() / 6).max(1)
                    && b.join(part).w() <= a.h() * 11 / 10;
                overlap || stacked_bar
            });
            if merge {
                let last = boxes.last_mut().unwrap();
                *last = last.join(part);
            } else {
                boxes.push(part);
            }
        }

        let mut start = 0;
        for end in 1..=boxes.len() {
            if end < boxes.len() && boxes[end].x.saturating_sub(boxes[end - 1].right) <= 2 * a.h() {
                continue;
            }
            let chunk = &boxes[start..end];
            start = end;
            if !chunk
                .iter()
                .any(|b| b.x <= a.x + 1 && a.right <= b.right + 1)
            {
                continue;
            }
            let row = chunk.iter().copied().fold(a, Rect::join);
            seen.push(row);
            if truncated_by_crop(pixels, frame_w, frame_h, area, row, working_mask, options.contrast) {
                break;
            }
            // Skip isolated single-speck background blobs that cannot form a
            // date, clock, or multi-letter title.
            if chunk.len() == 1
                && chunk[0].w() * 10 < row.h() * 9
                && !(title_region && options.letters <= 1)
            {
                break;
            }
            if let Some(line) = read_line(
                plane,
                working_mask,
                area,
                row,
                chunk,
                light,
                timestamp_region,
                title_region,
                options,
            ) {
                result.push(line);
            }
            break;
        }
    }
    Ok(result)
}

fn mask_signature(mask: &[u8], light: bool) -> (bool, usize, u64) {
    let mut count = 0usize;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for (i, &v) in mask.iter().enumerate() {
        if v != 0 {
            count += 1;
            hash ^= (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    }
    (light, count, hash)
}

fn merge_line(found: &mut Vec<Line>, mut line: Line, options: &Options) {
    let b = line.bounds;
    if let Some(old) = found.iter_mut().find(|old| {
        let a = old.bounds;
        a.y.max(b.y) < a.bottom.min(b.bottom) && a.x.max(b.x) < a.right.min(b.right)
    }) {
        let old_ts = old.timestamp && {
            let (d, t) = stamp::parse(&old.text, &options.order, options.year_start);
            d.is_some() || t.is_some()
        };
        let new_ts = line.timestamp && {
            let (d, t) = stamp::parse(&line.text, &options.order, options.year_start);
            d.is_some() || t.is_some()
        };
        let old_useful = old_ts || old.title;
        let new_useful = new_ts || line.title;
        let new_better = (new_ts, new_useful, line.confidence, line.text.len())
            > (old_ts, old_useful, old.confidence, old.text.len());
        if new_better {
            std::mem::swap(old, &mut line);
        }
        old.title |= line.title;
        old.timestamp |= line.timestamp;
    } else {
        found.push(line);
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_plane(
    pixels: &[u8],
    frame_w: usize,
    frame_h: usize,
    plane: &[u8],
    area: Rect,
    timestamp_region: bool,
    title_region: bool,
    options: &Options,
    seen_masks: &mut HashSet<(bool, usize, u64)>,
    found: &mut Vec<Line>,
    cancel: Option<&AtomicBool>,
) -> R<()> {
    let w = area.w();
    let h = area.h();
    let mut run_candidates = |cands: Vec<(Vec<u8>, bool)>,
                              seen_masks: &mut HashSet<(bool, usize, u64)>,
                              found: &mut Vec<Line>|
     -> R<()> {
        for (mut mask, light) in cands {
            check_cancel(cancel)?;
            let sig = mask_signature(&mask, light);
            if sig.1 == 0 || sig.1 == mask.len() || !seen_masks.insert(sig) {
                continue;
            }
            for line in lines_from_mask(
                pixels,
                frame_w,
                frame_h,
                plane,
                &mut mask,
                area,
                light,
                timestamp_region,
                title_region,
                options,
                cancel,
            )? {
                merge_line(found, line, options);
            }
        }
        Ok(())
    };

    if options.binarization != "adaptive" || options.threshold != 0 {
        let mut global = Vec::new();
        for (cut, light) in preprocess::global_thresholds(plane, options) {
            let mask: Vec<u8> = plane
                .iter()
                .map(|&v| u8::from(if light { v >= cut } else { v <= cut }))
                .collect();
            global.push((mask, light));
        }
        run_candidates(global, seen_masks, found)?;
    }
    if options.threshold == 0 && options.binarization != "global" {
        let sauvola = preprocess::adaptive_sauvola_masks(plane, w, h, options);
        run_candidates(sauvola, seen_masks, found)?;
        let has_strong_ts = timestamp_region
            && found.iter().any(|l| {
                l.timestamp && l.confidence >= 88 && {
                    let (d, t) = stamp::parse(&l.text, &options.order, options.year_start);
                    d.is_some() || t.is_some()
                }
            });
        if !has_strong_ts || options.binarization == "adaptive" {
            let tophat = preprocess::tophat_masks(plane, w, h, options);
            run_candidates(tophat, seen_masks, found)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn scan_rgb_crop(
    pixels: &[u8],
    frame_w: usize,
    frame_h: usize,
    rgb: &[u8],
    area: Rect,
    timestamp_region: bool,
    title_region: bool,
    options: &Options,
    found: &mut Vec<Line>,
    cancel: Option<&AtomicBool>,
) -> R<()> {
    let w = area.w();
    let h = area.h();
    let planes = preprocess::extract_planes(rgb, w, h, options.contrast, cancel)?;
    let mut seen_masks = HashSet::new();

    for plane in &planes {
        scan_plane(
            pixels,
            frame_w,
            frame_h,
            plane,
            area,
            timestamp_region,
            title_region,
            options,
            &mut seen_masks,
            found,
            cancel,
        )?;
        let sharp_amount = match options.sharpen.as_str() {
            "off" => 0.0,
            "light" => 0.9,
            "strong" => 1.65,
            _ => {
                // `auto`: engage unsharp restoration when edge sharpness is soft
                // (blur or low-res upscaling).
                if preprocess::sharpness_score(plane, w, h) < 0.45 {
                    1.25
                } else {
                    0.0
                }
            }
        };
        if sharp_amount > 0.0 {
            let sharp = preprocess::unsharp_mask(plane, w, h, sharp_amount);
            scan_plane(
                pixels,
                frame_w,
                frame_h,
                &sharp,
                area,
                timestamp_region,
                title_region,
                options,
                &mut seen_masks,
                found,
                cancel,
            )?;
        }
    }
    Ok(())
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
        let ts = options.stamps.contains(&region);
        let title = options.titles.contains(&region);
        let rgb = preprocess::crop_rgb(pixels, width, area, cancel)?;
        let w = area.w();
        let h = area.h();

        match options.deinterlace.as_str() {
            "off" => {
                scan_rgb_crop(pixels, width, height, &rgb, area, ts, title, options, &mut found, cancel)?;
            }
            "top_field" => {
                let field = preprocess::reconstruct_field_rgb(&rgb, w, h, area.y, false);
                scan_rgb_crop(pixels, width, height, &field, area, ts, title, options, &mut found, cancel)?;
            }
            "bottom_field" => {
                let field = preprocess::reconstruct_field_rgb(&rgb, w, h, area.y, true);
                scan_rgb_crop(pixels, width, height, &field, area, ts, title, options, &mut found, cancel)?;
            }
            "bob" => {
                for bottom in [false, true] {
                    let field = preprocess::reconstruct_field_rgb(&rgb, w, h, area.y, bottom);
                    scan_rgb_crop(pixels, width, height, &field, area, ts, title, options, &mut found, cancel)?;
                }
            }
            _ => {
                // `auto`: measure combing on the cropped luma plane. Scan
                // progressive first, and scan reconstructed top/bottom fields
                // whenever combing or single-field interlacing is detected.
                let mut luma = Vec::with_capacity(w * h);
                for px in rgb.chunks_exact(3) {
                    luma.push(((77 * px[0] as u32 + 150 * px[1] as u32 + 29 * px[2] as u32) >> 8) as u8);
                }
                let comb = preprocess::combing_score(&luma, w, h);
                if comb >= 0.14 {
                    for bottom in [false, true] {
                        let field = preprocess::reconstruct_field_rgb(&rgb, w, h, area.y, bottom);
                        scan_rgb_crop(pixels, width, height, &field, area, ts, title, options, &mut found, cancel)?;
                    }
                    // Also check progressive in case a clean progressive stamp
                    // sits over a combed moving background.
                    scan_rgb_crop(pixels, width, height, &rgb, area, ts, title, options, &mut found, cancel)?;
                } else {
                    let before = found.len();
                    scan_rgb_crop(pixels, width, height, &rgb, area, ts, title, options, &mut found, cancel)?;
                    if found.len() == before && comb >= 0.05 {
                        for bottom in [false, true] {
                            let field =
                                preprocess::reconstruct_field_rgb(&rgb, w, h, area.y, bottom);
                            scan_rgb_crop(pixels, width, height, &field, area, ts, title, options, &mut found, cancel)?;
                        }
                    }
                }
            }
        }
    }
    found.sort_by_key(|l| (l.bounds.y, l.bounds.x));
    Ok(found)
}
