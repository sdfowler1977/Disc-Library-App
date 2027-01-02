//! Adaptive 2D local-contrast segmentation, touching-glyph splitting,
//! multi-orientation deskewing, and multi-feature multi-script glyph matching.
//! Work stays in memory. Only category and geometry escape.
//! Exact fixed thresholds and their references are listed in
//! docs/private-data-redaction.md under "Detector numeric references".
#[allow(dead_code)]
#[path = "../subtitle_image_recognition/font.rs"]
mod ocr_font;

use super::{
    mask::{stripes, Raster},
    reserve, Kind, Policy, Rect, R,
};
use crate::screen_capture::studio::{scene_sources::glyph_8x8, sources::glyph_5x7};
use ocr_font::{extract_features, FeatureDescriptor, HeightClass, Script, Template};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

const LIGHT: u8 = 1;
const DARK: u8 = 2;
const VISITED: u8 = 4;

// Ridler & Calvard (1978) iterative thresholding iterations.
const RIDLER_CALVARD_ITERATIONS: usize = 4;

// Slant shear ratios tested when splitting touching italic or kerned glyphs.
const SPLIT_SHEARS: [f32; 3] = [0.0, -0.25, 0.25];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DigitScript {
    Ascii,
    ArabicIndic,
    Devanagari,
}

#[derive(Clone, Debug)]
struct Component {
    id: u32,
    area: Rect,
    pixel_count: usize,
}

#[derive(Clone, Debug)]
struct GlyphBox {
    /// Original image-space bounding rectangle.
    area: Rect,
    /// Transformed coordinates in the active reading orientation.
    oriented: Rect,
    /// Owned component IDs belonging to this glyph (base + merged diacritics).
    ids: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Orientation {
    Deg0,
    Deg180,
    Deg90Ccw,
    Deg90Cw,
}

struct SegmentedFrame {
    w: usize,
    h: usize,
    /// Bit 0 = LIGHT, bit 1 = DARK, bit 2 = VISITED during flood fill.
    ink: Vec<u8>,
    /// Soft foreground coverage in 0..=255 for the pixel's assigned polarity.
    cov: Vec<u8>,
    /// Component ID per pixel (0 = unowned, 1.. = owned component).
    owner: Vec<u32>,
    next_id: u32,
}

#[derive(Clone, Copy)]
struct TileBounds {
    luma_lo: u8,
    luma_hi: u8,
    rgb_lo: [u8; 3],
    rgb_hi: [u8; 3],
}

impl TileBounds {
    const EMPTY: Self = Self {
        luma_lo: 255,
        luma_hi: 0,
        rgb_lo: [255; 3],
        rgb_hi: [0; 3],
    };
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FrameDigestKey {
    emails: bool,
    phones: bool,
    cards: bool,
    contrast: usize,
    min_height: usize,
    tolerance_bits: u64,
    width: usize,
    height: usize,
    digest: [u8; 32],
}

fn compute_frame_digest(picture: &impl Raster, workers: usize) -> R<[u8; 32]> {
    let (_, h) = picture.size();
    let mut row_digests = vec![[0u8; 32]; h];
    stripes(&mut row_digests, 1, workers, |base_y, chunk| {
        for (dy, out) in chunk.iter_mut().enumerate() {
            let mut hasher = Sha256::new();
            picture.hash_row(base_y + dy, &mut hasher);
            out.copy_from_slice(&hasher.finalize());
        }
    })?;
    let mut frame_hasher = Sha256::new();
    for row in &row_digests {
        frame_hasher.update(row);
    }
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&frame_hasher.finalize());
    Ok(digest)
}

impl SegmentedFrame {
    fn from_raster(policy: &Policy, picture: &impl Raster) -> R<Self> {
        let (w, h) = picture.size();
        let bytes = w
            .checked_mul(h)
            .and_then(|n| n.checked_mul(12))
            .ok_or("Picture size overflow")?;
        let _lease = reserve(bytes)?;

        // Stage 1a + 1b: Single parallel pass computing ITU-R BT.709-6 item 3.5
        // fixed-point luma [54, 183, 19] / 256 and per-tile luma + RGB bounds
        // for tiles of size min(extent, 4 * min_height).
        let cell_x = policy.min_height.saturating_mul(4).min(w);
        let cell_y = policy.min_height.saturating_mul(4).min(h);
        let tiles_x = w.div_ceil(cell_x);
        let tiles_y = h.div_ceil(cell_y);

        let mut luma = vec![0u8; w * h];
        let mut tile_bounds = vec![TileBounds::EMPTY; tiles_x * tiles_y];
        let tile_workers = policy.workers.min(tiles_y).max(1);
        let compute_tile_rows = |ty_start: usize,
                                 ty_count: usize,
                                 luma_slice: &mut [u8],
                                 bounds_slice: &mut [TileBounds]| {
            let y_base = ty_start * cell_y;
            for dt in 0..ty_count {
                let ty = ty_start + dt;
                let y0 = ty * cell_y;
                let y1 = (y0 + cell_y).min(h);
                let row_bounds = &mut bounds_slice[dt * tiles_x..(dt + 1) * tiles_x];
                for y in y0..y1 {
                    let src_off = y * w;
                    let dst_row = &mut luma_slice[(y - y_base) * w..(y - y_base + 1) * w];
                    for (tx, tb) in row_bounds.iter_mut().enumerate() {
                        let x0 = tx * cell_x;
                        let x1 = (x0 + cell_x).min(w);
                        let mut l_lo = tb.luma_lo;
                        let mut l_hi = tb.luma_hi;
                        let mut r_lo = tb.rgb_lo[0];
                        let mut r_hi = tb.rgb_hi[0];
                        let mut g_lo = tb.rgb_lo[1];
                        let mut g_hi = tb.rgb_hi[1];
                        let mut b_lo = tb.rgb_lo[2];
                        let mut b_hi = tb.rgb_hi[2];
                        for x in x0..x1 {
                            let (l, [r, g, b]) = picture.luma_and_rgb8(src_off + x);
                            dst_row[x] = l;
                            l_lo = l_lo.min(l);
                            l_hi = l_hi.max(l);
                            r_lo = r_lo.min(r);
                            r_hi = r_hi.max(r);
                            g_lo = g_lo.min(g);
                            g_hi = g_hi.max(g);
                            b_lo = b_lo.min(b);
                            b_hi = b_hi.max(b);
                        }
                        tb.luma_lo = l_lo;
                        tb.luma_hi = l_hi;
                        tb.rgb_lo = [r_lo, g_lo, b_lo];
                        tb.rgb_hi = [r_hi, g_hi, b_hi];
                    }
                }
            }
        };
        if tile_workers == 1 {
            compute_tile_rows(0, tiles_y, &mut luma, &mut tile_bounds);
        } else {
            std::thread::scope(|scope| -> R<()> {
                let mut handles = Vec::new();
                let mut rest_luma = luma.as_mut_slice();
                let mut rest_bounds = tile_bounds.as_mut_slice();
                let mut ty_cur = 0;
                for i in 0..tile_workers {
                    let take_ty = tiles_y / tile_workers + usize::from(i < tiles_y % tile_workers);
                    if take_ty == 0 {
                        break;
                    }
                    let y_start = ty_cur * cell_y;
                    let y_end = ((ty_cur + take_ty) * cell_y).min(h);
                    let take_px = (y_end - y_start) * w;
                    let (l_chunk, l_tail) = rest_luma.split_at_mut(take_px);
                    rest_luma = l_tail;
                    let (b_chunk, b_tail) = rest_bounds.split_at_mut(take_ty * tiles_x);
                    rest_bounds = b_tail;
                    let start = ty_cur;
                    handles.push(
                        std::thread::Builder::new()
                            .spawn_scoped(scope, move || {
                                compute_tile_rows(start, take_ty, l_chunk, b_chunk);
                            })
                            .map_err(|e| format!("Cannot start redaction worker: {e}"))?,
                    );
                    ty_cur += take_ty;
                }
                for handle in handles {
                    handle.join().map_err(|_| "Redaction worker failed")?;
                }
                Ok(())
            })?;
        }

        // Stage 1c: Ridler-Calvard iterative thresholding on active 3x3 tile
        // neighborhoods, using precomputed per-tile RGB bounds for zero-cost
        // flat-tile rejection and writing ink/cov directly in parallel.
        let mut ink = vec![0u8; w * h];
        let mut cov = vec![0u8; w * h];
        let threshold_tile_rows =
            |ty_start: usize, ty_count: usize, ink_slice: &mut [u8], cov_slice: &mut [u8]| {
                let y_base = ty_start * cell_y;
                for dt in 0..ty_count {
                    let ty = ty_start + dt;
                    let tile_y0 = ty * cell_y;
                    let tile_y1 = (tile_y0 + cell_y).min(h);
                    let ny0 = ty.saturating_sub(1) * cell_y;
                    let ny1 = ((ty + 2) * cell_y).min(h);
                    let nty0 = ty.saturating_sub(1);
                    let nty1 = (ty + 2).min(tiles_y);

                    for tx in 0..tiles_x {
                        let x0 = tx * cell_x;
                        let x1 = (x0 + cell_x).min(w);
                        let nx0 = tx.saturating_sub(1) * cell_x;
                        let nx1 = ((tx + 2) * cell_x).min(w);
                        let ntx0 = tx.saturating_sub(1);
                        let ntx1 = (tx + 2).min(tiles_x);

                        let mut lo = 255u8;
                        let mut hi = 0u8;
                        let mut clo = [255u8; 3];
                        let mut chi = [0u8; 3];
                        for nty in nty0..nty1 {
                            let row_off = nty * tiles_x;
                            for ntx in ntx0..ntx1 {
                                let tb = tile_bounds[row_off + ntx];
                                lo = lo.min(tb.luma_lo);
                                hi = hi.max(tb.luma_hi);
                                for c in 0..3 {
                                    clo[c] = clo[c].min(tb.rgb_lo[c]);
                                    chi[c] = chi[c].max(tb.rgb_hi[c]);
                                }
                            }
                        }

                        // Channel selector: None = luma, Some(0/1/2) = R/G/B fallback.
                        let mut channel: Option<usize> = None;
                        let mut range = usize::from(hi.saturating_sub(lo));
                        if range < policy.contrast {
                            // Chromatic fallback for colored text on equal-luma backgrounds.
                            let mut best_c = 0;
                            let mut best_r = 0usize;
                            for c in 0..3 {
                                let r = usize::from(chi[c].saturating_sub(clo[c]));
                                if r > best_r {
                                    best_r = r;
                                    best_c = c;
                                }
                            }
                            if best_r < policy.contrast {
                                continue;
                            }
                            channel = Some(best_c);
                            lo = clo[best_c];
                            hi = chi[best_c];
                            range = best_r;
                        }
                        if range < policy.contrast {
                            continue;
                        }

                        let mut hist = [0u32; 256];
                        match channel {
                            None => {
                                for y in ny0..ny1 {
                                    let row_off = y * w;
                                    for &v in &luma[row_off + nx0..row_off + nx1] {
                                        hist[usize::from(v)] += 1;
                                    }
                                }
                            }
                            Some(c) => {
                                for y in ny0..ny1 {
                                    let row_off = y * w;
                                    for x in nx0..nx1 {
                                        let v = picture.rgb8(row_off + x)[c];
                                        hist[usize::from(v)] += 1;
                                    }
                                }
                            }
                        }

                        let (m_lo, m_hi, pivot) = ridler_calvard(&hist, lo, hi);
                        // Require bimodal separation >= 0.75 * contrast to reject flat ringing noise.
                        if usize::from(m_hi.saturating_sub(m_lo)) * 4 < policy.contrast * 3 {
                            continue;
                        }
                        let span = u32::from(m_hi.saturating_sub(m_lo).max(1));
                        for y in tile_y0..tile_y1 {
                            let dst_off = (y - y_base) * w;
                            let src_off = y * w;
                            for x in x0..x1 {
                                let val = match channel {
                                    None => luma[src_off + x],
                                    Some(c) => picture.rgb8(src_off + x)[c],
                                };
                                let (pol, c) = if val > pivot {
                                    let c = (u32::from(val.saturating_sub(m_lo)) * 255 / span)
                                        .min(255) as u8;
                                    (LIGHT, c)
                                } else {
                                    let c = (u32::from(m_hi.saturating_sub(val)) * 255 / span)
                                        .min(255) as u8;
                                    (DARK, c)
                                };
                                ink_slice[dst_off + x] = pol;
                                cov_slice[dst_off + x] = c;
                            }
                        }
                    }
                }
            };
        if tile_workers == 1 {
            threshold_tile_rows(0, tiles_y, &mut ink, &mut cov);
        } else {
            std::thread::scope(|scope| -> R<()> {
                let mut handles = Vec::new();
                let mut rest_ink = ink.as_mut_slice();
                let mut rest_cov = cov.as_mut_slice();
                let mut ty_cur = 0;
                for i in 0..tile_workers {
                    let take_ty = tiles_y / tile_workers + usize::from(i < tiles_y % tile_workers);
                    if take_ty == 0 {
                        break;
                    }
                    let y_start = ty_cur * cell_y;
                    let y_end = ((ty_cur + take_ty) * cell_y).min(h);
                    let take_px = (y_end - y_start) * w;
                    let (i_chunk, i_tail) = rest_ink.split_at_mut(take_px);
                    rest_ink = i_tail;
                    let (c_chunk, c_tail) = rest_cov.split_at_mut(take_px);
                    rest_cov = c_tail;
                    let start = ty_cur;
                    handles.push(
                        std::thread::Builder::new()
                            .spawn_scoped(scope, move || {
                                threshold_tile_rows(start, take_ty, i_chunk, c_chunk);
                            })
                            .map_err(|e| format!("Cannot start redaction worker: {e}"))?,
                    );
                    ty_cur += take_ty;
                }
                for handle in handles {
                    handle.join().map_err(|_| "Redaction worker failed")?;
                }
                Ok(())
            })?;
        }

        Ok(Self {
            w,
            h,
            ink,
            cov,
            owner: vec![0u32; w * h],
            next_id: 1,
        })
    }

    fn from_strip(w: usize, h: usize, strip_cov: &[f32]) -> Self {
        let mut ink = vec![0u8; w * h];
        let mut cov = vec![0u8; w * h];
        for (i, &v) in strip_cov.iter().enumerate() {
            let clamped = v.clamp(0.0, 1.0);
            let c8 = (clamped * 255.0).round() as u8;
            // Threshold at 0.40 in normalized strip coverage for crisp deskewed ink.
            if clamped >= 0.40 {
                ink[i] = DARK;
                cov[i] = c8;
            } else {
                ink[i] = LIGHT;
                cov[i] = 255 - c8;
            }
        }
        Self {
            w,
            h,
            ink,
            cov,
            owner: vec![0u32; w * h],
            next_id: 1,
        }
    }

    /// Extract 8-connected components for `polarity` (or both polarities if None).
    fn extract_components(&mut self, single_polarity: Option<u8>) -> [Vec<Component>; 2] {
        let mut pieces = [Vec::new(), Vec::new()];
        let mut stack = Vec::new();
        for i in 0..self.ink.len() {
            let polarity = self.ink[i];
            if !matches!(polarity, LIGHT | DARK) {
                continue;
            }
            if single_polarity.is_some_and(|p| p != polarity) {
                continue;
            }
            let id = self.next_id;
            self.next_id = self.next_id.saturating_add(1);
            let (area, pixel_count) = self.flood_fill(i, polarity, id, &mut stack);
            // Skip full-frame background canvases covering the entire picture.
            if area.width() == self.w && area.height() == self.h {
                continue;
            }
            pieces[polarity as usize - 1].push(Component {
                id,
                area,
                pixel_count,
            });
        }
        pieces
    }

    /// Span flood fill joins 8-connected strokes and records exact pixel ownership.
    fn flood_fill(
        &mut self,
        start: usize,
        polarity: u8,
        id: u32,
        stack: &mut Vec<usize>,
    ) -> (Rect, usize) {
        let (w, h) = (self.w, self.h);
        let mut bounds = Rect {
            x: start % w,
            y: start / w,
            end_x: start % w + 1,
            end_y: start / w + 1,
        };
        let mut count = 0usize;
        stack.push(start);
        while let Some(at) = stack.pop() {
            if self.ink[at] != polarity {
                continue;
            }
            let y = at / w;
            let base = y * w;
            let (mut left, mut right) = (at - base, at - base + 1);
            while left > 0 && self.ink[base + left - 1] == polarity {
                left -= 1;
            }
            while right < w && self.ink[base + right] == polarity {
                right += 1;
            }
            self.ink[base + left..base + right].fill(polarity | VISITED);
            self.owner[base + left..base + right].fill(id);
            count += right - left;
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
                    let val = self.ink[row * w + x] == polarity;
                    if val && !inside {
                        stack.push(row * w + x);
                    }
                    inside = val;
                }
            }
        }
        (bounds, count)
    }

    /// Score a horizontal slice `[dx0..dx1)` of `comp` against the fast segmentation
    /// template subset for recognition-based DP segmentation (Casey & Lecolinet 1996).
    fn score_horizontal_slice(&self, comp: &Component, dx0: usize, dx1: usize) -> f32 {
        let ch = comp.area.height();
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
        for dy in 0..ch {
            let row_off = (comp.area.y + dy) * self.w + comp.area.x;
            for dx in dx0..dx1 {
                if self.owner[row_off + dx] == comp.id {
                    x0 = x0.min(dx);
                    y0 = y0.min(dy);
                    x1 = x1.max(dx + 1);
                    y1 = y1.max(dy + 1);
                }
            }
        }
        if x0 >= x1 || y0 >= y1 {
            return 0.0;
        }
        let bw = x1 - x0;
        let bh = y1 - y0;
        let mut grid = vec![0.0f32; bw * bh];
        for dy in 0..bh {
            let row_off = (comp.area.y + y0 + dy) * self.w + comp.area.x + x0;
            for dx in 0..bw {
                let idx = row_off + dx;
                if self.owner[idx] == comp.id {
                    grid[dy * bw + dx] = f32::from(self.cov[idx]) / 255.0;
                }
            }
        }
        let rel_top = y0 as f32 / ch.max(1) as f32;
        let rel_bottom = y1 as f32 / ch.max(1) as f32;
        let class = if rel_bottom > 1.12 {
            HeightClass::Desc
        } else if rel_top > 0.18 && (rel_bottom - rel_top) < 0.80 {
            HeightClass::X
        } else {
            HeightClass::Cap
        };
        let features = extract_features(&grid, bw, bh, class, Some((rel_top, rel_bottom)), Some(1));
        fast_match_best_score(&features, fast_segmentation_bank())
    }

    /// Split wide horizontal touching-glyph components using mid-height hyphen
    /// plateau carve-out followed by globally optimal width-weighted 1D dynamic
    /// programming segmentation (Casey & Lecolinet 1996), updating exact pixel ownership.
    fn split_touching_horizontal(
        &mut self,
        comp: Component,
        min_height: usize,
        frame_h: usize,
        out: &mut Vec<Component>,
    ) {
        let cw = comp.area.width();
        let ch = comp.area.height();
        // Trigger splitting on non-solid components wider than 0.75 * height.
        if ch < min_height || cw * 4 <= ch * 3 {
            out.push(comp);
            return;
        }
        // Reject solid bars and background slabs (fill density >= 72% or spanning
        // the full frame height wider than tall).
        if comp.pixel_count * 100 >= cw * ch * 72
            || (comp.area.y == 0 && comp.area.end_y == frame_h && cw > ch)
        {
            out.push(comp);
            return;
        }
        let min_part_w = (ch / 5).max(2);
        let max_char_w = ((ch as f32 * 1.15).ceil() as usize).max(min_part_w + 1);
        if cw < min_part_w * 2 {
            out.push(comp);
            return;
        }

        // Compute upright column projection and horizontal bridge count.
        let mut col_ink = vec![0usize; cw];
        let mut seam_ink = vec![0usize; cw + 1];
        for dy in 0..ch {
            let row_off = (comp.area.y + dy) * self.w + comp.area.x;
            for dx in 0..cw {
                if self.owner[row_off + dx] == comp.id {
                    col_ink[dx] += 1;
                    if dx > 0 && self.owner[row_off + dx - 1] == comp.id {
                        seam_ink[dx] += 1;
                    }
                }
            }
        }

        // Step 1: Carve out wide upright mid-height hyphen/dash plateaus (fused '-'
        // spanning >= max(3, ch/4) columns with ink <= ch/3, height < ch/2, and
        // strictly interior vertical bounds so letter bars like 'L'/'U' are preserved).
        let p_min_dx = min_part_w;
        let p_max_dx = cw.saturating_sub(min_part_w);
        let mut best_plateau: Option<(usize, usize)> = None;
        let mut best_plateau_ink = usize::MAX;
        let mut dx = p_min_dx;
        while dx < p_max_dx {
            let v = col_ink[dx];
            let mut end_dx = dx;
            while end_dx + 1 < p_max_dx && col_ink[end_dx + 1] == v {
                end_dx += 1;
            }
            let plateau_w = end_dx - dx + 1;
            if plateau_w >= (ch / 4).max(3) && v <= (ch / 3).max(1) && v < best_plateau_ink {
                let (mut py0, mut py1) = (usize::MAX, 0usize);
                for dy in 0..ch {
                    let row_off = (comp.area.y + dy) * self.w + comp.area.x;
                    for px in dx..=end_dx {
                        if self.owner[row_off + px] == comp.id {
                            py0 = py0.min(dy);
                            py1 = py1.max(dy + 1);
                        }
                    }
                }
                if py0 > 0 && py1 < ch && py1 > py0 && (py1 - py0) * 2 < ch {
                    best_plateau_ink = v;
                    best_plateau = Some((dx, end_dx));
                }
            }
            dx = end_dx + 1;
        }
        if let Some((span_start, span_end)) = best_plateau {
            let left_id = self.next_id;
            let mid_id = self.next_id.saturating_add(1);
            let right_id = self.next_id.saturating_add(2);
            self.next_id = self.next_id.saturating_add(3);
            let mut bounds_acc = [(usize::MAX, usize::MAX, 0usize, 0usize, 0usize); 3];
            for dy in 0..ch {
                let y = comp.area.y + dy;
                let row_off = y * self.w;
                for dx in 0..cw {
                    let x = comp.area.x + dx;
                    if self.owner[row_off + x] != comp.id {
                        continue;
                    }
                    let (slot, id) = if dx < span_start {
                        (0, left_id)
                    } else if dx <= span_end {
                        (1, mid_id)
                    } else {
                        (2, right_id)
                    };
                    self.owner[row_off + x] = id;
                    let b = &mut bounds_acc[slot];
                    b.0 = b.0.min(x);
                    b.1 = b.1.min(y);
                    b.2 = b.2.max(x + 1);
                    b.3 = b.3.max(y + 1);
                    b.4 += 1;
                }
            }
            let ok_l = bounds_acc[0].4 > 0 && bounds_acc[0].2 - bounds_acc[0].0 >= min_part_w;
            let ok_m = bounds_acc[1].4 > 0;
            let ok_r = bounds_acc[2].4 > 0 && bounds_acc[2].2 - bounds_acc[2].0 >= min_part_w;
            if ok_l && ok_m && ok_r {
                let make = |id: u32, b: (usize, usize, usize, usize, usize)| Component {
                    id,
                    area: Rect {
                        x: b.0,
                        y: b.1,
                        end_x: b.2,
                        end_y: b.3,
                    },
                    pixel_count: b.4,
                };
                self.split_touching_horizontal(
                    make(left_id, bounds_acc[0]),
                    min_height,
                    frame_h,
                    out,
                );
                out.push(make(mid_id, bounds_acc[1]));
                self.split_touching_horizontal(
                    make(right_id, bounds_acc[2]),
                    min_height,
                    frame_h,
                    out,
                );
                return;
            }
            for y in comp.area.y..comp.area.end_y {
                let row_off = y * self.w;
                for x in comp.area.x..comp.area.end_x {
                    let o = self.owner[row_off + x];
                    if o == left_id || o == mid_id || o == right_id {
                        self.owner[row_off + x] = comp.id;
                    }
                }
            }
        }

        // Step 2: Globally optimal width-weighted 1D DP segmentation over column
        // positions spaced by at least step = max(1, ch / 7) (keeping every
        // local seam_ink minimum). Maximizes sum((b - a) * ocr_score(a, b)) minus
        // cut cost (0.06 * ch + 0.10 * seam_ink[a]) per internal boundary.
        let mut nodes: Vec<usize> = Vec::new();
        nodes.push(0);
        let step = (ch / 7).max(1);
        let mut last_node = 0usize;
        for x in min_part_w..=cw.saturating_sub(min_part_w) {
            let local_min = seam_ink[x] <= seam_ink[x - 1]
                && seam_ink[x] < seam_ink.get(x + 1).copied().unwrap_or(usize::MAX);
            if x - last_node >= step || (local_min && x - last_node >= (step / 2).max(1)) {
                nodes.push(x);
                last_node = x;
            }
        }
        if *nodes.last().unwrap() != cw {
            nodes.push(cw);
        }

        let m = nodes.len();
        let cut_base_cost = 0.06 * ch as f32;
        let mut dp = vec![f32::NEG_INFINITY; m];
        let mut prev = vec![0usize; m];
        dp[0] = 0.0;
        let mut whole_seeded = false;
        if cw <= max_char_w {
            if m <= 2 {
                out.push(comp);
                return;
            }
            // Exact DP lower bound: if keeping the single component unsplit already
            // beats the theoretical upper bound of any multi-segment split (every
            // segment <= 1.0 minus at least one internal cut cost), no split can win.
            let min_seam = nodes[1..m - 1]
                .iter()
                .map(|&x| seam_ink[x])
                .min()
                .unwrap_or(0);
            let whole_score = self.score_horizontal_slice(&comp, 0, cw);
            let no_split = (cw as f32) * whole_score;
            let max_split = (cw as f32) - (cut_base_cost + 0.10 * min_seam as f32);
            if no_split >= max_split {
                out.push(comp);
                return;
            }
            dp[m - 1] = no_split;
            prev[m - 1] = 0;
            whole_seeded = true;
        }

        for i in 0..m {
            if !dp[i].is_finite() {
                continue;
            }
            let a = nodes[i];
            let cut_cost = if i == 0 {
                0.0
            } else {
                cut_base_cost + 0.10 * seam_ink[a] as f32
            };
            for j in (i + 1)..m {
                if whole_seeded && i == 0 && j == m - 1 {
                    continue;
                }
                let b = nodes[j];
                let seg_w = b - a;
                if seg_w < min_part_w {
                    continue;
                }
                if seg_w > max_char_w {
                    break;
                }
                let score = self.score_horizontal_slice(&comp, a, b);
                let cand = dp[i] + (seg_w as f32) * score - cut_cost;
                if cand > dp[j] {
                    dp[j] = cand;
                    prev[j] = i;
                }
            }
        }

        // Reconstruct optimal cut sequence [0 = x_0 < x_1 < ... < x_k = cw].
        let mut cuts = Vec::new();
        if dp[m - 1].is_finite() {
            let mut cur = m - 1;
            while cur > 0 {
                cuts.push(nodes[cur]);
                cur = prev[cur];
            }
            cuts.push(0);
            cuts.reverse();
        }
        if cuts.len() <= 2 {
            // Fall back to slanted italic cut only if no upright split was found
            // and the component is wider than 1.25 * height.
            if cw * 4 > ch * 5 {
                let mid_y = (ch as f32) * 0.5;
                let cut_lo = min_part_w;
                let cut_hi = (cw - min_part_w).min(max_char_w);
                let mut best_seam = usize::MAX;
                let mut best_dx = None;
                let mut best_shear = 0.0f32;
                for &shear in &SPLIT_SHEARS[1..] {
                    let mut s_seam = vec![0usize; cw];
                    for dy in 0..ch {
                        let row_off = (comp.area.y + dy) * self.w + comp.area.x;
                        let shift = ((dy as f32 - mid_y) * shear).round() as isize;
                        for dx in 1..cw {
                            if self.owner[row_off + dx] == comp.id
                                && self.owner[row_off + dx - 1] == comp.id
                            {
                                let idx = dx as isize + shift;
                                if idx >= 0 && (idx as usize) < cw {
                                    s_seam[idx as usize] += 1;
                                }
                            }
                        }
                    }
                    for dx in cut_lo..=cut_hi {
                        if s_seam[dx] < best_seam {
                            best_seam = s_seam[dx];
                            best_dx = Some(dx);
                            best_shear = shear;
                        }
                    }
                }
                if let Some(split_dx) = best_dx.filter(|_| best_seam <= (ch * 2 / 5).max(1)) {
                    let left_id = self.next_id;
                    let right_id = self.next_id.saturating_add(1);
                    self.next_id = self.next_id.saturating_add(2);
                    let mut acc = [(usize::MAX, usize::MAX, 0usize, 0usize, 0usize); 2];
                    for dy in 0..ch {
                        let y = comp.area.y + dy;
                        let row_off = y * self.w;
                        let cut = split_dx as f32 - (dy as f32 - mid_y) * best_shear;
                        for dx in 0..cw {
                            let x = comp.area.x + dx;
                            if self.owner[row_off + x] != comp.id {
                                continue;
                            }
                            let (slot, id) = if (dx as f32) < cut {
                                (0, left_id)
                            } else {
                                (1, right_id)
                            };
                            self.owner[row_off + x] = id;
                            let b = &mut acc[slot];
                            b.0 = b.0.min(x);
                            b.1 = b.1.min(y);
                            b.2 = b.2.max(x + 1);
                            b.3 = b.3.max(y + 1);
                            b.4 += 1;
                        }
                    }
                    if acc[0].4 > 0
                        && acc[1].4 > 0
                        && acc[0].2 - acc[0].0 >= min_part_w
                        && acc[1].2 - acc[1].0 >= min_part_w
                    {
                        let make = |id: u32, b: (usize, usize, usize, usize, usize)| Component {
                            id,
                            area: Rect {
                                x: b.0,
                                y: b.1,
                                end_x: b.2,
                                end_y: b.3,
                            },
                            pixel_count: b.4,
                        };
                        self.split_touching_horizontal(
                            make(left_id, acc[0]),
                            min_height,
                            frame_h,
                            out,
                        );
                        self.split_touching_horizontal(
                            make(right_id, acc[1]),
                            min_height,
                            frame_h,
                            out,
                        );
                        return;
                    }
                    for y in comp.area.y..comp.area.end_y {
                        let row_off = y * self.w;
                        for x in comp.area.x..comp.area.end_x {
                            let o = self.owner[row_off + x];
                            if o == left_id || o == right_id {
                                self.owner[row_off + x] = comp.id;
                            }
                        }
                    }
                }
            }
            out.push(comp);
            return;
        }

        // Assign disjoint component IDs for each DP segment and emit tightened rects.
        let num_segs = cuts.len() - 1;
        let first_id = self.next_id;
        self.next_id = self.next_id.saturating_add(num_segs as u32);
        let mut acc = vec![(usize::MAX, usize::MAX, 0usize, 0usize, 0usize); num_segs];
        for (seg_idx, win) in cuts.windows(2).enumerate() {
            let (dx0, dx1) = (win[0], win[1]);
            let id = first_id + seg_idx as u32;
            let b = &mut acc[seg_idx];
            for dy in 0..ch {
                let y = comp.area.y + dy;
                let row_off = y * self.w;
                for dx in dx0..dx1 {
                    let x = comp.area.x + dx;
                    if self.owner[row_off + x] == comp.id {
                        self.owner[row_off + x] = id;
                        b.0 = b.0.min(x);
                        b.1 = b.1.min(y);
                        b.2 = b.2.max(x + 1);
                        b.3 = b.3.max(y + 1);
                        b.4 += 1;
                    }
                }
            }
        }
        for (seg_idx, b) in acc.into_iter().enumerate() {
            if b.4 > 0 {
                out.push(Component {
                    id: first_id + seg_idx as u32,
                    area: Rect {
                        x: b.0,
                        y: b.1,
                        end_x: b.2,
                        end_y: b.3,
                    },
                    pixel_count: b.4,
                });
            }
        }
    }

    /// Extract exact 8-bit soft coverage for one glyph's owned components,
    /// rotating it into upright reading orientation. Neighboring components never bleed in.
    fn extract_glyph_bitmap_u8(
        &self,
        glyph: &GlyphBox,
        polarity: u8,
        orientation: Orientation,
    ) -> (Vec<u8>, usize, usize) {
        let r = glyph.area;
        let (rw, rh) = (r.width(), r.height());
        let mut raw = vec![0u8; rw * rh];
        let owned = |id: u32| id != 0 && glyph.ids.contains(&id);

        for dy in 0..rh {
            let y = r.y + dy;
            let row_off = y * self.w;
            for dx in 0..rw {
                let x = r.x + dx;
                let idx = row_off + x;
                let o = self.owner[idx];
                if owned(o) {
                    raw[dy * rw + dx] = self.cov[idx];
                } else if self.ink[idx] & 3 != polarity && self.ink[idx] != 0 {
                    // Anti-aliased background fringe adjacent to this glyph only.
                    let touches_owned = (x > 0 && owned(self.owner[idx - 1]))
                        || (x + 1 < self.w && owned(self.owner[idx + 1]))
                        || (y > 0 && owned(self.owner[idx - self.w]))
                        || (y + 1 < self.h && owned(self.owner[idx + self.w]));
                    if touches_owned {
                        raw[dy * rw + dx] = 255u8.saturating_sub(self.cov[idx]);
                    }
                }
            }
        }

        match orientation {
            Orientation::Deg0 => (raw, rw, rh),
            Orientation::Deg180 => {
                let mut out = vec![0u8; rw * rh];
                for y in 0..rh {
                    for x in 0..rw {
                        out[y * rw + x] = raw[(rh - 1 - y) * rw + (rw - 1 - x)];
                    }
                }
                (out, rw, rh)
            }
            Orientation::Deg90Ccw => {
                // Text rotated 90° CCW on screen -> rotate bitmap 90° CW to make upright.
                let (ow, oh) = (rh, rw);
                let mut out = vec![0u8; ow * oh];
                for oy in 0..oh {
                    for ox in 0..ow {
                        out[oy * ow + ox] = raw[(rh - 1 - ox) * rw + oy];
                    }
                }
                (out, ow, oh)
            }
            Orientation::Deg90Cw => {
                // Text rotated 90° CW on screen -> rotate bitmap 90° CCW to make upright.
                let (ow, oh) = (rh, rw);
                let mut out = vec![0u8; ow * oh];
                for oy in 0..oh {
                    for ox in 0..ow {
                        out[oy * ow + ox] = raw[ox * rw + (rw - 1 - oy)];
                    }
                }
                (out, ow, oh)
            }
        }
    }

    /// Sample continuous foreground coverage for `polarity` at a sub-pixel coordinate.
    fn sample_polarity_cov(&self, fx: f64, fy: f64, polarity: u8) -> f32 {
        if fx < 0.0 || fy < 0.0 || fx >= (self.w as f64 - 1.0) || fy >= (self.h as f64 - 1.0) {
            return 0.0;
        }
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let tx = (fx - x0 as f64) as f32;
        let ty = (fy - y0 as f64) as f32;
        let at = |x: usize, y: usize| -> f32 {
            let idx = y * self.w + x;
            let p = self.ink[idx] & 3;
            if p == polarity {
                f32::from(self.cov[idx]) / 255.0
            } else if p != 0 {
                f32::from(255u8.saturating_sub(self.cov[idx])) / 255.0
            } else {
                0.0
            }
        };
        let c00 = at(x0, y0);
        let c10 = at(x0 + 1, y0);
        let c01 = at(x0, y0 + 1);
        let c11 = at(x0 + 1, y0 + 1);
        let top = c00 + (c10 - c00) * tx;
        let bot = c01 + (c11 - c01) * tx;
        top + (bot - top) * ty
    }
}

/// Ridler & Calvard (1978) iterative bimodal threshold selection on an 8-bit histogram.
fn ridler_calvard(hist: &[u32; 256], lo: u8, hi: u8) -> (u8, u8, u8) {
    let mut pivot = lo + (hi - lo) / 2;
    let mut mean_lo = lo;
    let mut mean_hi = hi;
    for _ in 0..RIDLER_CALVARD_ITERATIONS {
        let (mut sum_lo, mut cnt_lo) = (0u64, 0u64);
        let (mut sum_hi, mut cnt_hi) = (0u64, 0u64);
        for v in usize::from(lo)..=usize::from(hi) {
            let c = u64::from(hist[v]);
            if c == 0 {
                continue;
            }
            if v <= usize::from(pivot) {
                sum_lo += c * v as u64;
                cnt_lo += c;
            } else {
                sum_hi += c * v as u64;
                cnt_hi += c;
            }
        }
        if cnt_lo == 0 || cnt_hi == 0 {
            break;
        }
        mean_lo = (sum_lo / cnt_lo) as u8;
        mean_hi = (sum_hi / cnt_hi) as u8;
        let next = mean_lo + (mean_hi.saturating_sub(mean_lo)) / 2;
        if next == pivot {
            break;
        }
        pivot = next;
    }
    (mean_lo, mean_hi, pivot)
}

pub(super) fn detect(policy: &Policy, picture: &impl Raster) -> R<Vec<(Rect, Kind)>> {
    static LAST_FRAME_CACHE: Mutex<Option<(FrameDigestKey, Vec<(Rect, Kind)>)>> = Mutex::new(None);
    let (w, h) = picture.size();
    if w == 0 || h == 0 {
        return Err("Empty redaction picture".into());
    }
    if h < policy.min_height && w < policy.min_height {
        return Ok(Vec::new());
    }

    // Reuse the immediately preceding frame's detections when dimensions, OCR
    // policy parameters, and exact per-row SHA-256 frame digest all match.
    // Only the 32-byte digest and geometry/category results are retained.
    let digest = compute_frame_digest(picture, policy.workers)?;
    let key = FrameDigestKey {
        emails: policy.emails,
        phones: policy.phones,
        cards: policy.cards,
        contrast: policy.contrast,
        min_height: policy.min_height,
        tolerance_bits: policy.tolerance.to_bits(),
        width: w,
        height: h,
        digest,
    };
    if let Ok(guard) = LAST_FRAME_CACHE.lock() {
        if let Some((cached_key, cached_hits)) = guard.as_ref() {
            if *cached_key == key {
                return Ok(cached_hits.clone());
            }
        }
    }

    let found = detect_uncached(policy, picture)?;
    if let Ok(mut guard) = LAST_FRAME_CACHE.lock() {
        *guard = Some((key, found.clone()));
    }
    Ok(found)
}

fn detect_uncached(policy: &Policy, picture: &impl Raster) -> R<Vec<(Rect, Kind)>> {
    let (_w, h) = picture.size();
    let mut seg = SegmentedFrame::from_raster(policy, picture)?;
    let raw_pieces = seg.extract_components(None);
    let mut found = Vec::new();

    // Run unsplit passes (horizontal 0°/180°, vertical 90°/270°, and tilted) across
    // both polarities first so touching-glyph DP only runs on genuinely unhit fused blobs.
    for (pol_idx, raw_list) in raw_pieces.iter().enumerate() {
        let polarity = pol_idx as u8 + 1;

        // Pass 1a: Horizontal 0° and 180° on unsplit connected components.
        let horiz_boxes: Vec<GlyphBox> = raw_list
            .iter()
            .filter(|c| {
                c.area.width() <= c.area.height() * 2 || c.area.height() < policy.min_height
            })
            .map(|c| GlyphBox {
                area: c.area,
                oriented: c.area,
                ids: vec![c.id],
            })
            .collect();
        let horiz_lines = group_lines(&horiz_boxes, policy.min_height);
        let horiz_hits = classify_and_recognize_lines(
            &seg,
            &horiz_lines,
            polarity,
            Orientation::Deg0,
            Some(Orientation::Deg180),
            policy,
        )?;
        for hit in horiz_hits {
            push_unique(&mut found, hit);
        }

        // Pass 2: Vertical 90° CCW (bottom-to-top) and 90° CW (top-to-bottom)
        // on unsplit components not already covered by a horizontal hit.
        let remaining_unsplit: Vec<&Component> = raw_list
            .iter()
            .filter(|c| !covered_by_hit(c.area, &found))
            .collect();
        if remaining_unsplit.len() >= 5 {
            let ccw_boxes: Vec<GlyphBox> = remaining_unsplit
                .iter()
                .filter(|c| {
                    c.area.height() <= c.area.width() * 2 || c.area.width() < policy.min_height
                })
                .map(|c| GlyphBox {
                    area: c.area,
                    oriented: Rect {
                        x: h - c.area.end_y,
                        y: c.area.x,
                        end_x: h - c.area.y,
                        end_y: c.area.end_x,
                    },
                    ids: vec![c.id],
                })
                .collect();
            let vert_lines = group_lines(&ccw_boxes, policy.min_height);
            let vert_hits = classify_and_recognize_lines(
                &seg,
                &vert_lines,
                polarity,
                Orientation::Deg90Ccw,
                Some(Orientation::Deg90Cw),
                policy,
            )?;
            for hit in vert_hits {
                push_unique(&mut found, hit);
            }
        }

        // Pass 3a: Arbitrary-angle tilted chains and elongated tilted blobs on
        // unsplit components not covered by horizontal or vertical passes.
        let mut tilted_blobs = Vec::new();
        for comp in raw_list {
            if !covered_by_hit(comp.area, &found) {
                if let Some(blob) = elongated_tilted_blob(&seg, comp, policy.min_height) {
                    tilted_blobs.push(blob);
                }
            }
        }
        let tilted_candidates: Vec<&Component> = raw_list
            .iter()
            .filter(|c| {
                !covered_by_hit(c.area, &found)
                    && c.area.width() <= c.area.height() * 3
                    && c.area.height() <= c.area.width() * 3
            })
            .collect();
        if tilted_candidates.len() >= 5 {
            let chains = find_tilted_chains(&tilted_candidates, policy.min_height);
            for (angle, cx, cy, u_min, u_max, v_min, v_max) in chains {
                detect_deskewed_strip(
                    &seg, polarity, angle, cx, cy, u_min, u_max, v_min, v_max, policy, &mut found,
                )?;
            }
        }
        for (angle, cx, cy, u_min, u_max, v_min, v_max) in tilted_blobs {
            detect_deskewed_strip(
                &seg, polarity, angle, cx, cy, u_min, u_max, v_min, v_max, policy, &mut found,
            )?;
        }
    }

    // Pass 1b: Split touching/joined horizontal components among remaining
    // unhit components in parallel across compact per-component patches, then
    // apply splits to `seg.owner` and re-run horizontal 0° / 180° recognition.
    for (pol_idx, raw_list) in raw_pieces.into_iter().enumerate() {
        let polarity = pol_idx as u8 + 1;
        let mut candidates = Vec::new();
        let mut passthrough = Vec::new();
        for comp in raw_list {
            if covered_by_hit(comp.area, &found) || overlaps_hit(comp.area, &found) {
                continue;
            }
            let cw = comp.area.width();
            let ch = comp.area.height();
            let min_part_w = (ch / 5).max(2);
            if ch >= policy.min_height
                && cw * 4 > ch * 3
                && comp.pixel_count * 100 < cw * ch * 72
                && !(comp.area.y == 0 && comp.area.end_y == seg.h && cw > ch)
                && cw >= min_part_w * 2
            {
                candidates.push(comp);
            } else {
                passthrough.push(comp);
            }
        }
        if candidates.is_empty() {
            continue;
        }
        let _ = fast_segmentation_bank();
        let mut patches: Vec<(Component, SegmentedFrame)> = candidates
            .into_iter()
            .map(|comp| {
                let cw = comp.area.width();
                let ch = comp.area.height();
                let mut owner = vec![0u32; cw * ch];
                let mut cov = vec![0u8; cw * ch];
                for dy in 0..ch {
                    let src_off = (comp.area.y + dy) * seg.w + comp.area.x;
                    let dst_off = dy * cw;
                    for dx in 0..cw {
                        if seg.owner[src_off + dx] == comp.id {
                            owner[dst_off + dx] = 1;
                            cov[dst_off + dx] = seg.cov[src_off + dx];
                        }
                    }
                }
                let patch = SegmentedFrame {
                    w: cw,
                    h: ch,
                    ink: Vec::new(),
                    cov,
                    owner,
                    next_id: 2,
                };
                (comp, patch)
            })
            .collect();

        let workers = policy.workers.min(patches.len()).max(1);
        let mut results: Vec<Vec<Component>> = vec![Vec::new(); patches.len()];
        let min_height = policy.min_height;
        if workers == 1 {
            for (slot, (comp, patch)) in results.iter_mut().zip(&mut patches) {
                let local = Component {
                    id: 1,
                    area: Rect {
                        x: 0,
                        y: 0,
                        end_x: comp.area.width(),
                        end_y: comp.area.height(),
                    },
                    pixel_count: comp.pixel_count,
                };
                patch.split_touching_horizontal(local, min_height, usize::MAX, slot);
            }
        } else {
            std::thread::scope(|scope| -> R<()> {
                let mut handles = Vec::new();
                let total = patches.len();
                let mut rest_patches = patches.as_mut_slice();
                let mut rest_results = results.as_mut_slice();
                for i in 0..workers {
                    let take = total / workers + usize::from(i < total % workers);
                    if take == 0 {
                        break;
                    }
                    let (p_chunk, p_tail) = rest_patches.split_at_mut(take);
                    rest_patches = p_tail;
                    let (r_chunk, r_tail) = rest_results.split_at_mut(take);
                    rest_results = r_tail;
                    handles.push(
                        std::thread::Builder::new()
                            .spawn_scoped(scope, move || {
                                for (slot, (comp, patch)) in r_chunk.iter_mut().zip(p_chunk) {
                                    let local = Component {
                                        id: 1,
                                        area: Rect {
                                            x: 0,
                                            y: 0,
                                            end_x: comp.area.width(),
                                            end_y: comp.area.height(),
                                        },
                                        pixel_count: comp.pixel_count,
                                    };
                                    patch.split_touching_horizontal(
                                        local,
                                        min_height,
                                        usize::MAX,
                                        slot,
                                    );
                                }
                            })
                            .map_err(|e| format!("Cannot start recognition worker: {e}"))?,
                    );
                }
                for handle in handles {
                    handle.join().map_err(|_| "Recognition worker failed")?;
                }
                Ok(())
            })?;
        }

        let mut split_parts = passthrough;
        let mut did_split = false;
        for ((orig, patch), parts) in patches.into_iter().zip(results) {
            if parts.len() <= 1 {
                split_parts.push(orig);
                continue;
            }
            did_split = true;
            let base_id = seg.next_id;
            seg.next_id = seg.next_id.saturating_add(parts.len() as u32);
            let mut id_map = HashMap::with_capacity(parts.len());
            for (idx, part) in parts.iter().enumerate() {
                let global_id = base_id + idx as u32;
                id_map.insert(part.id, global_id);
                split_parts.push(Component {
                    id: global_id,
                    area: Rect {
                        x: orig.area.x + part.area.x,
                        y: orig.area.y + part.area.y,
                        end_x: orig.area.x + part.area.end_x,
                        end_y: orig.area.y + part.area.end_y,
                    },
                    pixel_count: part.pixel_count,
                });
            }
            let cw = orig.area.width();
            let ch = orig.area.height();
            for dy in 0..ch {
                let dst_off = (orig.area.y + dy) * seg.w + orig.area.x;
                let src_off = dy * cw;
                for dx in 0..cw {
                    let local_id = patch.owner[src_off + dx];
                    if local_id != 0 {
                        if let Some(&global_id) = id_map.get(&local_id) {
                            seg.owner[dst_off + dx] = global_id;
                        }
                    }
                }
            }
        }

        if did_split {
            let split_boxes: Vec<GlyphBox> = split_parts
                .iter()
                .filter(|c| {
                    c.area.width() <= c.area.height() * 2 || c.area.height() < policy.min_height
                })
                .map(|c| GlyphBox {
                    area: c.area,
                    oriented: c.area,
                    ids: vec![c.id],
                })
                .collect();
            let split_lines = group_lines(&split_boxes, policy.min_height);
            let split_hits = classify_and_recognize_lines(
                &seg,
                &split_lines,
                polarity,
                Orientation::Deg0,
                Some(Orientation::Deg180),
                policy,
            )?;
            for hit in split_hits {
                push_unique(&mut found, hit);
            }
        }
    }

    found.sort_by_key(|(r, _)| (r.y, r.x));
    Ok(found)
}

fn covered_by_hit(r: Rect, hits: &[(Rect, Kind)]) -> bool {
    let cx = (r.x + r.end_x) / 2;
    let cy = (r.y + r.end_y) / 2;
    hits.iter()
        .any(|(hr, _)| cx >= hr.x && cx < hr.end_x && cy >= hr.y && cy < hr.end_y)
}

fn overlaps_hit(r: Rect, hits: &[(Rect, Kind)]) -> bool {
    hits.iter().any(|(hr, _)| {
        let ix = r.end_x.min(hr.end_x).saturating_sub(r.x.max(hr.x));
        let iy = r.end_y.min(hr.end_y).saturating_sub(r.y.max(hr.y));
        let inter = ix * iy;
        let hr_area = hr.width() * hr.height();
        hr_area > 0 && inter * 2 >= hr_area
    })
}

fn push_unique(out: &mut Vec<(Rect, Kind)>, candidate: (Rect, Kind)) {
    let (r, k) = candidate;
    let duplicate = out.iter().any(|&(er, ek)| {
        if ek != k {
            return false;
        }
        let ix = r.end_x.min(er.end_x).saturating_sub(r.x.max(er.x));
        let iy = r.end_y.min(er.end_y).saturating_sub(r.y.max(er.y));
        let inter = ix * iy;
        let min_area = (r.width() * r.height()).min(er.width() * er.height());
        min_area > 0 && inter * 2 >= min_area
    });
    if !duplicate {
        out.push(candidate);
    }
}

/// Detect whether a single wide/tall connected component is a tilted multi-character
/// ink blob (e.g., joined characters rotated at an oblique angle) via 2x2 PCA.
fn elongated_tilted_blob(
    seg: &SegmentedFrame,
    comp: &Component,
    min_height: usize,
) -> Option<(f64, f64, f64, f64, f64, f64, f64)> {
    let cw = comp.area.width();
    let ch = comp.area.height();
    let major = cw.max(ch);
    let minor = cw.min(ch);
    if minor < min_height || major < min_height * 3 || comp.pixel_count < min_height * 4 {
        return None;
    }
    let (mut sx, mut sy, mut cnt) = (0.0f64, 0.0f64, 0.0f64);
    for y in comp.area.y..comp.area.end_y {
        let row_off = y * seg.w;
        for x in comp.area.x..comp.area.end_x {
            if seg.owner[row_off + x] == comp.id {
                sx += x as f64 + 0.5;
                sy += y as f64 + 0.5;
                cnt += 1.0;
            }
        }
    }
    if cnt < 16.0 {
        return None;
    }
    let cx = sx / cnt;
    let cy = sy / cnt;
    let (mut cxx, mut cxy, mut cyy) = (0.0f64, 0.0f64, 0.0f64);
    for y in comp.area.y..comp.area.end_y {
        let row_off = y * seg.w;
        for x in comp.area.x..comp.area.end_x {
            if seg.owner[row_off + x] == comp.id {
                let dx = x as f64 + 0.5 - cx;
                let dy = y as f64 + 0.5 - cy;
                cxx += dx * dx;
                cxy += dx * dy;
                cyy += dy * dy;
            }
        }
    }
    let trace = cxx + cyy;
    let diff = cxx - cyy;
    let disc = (diff * diff + 4.0 * cxy * cxy).sqrt();
    let l1 = (trace + disc) * 0.5;
    let l2 = ((trace - disc) * 0.5).max(0.0);
    // Require strong elongation (principal eigenvalue ratio >= 4.0) and oblique
    // angle (|sin(2θ)| > 0.17, ~5° away from horizontal/vertical axes).
    if l1 <= 0.0 || l1 < l2 * 4.0 {
        return None;
    }
    let angle = 0.5 * (2.0 * cxy).atan2(diff);
    if (2.0 * angle).sin().abs() <= 0.17 {
        return None;
    }
    let (cos_t, sin_t) = (angle.cos(), angle.sin());
    let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for y in comp.area.y..comp.area.end_y {
        let row_off = y * seg.w;
        for x in comp.area.x..comp.area.end_x {
            if seg.owner[row_off + x] == comp.id {
                let dx = x as f64 + 0.5 - cx;
                let dy = y as f64 + 0.5 - cy;
                let u = dx * cos_t + dy * sin_t;
                let v = -dx * sin_t + dy * cos_t;
                u_min = u_min.min(u);
                u_max = u_max.max(u);
                v_min = v_min.min(v);
                v_max = v_max.max(v);
            }
        }
    }
    let thickness = v_max - v_min;
    if thickness < min_height as f64 * 0.8 || (u_max - u_min) < thickness * 2.5 {
        return None;
    }
    // Reserve a deskew margin of max(3.0, 0.5 * thickness) pixels around the blob.
    let pad = (thickness * 0.5).max(3.0);
    Some((
        angle,
        cx,
        cy,
        u_min - pad,
        u_max + pad,
        v_min - pad,
        v_max + pad,
    ))
}

/// Find collinear chains of tilted components at arbitrary oblique angles.
fn find_tilted_chains(
    comps: &[&Component],
    min_height: usize,
) -> Vec<(f64, f64, f64, f64, f64, f64, f64)> {
    let n = comps.len();
    let centers: Vec<(f64, f64, f64)> = comps
        .iter()
        .map(|c| {
            let cx = (c.area.x + c.area.end_x) as f64 * 0.5;
            let cy = (c.area.y + c.area.end_y) as f64 * 0.5;
            let s = c.area.width().max(c.area.height()) as f64;
            (cx, cy, s)
        })
        .collect();

    let mut seed_order: Vec<usize> = (0..n).collect();
    seed_order.sort_unstable_by(|&a, &b| {
        centers[b]
            .2
            .total_cmp(&centers[a].2)
            .then_with(|| a.cmp(&b))
    });
    let mut by_x: Vec<usize> = (0..n).collect();
    by_x.sort_unstable_by(|&a, &b| {
        centers[a]
            .0
            .total_cmp(&centers[b].0)
            .then_with(|| a.cmp(&b))
    });
    let mut used = vec![false; n];
    let mut chains = Vec::new();

    for seed in seed_order {
        if used[seed] {
            continue;
        }
        let (sx, sy, ss) = centers[seed];
        if ss < min_height as f64 {
            continue;
        }
        let max_dist = ss * 2.5;
        let x_lo = by_x.partition_point(|&i| centers[i].0 < sx - max_dist);
        let x_hi = by_x.partition_point(|&i| centers[i].0 <= sx + max_dist);
        let mut best_chain: Vec<usize> = Vec::new();
        for &nb in &by_x[x_lo..x_hi] {
            if nb == seed || used[nb] {
                continue;
            }
            let (nx, ny, ns) = centers[nb];
            if (ny - sy).abs() > max_dist || ns < ss * 0.4 || ns > ss * 2.2 {
                continue;
            }
            let dx = nx - sx;
            let dy = ny - sy;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist < ss * 0.3 || dist > max_dist {
                continue;
            }
            let ux = dx / dist;
            let uy = dy / dist;
            // Oblique directions only (~4.6° away from horizontal and vertical axes).
            if ux.abs() <= 0.08 || uy.abs() <= 0.08 {
                continue;
            }
            let mut line_pts: Vec<(f64, usize)> = Vec::new();
            for (k, &(kx, ky, ks)) in centers.iter().enumerate() {
                if used[k] || ks > ss * 2.2 {
                    continue;
                }
                let rx = kx - sx;
                let ry = ky - sy;
                let perp = (-rx * uy + ry * ux).abs();
                if perp <= ss * 0.80 {
                    let along = rx * ux + ry * uy;
                    line_pts.push((along, k));
                }
            }
            if line_pts.len() < 5 {
                continue;
            }
            line_pts.sort_by(|a, b| a.0.total_cmp(&b.0));
            let seed_pos = line_pts.iter().position(|&(_, idx)| idx == seed).unwrap();
            let mut lo = seed_pos;
            while lo > 0 && (line_pts[lo].0 - line_pts[lo - 1].0) <= ss * 2.0 {
                lo -= 1;
            }
            let mut hi = seed_pos;
            while hi + 1 < line_pts.len() && (line_pts[hi + 1].0 - line_pts[hi].0) <= ss * 2.0 {
                hi += 1;
            }
            let slice = &line_pts[lo..=hi];
            let tall = slice
                .iter()
                .filter(|&&(_, idx)| centers[idx].2 >= min_height as f64)
                .count();
            if slice.len() >= 5 && tall >= 3 && slice.len() > best_chain.len() {
                best_chain = slice.iter().map(|&(_, idx)| idx).collect();
            }
        }
        if best_chain.len() >= 5 {
            // Refine the chain angle by 2x2 PCA and re-grow along the exact axis
            // so end-of-line ascenders/descenders are never dropped by 2-point angle drift.
            let pca = |chain: &[usize]| -> (f64, f64, f64) {
                let k = chain.len() as f64;
                let cx = chain.iter().map(|&i| centers[i].0).sum::<f64>() / k;
                let cy = chain.iter().map(|&i| centers[i].1).sum::<f64>() / k;
                let (mut cxx, mut cxy, mut cyy) = (0.0, 0.0, 0.0);
                for &i in chain {
                    let dx = centers[i].0 - cx;
                    let dy = centers[i].1 - cy;
                    cxx += dx * dx;
                    cxy += dx * dy;
                    cyy += dy * dy;
                }
                (cx, cy, 0.5 * (2.0 * cxy).atan2(cxx - cyy))
            };
            let (rcx, rcy, rangle) = pca(&best_chain);
            let (rux, ruy) = (rangle.cos(), rangle.sin());
            let mut refined: Vec<(f64, usize)> = Vec::new();
            for (k, &(kx, ky, ks)) in centers.iter().enumerate() {
                if used[k] || ks > ss * 2.2 {
                    continue;
                }
                let rx = kx - rcx;
                let ry = ky - rcy;
                if (-rx * ruy + ry * rux).abs() <= ss * 0.80 {
                    refined.push((rx * rux + ry * ruy, k));
                }
            }
            refined.sort_by(|a, b| a.0.total_cmp(&b.0));
            if let Some(seed_pos) = refined.iter().position(|&(_, idx)| idx == seed) {
                let mut lo = seed_pos;
                while lo > 0 && (refined[lo].0 - refined[lo - 1].0) <= ss * 2.0 {
                    lo -= 1;
                }
                let mut hi = seed_pos;
                while hi + 1 < refined.len() && (refined[hi + 1].0 - refined[hi].0) <= ss * 2.0 {
                    hi += 1;
                }
                let grown: Vec<usize> = refined[lo..=hi].iter().map(|&(_, idx)| idx).collect();
                if grown.len() >= best_chain.len() {
                    best_chain = grown;
                }
            }
            for &idx in &best_chain {
                used[idx] = true;
            }
            let (cx, cy, angle) = pca(&best_chain);
            let (cos_t, sin_t) = (angle.cos(), angle.sin());
            let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
            for &i in &best_chain {
                let r = comps[i].area;
                for &(px, py) in &[
                    (r.x as f64, r.y as f64),
                    (r.end_x as f64, r.y as f64),
                    (r.x as f64, r.end_y as f64),
                    (r.end_x as f64, r.end_y as f64),
                ] {
                    let dx = px - cx;
                    let dy = py - cy;
                    let u = dx * cos_t + dy * sin_t;
                    let v = -dx * sin_t + dy * cos_t;
                    u_min = u_min.min(u);
                    u_max = u_max.max(u);
                    v_min = v_min.min(v);
                    v_max = v_max.max(v);
                }
            }
            // Reserve a deskew margin of max(3.0, 0.5 * size) pixels around the chain.
            let pad = (ss * 0.5).max(3.0);
            chains.push((
                angle,
                cx,
                cy,
                u_min - pad,
                u_max + pad,
                v_min - pad,
                v_max + pad,
            ));
        }
    }
    chains
}

/// Resample a tilted strip upright at `-angle`, run horizontal OCR (0° and 180°),
/// and project any detected private data rectangles back to original image coordinates.
#[allow(clippy::too_many_arguments)]
fn detect_deskewed_strip(
    seg: &SegmentedFrame,
    polarity: u8,
    angle: f64,
    cx: f64,
    cy: f64,
    u_min: f64,
    u_max: f64,
    v_min: f64,
    v_max: f64,
    policy: &Policy,
    out: &mut Vec<(Rect, Kind)>,
) -> R<()> {
    let sw = (u_max - u_min).ceil() as usize;
    let sh = (v_max - v_min).ceil() as usize;
    if sw < policy.min_height || sh < policy.min_height {
        return Ok(());
    }
    let strip_bytes = sw
        .checked_mul(sh)
        .and_then(|n| n.checked_mul(12))
        .ok_or("Deskew strip overflow")?;
    let _lease = reserve(strip_bytes)?;

    let (cos_t, sin_t) = (angle.cos(), angle.sin());
    let mut strip_cov = vec![0.0f32; sw * sh];
    for sy in 0..sh {
        let v = v_min + sy as f64 + 0.5;
        let row_off = sy * sw;
        for sx in 0..sw {
            let u = u_min + sx as f64 + 0.5;
            let fx = cx + u * cos_t - v * sin_t;
            let fy = cy + u * sin_t + v * cos_t;
            strip_cov[row_off + sx] = seg.sample_polarity_cov(fx, fy, polarity);
        }
    }

    let mut strip = SegmentedFrame::from_strip(sw, sh, &strip_cov);
    let dark_raw = strip.extract_components(Some(DARK));
    let raw_comps = &dark_raw[DARK as usize - 1];
    let boxes: Vec<GlyphBox> = raw_comps
        .iter()
        .filter(|c| c.area.width() <= c.area.height() * 2 || c.area.height() < policy.min_height)
        .map(|c| GlyphBox {
            area: c.area,
            oriented: c.area,
            ids: vec![c.id],
        })
        .collect();
    let strip_lines = group_lines(&boxes, policy.min_height);
    let mut hits = classify_and_recognize_lines(
        &strip,
        &strip_lines,
        DARK,
        Orientation::Deg0,
        Some(Orientation::Deg180),
        policy,
    )?;
    if hits.is_empty() {
        let mut parts = Vec::new();
        let mut did_split = false;
        for comp in raw_comps.iter().cloned() {
            let before = parts.len();
            strip.split_touching_horizontal(comp, policy.min_height, strip.h, &mut parts);
            if parts.len() > before + 1 {
                did_split = true;
            }
        }
        if did_split {
            let split_boxes: Vec<GlyphBox> = parts
                .iter()
                .filter(|c| {
                    c.area.width() <= c.area.height() * 2 || c.area.height() < policy.min_height
                })
                .map(|c| GlyphBox {
                    area: c.area,
                    oriented: c.area,
                    ids: vec![c.id],
                })
                .collect();
            let split_lines = group_lines(&split_boxes, policy.min_height);
            hits = classify_and_recognize_lines(
                &strip,
                &split_lines,
                DARK,
                Orientation::Deg0,
                Some(Orientation::Deg180),
                policy,
            )?;
        }
    }

    for (hr, kind) in hits {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        // Include the 1px 2x2 bilinear interpolation support radius on each strip edge.
        for &(sx, sy) in &[
            (hr.x as f64 - 1.0, hr.y as f64 - 1.0),
            (hr.end_x as f64 + 1.0, hr.y as f64 - 1.0),
            (hr.x as f64 - 1.0, hr.end_y as f64 + 1.0),
            (hr.end_x as f64 + 1.0, hr.end_y as f64 + 1.0),
        ] {
            let u = u_min + sx;
            let v = v_min + sy;
            let fx = cx + u * cos_t - v * sin_t;
            let fy = cy + u * sin_t + v * cos_t;
            min_x = min_x.min(fx);
            min_y = min_y.min(fy);
            max_x = max_x.max(fx);
            max_y = max_y.max(fy);
        }
        let mapped = Rect {
            x: (min_x.floor().max(0.0) as usize).min(seg.w),
            y: (min_y.floor().max(0.0) as usize).min(seg.h),
            end_x: (max_x.ceil().max(0.0) as usize).min(seg.w),
            end_y: (max_y.ceil().max(0.0) as usize).min(seg.h),
        };
        if mapped.x < mapped.end_x && mapped.y < mapped.end_y {
            push_unique(out, (mapped, kind));
        }
    }
    Ok(())
}

fn center_y(r: Rect) -> usize {
    (r.y + r.end_y) / 2
}

fn center_x(r: Rect) -> usize {
    (r.x + r.end_x) / 2
}

/// Group components into reading-order lines in oriented coordinates.
/// Preserves side-by-side overlapping italic/kerned glyphs as separate entries
/// while merging vertically stacked diacritics/dots (e.g. 'i', 'é', 'ü', ':').
fn group_lines(boxes: &[GlyphBox], min_height: usize) -> Vec<Vec<GlyphBox>> {
    let mut pieces = boxes.to_vec();
    pieces.sort_unstable_by_key(|b| (center_y(b.oriented), b.oriented.x));
    // Seed each line from the tallest unused glyph first so inverted orientations
    // (180° / 90° CW) still establish true cap height rather than lowercase x-height.
    let mut seed_order: Vec<usize> = (0..pieces.len()).collect();
    seed_order.sort_unstable_by(|&a, &b| {
        pieces[b]
            .oriented
            .height()
            .cmp(&pieces[a].oriented.height())
            .then_with(|| a.cmp(&b))
    });
    let mut used = vec![false; pieces.len()];
    let mut groups = Vec::new();
    let mut line: Vec<GlyphBox> = Vec::new();

    for index in seed_order {
        let seed = pieces[index].oriented;
        if used[index] || seed.height() < min_height {
            continue;
        }
        let h = seed.height();
        // Extend symmetrically by h/2 above and below the seed to capture accents,
        // diacritics, descenders, and baseline dots in both upright and inverted orientations.
        let top = seed.y.saturating_sub(h / 2);
        let bottom = seed.end_y + h / 2;
        let start = pieces.partition_point(|b| center_y(b.oriented) < top);
        line.clear();
        for (j, item) in pieces.iter().enumerate().skip(start) {
            let r = item.oriented;
            if center_y(r) > bottom {
                break;
            }
            if used[j] || r.height() * 2 > h * 3 || r.width() > h * 2 {
                continue;
            }
            if r.height() * 2 >= h && center_y(r).abs_diff(center_y(seed)) * 5 > h * 2 {
                continue;
            }
            used[j] = true;
            line.push(item.clone());
        }
        if line.len() < 5 {
            continue;
        }
        line.sort_unstable_by_key(|b| (center_x(b.oriented), b.oriented.x));

        // Merge only vertically stacked pieces (diacritics, dot of i/j, colon)
        // without fusing side-by-side leaning italic glyphs.
        let mut merged: Vec<GlyphBox> = Vec::new();
        for item in line.drain(..) {
            let mut attached = false;
            // Check the last two glyphs in case an accent sorts adjacent to its base.
            let check_from = merged.len().saturating_sub(2);
            for prev in &mut merged[check_from..] {
                let a = prev.oriented;
                let b = item.oriented;
                let h_overlap = a.end_x.min(b.end_x).saturating_sub(a.x.max(b.x));
                let min_w = a.width().min(b.width());
                let v_overlap = a.end_y.min(b.end_y).saturating_sub(a.y.max(b.y));
                let min_h = a.height().min(b.height());
                let combined = a.union(b);
                if min_w > 0
                    && h_overlap * 2 >= min_w
                    && v_overlap * 10 < min_h * 3
                    && combined.height() * 2 <= h * 3
                {
                    prev.oriented = combined;
                    prev.area = prev.area.union(item.area);
                    prev.ids.extend_from_slice(&item.ids);
                    attached = true;
                    break;
                }
            }
            if !attached {
                merged.push(item);
            }
        }
        merged.sort_unstable_by_key(|b| (center_x(b.oriented), b.oriented.x));
        let height = merged
            .iter()
            .map(|b| b.oriented.height())
            .max()
            .unwrap_or(h);
        for group in
            merged.chunk_by(|a, b| b.oriented.x.saturating_sub(a.oriented.end_x) * 2 <= height * 3)
        {
            if group.len() >= 5
                && group
                    .iter()
                    .filter(|b| b.oriented.height() >= min_height)
                    .count()
                    >= 3
            {
                groups.push(group.to_vec());
            }
        }
    }
    groups
}

/// Classify all candidate lines (parallelized across `policy.workers` when
/// multiple lines exist) and run email/phone/card recognition.
fn classify_and_recognize_lines(
    seg: &SegmentedFrame,
    lines: &[Vec<GlyphBox>],
    polarity: u8,
    primary: Orientation,
    flipped: Option<Orientation>,
    policy: &Policy,
) -> R<Vec<(Rect, Kind)>> {
    if lines.is_empty() {
        return Ok(Vec::new());
    }
    // Ensure the fast template bank is initialized before spawning worker threads.
    let _ = fast_templates_bank();
    let mut per_line = vec![Vec::new(); lines.len()];
    // Spawn threads only for nonempty line chunks, matching mask::stripes.
    let workers = policy.workers.min(lines.len()).max(1);
    if workers == 1 {
        let mut memo = HashMap::new();
        for (slot, line) in per_line.iter_mut().zip(lines) {
            recognize_oriented_line(
                seg, line, polarity, primary, flipped, policy, &mut memo, slot,
            );
        }
    } else {
        std::thread::scope(|scope| -> R<()> {
            let mut handles = Vec::new();
            let total = lines.len();
            let mut rest = per_line.as_mut_slice();
            let mut start = 0;
            for i in 0..workers {
                let take = total / workers + usize::from(i < total % workers);
                if take == 0 {
                    break;
                }
                let (chunk_out, tail) = rest.split_at_mut(take);
                rest = tail;
                let chunk_in = &lines[start..start + take];
                start += take;
                handles.push(
                    std::thread::Builder::new()
                        .spawn_scoped(scope, move || {
                            let mut memo = HashMap::new();
                            for (slot, line) in chunk_out.iter_mut().zip(chunk_in) {
                                recognize_oriented_line(
                                    seg, line, polarity, primary, flipped, policy, &mut memo, slot,
                                );
                            }
                        })
                        .map_err(|e| format!("Cannot start recognition worker: {e}"))?,
                );
            }
            for handle in handles {
                handle.join().map_err(|_| "Recognition worker failed")?;
            }
            Ok(())
        })?;
    }
    let mut out = Vec::new();
    for hits in per_line {
        out.extend(hits);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn recognize_oriented_line(
    seg: &SegmentedFrame,
    line: &[GlyphBox],
    polarity: u8,
    primary: Orientation,
    flipped: Option<Orientation>,
    policy: &Policy,
    memo: &mut HashMap<LineGlyphKey, GlyphMatchSummary>,
    out: &mut Vec<(Rect, Kind)>,
) {
    let mut primary_hits = Vec::new();
    let glyphs = classify_line(seg, line, polarity, primary, memo);
    recognize(&glyphs, policy, &mut primary_hits);

    let line_fully_covered =
        !primary_hits.is_empty() && line.iter().all(|b| covered_by_hit(b.area, &primary_hits));
    if !line_fully_covered {
        if let Some(alt) = flipped {
            let mut reversed = line.to_vec();
            reversed.reverse();
            let max_x = reversed.iter().map(|b| b.oriented.end_x).max().unwrap_or(0);
            let max_y = reversed.iter().map(|b| b.oriented.end_y).max().unwrap_or(0);
            for b in &mut reversed {
                b.oriented = Rect {
                    x: max_x - b.oriented.end_x,
                    y: max_y - b.oriented.end_y,
                    end_x: max_x - b.oriented.x,
                    end_y: max_y - b.oriented.y,
                };
            }
            let mut alt_hits = Vec::new();
            let alt_glyphs = classify_line(seg, &reversed, polarity, alt, memo);
            recognize(&alt_glyphs, policy, &mut alt_hits);
            let area_of = |hits: &[(Rect, Kind)]| -> usize {
                hits.iter().map(|(r, _)| r.width() * r.height()).sum()
            };
            if area_of(&alt_hits) > area_of(&primary_hits) {
                for hit in alt_hits {
                    push_unique(out, hit);
                }
                return;
            }
        }
    }
    for hit in primary_hits {
        push_unique(out, hit);
    }
}

/// Compact template subset (regular Latin vector + 5x7/6x9 ASCII) for fast
/// DP touching-character boundary scoring.
fn segmentation_templates() -> &'static [Template] {
    static SEG_BANK: OnceLock<Vec<Template>> = OnceLock::new();
    SEG_BANK.get_or_init(|| {
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for t in ocr_font::templates_for(Script::Latin) {
            if (t.ch.is_ascii_alphanumeric() || matches!(t.ch, '@' | '.' | '-' | '+' | '(' | ')'))
                && seen.insert(t.ch)
            {
                out.push(t);
            }
        }
        for ch in ('0'..='9')
            .chain('A'..='Z')
            .chain('a'..='z')
            .chain(['@', '.', '-', '+', '(', ')'])
        {
            for (rows, full_h) in [
                (&glyph_5x7(ch)[..], 7usize),
                (&disc_library::ui_font::glyph_6x9(ch).0[..], 9usize),
            ] {
                let Some(top) = rows.iter().position(|&b| b != 0) else {
                    continue;
                };
                let bottom = rows.iter().rposition(|&b| b != 0).unwrap() + 1;
                let bits = rows.iter().fold(0u8, |a, b| a | b);
                let left = bits.leading_zeros() as usize;
                let right = 8 - bits.trailing_zeros() as usize;
                if left >= right {
                    continue;
                }
                let w = right - left;
                let h = bottom - top;
                let mut grid = vec![0.0f32; w * h];
                for y in 0..h {
                    let row = rows[top + y];
                    for x in 0..w {
                        if row & (128 >> (left + x)) != 0 {
                            grid[y * w + x] = 1.0;
                        }
                    }
                }
                let class = char_height_class(ch);
                let features = extract_features(
                    &grid,
                    w,
                    h,
                    class,
                    Some((top as f32 / full_h as f32, bottom as f32 / full_h as f32)),
                    None,
                );
                out.push(Template {
                    ch,
                    class,
                    features,
                });
            }
        }
        out
    })
}

/// Multi-style, multi-script OCR template bank combining:
/// 1. Resolution-independent vector templates (Regular, Bold, Italic, Light,
///    Serif & structural alternates) for Latin, Western diacritics, and Cyrillic.
/// 2. Crisp bitmap raster templates (5x7, 8x8, 6x9, 3x5 micro-font, alternates).
/// 3. Arabic-Indic (٠-٩) and Devanagari (०-९) digit templates.
fn templates() -> &'static [Template] {
    static BANK: OnceLock<Vec<Template>> = OnceLock::new();
    BANK.get_or_init(|| {
        // Put Latin first so Latin glyphs win exact ties over Cyrillic homoglyphs.
        let mut bank = ocr_font::templates_for(Script::Latin);
        for t in ocr_font::templates_for(Script::Cyrillic) {
            if !t.ch.is_ascii() && !bank.iter().any(|e| e.ch == t.ch) {
                bank.push(t);
            } else if !t.ch.is_ascii() && ('А'..='я').contains(&t.ch) || matches!(t.ch, 'Ё' | 'ё')
            {
                bank.push(t);
            }
        }
        let mut insert_bitmap = |ch: char, rows: &[u8], full_height: usize| {
            let Some(top) = rows.iter().position(|&b| b != 0) else {
                return;
            };
            let bottom = rows.iter().rposition(|&b| b != 0).unwrap() + 1;
            let bits = rows.iter().fold(0u8, |a, b| a | b);
            let left = bits.leading_zeros() as usize;
            let right = 8 - bits.trailing_zeros() as usize;
            if left >= right {
                return;
            }
            let w = right - left;
            let h = bottom - top;
            let mut grid = vec![0.0f32; w * h];
            for y in 0..h {
                let row = rows[top + y];
                for x in 0..w {
                    if row & (128 >> (left + x)) != 0 {
                        grid[y * w + x] = 1.0;
                    }
                }
            }
            let class = char_height_class(ch);
            let rel_top = top as f32 / full_height.max(1) as f32;
            let rel_bottom = bottom as f32 / full_height.max(1) as f32;
            let features = extract_features(&grid, w, h, class, Some((rel_top, rel_bottom)), None);
            bank.push(Template {
                ch,
                class,
                features,
            });
        };

        // Raster bitmap templates for crisp UI/terminal/small pixel fonts.
        for ch in '!'..='~' {
            insert_bitmap(ch, &glyph_5x7(ch), 7);
            insert_bitmap(ch, &glyph_8x8(ch), 8);
            insert_bitmap(ch, disc_library::ui_font::glyph_6x9(ch).0, 9);
        }
        for ch in [
            'ä', 'ë', 'ö', 'ü', 'á', 'é', 'ó', 'ú', 'à', 'è', 'ò', 'ù', 'â', 'ê', 'ô', 'û', 'ñ',
            'š', 'č', 'ž', 'Ä', 'Ö', 'Ü', 'ß', 'ç', 'ï', 'í', 'ì', 'î',
        ] {
            insert_bitmap(ch, disc_library::ui_font::glyph_6x9(ch).0, 9);
        }
        // Alternate bitmap forms: unslashed zero, open four, stem one, round at-sign.
        insert_bitmap('0', &[14, 17, 17, 17, 17, 17, 14], 7);
        insert_bitmap('1', &[2, 6, 2, 2, 2, 2, 2], 7);
        insert_bitmap('1', &[1, 1, 1, 1, 1, 1, 1], 7);
        insert_bitmap('2', &[14, 17, 1, 2, 4, 8, 31], 7);
        insert_bitmap('3', &[30, 1, 1, 14, 1, 1, 30], 7);
        insert_bitmap('4', &[2, 6, 10, 18, 31, 2, 2], 7);
        insert_bitmap('4', &[2, 4, 8, 18, 31, 2, 2], 7);
        insert_bitmap('7', &[31, 1, 2, 4, 8, 8, 8], 7);
        insert_bitmap('@', &[60, 66, 157, 165, 165, 158, 64, 62], 8);
        insert_bitmap('@', &[62, 65, 93, 85, 95, 64, 62], 7);

        // Micro 3x5 / 5x5 bitmap templates for tiny 5px-tall text.
        for &(ch, rows, _bw) in MICRO_5PX_GLYPHS {
            insert_bitmap(ch, rows, 5);
        }
        // Non-ASCII digit templates: Arabic-Indic (٠-٩) and Devanagari (०-९).
        for &(ch, rows) in ARABIC_INDIC_DIGITS {
            insert_bitmap(ch, rows, 9);
        }
        for &(ch, rows) in DEVANAGARI_DIGITS {
            insert_bitmap(ch, rows, 9);
        }
        bank
    })
}

fn char_height_class(ch: char) -> HeightClass {
    match ch {
        'g' | 'j' | 'p' | 'q' | 'y' | ',' | ';' => HeightClass::Desc,
        'a' | 'c' | 'e' | 'm' | 'n' | 'o' | 'r' | 's' | 'u' | 'v' | 'w' | 'x' | 'z' | '.' | '-' => {
            HeightClass::X
        }
        _ => HeightClass::Cap,
    }
}

/// Crisp 5px-tall micro-font glyphs for tiny screen text.
const MICRO_5PX_GLYPHS: &[(char, &[u8], usize)] = &[
    ('0', &[0b111, 0b101, 0b101, 0b101, 0b111], 3),
    ('1', &[0b010, 0b110, 0b010, 0b010, 0b111], 3),
    ('1', &[0b1, 0b1, 0b1, 0b1, 0b1], 1),
    ('2', &[0b111, 0b001, 0b111, 0b100, 0b111], 3),
    ('3', &[0b111, 0b001, 0b111, 0b001, 0b111], 3),
    ('4', &[0b101, 0b101, 0b111, 0b001, 0b001], 3),
    ('5', &[0b111, 0b100, 0b111, 0b001, 0b111], 3),
    ('6', &[0b111, 0b100, 0b111, 0b101, 0b111], 3),
    ('7', &[0b111, 0b001, 0b010, 0b010, 0b010], 3),
    ('8', &[0b111, 0b101, 0b111, 0b101, 0b111], 3),
    ('9', &[0b111, 0b101, 0b111, 0b001, 0b111], 3),
    ('@', &[0b01110, 0b10001, 0b10111, 0b10101, 0b01110], 5),
    ('@', &[0b01110, 0b10111, 0b10101, 0b10111, 0b01100], 5),
    ('+', &[0b000, 0b010, 0b111, 0b010, 0b000], 3),
    ('-', &[0b000, 0b000, 0b111, 0b000, 0b000], 3),
    ('(', &[0b01, 0b10, 0b10, 0b10, 0b01], 2),
    (')', &[0b10, 0b01, 0b01, 0b01, 0b10], 2),
    (':', &[0b0, 0b1, 0b0, 0b1, 0b0], 1),
    ('.', &[0b0, 0b0, 0b0, 0b0, 0b1], 1),
];

/// Arabic-Indic digits ٠..٩ (U+0660..U+0669) in 7x9 raster bitmaps.
const ARABIC_INDIC_DIGITS: &[(char, &[u8])] = &[
    ('٠', &[0, 0, 0, 0b0011000, 0b0111100, 0b0011000, 0, 0, 0]),
    (
        '١',
        &[
            0b0001000, 0b0001100, 0b0001100, 0b0001100, 0b0001100, 0b0001100, 0b0001100, 0b0001100,
            0b0001100,
        ],
    ),
    (
        '٢',
        &[
            0b1000010, 0b1100110, 0b0111100, 0b0011000, 0b0011000, 0b0011000, 0b0011000, 0b0011000,
            0b0011000,
        ],
    ),
    (
        '٣',
        &[
            0b1001001, 0b1101101, 0b0111110, 0b0011000, 0b0011000, 0b0011000, 0b0011000, 0b0011000,
            0b0011000,
        ],
    ),
    (
        '٤',
        &[
            0b0011100, 0b0110010, 0b0110000, 0b0011100, 0b0110000, 0b0110010, 0b0011110, 0b0000110,
            0b0000010,
        ],
    ),
    (
        '٥',
        &[
            0b0011000, 0b0111100, 0b1100110, 0b1100110, 0b1100110, 0b1100110, 0b0111100, 0b0011000,
            0,
        ],
    ),
    (
        '٦',
        &[
            0b0111110, 0b1100011, 0b0000011, 0b0000011, 0b0000011, 0b0000011, 0b0000011, 0b0000011,
            0b0000011,
        ],
    ),
    (
        '٧',
        &[
            0b1100011, 0b1100011, 0b0110110, 0b0110110, 0b0110110, 0b0011100, 0b0011100, 0b0001000,
            0b0001000,
        ],
    ),
    (
        '٨',
        &[
            0b0001000, 0b0001000, 0b0011100, 0b0011100, 0b0110110, 0b0110110, 0b0110110, 0b1100011,
            0b1100011,
        ],
    ),
    (
        '٩',
        &[
            0b0111100, 0b1100110, 0b1100110, 0b0111110, 0b0000110, 0b0000110, 0b0000110, 0b0001100,
            0b0001100,
        ],
    ),
];

/// Devanagari digits ०..९ (U+0966..U+096F) in 7x9 raster bitmaps.
const DEVANAGARI_DIGITS: &[(char, &[u8])] = &[
    (
        '०',
        &[
            0b0011100, 0b0110110, 0b1100011, 0b1100011, 0b1100011, 0b1100011, 0b0110110, 0b0011100,
            0,
        ],
    ),
    (
        '१',
        &[
            0b0011100, 0b0110110, 0b0110110, 0b0011110, 0b0001100, 0b0011000, 0b0110000, 0b0011000,
            0b0001100,
        ],
    ),
    (
        '२',
        &[
            0b0111100, 0b1100110, 0b0000110, 0b0001100, 0b0111000, 0b1101100, 0b1100110, 0b0111011,
            0b0000011,
        ],
    ),
    (
        '३',
        &[
            0b0111100, 0b1100110, 0b0001100, 0b0011100, 0b0000110, 0b1100110, 0b0111100, 0b0001100,
            0b0000110,
        ],
    ),
    (
        '४',
        &[
            0b0110011, 0b0110011, 0b0110110, 0b0011100, 0b0110110, 0b1100110, 0b1100110, 0b0111100,
            0b0000011,
        ],
    ),
    (
        '५',
        &[
            0b0110011, 0b0110011, 0b0110011, 0b0011111, 0b0000110, 0b0001100, 0b0011000, 0b0001100,
            0b0000110,
        ],
    ),
    (
        '६',
        &[
            0b0011110, 0b0110000, 0b1101100, 0b1100110, 0b1100110, 0b0111100, 0b0001100, 0b0011000,
            0b0001100,
        ],
    ),
    (
        '७',
        &[
            0b0011100, 0b0110110, 0b0110110, 0b0011100, 0b1100011, 0b1100011, 0b0110110, 0b0011100,
            0,
        ],
    ),
    (
        '८',
        &[
            0b0001110, 0b0011000, 0b0110000, 0b1100000, 0b1101110, 0b1100011, 0b1100011, 0b0111110,
            0,
        ],
    ),
    (
        '९',
        &[
            0b0011100, 0b0110110, 0b0110110, 0b0011100, 0b0000110, 0b0001100, 0b0011000, 0b0110000,
            0b0011000,
        ],
    ),
];

fn digit_value_and_script(ch: char) -> Option<(u8, DigitScript)> {
    match ch {
        '0'..='9' => Some((ch as u8 - b'0', DigitScript::Ascii)),
        '٠'..='٩' => Some(((ch as u32 - '٠' as u32) as u8, DigitScript::ArabicIndic)),
        '०'..='९' => Some(((ch as u32 - '०' as u32) as u8, DigitScript::Devanagari)),
        _ => None,
    }
}

#[derive(Debug)]
struct Glyph {
    /// Original image-space bounding rectangle.
    area: Rect,
    /// Reading-orientation rectangle used for baseline and inter-glyph gaps.
    oriented: Rect,
    best: char,
    best_distance: f64,
    digit: u8,
    distance: f64,
    intl_digit: Option<(u8, DigitScript)>,
    intl_distance: f64,
    at: f64,
}

struct FastTemplate {
    char_first_order: usize,
    ch: char,
    ascii_digit: Option<u8>,
    intl_digit: Option<(u8, DigitScript)>,
    is_at: bool,
    features: FeatureDescriptor,
    ink_indices: Vec<u8>,
    inv_ink_count: f32,
}

#[derive(Clone, Copy)]
struct GlyphMatchSummary {
    best: char,
    best_distance: f64,
    digit: u8,
    distance: f64,
    intl_digit: Option<(u8, DigitScript)>,
    intl_distance: f64,
    at: f64,
}

fn build_fast_bank(raw: &[Template], prioritize_core: bool) -> Vec<FastTemplate> {
    let mut first_order: HashMap<char, usize> = HashMap::with_capacity(256);
    for (idx, t) in raw.iter().enumerate() {
        first_order.entry(t.ch).or_insert(idx);
    }
    let mut core = Vec::new();
    let mut rest = Vec::new();
    let mut seen_core: HashMap<char, usize> = HashMap::new();
    for t in raw {
        let ink_indices: Vec<u8> = t
            .features
            .ink_mask
            .iter()
            .enumerate()
            .filter_map(|(i, &on)| on.then_some(i as u8))
            .collect();
        let inv_ink_count = if ink_indices.is_empty() {
            0.0
        } else {
            1.0 / ink_indices.len() as f32
        };
        let (ascii_digit, intl_digit) = match digit_value_and_script(t.ch) {
            Some((v, DigitScript::Ascii)) => (Some(v), None),
            Some((v, s)) => (None, Some((v, s))),
            None => (None, None),
        };
        let ft = FastTemplate {
            char_first_order: first_order[&t.ch],
            ch: t.ch,
            ascii_digit,
            intl_digit,
            is_at: t.ch == '@',
            features: t.features.clone(),
            ink_indices,
            inv_ink_count,
        };
        if prioritize_core {
            let is_core_char = t.ch.is_ascii_alphanumeric()
                || matches!(t.ch, '@' | '.' | '-' | '+' | '(' | ')' | ':')
                || intl_digit.is_some();
            let entry = seen_core.entry(t.ch).or_insert(0);
            // Evaluate the first variant of each core character first so
            // exact branch-and-bound raises the lower bound immediately.
            if is_core_char && *entry == 0 {
                *entry = 1;
                core.push(ft);
            } else {
                rest.push(ft);
            }
        } else {
            rest.push(ft);
        }
    }
    core.extend(rest);
    core
}

fn fast_segmentation_bank() -> &'static [FastTemplate] {
    static FAST_SEG: OnceLock<Vec<FastTemplate>> = OnceLock::new();
    FAST_SEG.get_or_init(|| build_fast_bank(segmentation_templates(), true))
}

fn fast_templates_bank() -> &'static [FastTemplate] {
    static FAST_MAIN: OnceLock<Vec<FastTemplate>> = OnceLock::new();
    FAST_MAIN.get_or_init(|| build_fast_bank(templates(), true))
}

/// Exact branch-and-bound evaluation of `ocr_font::score_descriptors`
/// (`src/subtitle_image_recognition/font.rs`): returns `None` only when the
/// exact remaining weight sum (`0.71`, `0.63`, `0.47`, `0.23`) plus `1e-5`
/// IEEE-754 `f32` summation margin falls strictly below `min_needed`,
/// guaranteeing identical winners and tie-breaking (see docs/private-data-redaction.md).
#[inline]
fn score_with_bound(
    obs: &FeatureDescriptor,
    obs_ink: &[u8],
    inv_obs_ink: f32,
    tmpl: &FastTemplate,
    min_needed: f32,
) -> Option<f32> {
    let tf = &tmpl.features;
    // Tier 0: 5 scalar features (combined weight 0.29, remaining max 0.71).
    let aspect_sim = (1.0 - (obs.log_aspect - tf.log_aspect).abs() / 0.85).clamp(0.0, 1.0);
    let vert_sim = if obs.has_line_metrics && tf.has_line_metrics {
        let err = (obs.rel_top - tf.rel_top).abs() + (obs.rel_bottom - tf.rel_bottom).abs();
        (1.0 - err / 0.65).clamp(0.0, 1.0)
    } else if obs.class == tf.class {
        1.0
    } else {
        0.35
    };
    let hole_sim = if obs.holes == tf.holes {
        if obs.holes > 0 {
            (1.0 - 0.35 * (obs.hole_y - tf.hole_y).abs()).clamp(0.65, 1.0)
        } else {
            1.0
        }
    } else if obs.holes.abs_diff(tf.holes) == 1 {
        0.45
    } else {
        0.15
    };
    let comp_sim = if obs.components == tf.components {
        1.0
    } else if obs.components.abs_diff(tf.components) == 1 {
        0.45
    } else {
        0.20
    };
    let density_sim = (1.0 - (obs.density - tf.density).abs() / 0.45).clamp(0.0, 1.0);
    let s0 = 0.08 * aspect_sim
        + 0.10 * vert_sim
        + 0.05 * hole_sim
        + 0.03 * comp_sim
        + 0.03 * density_sim;
    if s0 + 0.71001 < min_needed {
        return None;
    }

    // Tier 1: horizontal + vertical projections (weight 0.08, remaining max 0.63).
    let mut ph = 0.0f32;
    let mut pv = 0.0f32;
    for i in 0..16 {
        ph += obs.proj_h[i] * tf.proj_h[i];
        pv += obs.proj_v[i] * tf.proj_v[i];
    }
    let proj_sim = (0.5 * (ph + pv)).clamp(0.0, 1.0);
    let s1 = s0 + 0.08 * proj_sim;
    if s1 + 0.63001 < min_needed {
        return None;
    }

    // Tier 2: 4x4x4 HOG cosine similarity (weight 0.16, remaining max 0.47).
    let mut hog = 0.0f32;
    for i in 0..64 {
        hog += obs.hog[i] * tf.hog[i];
    }
    let hog_sim = hog.clamp(0.0, 1.0);
    let s2 = s1 + 0.16 * hog_sim;
    if s2 + 0.47001 < min_needed {
        return None;
    }

    // Tier 3: 16x16 Normalized Cross-Correlation (weight 0.24, remaining max 0.23).
    let mut ncc = 0.0f32;
    for i in 0..256 {
        ncc += obs.norm_grid[i] * tf.norm_grid[i];
    }
    let ncc_sim = ncc.clamp(0.0, 1.0);
    let s3 = s2 + 0.24 * ncc_sim;
    if s3 + 0.23001 < min_needed {
        return None;
    }

    // Tier 4: Bidirectional Chamfer distance over precomputed ink indices (weight 0.23).
    let chamfer_dist = if !obs_ink.is_empty() && !tmpl.ink_indices.is_empty() {
        let mut d_o2t = 0.0f32;
        for &idx in obs_ink {
            d_o2t += tf.chamfer_dt[usize::from(idx)];
        }
        let mut d_t2o = 0.0f32;
        for &idx in &tmpl.ink_indices {
            d_t2o += obs.chamfer_dt[usize::from(idx)];
        }
        0.5 * (d_o2t * inv_obs_ink + d_t2o * tmpl.inv_ink_count)
    } else {
        1.0
    };
    let chamfer_sim = (-chamfer_dist * 6.5).exp().clamp(0.0, 1.0);
    Some((s3 + 0.23 * chamfer_sim).clamp(0.0, 1.0))
}

fn fast_match_best_score(obs: &FeatureDescriptor, bank: &[FastTemplate]) -> f32 {
    let obs_ink: Vec<u8> = obs
        .ink_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &on)| on.then_some(i as u8))
        .collect();
    let inv_obs_ink = if obs_ink.is_empty() {
        0.0
    } else {
        1.0 / obs_ink.len() as f32
    };
    let mut best = 0.0f32;
    for tmpl in bank {
        if let Some(score) = score_with_bound(obs, &obs_ink, inv_obs_ink, tmpl, best) {
            if score > best {
                best = score;
            }
        }
    }
    best
}

fn fast_match_glyph(obs: &FeatureDescriptor, bank: &[FastTemplate]) -> GlyphMatchSummary {
    let obs_ink: Vec<u8> = obs
        .ink_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &on)| on.then_some(i as u8))
        .collect();
    let inv_obs_ink = if obs_ink.is_empty() {
        0.0
    } else {
        1.0 / obs_ink.len() as f32
    };
    let mut best_ch = '?';
    let mut best_score = -1.0f32;
    let mut best_order = usize::MAX;
    let mut digit = 0u8;
    let mut digit_score = -1.0f32;
    let mut digit_order = usize::MAX;
    let mut intl_digit: Option<(u8, DigitScript)> = None;
    let mut intl_score = -1.0f32;
    let mut intl_order = usize::MAX;
    let mut at_score = -1.0f32;

    for tmpl in bank {
        let mut min_needed = best_score;
        if tmpl.ascii_digit.is_some() {
            min_needed = min_needed.min(digit_score);
        } else if tmpl.intl_digit.is_some() {
            min_needed = min_needed.min(intl_score);
        } else if tmpl.is_at {
            min_needed = min_needed.min(at_score);
        }
        let Some(score) = score_with_bound(obs, &obs_ink, inv_obs_ink, tmpl, min_needed) else {
            continue;
        };
        if score > best_score || (score == best_score && tmpl.char_first_order < best_order) {
            best_score = score;
            best_ch = tmpl.ch;
            best_order = tmpl.char_first_order;
        }
        if let Some(val) = tmpl.ascii_digit {
            if score > digit_score || (score == digit_score && tmpl.char_first_order < digit_order)
            {
                digit_score = score;
                digit = val;
                digit_order = tmpl.char_first_order;
            }
        } else if let Some(iv) = tmpl.intl_digit {
            if score > intl_score || (score == intl_score && tmpl.char_first_order < intl_order) {
                intl_score = score;
                intl_digit = Some(iv);
                intl_order = tmpl.char_first_order;
            }
        }
        if tmpl.is_at && score > at_score {
            at_score = score;
        }
    }

    GlyphMatchSummary {
        best: best_ch,
        best_distance: 1.0 - f64::from(best_score.max(0.0)),
        digit,
        distance: if digit_score >= 0.0 {
            1.0 - f64::from(digit_score)
        } else {
            f64::INFINITY
        },
        intl_digit,
        intl_distance: if intl_score >= 0.0 {
            1.0 - f64::from(intl_score)
        } else {
            f64::INFINITY
        },
        at: if at_score >= 0.0 {
            1.0 - f64::from(at_score)
        } else {
            f64::INFINITY
        },
    }
}

#[derive(Hash, PartialEq, Eq)]
struct LineGlyphKey {
    width: usize,
    height: usize,
    class: u8,
    rel_top_bits: u32,
    rel_bottom_bits: u32,
    components: u8,
    pixels: Vec<u8>,
}

fn classify_line(
    seg: &SegmentedFrame,
    line: &[GlyphBox],
    polarity: u8,
    orientation: Orientation,
    memo: &mut HashMap<LineGlyphKey, GlyphMatchSummary>,
) -> Vec<Glyph> {
    let mut heights: Vec<_> = line.iter().map(|b| b.oriented.height()).collect();
    heights.sort_unstable();
    let ref_h = heights[heights.len() * 2 / 3].max(1);

    let mut tall_tops: Vec<usize> = line
        .iter()
        .filter(|b| b.oriented.height() * 4 >= ref_h * 3)
        .map(|b| b.oriented.y)
        .collect();
    let mut tall_bots: Vec<usize> = line
        .iter()
        .filter(|b| b.oriented.height() * 4 >= ref_h * 3)
        .map(|b| b.oriented.end_y)
        .collect();
    tall_tops.sort_unstable();
    tall_bots.sort_unstable();
    let cap_top = tall_tops
        .get(tall_tops.len() / 4)
        .copied()
        .unwrap_or_else(|| line.iter().map(|b| b.oriented.y).min().unwrap_or(0));
    let baseline = tall_bots
        .get(tall_bots.len() / 2)
        .copied()
        .unwrap_or(cap_top + ref_h);
    let cap_h = baseline.saturating_sub(cap_top).max(ref_h) as f32;

    let bank = fast_templates_bank();
    line.iter()
        .map(|gbox| {
            let (raw_u8, bw, bh) = seg.extract_glyph_bitmap_u8(gbox, polarity, orientation);
            let rel_top = (gbox.oriented.y as f32 - cap_top as f32) / cap_h;
            let rel_bottom = (gbox.oriented.end_y as f32 - cap_top as f32) / cap_h;
            let (class, class_id) = if rel_bottom > 1.12 {
                (HeightClass::Desc, 2u8)
            } else if rel_top > 0.18 && (rel_bottom - rel_top) < 0.80 {
                (HeightClass::X, 1u8)
            } else {
                (HeightClass::Cap, 0u8)
            };
            // ocr_font's component-count descriptor field is capped at 4
            // (see docs/private-data-redaction.md).
            let components = gbox.ids.len().min(4) as u8;
            let key = LineGlyphKey {
                width: bw,
                height: bh,
                class: class_id,
                rel_top_bits: rel_top.to_bits(),
                rel_bottom_bits: rel_bottom.to_bits(),
                components,
                pixels: raw_u8,
            };
            let summary = if let Some(&cached) = memo.get(&key) {
                cached
            } else {
                let grid: Vec<f32> = key.pixels.iter().map(|&v| f32::from(v) / 255.0).collect();
                let features = extract_features(
                    &grid,
                    bw,
                    bh,
                    class,
                    Some((rel_top, rel_bottom)),
                    Some(components),
                );
                let computed = fast_match_glyph(&features, bank);
                memo.insert(key, computed);
                computed
            };
            Glyph {
                area: gbox.area,
                oriented: gbox.oriented,
                best: summary.best,
                best_distance: summary.best_distance,
                digit: summary.digit,
                distance: summary.distance,
                intl_digit: summary.intl_digit,
                intl_distance: summary.intl_distance,
                at: summary.at,
            }
        })
        .collect()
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

fn oriented_bounds(group: &[Glyph]) -> Rect {
    group
        .iter()
        .map(|g| g.oriented)
        .reduce(Rect::union)
        .unwrap()
}

fn recognize(line: &[Glyph], policy: &Policy, out: &mut Vec<(Rect, Kind)>) {
    let mut heights: Vec<_> = line.iter().map(|g| g.oriented.height()).collect();
    heights.sort_unstable();
    // Use the documented floor(2N/3) height order statistic as line scale.
    let h = heights[heights.len() * 2 / 3];
    if h < policy.min_height {
        return;
    }
    let gap = |i: usize| {
        line[i]
            .oriented
            .x
            .saturating_sub(line[i - 1].oriented.end_x)
    };
    // The documented baseline is two thirds of the chosen glyph-row height.
    let baseline = oriented_bounds(line).y + h * 2 / 3;
    // Punctuation dots are under half the reference height and width, and
    // their lower edge reaches the two-thirds baseline (see the docs table).
    let dot = |g: &Glyph| {
        g.oriented.height() * 2 < h && g.oriented.width() * 2 <= h && g.oriented.end_y >= baseline
    };
    if policy.emails {
        // Email glyph shape, width, height, look-ahead and gap thresholds are
        // listed in the "Detector numeric references" documentation table.
        // Supports RFC 5322 ASCII and RFC 6531 internationalized addresses.
        for (i, g) in line.iter().enumerate().skip(1) {
            let likely_at = g.best == '@'
                || (g.at <= policy.tolerance
                    && g.at <= g.best_distance + policy.tolerance * 0.25
                    && g.oriented.width() * 10 >= h * 7);
            if !likely_at || g.oriented.height() * 5 < h * 4 || i + 3 >= line.len() {
                continue;
            }
            let mut start = i;
            while start > 0
                && (gap(start) * 4 <= h * 3 || dot(&line[start - 1]) || dot(&line[start]))
            {
                if line[start - 1].best == ':' && !dot(&line[start - 1]) {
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
                    let has_following =
                        end + 1 < line.len() && (gap(end + 1) * 4 <= h * 3 || dot(&line[end + 1]));
                    if has_following {
                        last_dot = Some(end);
                    }
                }
                end += 1;
            }
            if start < i && last_dot.is_some_and(|d| d + 1 < end) {
                let area = bounds(&line[start..end]);
                push_unique(out, (area, Kind::Email));
            }
        }
    }
    if !(policy.phones || policy.cards) {
        return;
    }

    recognize_number_runs(line, h, policy, DigitScript::Ascii, out);
    recognize_number_runs(line, h, policy, DigitScript::ArabicIndic, out);
    recognize_number_runs(line, h, policy, DigitScript::Devanagari, out);
}

fn recognize_number_runs(
    line: &[Glyph],
    h: usize,
    policy: &Policy,
    script: DigitScript,
    out: &mut Vec<(Rect, Kind)>,
) {
    let gap = |i: usize| {
        line[i]
            .oriented
            .x
            .saturating_sub(line[i - 1].oriented.end_x)
    };
    let narrow_one = |g: &Glyph| {
        script == DigitScript::Ascii
            && g.digit == 1
            && matches!(g.best, '1' | 'l' | 'I' | '|' | '!')
            && g.oriented.width() * 20 <= h * 11
    };
    let glyph_digit = |g: &Glyph| -> Option<(u8, f64, bool)> {
        if g.oriented.height() * 4 < h * 3 || g.oriented.width() * 10 > h * 11 {
            return None;
        }
        match script {
            DigitScript::Ascii => {
                if g.distance > policy.tolerance * 1.35 {
                    return None;
                }
                if !(narrow_one(g) || g.distance <= g.best_distance + policy.tolerance * 0.20) {
                    return None;
                }
                let certain = g.best.is_ascii_digit()
                    || g.distance <= policy.tolerance * 0.65
                    || (narrow_one(g) && g.distance <= policy.tolerance);
                Some((g.digit, g.distance, certain))
            }
            DigitScript::ArabicIndic | DigitScript::Devanagari => {
                let (val, s) = g.intl_digit?;
                if s != script || g.intl_distance > policy.tolerance * 1.35 {
                    return None;
                }
                // Non-ASCII digit scripts require a strong script-specific match so
                // Latin punctuation or letters are never misread as foreign digits.
                if g.intl_distance > g.best_distance + policy.tolerance * 0.25 {
                    return None;
                }
                let best_is_script =
                    digit_value_and_script(g.best).is_some_and(|(_, bs)| bs == script);
                let certain = best_is_script || g.intl_distance <= policy.tolerance * 0.65;
                Some((val, g.intl_distance, certain))
            }
        }
    };
    let separator =
        |g: &Glyph| g.oriented.height() * 2 <= h || matches!(g.best, '(' | ')' | '+' | '-');
    let mut i = 0;
    while i < line.len() {
        if glyph_digit(&line[i]).is_none() {
            i += 1;
            continue;
        }
        let mut start = i;
        let mut digits = Vec::new();
        let mut certain = 0usize;
        let mut end = i;
        let mut parenthesized = false;
        while i < line.len() {
            let g = &line[i];
            // Numeric runs break at gaps above 1.5 * reference_height.
            if i > start && gap(i) * 2 > h * 3 {
                break;
            }
            if let Some((d, _, is_certain)) = glyph_digit(g) {
                digits.push(d);
                if is_certain {
                    certain += 1;
                }
                end = i + 1;
            } else if separator(g) {
                if g.best == '+' && !digits.is_empty() {
                    break;
                }
                if matches!(g.best, '(' | ')') {
                    parenthesized = true;
                }
            } else {
                break;
            }
            i += 1;
        }
        // The 7-digit detector floor, 50% certainty threshold, 15-digit phone
        // limit (ITU-T E.164), and 10–19 digit card range (ISO/IEC 7812-1)
        // are documented in docs/private-data-redaction.md.
        if digits.len() < 7 || certain * 2 < digits.len() {
            continue;
        }
        // Non-ASCII digit runs require at least 2 distinct digit values to prevent
        // repeated decorative shapes from matching as foreign digits.
        if script != DigitScript::Ascii {
            let first = digits[0];
            if digits.iter().all(|&d| d == first) {
                continue;
            }
        }
        while start > 0 && matches!(line[start - 1].best, '+' | '(') && gap(start) * 4 <= h * 3 {
            if line[start - 1].best == '(' {
                parenthesized = true;
            }
            start -= 1;
        }
        if end < line.len() && line[end].best == ')' && gap(end) * 4 <= h * 3 {
            parenthesized = true;
            end += 1;
        }
        let international = line[start].best == '+';
        // ISO/IEC 7812-1 and ISO's PAN length overview specify 10–19 digits.
        // 10–12 digit card candidates require Luhn validation and exclude
        // phone-specific '+' or parenthesized syntax; 13–19 digits without
        // phone syntax are conservatively covered.
        let payment = (10..=19).contains(&digits.len())
            && !international
            && !parenthesized
            && (luhn(&digits) || digits.len() >= 13);
        let kind = if payment && policy.cards {
            Kind::Card
        } else if !payment && digits.len() <= 15 && policy.phones {
            Kind::Phone
        } else {
            continue;
        };
        push_unique(out, (bounds(&line[start..end]), kind));
    }
}
