//! A banded, monotone dynamic program on presentation time. A change in
//! displacement costs the same in either direction. A missing observation
//! carries no preference for a particular offset.
use super::*;
use crate::footage::PrecisionFrame;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Shift {
    pub x: f64,
    pub y: f64,
}

pub(super) struct Descriptor {
    grid: Vec<u16>,
    distribution: Vec<u16>,
    pub quality: f64,
    pub blank: bool,
}

fn describe(frame: &PrecisionFrame, cols: usize, rows: usize, s: &Settings) -> Descriptor {
    let (w, h) = match frame {
        PrecisionFrame::Yuv(p) => (p.width() as usize, p.height() as usize),
        PrecisionFrame::Rgb16(p) => (p.width() as usize, p.height() as usize),
    };
    let mut grid = Vec::with_capacity(cols * rows);
    let mut clipped = 0usize;
    let mut detail = 0.;
    let mut noise = 0.;
    let mut min = 1f64;
    let mut max = 0f64;
    let (floor, span) = match frame {
        PrecisionFrame::Yuv(p) if !p.color().full_range => {
            let scale = (1u32 << (p.bit_depth() - 8)) as f64;
            (16. * scale, 219. * scale)
        }
        PrecisionFrame::Yuv(p) => (0., ((1u32 << p.bit_depth()) - 1) as f64),
        _ => (0., 65535.),
    };
    let luma = |i: usize| match frame {
        PrecisionFrame::Yuv(p) => ((p.y()[i] as f64 - floor) / span).clamp(0., 1.),
        PrecisionFrame::Rgb16(p) => {
            let c = p.pixels()[i];
            (0.2126 * c.r as f64 + 0.7152 * c.g as f64 + 0.0722 * c.b as f64) / 65535.
        }
    };
    // First differences reward resolved structure. Opposite-signed pairs
    // isolate impulse noise instead of rewarding it as fine detail.
    let mut prev_row = vec![0.; w];
    let mut vertical = vec![0.; w];
    for gy in 0..rows {
        let mut sums = vec![0.; cols];
        let y0 = gy * h / rows;
        let y1 = (gy + 1) * h / rows;
        for y in y0..y1 {
            let mut prev = 0.;
            let mut horizontal = 0.;
            for x in 0..w {
                let v = luma(y * w + x);
                sums[x * cols / w] += v;
                min = min.min(v);
                max = max.max(v);
                clipped += usize::from(v <= s.clip_margin || v >= 1. - s.clip_margin);
                let dx = if x > 0 { v - prev } else { 0. };
                let dy = if y > 0 { v - prev_row[x] } else { 0. };
                detail += dx.abs() + dy.abs();
                if dx * horizontal < 0. {
                    noise += dx.abs().min(f64::abs(horizontal));
                }
                if dy * vertical[x] < 0. {
                    noise += dy.abs().min(f64::abs(vertical[x]));
                }
                prev = v;
                prev_row[x] = v;
                horizontal = dx;
                vertical[x] = dy;
            }
        }
        for (gx, sum) in sums.into_iter().enumerate() {
            let size = ((gx + 1) * w).div_ceil(cols) - (gx * w).div_ceil(cols);
            grid.push((65535. * sum / ((y1 - y0) * size) as f64).round() as u16);
        }
    }
    let n = (w * h) as f64;
    let clean = 1. - clipped as f64 / n;
    let contrast = (detail - noise) / (2. * n);
    let noise = noise / (2. * n);
    // A smaller rejection tolerance can insist on exact sample agreement,
    // but it cannot resolve contrast below one working code value.
    let unit = s.damage_threshold.max(1. / 65535.);
    let quality = (clean + 1. / n) * (1. + contrast / unit) / (1. + noise / unit).powi(2);
    let mut distribution = grid.clone();
    distribution.sort_unstable();
    Descriptor {
        grid,
        distribution,
        quality,
        blank: max <= s.clip_margin || min >= 1. - s.clip_margin,
    }
}

fn distance(a: &Descriptor, b: &Descriptor, limit: f64) -> f64 {
    if a.blank || b.blank {
        return if a.blank && b.blank && a.grid == b.grid {
            0.
        } else {
            limit
        };
    }
    // Both spatial layout and a translation-invariant ordering of cell
    // averages contribute. Bound individual dropouts' influence.
    let loss = |left: &[u16], right: &[u16]| {
        left.iter()
            .zip(right)
            .map(|(&x, &y)| (x.abs_diff(y) as f64 / 65535.).min(limit))
            .sum::<f64>()
    };
    (loss(&a.grid, &b.grid) + loss(&a.distribution, &b.distribution)) / (2. * a.grid.len() as f64)
}

fn time(h: &PrecisionHeader, i: usize) -> u64 {
    h.presentation_ns()
        .and_then(|t| t.get(i).copied())
        .unwrap_or_else(|| {
            ((i as u128 * 1_000_000_000 * h.fps.1 as u128 + h.fps.0 as u128 / 2) / h.fps.0 as u128)
                .min(u64::MAX as u128) as u64
        })
}

fn nearest(h: &PrecisionHeader, t: u64) -> i128 {
    if let Some(times) = h.presentation_ns().filter(|p| p.len() > h.frame_count) {
        let k = times.partition_point(|&v| v < t);
        if k == 0 {
            return 0;
        }
        if k < times.len() {
            return if times[k] - t < t - times[k - 1] {
                k as i128
            } else {
                (k - 1) as i128
            };
        }
        return h.frame_count as i128 + nominal(h, t - times[h.frame_count]);
    }
    nominal(h, t)
}

fn nominal(h: &PrecisionHeader, t: u64) -> i128 {
    let step = 1_000_000_000i128 * h.fps.1 as i128;
    (t as i128 * h.fps.0 as i128 + step / 2) / step
}

fn path(reference: &Input, other: &Input, s: &Settings, job: &Job) -> R<Vec<Option<usize>>> {
    let n = reference.descriptors.len();
    let m = other.descriptors.len();
    let center = |i: usize| {
        nearest(other.reader.header(), time(reference.reader.header(), i))
            + other.spec.offset as i128
    };
    let r = s.temporal_radius as i128;
    // Remove only columns that never intersect any physical picture.
    let low = (-r).max(-center(n - 1));
    let high = r.min(m as i128 - 1 - center(0));
    if low > high {
        return Ok(vec![None; n]);
    }
    let width = usize::try_from(high - low + 1).map_err(|_| "Time search is too wide")?;
    let bytes = (n as u128 + 6) * width as u128 * std::mem::size_of::<usize>() as u128;
    let _memory = BudgetLease::reserve(
        "fusion time path",
        u64::try_from(bytes).map_err(|_| "Time path overflow")?,
        shared_mode().is_yolo(),
    )?;
    let mut parents = Vec::new();
    parents
        .try_reserve_exact(n.checked_mul(width).ok_or("Time path overflow")?)
        .map_err(|e| e.to_string())?;
    let mut cost = vec![0.; width];
    let mut next = vec![0.; width];
    let mut left = vec![0usize; width];
    let mut distance_to_right = std::collections::VecDeque::new();
    let penalty = s.drift_penalty;
    let source = |i: usize, j: usize| {
        usize::try_from(center(i) + low + j as i128)
            .ok()
            .filter(|&k| k < m)
    };
    for i in 0..n {
        job.check()?;
        let advance = if i == 0 {
            0
        } else {
            usize::try_from(center(i) - center(i - 1)).unwrap_or(usize::MAX)
        };
        // Running prefix minimum for lower offsets, monotone deque for
        // higher offsets. The latter cannot step back in source time.
        for j in 1..width {
            let k = left[j - 1];
            left[j] = if cost[k] + penalty * ((j - k) as f64) < cost[j] {
                k
            } else {
                j
            };
        }
        distance_to_right.clear();
        let mut end = 0usize;
        for j in 0..width {
            while end <= j.saturating_add(advance).min(width - 1) {
                while let Some(&k) = distance_to_right.back() {
                    if cost[k] + penalty * k as f64 <= cost[end] + penalty * end as f64 {
                        break;
                    }
                    distance_to_right.pop_back();
                }
                distance_to_right.push_back(end);
                end += 1;
            }
            while distance_to_right.front().is_some_and(|&k| k < j) {
                distance_to_right.pop_front();
            }
            let right = distance_to_right[0];
            let parent_cost = |k: usize| cost[k] + penalty * k.abs_diff(j) as f64;
            let best = if parent_cost(right) < parent_cost(left[j]) {
                right
            } else {
                left[j]
            };
            parents.push(best);
            let local = source(i, j).map_or(s.damage_threshold, |k| {
                distance(
                    &reference.descriptors[i],
                    &other.descriptors[k],
                    s.damage_threshold,
                )
            });
            next[j] = parent_cost(best) + local;
        }
        std::mem::swap(&mut next, &mut cost);
    }
    let mut j = (0..width)
        .min_by(|&a, &b| {
            cost[a]
                .total_cmp(&cost[b])
                .then_with(|| (low + a as i128).abs().cmp(&(low + b as i128).abs()))
        })
        .unwrap();
    let mut result = vec![None; n];
    for i in (0..n).rev() {
        result[i] = source(i, j);
        j = parents[i * width + j];
    }
    Ok(result)
}

pub(super) fn plan(inputs: &mut [Input], s: &Settings, job: &Job) -> R<()> {
    let cols = inputs
        .iter()
        .map(|c| c.reader.header().width)
        .fold(s.grid_size, usize::min);
    let rows = inputs
        .iter()
        .map(|c| c.reader.header().height)
        .fold(s.grid_size, usize::min);
    for (index, c) in inputs.iter_mut().enumerate() {
        for frame in 0..c.reader.header().frame_count {
            job.check()?;
            let p = c
                .reader
                .load_frame(frame)
                .map_err(|e| format!("Copy {}, frame {}: {e}", index + 1, frame + 1))?;
            c.descriptors.push(describe(&p, cols, rows, s));
        }
        c.reader.clear_cache();
    }
    for i in 0..inputs.len() {
        inputs[i].frames = if i == s.reference {
            (0..inputs[i].descriptors.len()).map(Some).collect()
        } else {
            path(&inputs[s.reference], &inputs[i], s, job)?
        };
    }
    Ok(())
}
