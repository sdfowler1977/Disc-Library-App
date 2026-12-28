//! The horizon track: the roll each frame carries against the frame before
//! it, measured by matching blocks of the picture, and the smoothed
//! cumulative correction the renderings carry.

use super::projection::{direction, Projection};
use crate::media_pipeline::compute::parallel_for_measured;
use std::sync::OnceLock;

/// The grid a frame is measured on: cells of four pixels, bounded so a small
/// picture still carries cells and a large one stays measurable.
pub fn grid_cells(width: usize, height: usize) -> (usize, usize) {
    let cells_w = (width / 4).clamp(8, 128);
    let cells_h = (height / 4).clamp(4, 64);
    (cells_w, cells_h)
}

/// The luma of a frame on a coarse grid, one entry per cell, each the mean
/// luma of the pixels the cell covers.
fn luma_grid(cells: (usize, usize), sample: impl Fn([f64; 3]) -> [u8; 3]) -> Vec<f64> {
    let (w, h) = cells;
    let mut grid = vec![0.0; w * h];
    // Match in spherical coordinates even for a packed, cropped, posed or
    // mesh-mapped source. Four taps per cell attenuate aliasing.
    for gy in 0..h {
        for gx in 0..w {
            for dy in [0.25, 0.75] {
                for dx in [0.25, 0.75] {
                    let (yaw, pitch) = Projection::Equirectangular
                        .angle((gx as f64 + dx) / w as f64, (gy as f64 + dy) / h as f64);
                    let [r, g, b] = sample(direction(yaw, pitch));
                    grid[gy * w + gx] +=
                        (0.299 * f64::from(r) + 0.587 * f64::from(g) + 0.114 * f64::from(b)) * 0.25;
                }
            }
        }
    }
    grid
}

/// The grid value at a continuous coordinate, mixed across the cells. The
/// yaw wraps through the seam when the picture is a full sphere.
fn sample_grid(grid: &[f64], cells_w: usize, cells_h: usize, x: f64, y: f64, wrap: bool) -> f64 {
    let y = y.clamp(0.0, (cells_h - 1) as f64);
    let y0 = y.floor() as usize;
    let y1 = (y0 + 1).min(cells_h - 1);
    let fy = y - y0 as f64;
    let x0 = if wrap {
        x.floor().rem_euclid(cells_w as f64)
    } else {
        x.floor().clamp(0.0, (cells_w - 1) as f64)
    };
    let x0 = x0 as usize;
    let x1 = if wrap {
        (x0 + 1) % cells_w
    } else {
        (x0 + 1).min(cells_w - 1)
    };
    let fx = if wrap {
        x - x.floor()
    } else {
        x.clamp(0.0, (cells_w - 1) as f64) - x0 as f64
    };
    let top = grid[y0 * cells_w + x0] + (grid[y0 * cells_w + x1] - grid[y0 * cells_w + x0]) * fx;
    let bottom = grid[y1 * cells_w + x0] + (grid[y1 * cells_w + x1] - grid[y1 * cells_w + x0]) * fx;
    top + (bottom - top) * fy
}

/// The roll, in degrees, that turns the next frame's grid into the previous
/// one best. The candidates run across the whole allowed range and the best
/// three points are fitted with a parabola for the part of a degree between
/// them.
fn measure_roll(previous: &[f64], next: &[f64], cells: (usize, usize), max_roll: f64) -> f64 {
    let (cells_w, cells_h) = cells;
    let center_y = (cells_h as f64 - 1.0) / 2.0;
    let band = (cells_h as f64 / 4.0).floor().max(1.0) as isize;
    let row_start = (center_y as isize - band).max(0) as usize;
    let row_end = (center_y as isize + band).min(cells_h as isize - 1) as usize;
    // Rotations repeat after one turn. Include zero even when the maximum
    // is not an exact multiple of the measurement resolution.
    let max_roll = max_roll.min(180.0);
    let steps = (max_roll / 0.5).ceil().max(1.0) as i32;
    let step = max_roll / f64::from(steps);
    let mut rays = Vec::with_capacity(cells_w * (row_end + 1 - row_start));
    for gy in row_start..=row_end {
        for gx in 0..cells_w {
            let (yaw, pitch) = Projection::Equirectangular.angle(
                (gx as f64 + 0.5) / cells_w as f64,
                (gy as f64 + 0.5) / cells_h as f64,
            );
            rays.push((previous[gy * cells_w + gx], direction(yaw, pitch)));
        }
    }
    let mut candidates: Vec<f64> = Vec::new();
    let mut scores: Vec<f64> = Vec::new();
    for n in -steps..=steps {
        let angle = f64::from(n) * step;
        let (sin, cos) = angle.to_radians().sin_cos();
        let mut total = 0.0f64;
        for &(reference, [x, y, z]) in &rays {
            let ray = [x * cos - y * sin, x * sin + y * cos, z];
            let (u, v) = Projection::Equirectangular.point_of(ray).unwrap();
            let sample = sample_grid(
                next,
                cells_w,
                cells_h,
                u * cells_w as f64 - 0.5,
                v * cells_h as f64 - 0.5,
                true,
            );
            total += (reference - sample).abs();
        }
        candidates.push(angle);
        scores.push(total / rays.len() as f64);
    }
    let mut best = steps as usize;
    for index in 0..scores.len() {
        if scores[index] < scores[best] {
            best = index;
        }
    }
    if best > 0 && best + 1 < scores.len() {
        let left = scores[best - 1];
        let middle = scores[best];
        let right = scores[best + 1];
        let bend = left - 2.0 * middle + right;
        if bend.abs() > 1e-12 {
            let offset = 0.5 * (left - right) / bend;
            if offset.abs() <= 1.0 {
                return candidates[best] + offset * step;
            }
        }
    }
    candidates[best]
}

/// Only the preceding grid and the two filter accumulators cross a render batch.
#[derive(Default)]
pub struct Stabilizer {
    previous: Option<Vec<f64>>,
    raw: f64,
    smoothed: f64,
    pub count: usize,
    pub peak: f64,
    pub last: f64,
}

impl Stabilizer {
    /// Compute independent grids and pairwise motion in parallel. The only
    /// ordered work is the cumulative filter. The last grid links batches.
    pub fn roll_track(
        &mut self,
        count: usize,
        cells: (usize, usize),
        strength: f64,
        smoothing: f64,
        limit: f64,
        sample: impl Fn(usize, [f64; 3]) -> [u8; 3] + Sync,
    ) -> Vec<f64> {
        let mut grids: Vec<_> = (0..count).map(|_| OnceLock::new()).collect();
        parallel_for_measured(count, |i| {
            grids[i].get_or_init(|| luma_grid(cells, |ray| sample(i, ray)));
        });
        let rolls: Vec<_> = (0..count).map(|_| OnceLock::new()).collect();
        parallel_for_measured(count, |i| {
            let previous = match i.checked_sub(1) {
                Some(j) => grids[j].get(),
                None => self.previous.as_ref(),
            };
            rolls[i].get_or_init(|| {
                previous.map_or(0.0, |old| {
                    measure_roll(old, grids[i].get().unwrap(), cells, limit)
                })
            });
        });
        if let Some(last) = grids.pop() {
            self.previous = last.into_inner();
        }
        rolls
            .into_iter()
            .map(|delta| {
                self.raw += delta.into_inner().unwrap();
                self.smoothed = if self.count <= 1 {
                    self.raw
                } else {
                    smoothing * self.smoothed + (1.0 - smoothing) * self.raw
                };
                self.count += 1;
                self.last = self.smoothed.clamp(-limit, limit) * strength;
                self.peak = self.peak.max(self.last.abs());
                self.last
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spherical_roll_tracks_the_same_rotation_across_batch_boundaries() {
        let image = |index: usize, ray| {
            let [x, y, z] = super::super::projection::rotate_roll(ray, -5.0 * index as f64);
            [
                (120.0 + 110.0 * x) as u8,
                (120.0 + 110.0 * y) as u8,
                (120.0 + 110.0 * z) as u8,
            ]
        };
        let mut level = Stabilizer::default();
        let mut separate = Stabilizer::default();
        let all = level.roll_track(3, (64, 32), 1.0, 0.0, 12.0, image);
        for i in 0..3 {
            let single = separate.roll_track(1, (64, 32), 1.0, 0.0, 12.0, |_, ray| image(i, ray));
            assert_eq!(all[i], single[0]);
            assert!((all[i] - 5.0 * i as f64).abs() < 0.5, "{all:?}");
        }
    }
}
