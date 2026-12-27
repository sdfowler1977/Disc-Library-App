//! The horizon track: the roll each frame carries against the frame before
//! it, measured by matching blocks of the picture, and the smoothed
//! cumulative correction the renderings carry.

use crate::media_pipeline::compute::{parallel_for_measured, SyncPtr};

/// The corrections a rendering run carries: one per frame, in degrees.
#[derive(Clone, Debug)]
pub struct HorizonTrack {
    /// The correction each frame carries.
    pub corrections: Vec<f64>,
}

/// The grid a frame is measured on: cells of four pixels, bounded so a small
/// picture still carries cells and a large one stays measurable.
pub fn grid_cells(width: usize, height: usize) -> (usize, usize) {
    let cells_w = (width / 4).clamp(8, 128);
    let cells_h = (height / 4).clamp(4, 64);
    (cells_w, cells_h)
}

/// The luma of a frame on a coarse grid, one entry per cell, each the mean
/// luma of the pixels the cell covers.
fn luma_grid(frame: &[u8], frame_width: usize, cells: (usize, usize)) -> Vec<f64> {
    let (cells_w, cells_h) = cells;
    let frame_height = frame.len() / (frame_width * 3).max(1);
    let cell_w = (frame_width / cells_w).max(1);
    let cell_h = (frame_height / cells_h).max(1);
    let mut grid = vec![0.0f64; cells_w * cells_h];
    for gy in 0..cells_h {
        for gx in 0..cells_w {
            let mut sum = 0.0f64;
            let mut count = 0.0f64;
            for dy in 0..cell_h {
                let y = gy * cell_h + dy;
                if y >= frame_height {
                    break;
                }
                for dx in 0..cell_w {
                    let x = gx * cell_w + dx;
                    if x >= frame_width {
                        break;
                    }
                    let start = (y * frame_width + x) * 3;
                    sum += 0.299 * f64::from(frame[start])
                        + 0.587 * f64::from(frame[start + 1])
                        + 0.114 * f64::from(frame[start + 2]);
                    count += 1.0;
                }
            }
            grid[gy * cells_w + gx] = if count > 0.0 { sum / count } else { 0.0 };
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
fn measure_roll(
    previous: &[f64],
    next: &[f64],
    cells: (usize, usize),
    max_roll: f64,
    wrap: bool,
) -> f64 {
    let (cells_w, cells_h) = cells;
    let center_x = (cells_w as f64 - 1.0) / 2.0;
    let center_y = (cells_h as f64 - 1.0) / 2.0;
    let band = (cells_h as f64 / 4.0).floor().max(1.0) as isize;
    let row_start = (center_y as isize - band).max(0) as usize;
    let row_end = (center_y as isize + band).min(cells_h as isize - 1) as usize;
    // Rotations repeat after one turn. Include zero even when the maximum
    // is not an exact multiple of the measurement resolution.
    let max_roll = max_roll.min(180.0);
    let steps = (max_roll / 0.5).ceil().max(1.0) as i32;
    let step = max_roll / f64::from(steps);
    let mut candidates: Vec<f64> = Vec::new();
    let mut scores: Vec<f64> = Vec::new();
    for n in -steps..=steps {
        let angle = f64::from(n) * step;
        let (sin, cos) = angle.to_radians().sin_cos();
        let mut total = 0.0f64;
        let mut count = 0.0f64;
        for gy in row_start..=row_end {
            for gx in 0..cells_w {
                let dx = gx as f64 - center_x;
                let dy = gy as f64 - center_y;
                let qx = (dx * cos - dy * sin) + center_x;
                let qy = (dx * sin + dy * cos) + center_y;
                let sample = sample_grid(next, cells_w, cells_h, qx, qy, wrap);
                total += (previous[gy * cells_w + gx] - sample).abs();
                count += 1.0;
            }
        }
        candidates.push(angle);
        scores.push(if count > 0.0 { total / count } else { 0.0 });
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
    pub fn next(
        &mut self,
        frame: &[u8],
        width: usize,
        wrap: bool,
        strength: f64,
        smoothing: f64,
        limit: f64,
    ) -> f64 {
        let cells = grid_cells(width, frame.len() / (width * 3));
        let grid = luma_grid(frame, width, cells);
        if let Some(old) = self.previous.replace(grid) {
            self.raw += measure_roll(&old, self.previous.as_ref().unwrap(), cells, limit, wrap);
            self.smoothed = if self.count == 1 {
                self.raw
            } else {
                smoothing * self.smoothed + (1.0 - smoothing) * self.raw
            };
        }
        self.count += 1;
        self.last = self.smoothed.clamp(-limit, limit) * strength;
        self.peak = self.peak.max(self.last.abs());
        self.last
    }
}

/// The corrections the frames carry: the measured rolls accumulated, the
/// running average that smooths them, the clamp that bounds them and the
/// strength that scales them. The first frame carries no correction, and a
/// picture of one frame carries none.
pub fn roll_track(
    frames: &[Vec<u8>],
    frame_width: usize,
    wrap: bool,
    strength: f64,
    smoothing: f64,
    max_roll: f64,
) -> HorizonTrack {
    let count = frames.len();
    if count < 2 {
        return HorizonTrack {
            corrections: vec![0.0; count],
        };
    }
    let frame_height = frames[0].len() / (frame_width * 3).max(1);
    let cells = grid_cells(frame_width, frame_height);
    let mut grids: Vec<Vec<f64>> = (0..count).map(|_| Vec::new()).collect();
    let grid_ptr = SyncPtr(grids.as_mut_ptr());
    parallel_for_measured(count, |index| {
        let grid = luma_grid(&frames[index], frame_width, cells);
        unsafe {
            *grid_ptr.offset(index) = grid;
        }
    });
    let mut rolls: Vec<f64> = vec![0.0; count - 1];
    let roll_ptr = SyncPtr(rolls.as_mut_ptr());
    parallel_for_measured(count - 1, |index| {
        let roll = measure_roll(&grids[index], &grids[index + 1], cells, max_roll, wrap);
        unsafe {
            *roll_ptr.offset(index) = roll;
        }
    });
    let alpha = smoothing.clamp(0.0, 1.0);
    let mut corrections = vec![0.0f64; count];
    let mut smoothed = 0.0f64;
    let mut raw = 0.0f64;
    for index in 0..count - 1 {
        raw += rolls[index];
        smoothed = if index == 0 {
            raw
        } else {
            alpha * smoothed + (1.0 - alpha) * raw
        };
        corrections[index + 1] = smoothed.clamp(-max_roll, max_roll) * strength;
    }
    HorizonTrack { corrections }
}
