//! Multi-frame detail reconstruction from several copies of one recording.
//!
//! The same picture is often read more than once: a restoration lab scans
//! a film several passes, a broadcast arrives over several deliveries, a
//! camera takes a burst of the same shot. Every copy carries the same
//! scene, and every copy carries its own noise, its own sub-pixel
//! placement and its own moving objects. The reconstruction lines the
//! copies up, adds the ones that agree, throws out the ones that do not,
//! and reports how far the result sits from the frame it was anchored to.
//!
//! Nothing here invents detail. Every value of the result is a mean of
//! measured source samples, so the result cannot show a tone no source
//! carried, and the report says how far it moved from the anchor. A
//! moving object is rejected rather than smeared: a copy whose content
//! disagrees with the consensus at a pixel does not vote at that pixel,
//! and where the anchor itself is the odd one out, or where the copies'
//! votes spread so far that no consensus holds, the anchor decides.
//!
//! Everything here is plain arithmetic over the standard library. There
//! is no unsafe code, no external program, and no decision a second
//! machine could make differently: the same frames always produce the
//! same result, whichever cores happen to be free.

use std::cmp::Ordering;

/// The largest sample value of the sixteen bit plane the work is done in.
pub const PEAK: u16 = u16::MAX;

/// The factor that lifts an eight bit sample into the sixteen bit plane.
pub const LIFT: u16 = 257;

/// How far a block may sit from the shift the blocks agree on and still
/// be counted as holding the same picture, in pixels.
const TRUSTED_TOLERANCE: f64 = 0.35;

/// How much worse than the blocks that agree a block has to fit before
/// it counts as holding something that moved.
const MOVING_RESIDUAL_FACTOR: f64 = 2.0;

/// How far the votes of the copies may spread about their consensus, in
/// multiples of the noise floor, before the consensus counts as unsettled
/// and the anchor decides the pixel.
///
/// Votes that spread far beyond the noise do not hold the same picture at
/// different levels of noise. Each copy samples a hard edge at its own
/// phase, or an object that moved sits at a different place, and the
/// middle of such votes is a blur no copy holds. The anchor is the copy
/// the result lives on, so it decides what the picture holds.
const UNSETTLED_SPREAD_FACTOR: f64 = 4.0;

/// A rectangular plane of sixteen bit samples in raster order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plane {
    /// The width of the plane in pixels.
    pub width: usize,
    /// The height of the plane in pixels.
    pub height: usize,
    /// The samples, row by row, left to right.
    pub samples: Vec<u16>,
}

impl Plane {
    /// A plane of the given geometry, filled with black.
    pub fn new(width: usize, height: usize) -> Plane {
        Plane {
            width,
            height,
            samples: vec![0; width * height],
        }
    }

    /// A plane of the given geometry, filled with one value.
    pub fn solid(width: usize, height: usize, value: u16) -> Plane {
        Plane {
            width,
            height,
            samples: vec![value; width * height],
        }
    }

    /// Lifts an eight bit luma plane into the sixteen bit plane.
    ///
    /// The lifted plane keeps the eight bit range exactly: every eight bit
    /// value has one sixteen bit image, and the full scale still reaches
    /// the peak of the sixteen bit range.
    pub fn from_u8(width: usize, height: usize, luma: &[u8]) -> Result<Plane, String> {
        if width == 0 || height == 0 {
            return Err("A plane needs at least one row and one column".into());
        }
        if luma.len() != width * height {
            return Err(format!(
                "The luma plane carries {} samples, the {} by {} geometry needs {}",
                luma.len(),
                width,
                height,
                width * height
            ));
        }
        Ok(Plane {
            width,
            height,
            samples: luma.iter().map(|s| *s as u16 * LIFT).collect(),
        })
    }

    /// The sample at a position.
    pub fn get(&self, x: usize, y: usize) -> u16 {
        self.samples[y * self.width + x]
    }

    /// Writes a sample at a position.
    pub fn set(&mut self, x: usize, y: usize, value: u16) {
        self.samples[y * self.width + x] = value;
    }
}

/// The settings of one reconstruction.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The edge of the blocks the registration searches, in pixels.
    pub block_size: usize,
    /// The radius of the integer search, in pixels.
    pub search_radius: usize,
    /// How far a sample may sit from the consensus, in noise sigmas.
    pub outlier_sigma: f64,
    /// How far a block may sit from the shift the blocks agree on, in
    /// pixels, before the block counts as moving.
    pub motion_threshold: f64,
    /// The copies that must agree before the result is a mean rather than
    /// the anchor's own sample.
    pub min_frames: usize,
    /// The workers to use. Zero asks for the machine's core count.
    pub workers: usize,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            block_size: 16,
            search_radius: 3,
            outlier_sigma: 3.0,
            motion_threshold: 0.75,
            min_frames: 2,
            workers: 0,
        }
    }
}

/// The shift one block found, and the cost it reached.
#[derive(Clone, Copy, Debug)]
pub struct BlockShift {
    /// The block column in the block grid.
    pub block_x: usize,
    /// The block row in the block grid.
    pub block_y: usize,
    /// The horizontal shift of the block, in pixels.
    pub dx: f64,
    /// The vertical shift of the block, in pixels.
    pub dy: f64,
    /// The mean absolute difference the block reached at that shift.
    pub residual: f64,
    /// The spread of the tones of the block. A block with a spread has
    /// something to say about where it sits, and a flat one does not.
    pub texture: f64,
    /// How much the cost of the block turned over at the best shift,
    /// across. A cost that barely turned over says little about where the
    /// block sits, however sharp the shift it points at looks.
    pub curvature_x: f64,
    /// How much the cost of the block turned over at the best shift, down.
    pub curvature_y: f64,
    /// How much the cost of the block changed over the whole search.
    pub spread: f64,
    /// Whether the block sat far enough from the shift the blocks agree on
    /// to count as a moving object.
    pub moving: bool,
}

/// The registration of one copy against the anchor copy.
#[derive(Clone, Debug)]
pub struct Registration {
    /// The index of the copy in the list that was reconstructed.
    pub frame: usize,
    /// The horizontal shift of the copy, in pixels.
    pub shift_x: f64,
    /// The vertical shift of the copy, in pixels.
    pub shift_y: f64,
    /// The mean absolute difference the copy reached at that shift.
    pub residual: f64,
    /// The blocks the search covered.
    pub blocks: Vec<BlockShift>,
}

/// How far the reconstruction sits from the frame it was anchored to.
#[derive(Clone, Debug)]
pub struct Fidelity {
    /// The pixels that were compared.
    pub pixels: usize,
    /// The peak signal to noise ratio of the difference, in decibels.
    pub psnr_db: f64,
    /// The largest absolute difference at any pixel.
    pub max_abs_diff: u16,
    /// The mean absolute difference over the pixels.
    pub mean_abs_diff: f64,
    /// The pixels whose difference exceeded one sample.
    pub changed_pixels: usize,
    /// The pixels that fell outside the range the sources carry around
    /// them. A correct reconstruction has none.
    pub envelope_violations: usize,
}

/// The result of one reconstruction.
#[derive(Clone, Debug)]
pub struct Reconstruction {
    /// The reconstructed plane, on the anchor's grid.
    pub plane: Plane,
    /// The index of the copy the reconstruction was anchored to.
    pub anchor: usize,
    /// The registration of every copy that was searched.
    pub registrations: Vec<Registration>,
    /// The fidelity of the result against the anchor.
    pub fidelity: Fidelity,
    /// The pixels the consensus did not settle, which the anchor decided.
    pub fallback_pixels: usize,
    /// The samples a moving block took out of the vote.
    pub rejected_samples: usize,
}

/// The sharpness of one edge, measured against the plane's own noise.
#[derive(Clone, Copy, Debug)]
pub struct EdgeSharpness {
    /// The column the edge sits between.
    pub column: usize,
    /// The distance the edge takes to climb from a tenth to nine tenths of
    /// its contrast, in pixels. The smaller the number, the sharper the
    /// edge.
    pub rise: f64,
    /// The contrast the edge carries.
    pub contrast: f64,
    /// The noise floor of the plane, in samples.
    pub noise: f64,
    /// The contrast of the edge over the noise floor. An edge that is lost
    /// in noise is not sharp, so this is the number that says whether the
    /// edge survives.
    pub sharpness: f64,
}

/// The grid the registration searches in.
struct BlockGrid {
    size: usize,
    stride: usize,
    columns: usize,
    rows: usize,
}

impl BlockGrid {
    fn new(width: usize, height: usize, size: usize) -> BlockGrid {
        let size = size.max(4);
        let stride = (size / 2).max(1);
        let columns = if width <= size {
            1
        } else {
            (width - size + stride - 1) / stride + 1
        };
        let rows = if height <= size {
            1
        } else {
            (height - size + stride - 1) / stride + 1
        };
        BlockGrid {
            size,
            stride,
            columns,
            rows,
        }
    }

    fn block_at(&self, x: usize, y: usize) -> (usize, usize) {
        (
            (x / self.stride).min(self.columns - 1),
            (y / self.stride).min(self.rows - 1),
        )
    }

    fn index(&self, block_x: usize, block_y: usize) -> usize {
        block_y * self.columns + block_x
    }
}

/// The number of workers to use for a job of the given size.
fn worker_count(asked: usize) -> usize {
    if asked > 0 {
        return asked;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// The middle of a set of values. The values are sorted in place.
fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let middle = values.len() / 2;
    if values.len() % 2 == 1 {
        values[middle]
    } else {
        0.5 * (values[middle - 1] + values[middle])
    }
}

/// The middle of a set of values, weighted by how much each one is worth.
///
/// A block that is flat carries nothing about where it sits, so its vote
/// is worth little. A block that has something to say is worth more, and
/// the middle of the votes is taken where the worth has gathered.
fn weighted_median(values: &[(f64, f64)]) -> f64 {
    let mut sorted: Vec<(f64, f64)> = values.to_vec();
    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    let total: f64 = sorted.iter().map(|(_, weight)| *weight).sum();
    if total <= 0.0 {
        return 0.0;
    }
    let mut running = 0.0f64;
    for (value, weight) in sorted.iter() {
        running += *weight;
        if running >= total / 2.0 {
            return *value;
        }
    }
    sorted.last().map(|(value, _)| *value).unwrap_or(0.0)
}

/// The mean absolute difference between two planes over a window, with one
/// plane taken at an integer offset. The window is the region the two
/// planes share at that offset.
fn cost_at(
    a: &Plane,
    b: &Plane,
    dx: i32,
    dy: i32,
    x0: usize,
    y0: usize,
    width: usize,
    height: usize,
) -> (f64, usize) {
    let mut sum = 0.0f64;
    let mut count = 0usize;
    let x_end = (x0 + width).min(a.width);
    let y_end = (y0 + height).min(a.height);
    for y in y0..y_end {
        let by = y as i64 + dy as i64;
        if by < 0 || by >= b.height as i64 {
            continue;
        }
        let by = by as usize;
        for x in x0..x_end {
            let bx = x as i64 + dx as i64;
            if bx < 0 || bx >= b.width as i64 {
                continue;
            }
            let bx = bx as usize;
            let left = a.samples[y * a.width + x] as f64;
            let right = b.samples[by * b.width + bx] as f64;
            sum += (left - right).abs();
            count += 1;
        }
    }
    if count == 0 {
        return (f64::MAX, 0);
    }
    (sum / count as f64, count)
}

/// The sub-pixel offset that a parabola through three costs points at,
/// and how sharply the costs turn over there.
///
/// The costs sit at one pixel apart, centred on the best one. The
/// offset cannot lie further than half a pixel from the middle cost,
/// because a shift of more than half a pixel is better described by the
/// shift beside it. Where the costs do not turn over at all the offset
/// is unknown, and is left at nothing.
fn parabola_offset(left: f64, centre: f64, right: f64) -> (f64, f64) {
    let denominator = left - 2.0 * centre + right;
    let curvature = denominator.abs();
    if curvature < 1e-9 * (left.abs() + right.abs() + centre.abs() + 1.0) {
        return (0.0, curvature);
    }
    let offset = (0.5 * (left - right) / denominator).clamp(-0.5, 0.5);
    (offset, curvature)
}

/// The Catmull-Rom weights of a kernel at a distance across one cell.
fn cubic_weights(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t3 + t2 - 0.5 * t,
        1.5 * t3 - 2.5 * t2 + 1.0,
        -1.5 * t3 + 2.0 * t2 + 0.5 * t,
        0.5 * t3 - 0.5 * t2,
    ]
}

/// A sample of a plane at a continuous position.
///
/// The kernel reads four samples in each direction and the result is held
/// inside the range of the samples it read, so the sample can never carry
/// a tone the plane did not have at that place.
fn sample_clamped(plane: &Plane, x: f64, y: f64) -> u16 {
    let cell_x = x.floor() as i64;
    let cell_y = y.floor() as i64;
    let weights_x = cubic_weights(x - cell_x as f64);
    let weights_y = cubic_weights(y - cell_y as f64);
    let mut total = 0.0f64;
    let mut lowest = f64::MAX;
    let mut highest = f64::MIN;
    for j in 0..4 {
        let sy = (cell_y + j as i64 - 1).clamp(0, plane.height as i64 - 1) as usize;
        for i in 0..4 {
            let sx = (cell_x + i as i64 - 1).clamp(0, plane.width as i64 - 1) as usize;
            let value = plane.samples[sy * plane.width + sx] as f64;
            total += weights_y[j] * weights_x[i] * value;
            if value < lowest {
                lowest = value;
            }
            if value > highest {
                highest = value;
            }
        }
    }
    let held = total.clamp(lowest, highest);
    held.round().clamp(0.0, PEAK as f64) as u16
}

/// A plane resampled onto another grid at a sub-pixel shift.
///
/// The result holds every tone inside the range of the samples the
/// kernel read, so a resampled copy cannot carry a tone the copy did not
/// have at that place.
pub fn resample(plane: &Plane, shift_x: f64, shift_y: f64) -> Plane {
    let mut out = Plane::new(plane.width, plane.height);
    for y in 0..plane.height {
        let sy = y as f64 + shift_y;
        for x in 0..plane.width {
            let sx = x as f64 + shift_x;
            out.samples[y * plane.width + x] = sample_clamped(plane, sx, sy);
        }
    }
    out
}

/// Searches every block of the grid for the shift that fits it best.
///
/// The blocks are searched over the whole grid and returned in the order
/// of the grid, so the result does not depend on which worker was free.
fn search_blocks(
    anchor: &Plane,
    frame: &Plane,
    grid: &BlockGrid,
    radius: i32,
    asked_workers: usize,
) -> Vec<BlockShift> {
    let workers = worker_count(asked_workers).min(grid.rows.max(1));
    let band = (grid.rows + workers - 1) / workers;
    let mut bands: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    while start < grid.rows {
        let end = (start + band).min(grid.rows);
        bands.push((start, end));
        start = end;
    }
    let mut blocks: Vec<BlockShift> = Vec::with_capacity(grid.columns * grid.rows);
    if bands.is_empty() {
        return blocks;
    }
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(bands.len());
        for (row_start, row_end) in bands.iter().copied() {
            handles.push(scope.spawn(move || {
                let mut found = Vec::with_capacity((row_end - row_start) * grid.columns);
                for block_y in row_start..row_end {
                    for block_x in 0..grid.columns {
                        found.push(search_block(anchor, frame, grid, block_x, block_y, radius));
                    }
                }
                found
            }));
        }
        for handle in handles {
            let found = handle.join().expect("A registration worker finished");
            blocks.extend(found);
        }
    });
    blocks
}

/// The shift that fits one block of the grid best.
///
/// The search runs over the integer shifts and the best of them is then
/// read to a sub-pixel offset from the parabola through the costs beside
/// it.
///
/// The blocks are compared over one set of pixels for every shift, so
/// that the costs can be set against each other. A shift that would take
/// a sample out of the picture is not allowed to change the set of
/// samples that are compared, or the shift that loses the fewest
/// samples would win for the wrong reason.
fn search_block(
    anchor: &Plane,
    frame: &Plane,
    grid: &BlockGrid,
    block_x: usize,
    block_y: usize,
    radius: i32,
) -> BlockShift {
    let x0 = block_x * grid.stride;
    let y0 = block_y * grid.stride;
    let width = grid.size.min(anchor.width.saturating_sub(x0));
    let height = grid.size.min(anchor.height.saturating_sub(y0));
    let reach = radius.max(0) as usize;
    let compare_x0 = x0.max(reach);
    let compare_y0 = y0.max(reach);
    let compare_x1 = (x0 + width).min(anchor.width.saturating_sub(reach));
    let compare_y1 = (y0 + height).min(anchor.height.saturating_sub(reach));
    let mut best_x = 0i32;
    let mut best_y = 0i32;
    let mut best_cost = f64::MAX;
    let mut surface: Vec<(i32, i32, f64)> =
        Vec::with_capacity(((2 * radius + 1) * (2 * radius + 1)) as usize);
    if compare_x1 > compare_x0 && compare_y1 > compare_y0 {
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                let (cost, count) = cost_at(
                    anchor,
                    frame,
                    dx,
                    dy,
                    compare_x0,
                    compare_y0,
                    compare_x1 - compare_x0,
                    compare_y1 - compare_y0,
                );
                if count == 0 {
                    continue;
                }
                surface.push((dx, dy, cost));
                if cost < best_cost {
                    best_cost = cost;
                    best_x = dx;
                    best_y = dy;
                }
            }
        }
    }
    if surface.is_empty() {
        return BlockShift {
            block_x,
            block_y,
            dx: 0.0,
            dy: 0.0,
            residual: 0.0,
            texture: 0.0,
            curvature_x: 0.0,
            curvature_y: 0.0,
            spread: 0.0,
            moving: false,
        };
    }
    let at = |dx: i32, dy: i32| -> Option<f64> {
        surface
            .iter()
            .find(|(sx, sy, _)| *sx == dx && *sy == dy)
            .map(|(_, _, cost)| *cost)
    };
    // Where the search ran out of shifts there is nothing beside the
    // best one to read the fraction of a pixel from, so the best one is
    // taken whole and the block is given no turn of the cost to speak of.
    let (offset_x, curvature_x) = match (at(best_x - 1, best_y), at(best_x + 1, best_y)) {
        (Some(left), Some(right)) => parabola_offset(left, best_cost, right),
        _ => (0.0, 0.0),
    };
    let (offset_y, curvature_y) = match (at(best_x, best_y - 1), at(best_x, best_y + 1)) {
        (Some(up), Some(down)) => parabola_offset(up, best_cost, down),
        _ => (0.0, 0.0),
    };
    let highest = surface
        .iter()
        .map(|(_, _, cost)| *cost)
        .fold(f64::MIN, |a, b| a.max(b));
    let lowest = surface
        .iter()
        .map(|(_, _, cost)| *cost)
        .fold(f64::MAX, |a, b| a.min(b));
    BlockShift {
        block_x,
        block_y,
        dx: best_x as f64 + offset_x,
        dy: best_y as f64 + offset_y,
        residual: best_cost,
        texture: block_texture(anchor, x0, y0, width, height),
        curvature_x,
        curvature_y,
        spread: highest - lowest,
        moving: false,
    }
}

/// The spread of the tones of a block.
///
/// A block that is flat tells nothing about where it sits, so its vote
/// about the shift of the picture is worth little. A block that carries a
/// spread of tones is worth a lot.
fn block_texture(plane: &Plane, x0: usize, y0: usize, width: usize, height: usize) -> f64 {
    let mut sum = 0.0f64;
    let mut squares = 0.0f64;
    let mut count = 0usize;
    for y in y0..(y0 + height).min(plane.height) {
        for x in x0..(x0 + width).min(plane.width) {
            let value = plane.samples[y * plane.width + x] as f64;
            sum += value;
            squares += value * value;
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    let mean = sum / count as f64;
    ((squares / count as f64) - mean * mean).max(0.0).sqrt()
}

/// A plane smoothed with a small binomial kernel.
///
/// The registration reads a smoothed copy of the picture. A hard edge
/// carries no sub-pixel information of its own, because the samples on
/// either side of it look the same wherever the edge falls, so the search
/// would settle on the edge and lose the fraction of a pixel it needs.
/// The smoothing turns the edge into a ramp whose shape says where the
/// edge sits, and it takes the noise down with it.
fn smooth(plane: &Plane) -> Plane {
    const KERNEL: [f64; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
    let total: f64 = KERNEL.iter().sum();
    let mut horizontal = Plane::new(plane.width, plane.height);
    for y in 0..plane.height {
        for x in 0..plane.width {
            let mut sum = 0.0f64;
            for (index, weight) in KERNEL.iter().enumerate() {
                let offset = index as i64 - 2;
                let sx = (x as i64 + offset).clamp(0, plane.width as i64 - 1) as usize;
                sum += weight * plane.samples[y * plane.width + sx] as f64;
            }
            horizontal.samples[y * plane.width + x] = (sum / total).round() as u16;
        }
    }
    let mut vertical = Plane::new(plane.width, plane.height);
    for y in 0..plane.height {
        for x in 0..plane.width {
            let mut sum = 0.0f64;
            for (index, weight) in KERNEL.iter().enumerate() {
                let offset = index as i64 - 2;
                let sy = (y as i64 + offset).clamp(0, plane.height as i64 - 1) as usize;
                sum += weight * horizontal.samples[sy * plane.width + x] as f64;
            }
            vertical.samples[y * plane.width + x] = (sum / total).round() as u16;
        }
    }
    vertical
}

/// The value of a plane at a continuous position.
///
/// This reading is not held inside the range of the samples it reads: it
/// is used to measure how far two pictures are apart, and holding it back
/// would bend the measurement.
fn sample_plain(plane: &Plane, x: f64, y: f64) -> f64 {
    let cell_x = x.floor() as i64;
    let cell_y = y.floor() as i64;
    let weights_x = cubic_weights(x - cell_x as f64);
    let weights_y = cubic_weights(y - cell_y as f64);
    let mut total = 0.0f64;
    for j in 0..4 {
        let sy = (cell_y + j as i64 - 1).clamp(0, plane.height as i64 - 1) as usize;
        for i in 0..4 {
            let sx = (cell_x + i as i64 - 1).clamp(0, plane.width as i64 - 1) as usize;
            total += weights_y[j] * weights_x[i] * plane.samples[sy * plane.width + sx] as f64;
        }
    }
    total
}

/// The shift that fits the copy to the anchor, read to a fraction of a
/// pixel.
///
/// The shift is found by letting the picture of the copy slide over the
/// anchor by the smallest amount that makes the two agree. The slope of
/// the copy is what says how far to slide it, and the two slopes of the
/// picture say how much of the slide is across and how much of it is
/// down. Only the blocks that hold the same picture are read, so
/// something that moved cannot pull the shift towards itself.
///
/// A ridge is laid under the reading, so that a picture with little in
/// it does not answer a question it cannot see.
fn refine_shift(
    anchor: &Plane,
    frame: &Plane,
    shift_x: f64,
    shift_y: f64,
    trusted: &[bool],
    grid: &BlockGrid,
) -> (f64, f64) {
    let mut across_across = 0.0f64;
    let mut across_down = 0.0f64;
    let mut down_down = 0.0f64;
    let mut across_residual = 0.0f64;
    let mut down_residual = 0.0f64;
    for y in 1..anchor.height.saturating_sub(1) {
        for x in 1..anchor.width.saturating_sub(1) {
            let (block_x, block_y) = grid.block_at(x, y);
            if !trusted[grid.index(block_x, block_y)] {
                continue;
            }
            let index = y * anchor.width + x;
            let across = (frame.samples[index + 1] as f64 - frame.samples[index - 1] as f64) * 0.5;
            let down = (frame.samples[index + anchor.width] as f64
                - frame.samples[index - anchor.width] as f64)
                * 0.5;
            let residual = anchor.samples[index] as f64
                - sample_plain(frame, x as f64 + shift_x, y as f64 + shift_y);
            across_across += across * across;
            across_down += across * down;
            down_down += down * down;
            across_residual += across * residual;
            down_residual += down * residual;
        }
    }
    let ridge = 0.01 * (across_across + down_down) * 0.5 + 1e-9;
    let determinant = (across_across + ridge) * (down_down + ridge) - across_down * across_down;
    if determinant.abs() < 1e-9 {
        return (shift_x, shift_y);
    }
    let step_x =
        ((down_down + ridge) * across_residual - across_down * down_residual) / determinant;
    let step_y =
        ((across_across + ridge) * down_residual - across_down * across_residual) / determinant;
    (
        shift_x + step_x.clamp(-1.0, 1.0),
        shift_y + step_y.clamp(-1.0, 1.0),
    )
}

/// The shift the blocks agree on.
///
/// The vote of a block is worth as much as the way its cost turned over:
/// a block whose cost rose and fell sharply knows where it sits, and a
/// flat block knows nothing however sharp the shift it points at looks.
/// The worth of a block is held to the worth of the block near the top
/// of the field, so that no single block can carry the vote on its own.
///
/// The blocks that are not trusted are left out of the vote when a list
/// of them is given.
fn consensus_shift(blocks: &[BlockShift], across: bool, trusted: Option<&[bool]>) -> f64 {
    if blocks.is_empty() {
        return 0.0;
    }
    let wanted = |index: usize| -> bool {
        match trusted {
            Some(list) => list.get(index).copied().unwrap_or(false),
            None => true,
        }
    };
    let mut curvatures: Vec<f64> = blocks
        .iter()
        .enumerate()
        .filter(|(index, _)| wanted(*index))
        .map(|(_, b)| if across { b.curvature_x } else { b.curvature_y })
        .collect();
    if curvatures.is_empty() {
        return 0.0;
    }
    curvatures.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let cap = curvatures[((curvatures.len() * 9) / 10).min(curvatures.len() - 1)];
    let votes: Vec<(f64, f64)> = blocks
        .iter()
        .enumerate()
        .filter(|(index, _)| wanted(*index))
        .map(|(_, block)| {
            let shift = if across { block.dx } else { block.dy };
            let curvature = if across {
                block.curvature_x
            } else {
                block.curvature_y
            };
            (shift, curvature.min(cap))
        })
        .collect();
    weighted_median(&votes)
}

/// Registers one copy against the anchor copy.
///
/// The search runs block by block over the integer shifts, then the shift
/// the blocks agree on is refined to a sub-pixel offset over the whole
/// plane. A block that lands far from that shift holds something that
/// moved, and is marked as such.
pub fn register(
    anchor: &Plane,
    frame: &Plane,
    settings: &Settings,
) -> Result<Registration, String> {
    if anchor.width != frame.width || anchor.height != frame.height {
        return Err(format!(
            "The copy is {} by {} and the anchor is {} by {}",
            frame.width, frame.height, anchor.width, anchor.height
        ));
    }
    if anchor.width == 0 || anchor.height == 0 {
        return Err("The plane has no pixels to align".into());
    }
    if anchor.samples.len() != anchor.width * anchor.height {
        return Err(format!(
            "The anchor carries {} samples for a {} by {} geometry",
            anchor.samples.len(),
            anchor.width,
            anchor.height
        ));
    }
    if frame.samples.len() != frame.width * frame.height {
        return Err(format!(
            "The copy carries {} samples for a {} by {} geometry",
            frame.samples.len(),
            frame.width,
            frame.height
        ));
    }
    let anchor_search = smooth(anchor);
    let frame_search = smooth(frame);
    let grid = BlockGrid::new(anchor.width, anchor.height, settings.block_size);
    let radius = settings.search_radius as i32;
    let mut blocks = search_blocks(
        &anchor_search,
        &frame_search,
        &grid,
        radius,
        settings.workers,
    );

    // The blocks that hold the same picture are the ones to believe. A
    // block that holds something that moved sits on its own, and its vote
    // is left out of the reading of the shift.
    let mut shift_x = consensus_shift(&blocks, true, None);
    let mut shift_y = consensus_shift(&blocks, false, None);
    let mut trusted: Vec<bool> = Vec::with_capacity(blocks.len());
    for _ in 0..2 {
        trusted = blocks
            .iter()
            .map(|b| {
                (b.dx - shift_x).abs() <= TRUSTED_TOLERANCE
                    && (b.dy - shift_y).abs() <= TRUSTED_TOLERANCE
            })
            .collect();
        let (read_x, read_y) = refine_shift(
            &anchor_search,
            &frame_search,
            shift_x,
            shift_y,
            &trusted,
            &grid,
        );
        shift_x = read_x;
        shift_y = read_y;
    }

    // A block that holds something that moved cannot be fitted to the
    // anchor as well as the blocks that hold the same picture, so it
    // stands out in the fit as well as in the shift.
    let mut typical: Vec<f64> = blocks
        .iter()
        .enumerate()
        .filter(|(index, _)| trusted[*index])
        .map(|(_, b)| b.residual)
        .collect();
    let typical_residual = median(&mut typical);
    for block in blocks.iter_mut() {
        let away = (block.dx - shift_x).abs().max((block.dy - shift_y).abs());
        block.moving = away > settings.motion_threshold
            && block.residual > typical_residual * MOVING_RESIDUAL_FACTOR;
    }

    let (centre, _) = cost_at(
        &anchor_search,
        &frame_search,
        shift_x.round() as i32,
        shift_y.round() as i32,
        0,
        0,
        anchor.width,
        anchor.height,
    );

    Ok(Registration {
        frame: 0,
        shift_x,
        shift_y,
        residual: centre,
        blocks,
    })
}

/// The noise floor of the difference between two planes, in samples.
///
/// The median of the absolute difference ignores the few pixels where the
/// two planes hold something different, so a moving object does not
/// inflate the floor.
fn difference_noise(left: &Plane, right: &Plane) -> f64 {
    let mut deviations: Vec<f64> = Vec::with_capacity(left.samples.len());
    for (a, b) in left.samples.iter().zip(right.samples.iter()) {
        deviations.push((*a as f64 - *b as f64).abs());
    }
    if deviations.is_empty() {
        return 0.0;
    }
    let middle = deviations.len() / 2;
    deviations.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let median_deviation = if deviations.len() % 2 == 1 {
        deviations[middle]
    } else {
        0.5 * (deviations[middle - 1] + deviations[middle])
    };
    // Two planes that each carry a noise of s differ by a spread of s*sqrt(2).
    median_deviation / (0.6745 * 1.41421356)
}

/// Adds the copies that agree and leaves the rest out.
///
/// At every pixel the copies vote. The consensus is the middle of their
/// votes and a copy that sits far from the consensus does not vote. Where
/// the anchor itself is the odd one out the anchor decides, so a moving
/// object stays where the anchor had it instead of being smeared along
/// the path it took. Where the copies' votes spread so far beyond the
/// noise that no consensus holds - an edge each copy samples at its own
/// phase, or the object that moved sitting somewhere else - the anchor
/// decides as well, so the blur of the votes never reaches the result.
fn accumulate(
    anchor: &Plane,
    resampled: &[Plane],
    moving: &[Vec<bool>],
    grid: &BlockGrid,
    settings: &Settings,
    noise_floor: f64,
) -> (Plane, usize, usize) {
    let mut out = Plane::new(anchor.width, anchor.height);
    let workers = worker_count(settings.workers).min(anchor.height.max(1));
    let rows = anchor.height;
    let band = (rows + workers - 1) / workers;
    let mut bands: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    while start < rows {
        let end = (start + band).min(rows);
        bands.push((start, end));
        start = end;
    }
    if bands.is_empty() {
        return (out, 0, 0);
    }

    let mut fallback = 0usize;
    let mut rejected = 0usize;
    let mut row = 0usize;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(bands.len());
        for (y0, y1) in bands.iter().copied() {
            handles.push(scope.spawn(move || {
                accumulate_band(
                    anchor,
                    resampled,
                    moving,
                    grid,
                    settings,
                    noise_floor,
                    y0,
                    y1,
                )
            }));
        }
        for handle in handles {
            let (band_samples, band_fallback, band_rejected) =
                handle.join().expect("A reconstruction worker finished");
            let mut index = row * anchor.width;
            for value in band_samples.iter() {
                out.samples[index] = *value;
                index += 1;
            }
            row += band_samples.len() / anchor.width.max(1);
            fallback += band_fallback;
            rejected += band_rejected;
        }
    });
    (out, fallback, rejected)
}

/// Adds the copies that agree over one band of rows.
fn accumulate_band(
    anchor: &Plane,
    resampled: &[Plane],
    moving: &[Vec<bool>],
    grid: &BlockGrid,
    settings: &Settings,
    noise_floor: f64,
    y0: usize,
    y1: usize,
) -> (Vec<u16>, usize, usize) {
    let mut band_samples = Vec::with_capacity((y1 - y0) * anchor.width);
    let mut fallback = 0usize;
    let mut rejected = 0usize;
    let frames = resampled.len() + 1;

    for y in y0..y1 {
        for x in 0..anchor.width {
            let pixel = y * anchor.width + x;
            let (block_x, block_y) = grid.block_at(x, y);
            let block = grid.index(block_x, block_y);
            let anchor_value = anchor.samples[pixel] as f64;

            let mut votes: Vec<f64> = Vec::with_capacity(frames);
            for (index, frame) in resampled.iter().enumerate() {
                if moving[index][block] {
                    rejected += 1;
                    continue;
                }
                votes.push(frame.samples[pixel] as f64);
            }

            if votes.is_empty() {
                band_samples.push(anchor_value as u16);
                fallback += 1;
                continue;
            }

            let mut middle = votes.clone();
            let consensus = median(&mut middle);
            let mut spread: Vec<f64> = votes.iter().map(|v| (v - consensus).abs()).collect();
            let local_scale = 1.4826 * median(&mut spread);
            // Votes that spread far beyond the noise do not hold the same
            // picture: each copy samples a hard edge at its own phase, or
            // the object that moved sits somewhere else. The middle of
            // those votes is a blur no copy holds, so the anchor decides.
            if local_scale > UNSETTLED_SPREAD_FACTOR * noise_floor {
                band_samples.push(anchor_value as u16);
                fallback += 1;
                continue;
            }
            let scale = local_scale.max(noise_floor);
            let allowed = settings.outlier_sigma * scale;

            let anchor_agrees = (anchor_value - consensus).abs() <= allowed;
            let mut total = 0.0f64;
            let mut weight = 0.0f64;
            if anchor_agrees {
                let mut accepted = 0usize;
                for vote in votes.iter() {
                    if (vote - consensus).abs() <= allowed {
                        total += vote;
                        weight += 1.0;
                        accepted += 1;
                    }
                }
                if accepted + 1 >= settings.min_frames {
                    total += anchor_value;
                    weight += 1.0;
                } else {
                    band_samples.push(anchor_value as u16);
                    fallback += 1;
                    continue;
                }
            } else {
                band_samples.push(anchor_value as u16);
                fallback += 1;
                continue;
            }
            let value = (total / weight).round().clamp(0.0, PEAK as f64);
            band_samples.push(value as u16);
        }
    }
    (band_samples, fallback, rejected)
}

/// Reconstructs one recording from its copies.
///
/// The first copy is the anchor: the result lives on its grid and stays
/// inside the tone range the copies carry. The other copies are aligned
/// to the anchor to a sub-pixel offset and added where they agree.
pub fn reconstruct(frames: &[Plane], settings: &Settings) -> Result<Reconstruction, String> {
    if frames.len() < 2 {
        return Err(format!(
            "A reconstruction needs at least two copies of the recording, {} were given",
            frames.len()
        ));
    }
    let anchor = &frames[0];
    if anchor.width == 0 || anchor.height == 0 {
        return Err("The plane has no pixels to reconstruct".into());
    }
    for (index, frame) in frames.iter().enumerate() {
        if frame.width != anchor.width || frame.height != anchor.height {
            return Err(format!(
                "Copy {} is {} by {} and the anchor is {} by {}",
                index, frame.width, frame.height, anchor.width, anchor.height
            ));
        }
        if frame.samples.len() != frame.width * frame.height {
            return Err(format!(
                "Copy {} carries {} samples for a {} by {} geometry",
                index,
                frame.samples.len(),
                frame.width,
                frame.height
            ));
        }
    }

    let grid = BlockGrid::new(anchor.width, anchor.height, settings.block_size);
    let mut registrations: Vec<Registration> = Vec::with_capacity(frames.len());
    let mut resampled: Vec<Plane> = Vec::with_capacity(frames.len() - 1);
    let mut moving: Vec<Vec<bool>> = Vec::with_capacity(frames.len() - 1);

    for (index, frame) in frames.iter().enumerate().skip(1) {
        let mut registration = register(anchor, frame, settings)?;
        registration.frame = index;
        let resampled_frame = resample(frame, registration.shift_x, registration.shift_y);
        let mut ordered = vec![false; grid.columns * grid.rows];
        for block in registration.blocks.iter() {
            ordered[grid.index(block.block_x, block.block_y)] = block.moving;
        }
        registrations.push(registration);
        resampled.push(resampled_frame);
        moving.push(ordered);
    }

    let mut floors: Vec<f64> = Vec::with_capacity(resampled.len());
    for frame in resampled.iter() {
        floors.push(difference_noise(anchor, frame));
    }
    let mut sorted = floors.clone();
    let noise_floor = median(&mut sorted);

    let (plane, fallback, rejected) =
        accumulate(anchor, &resampled, &moving, &grid, settings, noise_floor);

    let mut fidelity = compare(&plane, anchor)?;
    fidelity.envelope_violations = envelope_violations(&plane, &resampled, anchor);

    Ok(Reconstruction {
        plane,
        anchor: 0,
        registrations,
        fidelity,
        fallback_pixels: fallback,
        rejected_samples: rejected,
    })
}

/// The peak signal to noise ratio of the difference between two planes, in
/// decibels.
pub fn psnr_db(left: &Plane, right: &Plane) -> Result<f64, String> {
    if left.width != right.width || left.height != right.height {
        return Err("The two planes do not have the same geometry".into());
    }
    if left.samples.is_empty() {
        return Err("The plane has no pixels to compare".into());
    }
    let mut sum = 0.0f64;
    for (a, b) in left.samples.iter().zip(right.samples.iter()) {
        let difference = *a as f64 - *b as f64;
        sum += difference * difference;
    }
    let root = (sum / left.samples.len() as f64).sqrt();
    if root <= 0.0 {
        return Ok(f64::INFINITY);
    }
    Ok(20.0 * (PEAK as f64 / root).log10())
}

/// Measures how far one plane sits from another.
pub fn compare(left: &Plane, right: &Plane) -> Result<Fidelity, String> {
    if left.width != right.width || left.height != right.height {
        return Err("The two planes do not have the same geometry".into());
    }
    if left.samples.is_empty() {
        return Err("The plane has no pixels to compare".into());
    }
    let mut sum = 0.0f64;
    let mut largest = 0u16;
    let mut changed = 0usize;
    for (a, b) in left.samples.iter().zip(right.samples.iter()) {
        let difference = (*a as f64 - *b as f64).abs();
        sum += difference;
        if difference > largest as f64 {
            largest = difference as u16;
        }
        if difference > 0.5 {
            changed += 1;
        }
    }
    let pixels = left.samples.len();
    Ok(Fidelity {
        pixels,
        psnr_db: psnr_db(left, right)?,
        max_abs_diff: largest,
        mean_abs_diff: sum / pixels as f64,
        changed_pixels: changed,
        envelope_violations: 0,
    })
}

/// The absolute difference of two planes, pixel by pixel.
pub fn diff_map(left: &Plane, right: &Plane) -> Result<Vec<u16>, String> {
    if left.width != right.width || left.height != right.height {
        return Err("The two planes do not have the same geometry".into());
    }
    Ok(left
        .samples
        .iter()
        .zip(right.samples.iter())
        .map(|(a, b)| (*a as f64 - *b as f64).abs() as u16)
        .collect())
}

/// The pixels of the result that fell outside the range the sources carry
/// around them.
///
/// The range is taken from the neighbourhood of every copy, so the check
/// is wide enough to hold a real edge and narrow enough to catch a value
/// that no source had.
pub fn envelope_violations(result: &Plane, copies: &[Plane], anchor: &Plane) -> usize {
    let mut violations = 0usize;
    for y in 0..result.height {
        for x in 0..result.width {
            let mut lowest = f64::MAX;
            let mut highest = f64::MIN;
            for frame in copies.iter().chain(std::iter::once(anchor)) {
                let mut lowest_here = f64::MAX;
                let mut highest_here = f64::MIN;
                for ny in y.saturating_sub(1)..(y + 2).min(frame.height) {
                    for nx in x.saturating_sub(1)..(x + 2).min(frame.width) {
                        let value = frame.samples[ny * frame.width + nx] as f64;
                        if value < lowest_here {
                            lowest_here = value;
                        }
                        if value > highest_here {
                            highest_here = value;
                        }
                    }
                }
                if lowest_here < lowest {
                    lowest = lowest_here;
                }
                if highest_here > highest {
                    highest = highest_here;
                }
            }
            let value = result.samples[y * result.width + x] as f64;
            if value < lowest || value > highest {
                violations += 1;
            }
        }
    }
    violations
}

/// The noise floor of a plane, in samples.
///
/// The floor is read from the second difference of the plane, which the
/// picture itself barely touches, and the reading is the middle of the
/// absolute differences so that the few edges of the picture cannot
/// inflate it.
pub fn noise_floor(plane: &Plane) -> f64 {
    let mut differences: Vec<f64> = Vec::new();
    for y in 0..plane.height {
        for x in 1..plane.width.saturating_sub(1) {
            let index = y * plane.width + x;
            let second = plane.samples[index - 1] as f64 - 2.0 * plane.samples[index] as f64
                + plane.samples[index + 1] as f64;
            differences.push(second.abs());
        }
    }
    if differences.is_empty() {
        return 0.0;
    }
    let middle = differences.len() / 2;
    differences.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let median_deviation = if differences.len() % 2 == 1 {
        differences[middle]
    } else {
        0.5 * (differences[middle - 1] + differences[middle])
    };
    median_deviation / (0.6745 * 2.4494897)
}

/// The column of the strongest vertical edge of a plane.
pub fn strongest_edge_column(plane: &Plane) -> usize {
    let mut best = 1usize;
    let mut best_step = 0.0f64;
    for x in 1..plane.width {
        let step = (column_profile(plane, x) - column_profile(plane, x - 1)).abs();
        if step > best_step {
            best_step = step;
            best = x;
        }
    }
    best
}

/// The mean of a column of a plane.
fn column_profile(plane: &Plane, x: usize) -> f64 {
    if plane.height == 0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for y in 0..plane.height {
        sum += plane.samples[y * plane.width + x] as f64;
    }
    sum / plane.height as f64
}

/// The mean of a plane over a range of columns.
fn profile_mean(plane: &Plane, start: usize, end: usize) -> f64 {
    let end = end.min(plane.width);
    if end <= start || plane.height == 0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for x in start..end {
        sum += column_profile(plane, x);
    }
    sum / (end - start) as f64
}

/// The sharpness of the vertical edge that sits between two columns.
///
/// The contrast of the edge is read from the mean of the columns on each
/// side of it. Those columns stand clear of the transition, so a step
/// that lies between two columns is still read whole. The rise is the
/// distance the mean takes to climb from a tenth to nine tenths of that
/// contrast. The sharpness is the contrast over the noise floor of the
/// plane, because an edge that is lost in noise is not sharp.
pub fn edge_sharpness_at(plane: &Plane, column: usize) -> EdgeSharpness {
    let width = plane.width;
    if width < 6 {
        return EdgeSharpness {
            column: 0,
            rise: 1.0,
            contrast: 0.0,
            noise: 0.0,
            sharpness: 0.0,
        };
    }
    let column = column.clamp(3, width - 3);
    let left = profile_mean(plane, column.saturating_sub(8), column.saturating_sub(3));
    let right = profile_mean(plane, column + 3, (column + 8).min(width));
    let contrast = (right - left).abs();

    let mut rise = 1.0f64;
    if contrast > 0.0 {
        let direction = if right >= left { 1.0 } else { -1.0 };
        let low_target = left + direction * contrast * 0.1;
        let high_target = left + direction * contrast * 0.9;
        let mut crossing_low = None;
        let mut crossing_high = None;
        let first = column.saturating_sub(8);
        let last = (column + 8).min(width).saturating_sub(1);
        for x in first..last {
            let here = column_profile(plane, x);
            let next = column_profile(plane, x + 1);
            if here == next {
                continue;
            }
            if crossing_low.is_none() && (here - low_target) * (next - low_target) <= 0.0 {
                crossing_low = Some(x as f64 + (low_target - here) / (next - here));
            }
            if crossing_high.is_none() && (here - high_target) * (next - high_target) <= 0.0 {
                crossing_high = Some(x as f64 + (high_target - here) / (next - here));
            }
            if crossing_low.is_some() && crossing_high.is_some() {
                break;
            }
        }
        if let (Some(low), Some(high)) = (crossing_low, crossing_high) {
            rise = (high - low).abs().max(1e-6);
        }
    }

    let noise = noise_floor(plane);
    EdgeSharpness {
        column,
        rise,
        contrast,
        noise,
        sharpness: if noise > 0.0 {
            contrast / noise
        } else {
            f64::INFINITY
        },
    }
}
