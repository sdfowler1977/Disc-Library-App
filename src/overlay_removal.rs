//! Detection and removal of the overlays a broadcast or a capture lays over
//! the picture: the station bug parked in a corner, the ticker scrolling
//! along an edge, and the head-up display elements that stay put while the
//! content behind them moves.
//!
//! The engine works on 8-bit luma pictures and is pure arithmetic over them.
//! Detection runs three passes over the frame sequence:
//!
//! - a quiet-region pass that measures the temporal standard deviation of
//!   every pixel and flags the pixels that stay put while their neighbours
//!   move. That catches opaque bugs and HUD elements, and it catches
//!   semi-transparent ones too, because a layer of opacity `a` over moving
//!   content only lets `(1 - a)` of the background variance through: the
//!   opacity is read straight off that attenuation.
//! - a ticker pass that scores every row and column of the picture by its
//!   mean frame-to-frame change and claims the active bands anchored to an
//!   edge, which is what a scrolling crawl looks like.
//! - an intermittent pass for overlays that only appear in some frames: the
//!   densest value cluster of each pixel is taken as the background, and the
//!   frames that sit far from it are the frames the overlay covers.
//!
//! Reconstruction then rebuilds every covered pixel, frame by frame:
//!
//! - when the overlay is absent in other frames, the pixel is rebuilt from
//!   those clean frames, weighted towards the frame being reconstructed;
//! - when the layer is semi-transparent and always on, its contribution is
//!   unmixed out of the observed value with the opacity the quiet-region
//!   pass measured;
//! - what is left is refilled by an edge-aware diffusion that grows inwards
//!   from the pixels around the hole, so the fill stops at strong edges
//!   instead of smearing across them.
//!
//! Every loop runs in a fixed order, every weight is a plain function of the
//! samples, and no clock, thread order or address can change a result: the
//! same input frames and settings always produce the same output bytes. The
//! module launches no external program and holds no unsafe code; it depends
//! on the standard library alone so the file also compiles on its own.

/// The crate-wide result alias, repeated here so this file also compiles as
/// a standalone unit.
type R<T> = Result<T, String>;

/// The marker a pixel carries when no overlay region claims it.
pub const NO_REGION: u32 = u32::MAX;

/// Maximum accepted mask-closing radius in pixels.
pub const MAX_DILATE_RADIUS: usize = 64;
/// Maximum accepted surrounding-ring width in pixels.
pub const MAX_RING_MARGIN: usize = 64;
/// Maximum accepted edge-aware diffusion neighborhood radius in pixels.
pub const MAX_INPAINT_RADIUS: usize = 32;
/// Maximum accepted diffusion sweeps per reconstructed frame.
pub const MAX_INPAINT_ITERATIONS: usize = 256;

/// Caller-supplied deterministic range-parallel executor so this module
/// remains standalone while production callers schedule pixel/frame chunks
/// across the bounded multicore CPU pool.
pub trait ParallelExec: Sync {
    /// Partition `0..total` into contiguous deterministic ranges (each at
    /// least `min_chunk` items when possible), run `f(start, end)` across
    /// workers, and return results in ascending range order.
    fn map_ranges<T, F>(&self, total: usize, min_chunk: usize, f: F) -> Vec<T>
    where
        T: Send,
        F: Fn(usize, usize) -> T + Sync;
}

/// Deterministic serial fallback executor used by single-call library APIs.
pub struct SerialExec;

impl ParallelExec for SerialExec {
    fn map_ranges<T, F>(&self, total: usize, _min_chunk: usize, f: F) -> Vec<T>
    where
        T: Send,
        F: Fn(usize, usize) -> T + Sync,
    {
        if total == 0 {
            Vec::new()
        } else {
            vec![f(0, total)]
        }
    }
}

/// Fallible zero/fill allocation so OOM returns a truthful error instead of
/// aborting the process.
fn try_vec_filled<T: Clone>(len: usize, value: T, label: &str) -> R<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| format!("overlay_removal: memory allocation failed for {label} ({len} items)"))?;
    out.resize(len, value);
    Ok(out)
}

/// Fallible empty capacity reservation.
fn try_vec_capacity<T>(cap: usize, label: &str) -> R<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(cap)
        .map_err(|_| format!("overlay_removal: memory allocation failed for {label} ({cap} items)"))?;
    Ok(out)
}

/// Integer BT.601 luma of one packed RGB24 triple.
#[inline]
fn rgb_pixel_luma(rgb: &[u8], pixel_index: usize) -> u8 {
    let i = pixel_index * 3;
    let y = (77 * u32::from(rgb[i]) + 150 * u32::from(rgb[i + 1]) + 29 * u32::from(rgb[i + 2]) + 128)
        >> 8;
    y.min(255) as u8
}

/// Borrowed sequence of single-channel luma samples across frames, either from
/// explicit `LumaFrame` planes or read directly on the fly from packed RGB24
/// frames without duplicating a full luma clip in memory.
#[derive(Clone, Copy)]
enum FrameSource<'a> {
    Luma(&'a [LumaFrame]),
    Rgb {
        frames: &'a [Vec<u8>],
        width: usize,
        height: usize,
    },
}

impl<'a> FrameSource<'a> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Luma(frames) => frames.len(),
            Self::Rgb { frames, .. } => frames.len(),
        }
    }

    #[inline]
    fn dims(&self) -> (usize, usize) {
        match self {
            Self::Luma(frames) => (frames[0].width, frames[0].height),
            Self::Rgb { width, height, .. } => (*width, *height),
        }
    }

    #[inline]
    fn luma_at(&self, frame_idx: usize, pixel_idx: usize) -> u8 {
        match self {
            Self::Luma(frames) => frames[frame_idx].samples[pixel_idx],
            Self::Rgb { frames, .. } => rgb_pixel_luma(&frames[frame_idx], pixel_idx),
        }
    }
}

/// A decoded picture reduced to its 8-bit luma plane. The detection runs on
/// luma alone; a caller that carries chroma runs the same mask and the same
/// reconstruction over each plane it holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LumaFrame {
    /// The width in pixels.
    pub width: usize,
    /// The height in pixels.
    pub height: usize,
    /// The luma samples, `width * height` of them in raster order.
    pub samples: Vec<u8>,
}

impl LumaFrame {
    /// A frame of the given geometry with every sample zeroed.
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            samples: vec![0; width.saturating_mul(height)],
        }
    }

    /// A frame of the given geometry filled with one uniform level.
    pub fn solid(width: usize, height: usize, level: u8) -> Self {
        Self {
            width,
            height,
            samples: vec![level; width.saturating_mul(height)],
        }
    }

    /// The sample at `(x, y)`. Out-of-range reads answer zero.
    pub fn sample(&self, x: usize, y: usize) -> u8 {
        if x < self.width && y < self.height {
            self.samples[y * self.width + x]
        } else {
            0
        }
    }

    /// The geometry check every pass runs before it touches the samples.
    pub fn validate(&self) -> R<()> {
        if self.width == 0 || self.height == 0 {
            return Err(format!(
                "overlay_removal: a frame must carry at least one pixel, got {}x{}",
                self.width, self.height
            ));
        }
        let need = self.width.saturating_mul(self.height);
        if self.samples.len() != need {
            return Err(format!(
                "overlay_removal: the luma plane carries {} samples, the {}x{} geometry needs {}",
                self.samples.len(),
                self.width,
                self.height,
                need
            ));
        }
        Ok(())
    }
}

/// What kind of overlay a region carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionKind {
    /// No overlay.
    None,
    /// A station bug or logo parked against a corner.
    Bug,
    /// A ticker or crawl anchored to an edge of the picture.
    Ticker,
    /// A head-up display element that sits anywhere else.
    Hud,
}

/// An inclusive pixel rectangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    /// The leftmost column.
    pub x0: usize,
    /// The topmost row.
    pub y0: usize,
    /// The rightmost column.
    pub x1: usize,
    /// The bottommost row.
    pub y1: usize,
}

/// One overlay region the detection found.
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    /// What kind of overlay the region carries.
    pub kind: RegionKind,
    /// The smallest rectangle holding every pixel of the region.
    pub bounds: Bounds,
    /// The estimated opacity of the layer, 1 to 255. A fully opaque layer
    /// answers 255; a semi-transparent one answers its measured share.
    pub opacity: u8,
    /// The number of pixels the region claims.
    pub pixel_count: usize,
    /// The mean temporal standard deviation over the region, in luma levels.
    pub mean_change: f32,
    /// The mean temporal standard deviation over the ring of pixels that
    /// surrounds the region, the background measurement the opacity is read
    /// against.
    pub ring_change: f32,
}

/// The overlay map of a whole clip: which pixels belong to which region, and
/// in which frames each pixel is covered.
#[derive(Clone, Debug, PartialEq)]
pub struct OverlayClip {
    /// The width in pixels.
    pub width: usize,
    /// The height in pixels.
    pub height: usize,
    /// Every region the detection found, in claim order.
    pub regions: Vec<Region>,
    /// Per pixel, the index of the region that claims it, or `NO_REGION`.
    pub region_of_pixel: Vec<u32>,
    /// Per frame and per pixel, whether an overlay covers that pixel in that
    /// frame.
    pub present_in_frame: Vec<Vec<bool>>,
}

impl OverlayClip {
    /// The region that claims `(x, y)`, if any.
    pub fn region_of(&self, x: usize, y: usize) -> Option<&Region> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let id = self.region_of_pixel[y * self.width + x];
        if id == NO_REGION {
            None
        } else {
            self.regions.get(id as usize)
        }
    }

    /// Whether an overlay covers `(x, y)` in the given frame.
    pub fn is_overlay(&self, frame: usize, x: usize, y: usize) -> bool {
        if x >= self.width || y >= self.height || frame >= self.present_in_frame.len() {
            return false;
        }
        self.present_in_frame[frame][y * self.width + x]
    }

    /// The geometry check `reconstruct` runs before it touches the planes.
    pub fn validate(&self, frames: &[LumaFrame]) -> R<()> {
        let first = frames
            .first()
            .ok_or_else(|| "overlay_removal: the clip carries no frames".to_string())?;
        if self.width != first.width || self.height != first.height {
            return Err(format!(
                "overlay_removal: the overlay map is {}x{} but the frames are {}x{}",
                self.width, self.height, first.width, first.height
            ));
        }
        if self.present_in_frame.len() != frames.len() {
            return Err(format!(
                "overlay_removal: the overlay map carries {} presence planes but the clip has {} frames",
                self.present_in_frame.len(),
                frames.len()
            ));
        }
        let need = self.width.saturating_mul(self.height);
        for plane in &self.present_in_frame {
            if plane.len() != need {
                return Err(format!(
                    "overlay_removal: a presence plane carries {} pixels, the geometry needs {}",
                    plane.len(),
                    need
                ));
            }
        }
        for id in &self.region_of_pixel {
            if *id != NO_REGION && (*id as usize) >= self.regions.len() {
                return Err(format!(
                    "overlay_removal: a pixel points at region {} but only {} regions exist",
                    id,
                    self.regions.len()
                ));
            }
        }
        Ok(())
    }
}

/// The knobs of the detection and the reconstruction. Every value is a plain
/// physical quantity: a spread in luma levels, a pixel count, a fraction of
/// the picture, or a number of passes.
#[derive(Clone, Debug)]
pub struct Settings {
    /// A pixel whose temporal standard deviation sits at or below this many
    /// luma levels is a quiet-region candidate.
    pub change_threshold: f64,
    /// A pixel is a candidate when its temporal standard deviation stays at
    /// or below this fraction of the clip-wide median, and a region is
    /// accepted only when its mean stays at or below this fraction of its
    /// ring's mean. The same knob sets the floor of the detectable opacity:
    /// a layer thinner than `1 - relative_change` lets too little variance
    /// through to be told apart from noise.
    pub relative_change: f64,
    /// A ring whose mean temporal standard deviation sits below this many
    /// luma levels is a locally stationary scene; a quiet region against it
    /// cannot be told from the background and is refused.
    pub ring_noise_floor: f64,
    /// The smallest area, in pixels, a quiet-region component must carry to
    /// become a region.
    pub min_region_area: usize,
    /// The largest fraction of the picture a quiet region may cover and
    /// still read as an overlay: a component that covers more than this is
    /// the stationary scene itself, not a layer laid over it.
    pub max_region_fraction: f64,
    /// The radius, in pixels, the candidate mask is closed through before
    /// its components are read: gaps of at most twice this radius inside an
    /// overlay are bridged.
    pub dilate_radius: usize,
    /// The width, in pixels, of the ring measured around every region.
    pub ring_margin: usize,
    /// The fraction of the picture width and height a corner box may span
    /// and still call a region a bug.
    pub corner_margin_fraction: f64,
    /// The mean frame-to-frame change, in luma levels, a row or a column
    /// must carry to count as ticker activity.
    pub ticker_activity: f64,
    /// The smallest number of rows or columns an edge-anchored band must
    /// carry to become a ticker.
    pub ticker_min_rows: usize,
    /// The largest fraction of the picture an edge band may span and still
    /// be read as a ticker rather than as a busy picture.
    pub ticker_max_height_fraction: f64,
    /// How far, in luma levels, a frame's sample must sit from the densest
    /// cluster of the pixel's values to count as an overlay frame.
    pub intermittent_shift: f64,
    /// The half-width, in luma levels, of the window the densest value
    /// cluster of a pixel is read through.
    pub intermittent_band: f64,
    /// The smallest number of overlay frames an intermittent overlay must
    /// carry to be read as one; a region also needs at least two clean
    /// frames behind it to be rebuilt from.
    pub intermittent_min_frames: usize,
    /// The half-life, in frames, of the weight the temporal reconstruction
    /// gives a clean sample: a sample one half-life away carries half the
    /// weight of a sample from the frame being rebuilt.
    pub temporal_half_life: f64,
    /// The radius, in pixels, the diffusion reads around every pixel it
    /// refills.
    pub inpaint_radius: usize,
    /// The largest number of diffusion sweeps one frame carries.
    pub inpaint_iterations: usize,
    /// The gradient, in luma levels per pixel, at which the diffusion
    /// conductance halves: stronger edges stop the fill instead of smearing
    /// across them.
    pub inpaint_conductance: f64,
    /// The largest per-pixel change, in luma levels, a diffusion sweep may
    /// carry before the frame is called converged.
    pub inpaint_epsilon: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            change_threshold: 4.0,
            relative_change: 0.8,
            ring_noise_floor: 2.0,
            min_region_area: 48,
            max_region_fraction: 0.5,
            dilate_radius: 2,
            ring_margin: 4,
            corner_margin_fraction: 0.25,
            ticker_activity: 16.0,
            ticker_min_rows: 3,
            ticker_max_height_fraction: 0.25,
            intermittent_shift: 12.0,
            intermittent_band: 3.0,
            intermittent_min_frames: 2,
            temporal_half_life: 4.0,
            inpaint_radius: 6,
            inpaint_iterations: 24,
            inpaint_conductance: 24.0,
            inpaint_epsilon: 0.25,
        }
    }
}

impl Settings {
    /// The settings tuned for captured screens: sharp edges, quiet scenes,
    /// and a tight diffusion around each hole. They are the defaults.
    pub fn screen_capture() -> Self {
        Self::default()
    }

    /// The settings tuned for tape restorations, where head noise and
    /// dropouts lift the temporal spread of the whole picture: the change
    /// gates rise, the diffusion widens and runs longer, and the temporal
    /// memory stretches so a burned-in ghost is read over more frames.
    pub fn tape_restoration() -> Self {
        Self {
            change_threshold: 8.0,
            ring_noise_floor: 4.0,
            min_region_area: 96,
            intermittent_shift: 18.0,
            temporal_half_life: 8.0,
            inpaint_radius: 10,
            inpaint_iterations: 48,
            inpaint_conductance: 12.0,
            ..Self::default()
        }
    }

    /// The range check every entry point runs before it reads a frame.
    pub fn validate(&self) -> R<()> {
        let refuse = |field: &str, bad: bool| -> R<()> {
            if bad {
                Err(format!("overlay_removal: the setting {field} is out of range"))
            } else {
                Ok(())
            }
        };
        refuse("change_threshold", !(self.change_threshold.is_finite() && self.change_threshold >= 0.0))?;
        refuse("relative_change", !(self.relative_change.is_finite() && self.relative_change > 0.0 && self.relative_change <= 1.0))?;
        refuse("ring_noise_floor", !(self.ring_noise_floor.is_finite() && self.ring_noise_floor >= 0.0))?;
        refuse("min_region_area", self.min_region_area < 1)?;
        refuse("max_region_fraction", !(self.max_region_fraction.is_finite() && self.max_region_fraction > 0.0 && self.max_region_fraction <= 1.0))?;
        refuse("dilate_radius", self.dilate_radius > MAX_DILATE_RADIUS)?;
        refuse("ring_margin", self.ring_margin < 1 || self.ring_margin > MAX_RING_MARGIN)?;
        refuse("corner_margin_fraction", !(self.corner_margin_fraction.is_finite() && self.corner_margin_fraction > 0.0 && self.corner_margin_fraction < 1.0))?;
        refuse("ticker_activity", !(self.ticker_activity.is_finite() && self.ticker_activity >= 0.0))?;
        refuse("ticker_min_rows", self.ticker_min_rows < 1)?;
        refuse("ticker_max_height_fraction", !(self.ticker_max_height_fraction.is_finite() && self.ticker_max_height_fraction > 0.0 && self.ticker_max_height_fraction <= 1.0))?;
        refuse("intermittent_shift", !(self.intermittent_shift.is_finite() && self.intermittent_shift >= 1.0))?;
        refuse("intermittent_band", !(self.intermittent_band.is_finite() && self.intermittent_band >= 0.5))?;
        refuse("intermittent_min_frames", self.intermittent_min_frames < 2)?;
        refuse("temporal_half_life", !(self.temporal_half_life.is_finite() && self.temporal_half_life > 0.0))?;
        refuse("inpaint_radius", self.inpaint_radius < 1 || self.inpaint_radius > MAX_INPAINT_RADIUS)?;
        refuse("inpaint_iterations", self.inpaint_iterations < 1 || self.inpaint_iterations > MAX_INPAINT_ITERATIONS)?;
        refuse("inpaint_conductance", !(self.inpaint_conductance.is_finite() && self.inpaint_conductance > 0.0))?;
        refuse("inpaint_epsilon", !(self.inpaint_epsilon.is_finite() && self.inpaint_epsilon > 0.0))?;
        Ok(())
    }
}

/// The per-pixel temporal statistics the quiet-region pass reads: the mean
/// level and the population standard deviation of every pixel across the
/// whole clip.
struct TemporalStats {
    mean: Vec<f64>,
    std: Vec<f64>,
}

fn temporal_stats_source(source: FrameSource<'_>, exec: &impl ParallelExec) -> R<TemporalStats> {
    let (width, height) = source.dims();
    let count = width.saturating_mul(height);
    let frames_total = source.len();
    let inv_n = 1.0 / frames_total.max(1) as f64;
    let chunks = exec.map_ranges(count, 4096, |start, end| -> R<(Vec<f64>, Vec<f64>)> {
        let len = end - start;
        let mut mean = try_vec_filled(len, 0.0f64, "temporal mean")?;
        let mut m2 = try_vec_filled(len, 0.0f64, "temporal variance")?;
        for frame_idx in 0..frames_total {
            let n = (frame_idx + 1) as f64;
            for offset in 0..len {
                let v = source.luma_at(frame_idx, start + offset) as f64;
                let d = v - mean[offset];
                mean[offset] += d / n;
                m2[offset] += d * (v - mean[offset]);
            }
        }
        for v in &mut m2 {
            *v = (v.max(0.0) * inv_n).sqrt();
        }
        Ok((mean, m2))
    });
    let mut mean = try_vec_capacity(count, "temporal mean assembly")?;
    let mut std = try_vec_capacity(count, "temporal std assembly")?;
    for chunk in chunks {
        let (cm, cs) = chunk?;
        mean.extend_from_slice(&cm);
        std.extend_from_slice(&cs);
    }
    Ok(TemporalStats { mean, std })
}

/// A quantile `q` in `[0.0, 1.0]` of a slice, by sorting a copy.
fn quantile_of(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Persistent spatial contrast across the perimeter of `mask`: in every frame,
/// measures the upper-half mean intensity jump between inner perimeter pixels
/// and outward background pixels two steps outside `mask`, then returns the
/// lower-quartile (25th-percentile) contrast that persists across the clip.
/// Genuine static overlays maintain crisp graphic contrast across frames,
/// whereas level-set contours of smooth background surfaces do not.
fn persistent_boundary_contrast(
    source: FrameSource<'_>,
    mask: &[bool],
    candidate: &[bool],
    width: usize,
    height: usize,
) -> f64 {
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let p = y * width + x;
            if !mask[p] || !candidate[p] {
                continue;
            }
            for (dx, dy) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
                let nx1 = x as i64 + dx;
                let ny1 = y as i64 + dy;
                if nx1 < 0 || ny1 < 0 || nx1 >= width as i64 || ny1 >= height as i64 {
                    continue;
                }
                let q1 = ny1 as usize * width + nx1 as usize;
                if mask[q1] {
                    continue;
                }
                // Step one additional pixel outward when available so 1-pixel
                // codec deblocking transitions across a logo edge are straddled.
                let nx2 = x as i64 + 2 * dx;
                let ny2 = y as i64 + 2 * dy;
                let q = if nx2 >= 0
                    && ny2 >= 0
                    && nx2 < width as i64
                    && ny2 < height as i64
                    && !mask[ny2 as usize * width + nx2 as usize]
                {
                    ny2 as usize * width + nx2 as usize
                } else {
                    q1
                };
                // Step one pixel inward when available to avoid deblocked rim blur.
                let ix = x as i64 - dx;
                let iy = y as i64 - dy;
                let pin = if ix >= 0
                    && iy >= 0
                    && ix < width as i64
                    && iy < height as i64
                    && mask[iy as usize * width + ix as usize]
                    && candidate[iy as usize * width + ix as usize]
                {
                    iy as usize * width + ix as usize
                } else {
                    p
                };
                pairs.push((pin, q));
            }
        }
    }
    if pairs.is_empty() {
        return 0.0;
    }
    let frames_total = source.len();
    let mut per_frame = Vec::with_capacity(frames_total);
    let mut diffs = Vec::with_capacity(pairs.len());
    for frame_idx in 0..frames_total {
        diffs.clear();
        for &(pin, q) in &pairs {
            diffs.push((source.luma_at(frame_idx, pin) as f64 - source.luma_at(frame_idx, q) as f64).abs());
        }
        diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let half = diffs.len() / 2;
        per_frame.push(mean_of(diffs[half..].iter().copied()));
    }
    quantile_of(&per_frame, 0.25)
}

/// Checks whether a localized overlay bounding box sits inside a genuinely
/// localized graphic footprint rather than spanning a full-width or full-height
/// background slab or wispy compression-block crack.
fn is_localized_overlay_shape(
    pixel_count: usize,
    bounds: &Bounds,
    width: usize,
    height: usize,
    max_region_fraction: f64,
) -> bool {
    let total = width.saturating_mul(height);
    if total == 0 || (pixel_count as f64) > max_region_fraction * (total as f64) {
        return false;
    }
    let bw = bounds.x1.saturating_sub(bounds.x0) + 1;
    let bh = bounds.y1.saturating_sub(bounds.y0) + 1;
    let box_area = bw.saturating_mul(bh).max(1);
    if width >= 16 && height >= 16 {
        // Reject full-width / near-full-width or near-full-height quiet background bands.
        if bw * 4 > width * 3 || bh * 4 > height * 3 {
            return false;
        }
        let max_box_frac = max_region_fraction.min(0.25);
        if (box_area as f64) > max_box_frac * (total as f64) {
            return false;
        }
    }
    let solidity = pixel_count as f64 / box_area as f64;
    solidity >= 0.20
}
/// The median of a slice, by sorting a copy.
fn median_of(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) * 0.5
    }
}

/// The densest window of `band` levels inside the sorted values of one
/// pixel: the background the intermittent pass reads the outliers against.
/// The answer is the mean of the values inside the densest window and the
/// number of values it carries. Ties go to the lower window.
fn densest_cluster(values: &mut Vec<u8>, band: f64) -> (f64, usize) {
    values.sort_unstable();
    let n = values.len();
    if n == 0 {
        return (0.0, 0);
    }
    let band = band as usize;
    let mut best_mean = values[0] as f64;
    let mut best_count = 1usize;
    let mut window: Vec<u8> = Vec::new();
    let mut head = 0usize;
    for tail in 0..n {
        window.push(values[tail]);
        while values[tail] as usize - values[head] as usize > 2 * band {
            window.remove(0);
            head += 1;
        }
        if window.len() > best_count {
            best_count = window.len();
            best_mean = window.iter().map(|v| *v as f64).sum::<f64>() / window.len() as f64;
        }
    }
    (best_mean, best_count)
}

/// Grows every set pixel of the mask through a square of the given radius.
fn dilate(mask: &[bool], width: usize, height: usize, radius: usize) -> Vec<bool> {
    let mut out = mask.to_vec();
    if radius == 0 {
        return out;
    }
    let r = radius as i64;
    for y in 0..height {
        for x in 0..width {
            if !mask[y * width + x] {
                continue;
            }
            for dy in -r..=r {
                for dx in -r..=r {
                    let nx = x as i64 + dx;
                    let ny = y as i64 + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < width && (ny as usize) < height {
                        out[ny as usize * width + nx as usize] = true;
                    }
                }
            }
        }
    }
    out
}

/// Shrinks every set pixel of the mask out through a square of the given
/// radius. A pixel survives only when its whole square stays set; the edge
/// of the picture counts as set, so a region against an edge of the picture
/// is not eroded inward.
fn erode(mask: &[bool], width: usize, height: usize, radius: usize) -> Vec<bool> {
    let mut out = mask.to_vec();
    if radius == 0 {
        return out;
    }
    let r = radius as i64;
    for y in 0..height {
        for x in 0..width {
            if !mask[y * width + x] {
                continue;
            }
            let mut keeps = true;
            'outer: for dy in -r..=r {
                for dx in -r..=r {
                    let nx = x as i64 + dx;
                    let ny = y as i64 + dy;
                    if nx < 0 || ny < 0 || (nx as usize) >= width || (ny as usize) >= height {
                        continue;
                    }
                    if !mask[ny as usize * width + nx as usize] {
                        keeps = false;
                        break 'outer;
                    }
                }
            }
            if !keeps {
                out[y * width + x] = false;
            }
        }
    }
    out
}

/// Closes the mask: grows it through the radius and shrinks it back, which
/// bridges gaps of at most twice the radius inside an overlay while leaving
/// the outer shape alone.
fn close(mask: &[bool], width: usize, height: usize, radius: usize) -> Vec<bool> {
    let grown = dilate(mask, width, height, radius);
    erode(&grown, width, height, radius)
}

/// Opens the mask: shrinks it through the radius and grows it back, which
/// deletes isolated pixels and the thin bridges they form while leaving solid
/// regions of their outer shape alone. Opening is anti-extensive, so it can
/// only ever drop candidate pixels, never add one.
fn open(mask: &[bool], width: usize, height: usize, radius: usize) -> Vec<bool> {
    let shrunk = erode(mask, width, height, radius);
    dilate(&shrunk, width, height, radius)
}

/// The 4-connected components of the mask, each as the sorted list of its
/// pixel indices, in the order the scan finds them.
fn components(mask: &[bool], width: usize, height: usize) -> Vec<Vec<usize>> {
    let count = width.saturating_mul(height);
    let mut seen = vec![false; count];
    let mut out = Vec::new();
    for seed in 0..count {
        if !mask[seed] || seen[seed] {
            continue;
        }
        let mut stack = vec![seed];
        let mut pixels = Vec::new();
        seen[seed] = true;
        while let Some(p) = stack.pop() {
            pixels.push(p);
            let x = (p % width) as i64;
            let y = (p / width) as i64;
            for (dx, dy) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
                let nx = x + dx;
                let ny = y + dy;
                if nx < 0 || ny < 0 || (nx as usize) >= width || (ny as usize) >= height {
                    continue;
                }
                let q = ny as usize * width + nx as usize;
                if mask[q] && !seen[q] {
                    seen[q] = true;
                    stack.push(q);
                }
            }
        }
        pixels.sort_unstable();
        out.push(pixels);
    }
    out
}

/// The inclusive pixel rectangle holding a set of pixel indices.
fn bounds_of(pixels: &[usize], width: usize) -> Bounds {
    let mut x0 = usize::MAX;
    let mut y0 = usize::MAX;
    let mut x1 = 0usize;
    let mut y1 = 0usize;
    for p in pixels {
        let x = p % width;
        let y = p / width;
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    Bounds { x0, y0, x1, y1 }
}

/// The mean of the values, or zero when there are none.
fn mean_of(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for value in values {
        sum += value;
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        sum / count as f64
    }
}

/// The opacity a variance attenuation reads: a region whose temporal spread
/// is `inner` against a ring whose spread is `outer` carries a layer of
/// `1 - inner / outer`. The answer is held inside the unit interval, and a
/// ring below the floor answers the opaque end.
fn opacity_from_spreads(inner: f64, outer: f64, floor: f64) -> f64 {
    if outer < floor {
        return 1.0;
    }
    (1.0 - inner / outer).clamp(0.0, 1.0)
}

/// The kind a region earns from where it sits: a compact region inside a
/// corner box of the picture is a bug, anything else is a head-up display
/// element.
fn classify_kind(bounds: &Bounds, width: usize, height: usize, settings: &Settings) -> RegionKind {
    let margin_x = settings.corner_margin_fraction * width as f64;
    let margin_y = settings.corner_margin_fraction * height as f64;
    let near_left = (bounds.x0 as f64) <= margin_x;
    let near_right = (bounds.x1 as f64 + 1.0) >= width as f64 - margin_x;
    let near_top = (bounds.y0 as f64) <= margin_y;
    let near_bottom = (bounds.y1 as f64 + 1.0) >= height as f64 - margin_y;
    if (near_left && near_top)
        || (near_right && near_top)
        || (near_left && near_bottom)
        || (near_right && near_bottom)
    {
        RegionKind::Bug
    } else {
        RegionKind::Hud
    }
}

/// The frame-sequence checks every entry point runs before it reads a
/// sample: the clip is not empty, it carries at least `minimum` frames, and
/// every frame agrees on one geometry.
fn check_frames(frames: &[LumaFrame], minimum: usize, what: &str) -> R<(usize, usize)> {
    if frames.is_empty() {
        return Err("overlay_removal: the clip carries no frames".to_string());
    }
    if frames.len() < minimum {
        return Err(format!(
            "overlay_removal: {what} needs at least {minimum} frames, got {}",
            frames.len()
        ));
    }
    let (width, height) = (frames[0].width, frames[0].height);
    for frame in frames {
        frame.validate()?;
        if frame.width != width || frame.height != height {
            return Err(format!(
                "overlay_removal: the frames disagree on geometry: {}x{} against {}x{}",
                frame.width, frame.height, width, height
            ));
        }
    }
    Ok((width, height))
}

/// Gives every pixel of `pixels` to the region `id` and marks the region as
/// covering it in every frame. Pixels an earlier region already claimed are
/// left alone. The answer is the number of pixels the region took.
fn claim_pixels(
    region_of_pixel: &mut [u32],
    present_in_frame: &mut [Vec<bool>],
    pixels: &[usize],
    id: u32,
) -> usize {
    let mut claimed = 0usize;
    for p in pixels {
        if region_of_pixel[*p] != NO_REGION {
            continue;
        }
        region_of_pixel[*p] = id;
        for plane in present_in_frame.iter_mut() {
            plane[*p] = true;
        }
        claimed += 1;
    }
    claimed
}

/// The opacity byte a measured opacity answers: rounded to the nearest step
/// of 1 over 255 and held inside the range the report publishes.
fn opacity_to_byte(alpha: f64) -> u8 {
    (alpha * 255.0).round().clamp(1.0, 255.0) as u8
}

/// The edge-anchored band of an activity profile: the run of active entries
/// that touches the edge and stays inside the largest fraction the settings
/// allow. For rows the edge is the bottom when `from_bottom` is set, the top
/// otherwise; for columns it is the right edge or the left edge. The answer
/// is the first and last index of the band, or nothing when the edge is
/// quiet or the band is thinner than the settings require.
fn edge_band(
    activity: &[f64],
    span: usize,
    settings: &Settings,
    from_bottom: bool,
) -> Option<(usize, usize)> {
    if span == 0 {
        return None;
    }
    let active = |index: usize| activity[index] >= settings.ticker_activity;
    let cap = ((settings.ticker_max_height_fraction * span as f64) as usize).max(1);
    let edge = if from_bottom { span - 1 } else { 0 };
    if !active(edge) {
        return None;
    }
    let step: i64 = if from_bottom { -1 } else { 1 };
    let mut far = edge;
    while (far as i64 + step) >= 0 && (far as i64 + step) < span as i64 {
        let next = (far as i64 + step) as usize;
        if !active(next) {
            break;
        }
        if (next.abs_diff(edge)) + 1 > cap {
            break;
        }
        far = next;
    }
    let (first, last) = if from_bottom {
        (far, edge)
    } else {
        (edge, far)
    };
    if last - first + 1 < settings.ticker_min_rows {
        return None;
    }
    Some((first, last))
}

/// Detects the overlays a clip carries. The three passes run in a fixed
/// order - quiet regions first, then ticker bands, then intermittent
/// overlays - and an earlier pass keeps the pixels it claimed, so a pixel
/// always belongs to the first region that covered it.
pub fn detect(frames: &[LumaFrame], settings: &Settings) -> R<OverlayClip> {
    detect_with_exec(frames, settings, &SerialExec)
}

/// Detects the overlays a luma clip carries using a caller-supplied bounded
/// multicore executor.
pub fn detect_with_exec(
    frames: &[LumaFrame],
    settings: &Settings,
    exec: &impl ParallelExec,
) -> R<OverlayClip> {
    settings.validate()?;
    let _ = check_frames(frames, 2, "the overlay detection")?;
    detect_source(FrameSource::Luma(frames), settings, exec)
}

/// Detects the overlays a packed RGB24 clip carries directly without
/// duplicating a full luma plane per frame, using a caller-supplied bounded
/// multicore executor.
pub fn detect_rgb_with_exec(
    rgb_frames: &[Vec<u8>],
    width: usize,
    height: usize,
    settings: &Settings,
    exec: &impl ParallelExec,
) -> R<OverlayClip> {
    settings.validate()?;
    if rgb_frames.len() < 2 {
        return Err(format!(
            "overlay_removal: the overlay detection needs at least 2 frames, got {}",
            rgb_frames.len()
        ));
    }
    if width == 0 || height == 0 {
        return Err(format!(
            "overlay_removal: a frame must carry at least one pixel, got {}x{}",
            width, height
        ));
    }
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| "overlay_removal: frame dimensions overflow".to_string())?;
    for frame in rgb_frames {
        if frame.len() != expected {
            return Err(format!(
                "overlay_removal: an RGB24 frame carries {} bytes, the {}x{} geometry needs {}",
                frame.len(),
                width,
                height,
                expected
            ));
        }
    }
    detect_source(
        FrameSource::Rgb {
            frames: rgb_frames,
            width,
            height,
        },
        settings,
        exec,
    )
}

fn detect_source(
    source: FrameSource<'_>,
    settings: &Settings,
    exec: &impl ParallelExec,
) -> R<OverlayClip> {
    let (width, height) = source.dims();
    let count = width
        .checked_mul(height)
        .ok_or_else(|| "overlay_removal: frame dimensions overflow".to_string())?;
    let frames_total = source.len();
    let stats = temporal_stats_source(source, exec)?;

    let mut regions: Vec<Region> = Vec::new();
    let mut region_of_pixel = try_vec_filled(count, NO_REGION, "region map")?;
    let mut present_in_frame = try_vec_capacity(frames_total, "presence planes")?;
    for _ in 0..frames_total {
        present_in_frame.push(try_vec_filled(count, false, "presence plane")?);
    }

    // The quiet-region pass: a pixel is a candidate when its temporal
    // spread sits at or below the absolute threshold, or (when the whole
    // scene is moving, measured at the lower quartile so stationary sky or
    // wall halves never flood the mask) at or below the relative gate.
    let _clip_median_std = median_of(&stats.std);
    let clip_q25_std = quantile_of(&stats.std, 0.25);
    let mut candidate = vec![false; count];
    for p in 0..count {
        candidate[p] = stats.std[p] <= settings.change_threshold
            || stats.std[p] <= settings.relative_change * clip_q25_std;
    }
    // Opening first strips the isolated codec-noise pixels that would
    // otherwise let a full-width letterbox bar closing-bridge into a nearby
    // compact overlay and drag the overlay out through the shape gate.
    let opened = open(&candidate, width, height, 1);
    let closed = close(&opened, width, height, settings.dilate_radius);
    for raw_pixels in components(&closed, width, height) {
        if raw_pixels.len() < settings.min_region_area {
            continue;
        }
        let raw_bounds = bounds_of(&raw_pixels, width);
        if !is_localized_overlay_shape(
            raw_pixels.len(),
            &raw_bounds,
            width,
            height,
            settings.max_region_fraction,
        ) {
            continue;
        }
        let mut mask = vec![false; count];
        for p in &raw_pixels {
            mask[*p] = true;
        }
        let ring_mask = dilate(&mask, width, height, settings.ring_margin);
        let ring: Vec<usize> = (0..count)
            .filter(|p| ring_mask[*p] && !mask[*p])
            .collect();
        let core: Vec<usize> = raw_pixels.iter().copied().filter(|p| candidate[*p]).collect();
        if core.is_empty() || ring.is_empty() {
            continue;
        }
        let region_std = mean_of(core.iter().map(|p| stats.std[*p]));
        let ring_std = mean_of(ring.iter().map(|p| stats.std[*p]));
        if ring_std < settings.ring_noise_floor {
            continue;
        }
        if region_std > settings.relative_change * ring_std {
            continue;
        }

        // Require an abrupt drop in temporal spread right across the boundary,
        // rejecting smooth aperture-problem patches and compression block islands
        // where temporal spread merely drifts across the threshold contour.
        let eroded_inner = erode(&mask, width, height, 2);
        let inner_rim_std = mean_of(
            core.iter()
                .copied()
                .filter(|&p| !eroded_inner[p])
                .map(|p| stats.std[p]),
        );
        let min_std_drop = settings.ring_noise_floor.max(3.0);
        if ring_std - inner_rim_std < min_std_drop
            || inner_rim_std > (settings.relative_change + 0.08).min(0.92) * ring_std
        {
            continue;
        }

        // Require moving content on at least two non-border sides of the
        // region (and at least half of all available non-border sides), so a
        // moving subject brushing one edge of a static background never turns
        // the static background into an overlay.
        let mut available_sides = 0usize;
        let mut active_sides = 0usize;
        for (avail, side_iter) in [
            (
                raw_bounds.x0 >= 2,
                ring.iter()
                    .copied()
                    .filter(|&p| (p % width) < raw_bounds.x0)
                    .collect::<Vec<usize>>(),
            ),
            (
                raw_bounds.x1 + 2 < width,
                ring.iter()
                    .copied()
                    .filter(|&p| (p % width) > raw_bounds.x1)
                    .collect::<Vec<usize>>(),
            ),
            (
                raw_bounds.y0 >= 2,
                ring.iter()
                    .copied()
                    .filter(|&p| (p / width) < raw_bounds.y0)
                    .collect::<Vec<usize>>(),
            ),
            (
                raw_bounds.y1 + 2 < height,
                ring.iter()
                    .copied()
                    .filter(|&p| (p / width) > raw_bounds.y1)
                    .collect::<Vec<usize>>(),
            ),
        ] {
            if avail && !side_iter.is_empty() {
                available_sides += 1;
                let side_std = mean_of(side_iter.into_iter().map(|p| stats.std[p]));
                if side_std >= settings.ring_noise_floor
                    && region_std <= settings.relative_change * side_std
                {
                    active_sides += 1;
                }
            }
        }
        if available_sides >= 2 && (active_sides < 2 || active_sides * 2 < available_sides) {
            continue;
        }

        // Require temporally persistent graphic edge contrast around the
        // boundary across the clip so flat interior sky/wall/shirt patches are
        // rejected even when surrounded by moving texture.
        let edge_contrast =
            persistent_boundary_contrast(source, &mask, &candidate, width, height);
        if edge_contrast < 10.0 {
            continue;
        }

        // Absorb at most a 2-pixel codec deblocking / chroma-subsampling halo
        // around opaque overlays where temporal spread is still strongly
        // attenuated (<= 55% of ring_std). On sharp uncompressed boundaries,
        // exterior pixels jump straight to ring_std and zero halo pixels are
        // added, keeping sharp boundaries pixel-exact.
        let mut final_mask = mask.clone();
        if region_std <= settings.change_threshold {
            let halo_cap = 0.55 * ring_std;
            for _ in 0..2 {
                let grown = dilate(&final_mask, width, height, 1);
                let mut added = false;
                for p in 0..count {
                    if grown[p] && !final_mask[p] && stats.std[p] <= halo_cap {
                        final_mask[p] = true;
                        added = true;
                    }
                }
                if !added {
                    break;
                }
            }
        }
        let pixels: Vec<usize> = (0..count).filter(|&p| final_mask[p]).collect();
        let bounds = bounds_of(&pixels, width);
        if !is_localized_overlay_shape(
            pixels.len(),
            &bounds,
            width,
            height,
            settings.max_region_fraction,
        ) {
            continue;
        }

        let alpha = opacity_from_spreads(region_std, ring_std, settings.ring_noise_floor);
        let kind = classify_kind(&bounds, width, height, settings);
        let id = regions.len() as u32;
        let claimed = claim_pixels(&mut region_of_pixel, &mut present_in_frame, &pixels, id);
        if claimed == 0 {
            continue;
        }
        regions.push(Region {
            kind,
            bounds,
            opacity: opacity_to_byte(alpha),
            pixel_count: claimed,
            mean_change: region_std as f32,
            ring_change: ring_std as f32,
        });
    }

    // The ticker pass: score every row by its mean frame-to-frame change
    // across CPU cores and claim the active bands anchored to the top and
    // bottom edges when they form a distinct edge banner with a sharp activity
    // drop inward.
    let row_chunks = exec.map_ranges(height, 16, |y0, y1| {
        let mut local = vec![0.0f64; y1 - y0];
        for pair in 1..frames_total {
            for y in y0..y1 {
                let row = y * width;
                let mut sum = 0.0f64;
                for x in 0..width {
                    let p = row + x;
                    sum += (source.luma_at(pair, p) as f64 - source.luma_at(pair - 1, p) as f64)
                        .abs();
                }
                local[y - y0] += sum;
            }
        }
        local
    });
    let mut row_acc = Vec::with_capacity(height);
    for chunk in row_chunks {
        row_acc.extend_from_slice(&chunk);
    }
    let pairs = (frames_total - 1) as f64;
    let row_activity: Vec<f64> = row_acc
        .iter()
        .map(|v| v / (width as f64 * pairs))
        .collect();

    let mut claimed_rows = vec![false; height];
    let active_rows = row_activity
        .iter()
        .filter(|v| **v >= settings.ticker_activity)
        .count();
    if active_rows <= height / 2 {
        for from_bottom in [true, false] {
            let band = match edge_band(&row_activity, height, settings, from_bottom) {
                Some(band) => band,
                None => continue,
            };
            let inward_row = if from_bottom {
                band.0.checked_sub(1)
            } else {
                (band.1 + 1 < height).then_some(band.1 + 1)
            };
            if inward_row.is_some_and(|r| row_activity[r] >= settings.ticker_activity) {
                continue;
            }
            let band_act = mean_of((band.0..=band.1).map(|y| row_activity[y]));
            let band_len = band.1 - band.0 + 1;
            let strip_act = if from_bottom {
                let start = band.0.saturating_sub(band_len);
                mean_of((start..band.0).map(|y| row_activity[y]))
            } else {
                let end = (band.1 + band_len).min(height.saturating_sub(1));
                if band.1 + 1 <= end {
                    mean_of(((band.1 + 1)..=end).map(|y| row_activity[y]))
                } else {
                    0.0
                }
            };
            if inward_row.is_some() && strip_act > 0.45 * band_act {
                continue;
            }
            for y in band.0..=band.1 {
                claimed_rows[y] = true;
            }
            let pixels: Vec<usize> = (band.0..=band.1)
                .flat_map(|y| (0..width).map(move |x| y * width + x))
                .collect();
            let id = regions.len() as u32;
            let claimed = claim_pixels(&mut region_of_pixel, &mut present_in_frame, &pixels, id);
            if claimed == 0 {
                continue;
            }
            let mean_change = mean_of(pixels.iter().map(|p| stats.std[*p]));
            let ring_change = mean_of(
                band_strip(band, width, height, true, from_bottom)
                    .iter()
                    .map(|p| stats.std[*p]),
            );
            regions.push(Region {
                kind: RegionKind::Ticker,
                bounds: Bounds { x0: 0, y0: band.0, x1: width - 1, y1: band.1 },
                opacity: 255,
                pixel_count: claimed,
                mean_change: mean_change as f32,
                ring_change: ring_change as f32,
            });
        }
    }

    // The column pass, measured over the rows the horizontal bands did not
    // claim, so a bottom ticker does not leak into every column of the
    // picture.
    let free_rows: Vec<usize> = (0..height).filter(|&y| !claimed_rows[y]).collect();
    let col_chunks = exec.map_ranges(width, 16, |x0, x1| {
        let mut local_acc = vec![0.0f64; x1 - x0];
        let mut local_cnt = vec![0usize; x1 - x0];
        for pair in 1..frames_total {
            for &y in &free_rows {
                let row = y * width;
                for x in x0..x1 {
                    let p = row + x;
                    local_acc[x - x0] += (source.luma_at(pair, p) as f64
                        - source.luma_at(pair - 1, p) as f64)
                        .abs();
                    local_cnt[x - x0] += 1;
                }
            }
        }
        (local_acc, local_cnt)
    });
    let mut col_acc_free = Vec::with_capacity(width);
    let mut col_counts = Vec::with_capacity(width);
    for (acc, cnt) in col_chunks {
        col_acc_free.extend_from_slice(&acc);
        col_counts.extend_from_slice(&cnt);
    }
    let col_activity_free: Vec<f64> = (0..width)
        .map(|x| {
            if col_counts[x] > 0 {
                col_acc_free[x] / col_counts[x] as f64
            } else {
                0.0
            }
        })
        .collect();
    let active_cols = col_activity_free
        .iter()
        .filter(|v| **v >= settings.ticker_activity)
        .count();
    if active_cols <= width / 2 {
        for from_right in [false, true] {
            let band = match edge_band(&col_activity_free, width, settings, from_right) {
                Some(band) => band,
                None => continue,
            };
            let inward_col = if from_right {
                band.0.checked_sub(1)
            } else {
                (band.1 + 1 < width).then_some(band.1 + 1)
            };
            if inward_col.is_some_and(|c| col_activity_free[c] >= settings.ticker_activity) {
                continue;
            }
            let band_act = mean_of((band.0..=band.1).map(|x| col_activity_free[x]));
            let band_len = band.1 - band.0 + 1;
            let strip_act = if from_right {
                let start = band.0.saturating_sub(band_len);
                mean_of((start..band.0).map(|x| col_activity_free[x]))
            } else {
                let end = (band.1 + band_len).min(width.saturating_sub(1));
                if band.1 + 1 <= end {
                    mean_of(((band.1 + 1)..=end).map(|x| col_activity_free[x]))
                } else {
                    0.0
                }
            };
            if inward_col.is_some() && strip_act > 0.45 * band_act {
                continue;
            }
            let pixels: Vec<usize> = (band.0..=band.1)
                .flat_map(|x| (0..height).map(move |y| y * width + x))
                .collect();
            let id = regions.len() as u32;
            let claimed = claim_pixels(&mut region_of_pixel, &mut present_in_frame, &pixels, id);
            if claimed == 0 {
                continue;
            }
            let mean_change = mean_of(pixels.iter().map(|p| stats.std[*p]));
            let ring_change = mean_of(
                band_strip(band, width, height, false, from_right)
                    .iter()
                    .map(|p| stats.std[*p]),
            );
            regions.push(Region {
                kind: RegionKind::Ticker,
                bounds: Bounds { x0: band.0, y0: 0, x1: band.1, y1: height - 1 },
                opacity: 255,
                pixel_count: claimed,
                mean_change: mean_change as f32,
                ring_change: ring_change as f32,
            });
        }
    }

    // The intermittent pass: the densest value cluster of each pixel is the
    // background, and the frames that sit far from it are the frames the
    // overlay covers. Genuine intermittent overlays hold a steady graphic
    // level while active and switch on and off coherently across the region,
    // distinguishing them from moving scene objects sweeping across space.
    let inter_chunks = exec.map_ranges(count, 2048, |start, end| -> R<(Vec<f64>, Vec<bool>)> {
        let len = end - start;
        let mut local_mean = try_vec_filled(len, 0.0f64, "intermittent cluster mean")?;
        let mut local_cand = try_vec_filled(len, false, "intermittent candidate")?;
        let mut column = Vec::with_capacity(frames_total);
        for offset in 0..len {
            let p = start + offset;
            column.clear();
            for t in 0..frames_total {
                column.push(source.luma_at(t, p));
            }
            let (cluster, cluster_count) = densest_cluster(&mut column, settings.intermittent_band);
            local_mean[offset] = cluster;
            let shift = (stats.mean[p] - cluster).abs();
            let mut outliers = 0usize;
            let mut out_sum = 0.0f64;
            let mut out_sq = 0.0f64;
            for t in 0..frames_total {
                let v = source.luma_at(t, p) as f64;
                if (v - cluster).abs() >= settings.intermittent_shift {
                    outliers += 1;
                    out_sum += v;
                    out_sq += v * v;
                }
            }
            let clean = frames_total - outliers;
            let outlier_std = if outliers > 0 {
                let m = out_sum / outliers as f64;
                ((out_sq / outliers as f64) - m * m).max(0.0).sqrt()
            } else {
                f64::MAX
            };
            local_cand[offset] = shift >= settings.intermittent_shift
                && outliers >= settings.intermittent_min_frames
                && outliers < clean
                && clean >= 2
                && cluster_count * 4 >= clean * 3
                && outlier_std <= settings.change_threshold;
        }
        Ok((local_mean, local_cand))
    });
    let mut cluster_mean = try_vec_capacity(count, "intermittent cluster mean assembly")?;
    let mut intermittent_candidate = try_vec_capacity(count, "intermittent candidate assembly")?;
    for chunk in inter_chunks {
        let (cm, cc) = chunk?;
        cluster_mean.extend_from_slice(&cm);
        intermittent_candidate.extend_from_slice(&cc);
    }
    let closed_intermittent =
        close(&intermittent_candidate, width, height, settings.dilate_radius);
    for pixels in components(&closed_intermittent, width, height) {
        if pixels.len() < settings.min_region_area {
            continue;
        }
        let bounds = bounds_of(&pixels, width);
        if !is_localized_overlay_shape(
            pixels.len(),
            &bounds,
            width,
            height,
            settings.max_region_fraction,
        ) {
            continue;
        }
        let unclaimed: Vec<usize> = pixels
            .iter()
            .copied()
            .filter(|&p| region_of_pixel[p] == NO_REGION)
            .collect();
        if unclaimed.len() < settings.min_region_area {
            continue;
        }

        // Verify synchronized frame-level appearance and disappearance across
        // the component: in active frames >= 70% of the graphic is present at
        // once, and in inactive frames <= 20% is outliers.
        let mut active_frames = 0usize;
        let mut bimodal = true;
        for t in 0..frames_total {
            let active_px = unclaimed
                .iter()
                .filter(|&&p| {
                    (source.luma_at(t, p) as f64 - cluster_mean[p]).abs()
                        >= settings.intermittent_shift
                })
                .count();
            let frac = active_px as f64 / unclaimed.len() as f64;
            if frac >= 0.70 {
                active_frames += 1;
            } else if frac > 0.20 {
                bimodal = false;
                break;
            }
        }
        let inactive_frames = frames_total.saturating_sub(active_frames);
        if !bimodal
            || active_frames < settings.intermittent_min_frames
            || inactive_frames < 2
            || active_frames >= inactive_frames
        {
            continue;
        }

        let id = regions.len() as u32;
        for &p in &unclaimed {
            region_of_pixel[p] = id;
        }
        for t in 0..frames_total {
            for &p in &unclaimed {
                if (source.luma_at(t, p) as f64 - cluster_mean[p]).abs()
                    >= settings.intermittent_shift
                {
                    present_in_frame[t][p] = true;
                }
            }
        }
        let mut mask = vec![false; count];
        for p in &pixels {
            mask[*p] = true;
        }
        let ring_mask = dilate(&mask, width, height, settings.ring_margin);
        let ring_change = mean_of(
            (0..count)
                .filter(|p| ring_mask[*p] && !mask[*p])
                .map(|p| stats.std[p]),
        );
        let mean_change = mean_of(pixels.iter().map(|p| stats.std[*p]));
        let kind = classify_kind(&bounds, width, height, settings);
        regions.push(Region {
            kind,
            bounds,
            opacity: 255,
            pixel_count: unclaimed.len(),
            mean_change: mean_change as f32,
            ring_change: ring_change as f32,
        });
    }

    Ok(OverlayClip {
        width,
        height,
        regions,
        region_of_pixel,
        present_in_frame,
    })
}

/// The strip of pixels the report reads a ticker band's background against:
/// the band of the same size that sits on the inward side of the band, held
/// inside the picture.
fn band_strip(
    band: (usize, usize),
    width: usize,
    height: usize,
    horizontal: bool,
    from_bottom: bool,
) -> Vec<usize> {
    let band_size = band.1 - band.0 + 1;
    if horizontal {
        let rows: Vec<usize> = if from_bottom {
            if band.0 == 0 {
                Vec::new()
            } else {
                let start = band.0.saturating_sub(band_size);
                (start..band.0).collect()
            }
        } else {
            let end = (band.1 + band_size).min(height.saturating_sub(1));
            if band.1 + 1 > end {
                Vec::new()
            } else {
                ((band.1 + 1)..=end).collect()
            }
        };
        rows.into_iter()
            .flat_map(|y| (0..width).map(move |x| y * width + x))
            .collect()
    } else {
        let cols: Vec<usize> = if from_bottom {
            if band.0 == 0 {
                Vec::new()
            } else {
                let start = band.0.saturating_sub(band_size);
                (start..band.0).collect()
            }
        } else {
            let end = (band.1 + band_size).min(width.saturating_sub(1));
            if band.1 + 1 > end {
                Vec::new()
            } else {
                ((band.1 + 1)..=end).collect()
            }
        };
        cols.into_iter()
            .flat_map(|x| (0..height).map(move |y| y * width + x))
            .collect()
    }
}

/// Refills every pixel the known mask leaves out by an isotropic boundary
/// harmonic seed followed by synchronous (double-buffered) edge-aware
/// diffusion. Diffusion executes strictly on the tight padded ROI bounding
/// box surrounding open pixels, keeping memory and CPU proportional to the
/// covered overlay footprint while producing identical numerical output.
fn diffuse(
    values: &mut [f64],
    known: &[bool],
    width: usize,
    height: usize,
    settings: &Settings,
) {
    let count = width.saturating_mul(height);
    let mut rx0 = width;
    let mut ry0 = height;
    let mut rx1 = 0usize;
    let mut ry1 = 0usize;
    let mut has_open = false;
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            if !known[row + x] {
                has_open = true;
                rx0 = rx0.min(x);
                ry0 = ry0.min(y);
                rx1 = rx1.max(x);
                ry1 = ry1.max(y);
            }
        }
    }
    if !has_open {
        return;
    }

    let pad = settings.inpaint_radius.saturating_add(2);
    let bx0 = rx0.saturating_sub(pad);
    let by0 = ry0.saturating_sub(pad);
    let bx1 = (rx1 + pad).min(width - 1);
    let by1 = (ry1 + pad).min(height - 1);
    let rw = bx1 - bx0 + 1;
    let rh = by1 - by0 + 1;
    let roi_count = rw * rh;

    if roi_count * 2 < count {
        let mut roi_vals = vec![0.0f64; roi_count];
        let mut roi_known = vec![true; roi_count];
        for ly in 0..rh {
            let src_row = (by0 + ly) * width + bx0;
            let dst_row = ly * rw;
            roi_vals[dst_row..dst_row + rw].copy_from_slice(&values[src_row..src_row + rw]);
            roi_known[dst_row..dst_row + rw].copy_from_slice(&known[src_row..src_row + rw]);
        }
        diffuse_full(&mut roi_vals, &roi_known, rw, rh, settings);
        for ly in 0..rh {
            let src_row = ly * rw;
            let dst_row = (by0 + ly) * width + bx0;
            for lx in 0..rw {
                if !roi_known[src_row + lx] {
                    values[dst_row + lx] = roi_vals[src_row + lx];
                }
            }
        }
    } else {
        diffuse_full(values, known, width, height, settings);
    }
}

fn diffuse_full(
    values: &mut [f64],
    known: &[bool],
    width: usize,
    height: usize,
    settings: &Settings,
) {
    let count = width.saturating_mul(height);
    let open_pixels: Vec<usize> = (0..count).filter(|&p| !known[p]).collect();
    if open_pixels.is_empty() {
        return;
    }

    let hole_mask: Vec<bool> = known.iter().map(|&k| !k).collect();
    let mut rim_seen = vec![false; count];
    for hole in components(&hole_mask, width, height) {
        let mut rim: Vec<usize> = Vec::new();
        for &p in &hole {
            let x = (p % width) as i64;
            let y = (p / width) as i64;
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x + dx;
                    let ny = y + dy;
                    if nx < 0 || ny < 0 || nx >= width as i64 || ny >= height as i64 {
                        continue;
                    }
                    let q = ny as usize * width + nx as usize;
                    if known[q] && !rim_seen[q] {
                        rim_seen[q] = true;
                        rim.push(q);
                    }
                }
            }
        }
        for &q in &rim {
            rim_seen[q] = false;
        }
        if rim.is_empty() {
            for q in 0..count {
                if known[q] {
                    rim.push(q);
                }
            }
        }
        if rim.is_empty() {
            continue;
        }
        let step = rim.len().div_ceil(192).max(1);
        let sampled_rim: Vec<(f64, f64, f64)> = rim
            .iter()
            .step_by(step)
            .map(|&q| ((q % width) as f64, (q / width) as f64, values[q]))
            .collect();
        for &p in &hole {
            let px = (p % width) as f64;
            let py = (p / width) as f64;
            let mut acc = 0.0f64;
            let mut wsum = 0.0f64;
            for &(qx, qy, qv) in &sampled_rim {
                let dx = px - qx;
                let dy = py - qy;
                let w = 1.0 / (dx * dx + dy * dy).max(0.25);
                acc += w * qv;
                wsum += w;
            }
            if wsum > 0.0 {
                values[p] = acc / wsum;
            }
        }
    }

    let radius = settings.inpaint_radius as i64;
    let radius_f = settings.inpaint_radius as f64;
    let sigma2 = (radius_f * radius_f * 0.5).max(0.5);
    let conductance2 = settings.inpaint_conductance * settings.inpaint_conductance;
    let mut scratch = values.to_vec();
    for _pass in 0..settings.inpaint_iterations {
        let mut max_delta = 0.0f64;
        for &p in &open_pixels {
            let x = (p % width) as i64;
            let y = (p / width) as i64;
            let mut acc = 0.0f64;
            let mut total = 0.0f64;
            for dy in -radius..=radius {
                let ny = y + dy;
                if ny < 0 || ny >= height as i64 {
                    continue;
                }
                let nyu = ny as usize;
                for dx in -radius..=radius {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x + dx;
                    if nx < 0 || nx >= width as i64 {
                        continue;
                    }
                    let d2 = (dx * dx + dy * dy) as f64;
                    if d2 > radius_f * radius_f {
                        continue;
                    }
                    let nxu = nx as usize;
                    let q = nyu * width + nxu;
                    let xm = if nx > 0 { nx - 1 } else { 0 } as usize;
                    let xp = if nx + 1 < width as i64 { nx + 1 } else { width as i64 - 1 } as usize;
                    let ym = if ny > 0 { ny - 1 } else { 0 } as usize;
                    let yp = if ny + 1 < height as i64 { ny + 1 } else { height as i64 - 1 } as usize;
                    let gx = (values[nyu * width + xp] - values[nyu * width + xm]) * 0.5;
                    let gy = (values[yp * width + nxu] - values[ym * width + nxu]) * 0.5;
                    let g2 = gx * gx + gy * gy;
                    let raw_cond = conductance2 / (conductance2 + g2);
                    let cond = if d2 <= 1.0 { raw_cond.max(0.20) } else { raw_cond };
                    let anchor = if known[q] { 1.5 } else { 1.0 };
                    let weight = anchor * (-d2 / sigma2).exp() * cond;
                    acc += weight * values[q];
                    total += weight;
                }
            }
            if total > 0.0 {
                let next = acc / total;
                max_delta = max_delta.max((next - values[p]).abs());
                scratch[p] = next;
            } else {
                scratch[p] = values[p];
            }
        }
        for &p in &open_pixels {
            values[p] = scratch[p];
        }
        if max_delta < settings.inpaint_epsilon {
            break;
        }
    }
}

/// Reconstruct a window of native 10-bit 4:2:2 YCbCr frames directly in
/// 10-bit (`u16` `[0..=1023]`) precision so unmasked pixels preserve their
/// exact 10-bit code values bit-for-bit and masked pixels are reconstructed
/// via temporal background synthesis, semi-transparent unmixing, and
/// edge-aware diffusion in full 10-bit precision without 8-bit collapse.
pub fn reconstruct_yuv422p10_window_with_exec(
    win_start: usize,
    win_end: usize,
    frames_10bit: &[crate::media_pipeline::mezzanine::Yuv422p10Frame],
    clip: &OverlayClip,
    settings: &Settings,
    exec: &impl ParallelExec,
) -> R<(Vec<crate::media_pipeline::mezzanine::Yuv422p10Frame>, usize)> {
    settings.validate()?;
    if frames_10bit.is_empty() {
        return Err("overlay_removal: no 10-bit frames provided".into());
    }
    let width = frames_10bit[0].width;
    let height = frames_10bit[0].height;
    let cw = width / 2;
    let y_count = width.saturating_mul(height);
    let c_count = cw.saturating_mul(height);
    let end = win_end.min(frames_10bit.len());
    if win_start >= end {
        return Ok((Vec::new(), 0));
    }
    let total_frames = frames_10bit.len();
    if clip.present_in_frame.len() != total_frames {
        return Err("overlay_removal: frame count mismatch between 10-bit clip and overlay map".into());
    }

    // Build half-width chroma presence map from luma mask (`true` if either horizontal pixel is masked).
    let chroma_present: Vec<Vec<bool>> = (0..total_frames)
        .map(|fi| {
            let mut cm = vec![false; c_count];
            for py in 0..height {
                for cx in 0..cw {
                    let p0 = py * width + cx * 2;
                    cm[py * cw + cx] =
                        clip.present_in_frame[fi][p0] || clip.present_in_frame[fi][p0 + 1];
                }
            }
            cm
        })
        .collect();

    // Scale diffusion conductance cleanly from 8-bit [0..255] to 10-bit [0..1023].
    let mut settings_10 = settings.clone();
    settings_10.inpaint_conductance = settings.inpaint_conductance * 4.0;
    settings_10.inpaint_epsilon = settings.inpaint_epsilon * 4.0;

    let reconstruct_plane = |frame_index: usize,
                             plane_w: usize,
                             plane_h: usize,
                             present_fn: &dyn Fn(usize, usize) -> bool,
                             sample_fn: &dyn Fn(usize, usize) -> u16,
                             lo_clamp: f64,
                             hi_clamp: f64|
     -> (Vec<u16>, usize) {
        let count = plane_w * plane_h;
        let mut work: Vec<f64> = (0..count).map(|p| f64::from(sample_fn(frame_index, p))).collect();
        let mut known: Vec<bool> = (0..count).map(|p| !present_fn(frame_index, p)).collect();
        let mut changed = 0usize;

        for p in 0..count {
            if known[p] {
                continue;
            }
            changed += 1;
            let mut acc = 0.0f64;
            let mut total = 0.0f64;
            for other in 0..total_frames {
                if present_fn(other, p) {
                    continue;
                }
                let distance = (other as i64 - frame_index as i64).abs() as f64;
                let weight = 0.5f64.powf(distance / settings.temporal_half_life);
                acc += weight * f64::from(sample_fn(other, p));
                total += weight;
            }
            if total > 0.0 {
                work[p] = acc / total;
                known[p] = true;
            }
        }
        if known.iter().any(|&k| !k) && known.iter().any(|&k| k) {
            diffuse(&mut work, &known, plane_w, plane_h, &settings_10);
        }
        let mut out = Vec::with_capacity(count);
        for p in 0..count {
            if !present_fn(frame_index, p) {
                // Bit-exact preservation of untouched 10-bit code values.
                out.push(sample_fn(frame_index, p));
            } else {
                out.push(work[p].round().clamp(lo_clamp, hi_clamp) as u16);
            }
        }
        (out, changed)
    };

    let window_len = end - win_start;
    let parts = exec.map_ranges(window_len, 1, |lo, hi| {
        let mut batch = Vec::with_capacity(hi - lo);
        let mut batch_changed = 0usize;
        for offset in lo..hi {
            let fi = win_start + offset;
            let (y_out, y_changed) = reconstruct_plane(
                fi,
                width,
                height,
                &|f, p| clip.present_in_frame[f][p],
                &|f, p| frames_10bit[f].y[p],
                64.0,
                940.0,
            );
            let (cb_out, _) = reconstruct_plane(
                fi,
                cw,
                height,
                &|f, p| chroma_present[f][p],
                &|f, p| frames_10bit[f].cb[p],
                64.0,
                960.0,
            );
            let (cr_out, _) = reconstruct_plane(
                fi,
                cw,
                height,
                &|f, p| chroma_present[f][p],
                &|f, p| frames_10bit[f].cr[p],
                64.0,
                960.0,
            );
            let _ = y_count;
            batch_changed = batch_changed.saturating_add(y_changed);
            batch.push(crate::media_pipeline::mezzanine::Yuv422p10Frame {
                width,
                height,
                y: y_out,
                cb: cb_out,
                cr: cr_out,
            });
        }
        (batch, batch_changed)
    });

    let mut out = Vec::with_capacity(window_len);
    let mut total_changed = 0usize;
    for (batch, changed) in parts {
        out.extend(batch);
        total_changed = total_changed.saturating_add(changed);
    }
    Ok((out, total_changed))
}

/// Whether a detected region is a genuine semi-transparent overlay whose
/// underlying moving background can be unmixed cleanly without amplifying
/// codec quantization noise into block artifacts.
fn region_can_unmix(region: &Region, settings: &Settings) -> bool {
    let alpha = region.opacity as f64 / 255.0;
    (0.05..=0.72).contains(&alpha) && (region.mean_change as f64) > settings.change_threshold
}

/// Rebuilds every pixel the overlay map covers, frame by frame. A pixel the
/// overlay misses in other frames is rebuilt from those frames; a
/// semi-transparent layer that is always on gives its measured contribution
/// back to the background; what is left is refilled by the diffusion around
/// it. Pixels the map leaves out come through unchanged.
pub fn reconstruct(
    frames: &[LumaFrame],
    clip: &OverlayClip,
    settings: &Settings,
) -> R<Vec<LumaFrame>> {
    settings.validate()?;
    let (width, height) = check_frames(frames, 1, "the overlay reconstruction")?;
    clip.validate(frames)?;
    let count = width.saturating_mul(height);
    let frames_total = frames.len();

    // The temporal mean of every pixel: the background estimate the
    // unmixing and the all-covered fallback read.
    let mut temporal_mean = vec![0.0f64; count];
    for frame in frames {
        for p in 0..count {
            temporal_mean[p] += frame.samples[p] as f64;
        }
    }
    for value in temporal_mean.iter_mut() {
        *value /= frames_total as f64;
    }

    // The per-region unmixing estimate: the level the semi-transparent
    // layer itself carries, read from the temporal mean against a smooth
    // diffused estimate of the background mean beneath the region.
    let mut unmix_overlay: Vec<Vec<f64>> = vec![Vec::new(); clip.regions.len()];
    for (index, region) in clip.regions.iter().enumerate() {
        if !region_can_unmix(region, settings) {
            continue;
        }
        let alpha = region.opacity as f64 / 255.0;
        let mut mask = vec![false; count];
        let mut bg_known = vec![true; count];
        for p in 0..count {
            if clip.region_of_pixel[p] == index as u32 {
                mask[p] = true;
                bg_known[p] = false;
            }
        }
        let mut bg_mean = temporal_mean.clone();
        if bg_known.iter().any(|&k| k) {
            diffuse(&mut bg_mean, &bg_known, width, height, settings);
        }
        let mut overlay = vec![0.0f64; count];
        for p in 0..count {
            if mask[p] {
                overlay[p] =
                    ((temporal_mean[p] - (1.0 - alpha) * bg_mean[p]) / alpha).clamp(0.0, 255.0);
            }
        }
        unmix_overlay[index] = overlay;
    }

    let mut out = Vec::with_capacity(frames_total);
    for (frame_index, frame) in frames.iter().enumerate() {
        let mut work: Vec<f64> = frame.samples.iter().map(|v| *v as f64).collect();
        let mut known: Vec<bool> = (0..count)
            .map(|p| !clip.present_in_frame[frame_index][p])
            .collect();

        // The temporal pass: a pixel the overlay misses in other frames is
        // rebuilt from those frames, weighted towards this one.
        for p in 0..count {
            if !clip.present_in_frame[frame_index][p] {
                continue;
            }
            let mut acc = 0.0f64;
            let mut total = 0.0f64;
            for (other, other_frame) in frames.iter().enumerate() {
                if clip.present_in_frame[other][p] {
                    continue;
                }
                let distance = (other as i64 - frame_index as i64).abs() as f64;
                let weight = 0.5f64.powf(distance / settings.temporal_half_life);
                acc += weight * other_frame.samples[p] as f64;
                total += weight;
            }
            if total > 0.0 {
                work[p] = acc / total;
                known[p] = true;
            }
        }

        // The unmixing pass: a semi-transparent layer that is always on
        // gives its contribution back to the background. A layer thin
        // enough to be left alone still serves as a source for the pixels
        // around it.
        for p in 0..count {
            if known[p] || !clip.present_in_frame[frame_index][p] {
                continue;
            }
            let id = clip.region_of_pixel[p];
            if id == NO_REGION {
                continue;
            }
            let region = &clip.regions[id as usize];
            let alpha = region.opacity as f64 / 255.0;
            if region_can_unmix(region, settings) && !unmix_overlay[id as usize].is_empty() {
                let value = (frame.samples[p] as f64 - alpha * unmix_overlay[id as usize][p])
                    / (1.0 - alpha);
                work[p] = value.clamp(0.0, 255.0);
                known[p] = true;
            } else if alpha <= 0.02 {
                known[p] = true;
            }
        }

        if !known.iter().any(|v| *v) {
            // The whole frame is covered: the temporal mean is the best
            // estimate the clip carries.
            for p in 0..count {
                work[p] = temporal_mean[p];
            }
        } else {
            diffuse(&mut work, &known, width, height, settings);
        }

        let samples = work
            .iter()
            .map(|v| v.round().clamp(0.0, 255.0) as u8)
            .collect();
        out.push(LumaFrame {
            width,
            height,
            samples,
        });
    }
    Ok(out)
}

/// Bounded-memory, streaming RGB24 overlay reconstructor.
///
/// Precomputes only the O(1 frame) per-channel temporal mean and sparse
/// per-region unmix estimates once, then reconstructs bounded frame windows
/// in parallel across CPU cores directly from packed RGB24 input without
/// duplicating full separate R, G, and B clip buffers in memory.
pub struct RgbReconstructor {
    width: usize,
    height: usize,
    temporal_mean: [Vec<f64>; 3],
    unmix_overlay: [Vec<Vec<f64>>; 3],
}

impl RgbReconstructor {
    /// Prepare shared temporal statistics and unmix tables for a clip.
    pub fn prepare_with_exec(
        rgb_frames: &[Vec<u8>],
        clip: &OverlayClip,
        settings: &Settings,
        exec: &impl ParallelExec,
    ) -> R<Self> {
        settings.validate()?;
        if rgb_frames.is_empty() {
            return Err("overlay_removal: the clip carries no frames".to_string());
        }
        let width = clip.width;
        let height = clip.height;
        let count = width
            .checked_mul(height)
            .ok_or_else(|| "overlay_removal: frame dimensions overflow".to_string())?;
        let expected_rgb = count
            .checked_mul(3)
            .ok_or_else(|| "overlay_removal: frame dimensions overflow".to_string())?;
        if clip.present_in_frame.len() != rgb_frames.len() {
            return Err(format!(
                "overlay_removal: the overlay map carries {} presence planes but the clip has {} frames",
                clip.present_in_frame.len(),
                rgb_frames.len()
            ));
        }
        for frame in rgb_frames {
            if frame.len() != expected_rgb {
                return Err("overlay_removal: RGB24 frame length mismatch".to_string());
            }
        }
        let frames_total = rgb_frames.len();
        let inv_n = 1.0 / frames_total as f64;
        let mean_chunks = exec.map_ranges(count, 4096, |start, end| -> R<[Vec<f64>; 3]> {
            let len = end - start;
            let mut mr = try_vec_filled(len, 0.0f64, "rgb mean r")?;
            let mut mg = try_vec_filled(len, 0.0f64, "rgb mean g")?;
            let mut mb = try_vec_filled(len, 0.0f64, "rgb mean b")?;
            for rgb in rgb_frames {
                for offset in 0..len {
                    let i = (start + offset) * 3;
                    mr[offset] += rgb[i] as f64;
                    mg[offset] += rgb[i + 1] as f64;
                    mb[offset] += rgb[i + 2] as f64;
                }
            }
            for v in &mut mr {
                *v *= inv_n;
            }
            for v in &mut mg {
                *v *= inv_n;
            }
            for v in &mut mb {
                *v *= inv_n;
            }
            Ok([mr, mg, mb])
        });
        let mut mean_r = try_vec_capacity(count, "rgb temporal mean r")?;
        let mut mean_g = try_vec_capacity(count, "rgb temporal mean g")?;
        let mut mean_b = try_vec_capacity(count, "rgb temporal mean b")?;
        for chunk in mean_chunks {
            let [cr, cg, cb] = chunk?;
            mean_r.extend_from_slice(&cr);
            mean_g.extend_from_slice(&cg);
            mean_b.extend_from_slice(&cb);
        }
        let temporal_mean = [mean_r, mean_g, mean_b];

        let mut unmix_r = vec![Vec::new(); clip.regions.len()];
        let mut unmix_g = vec![Vec::new(); clip.regions.len()];
        let mut unmix_b = vec![Vec::new(); clip.regions.len()];
        for (index, region) in clip.regions.iter().enumerate() {
            if !region_can_unmix(region, settings) {
                continue;
            }
            let alpha = region.opacity as f64 / 255.0;
            let mut mask = try_vec_filled(count, false, "unmix region mask")?;
            let mut bg_known = try_vec_filled(count, true, "unmix bg mask")?;
            for p in 0..count {
                if clip.region_of_pixel[p] == index as u32 {
                    mask[p] = true;
                    bg_known[p] = false;
                }
            }
            let has_known = bg_known.iter().any(|&k| k);
            for (ch, target_slot) in [&mut unmix_r, &mut unmix_g, &mut unmix_b]
                .into_iter()
                .enumerate()
            {
                let mut bg_mean = try_vec_capacity(count, "unmix bg mean")?;
                bg_mean.extend_from_slice(&temporal_mean[ch]);
                if has_known {
                    diffuse(&mut bg_mean, &bg_known, width, height, settings);
                }
                let mut overlay = try_vec_filled(count, 0.0f64, "unmix overlay")?;
                for p in 0..count {
                    if mask[p] {
                        overlay[p] = ((temporal_mean[ch][p] - (1.0 - alpha) * bg_mean[p]) / alpha)
                            .clamp(0.0, 255.0);
                    }
                }
                target_slot[index] = overlay;
            }
        }
        Ok(Self {
            width,
            height,
            temporal_mean,
            unmix_overlay: [unmix_r, unmix_g, unmix_b],
        })
    }

    /// Reconstruct one RGB24 frame on demand, touching only pixels covered by
    /// the overlay map. Returns `(rebuilt_rgb, changed_pixel_count)`.
    pub fn reconstruct_frame(
        &self,
        frame_index: usize,
        rgb_frames: &[Vec<u8>],
        clip: &OverlayClip,
        settings: &Settings,
    ) -> R<(Vec<u8>, usize)> {
        let count = self.width.saturating_mul(self.height);
        let mask = &clip.present_in_frame[frame_index];
        let src = &rgb_frames[frame_index];
        if !mask.iter().any(|&m| m) {
            let mut copy = try_vec_capacity(src.len(), "passthrough rgb frame")?;
            copy.extend_from_slice(src);
            return Ok((copy, 0));
        }

        // Compute tight padded ROI covering all masked pixels in this frame
        // so working float arrays stay proportional to overlay area rather than
        // full frame area whenever overlays are localized.
        let mut rx0 = self.width;
        let mut ry0 = self.height;
        let mut rx1 = 0usize;
        let mut ry1 = 0usize;
        for y in 0..self.height {
            let row = y * self.width;
            for x in 0..self.width {
                if mask[row + x] {
                    rx0 = rx0.min(x);
                    ry0 = ry0.min(y);
                    rx1 = rx1.max(x);
                    ry1 = ry1.max(y);
                }
            }
        }
        let pad = settings.inpaint_radius.saturating_add(2);
        let bx0 = rx0.saturating_sub(pad);
        let by0 = ry0.saturating_sub(pad);
        let bx1 = (rx1 + pad).min(self.width - 1);
        let by1 = (ry1 + pad).min(self.height - 1);
        let rw = bx1 - bx0 + 1;
        let rh = by1 - by0 + 1;
        let roi_count = rw * rh;

        let mut out = try_vec_capacity(src.len(), "rebuilt rgb frame")?;
        out.extend_from_slice(src);

        let mut work_r = try_vec_filled(roi_count, 0.0f64, "roi work r")?;
        let mut work_g = try_vec_filled(roi_count, 0.0f64, "roi work g")?;
        let mut work_b = try_vec_filled(roi_count, 0.0f64, "roi work b")?;
        let mut known = try_vec_filled(roi_count, true, "roi known")?;

        for ly in 0..rh {
            let gy = by0 + ly;
            let g_row = gy * self.width + bx0;
            let l_row = ly * rw;
            for lx in 0..rw {
                let p = g_row + lx;
                let lp = l_row + lx;
                let i = p * 3;
                work_r[lp] = src[i] as f64;
                work_g[lp] = src[i + 1] as f64;
                work_b[lp] = src[i + 2] as f64;
                known[lp] = !mask[p];
            }
        }

        // Temporal refill + semi-transparent unmixing on masked ROI pixels.
        for ly in 0..rh {
            let gy = by0 + ly;
            let g_row = gy * self.width + bx0;
            let l_row = ly * rw;
            for lx in 0..rw {
                let p = g_row + lx;
                let lp = l_row + lx;
                if known[lp] {
                    continue;
                }
                let mut acc_r = 0.0f64;
                let mut acc_g = 0.0f64;
                let mut acc_b = 0.0f64;
                let mut total = 0.0f64;
                for (other, other_rgb) in rgb_frames.iter().enumerate() {
                    if clip.present_in_frame[other][p] {
                        continue;
                    }
                    let distance = (other as i64 - frame_index as i64).abs() as f64;
                    let weight = 0.5f64.powf(distance / settings.temporal_half_life);
                    let oi = p * 3;
                    acc_r += weight * other_rgb[oi] as f64;
                    acc_g += weight * other_rgb[oi + 1] as f64;
                    acc_b += weight * other_rgb[oi + 2] as f64;
                    total += weight;
                }
                if total > 0.0 {
                    work_r[lp] = acc_r / total;
                    work_g[lp] = acc_g / total;
                    work_b[lp] = acc_b / total;
                    known[lp] = true;
                    continue;
                }
                let id = clip.region_of_pixel[p];
                if id != NO_REGION {
                    let region = &clip.regions[id as usize];
                    let alpha = region.opacity as f64 / 255.0;
                    if region_can_unmix(region, settings)
                        && !self.unmix_overlay[0][id as usize].is_empty()
                    {
                        let i = p * 3;
                        work_r[lp] = ((src[i] as f64
                            - alpha * self.unmix_overlay[0][id as usize][p])
                            / (1.0 - alpha))
                            .clamp(0.0, 255.0);
                        work_g[lp] = ((src[i + 1] as f64
                            - alpha * self.unmix_overlay[1][id as usize][p])
                            / (1.0 - alpha))
                            .clamp(0.0, 255.0);
                        work_b[lp] = ((src[i + 2] as f64
                            - alpha * self.unmix_overlay[2][id as usize][p])
                            / (1.0 - alpha))
                            .clamp(0.0, 255.0);
                        known[lp] = true;
                    } else if alpha <= 0.02 {
                        known[lp] = true;
                    }
                }
            }
        }

        let any_known = known.iter().any(|&k| k);
        if !any_known {
            for ly in 0..rh {
                let g_row = (by0 + ly) * self.width + bx0;
                let l_row = ly * rw;
                for lx in 0..rw {
                    let p = g_row + lx;
                    let lp = l_row + lx;
                    work_r[lp] = self.temporal_mean[0][p];
                    work_g[lp] = self.temporal_mean[1][p];
                    work_b[lp] = self.temporal_mean[2][p];
                }
            }
        } else {
            diffuse_full(&mut work_r, &known, rw, rh, settings);
            diffuse_full(&mut work_g, &known, rw, rh, settings);
            diffuse_full(&mut work_b, &known, rw, rh, settings);
        }

        let mut changed_pixels = 0usize;
        for ly in 0..rh {
            let g_row = (by0 + ly) * self.width + bx0;
            let l_row = ly * rw;
            for lx in 0..rw {
                let p = g_row + lx;
                if p >= count || !mask[p] {
                    continue;
                }
                let lp = l_row + lx;
                let nr = work_r[lp].round().clamp(0.0, 255.0) as u8;
                let ng = work_g[lp].round().clamp(0.0, 255.0) as u8;
                let nb = work_b[lp].round().clamp(0.0, 255.0) as u8;
                let i = p * 3;
                if nr != src[i] || ng != src[i + 1] || nb != src[i + 2] {
                    changed_pixels += 1;
                }
                out[i] = nr;
                out[i + 1] = ng;
                out[i + 2] = nb;
            }
        }
        Ok((out, changed_pixels))
    }

    /// Reconstruct a bounded window `[start..end]` of RGB24 frames in parallel
    /// across CPU cores while maintaining deterministic order.
    pub fn reconstruct_window_with_exec(
        &self,
        start: usize,
        end: usize,
        rgb_frames: &[Vec<u8>],
        clip: &OverlayClip,
        settings: &Settings,
        exec: &impl ParallelExec,
    ) -> R<(Vec<Vec<u8>>, usize)> {
        let len = end.saturating_sub(start);
        let chunks = exec.map_ranges(len, 1, |c0, c1| -> R<(Vec<Vec<u8>>, usize)> {
            let mut local_frames = try_vec_capacity(c1 - c0, "window rgb frames")?;
            let mut local_changed = 0usize;
            for offset in c0..c1 {
                let (frame, changed) =
                    self.reconstruct_frame(start + offset, rgb_frames, clip, settings)?;
                local_frames.push(frame);
                local_changed += changed;
            }
            Ok((local_frames, local_changed))
        });
        let mut out = try_vec_capacity(len, "window assembly")?;
        let mut total_changed = 0usize;
        for chunk in chunks {
            let (frames, changed) = chunk?;
            out.extend(frames);
            total_changed += changed;
        }
        Ok((out, total_changed))
    }
}

/// A clip after the overlay removal: the map of what was found and the
/// rebuilt frames.
#[derive(Clone, Debug, PartialEq)]
pub struct Removal {
    /// The overlay map the detection produced.
    pub clip: OverlayClip,
    /// The rebuilt frames, one per input frame.
    pub frames: Vec<LumaFrame>,
}

/// Runs the detection and the reconstruction over the clip in one call.
pub fn remove_overlays(frames: &[LumaFrame], settings: &Settings) -> R<Removal> {
    let clip = detect(frames, settings)?;
    let out = reconstruct(frames, &clip, settings)?;
    Ok(Removal {
        clip,
        frames: out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A moving background with one temporal spread per pixel: the level is
    /// a sawtooth over the pixel position plus a linear drift over the
    /// frames, so every pixel carries the same population spread across the
    /// clip and the detector reads a clean signal.
    fn moving_level(x: usize, y: usize, frame: usize) -> u8 {
        (40 + ((x * 7 + y * 11) % 61) + 9 * frame) as u8
    }

    fn moving_clip(width: usize, height: usize, frame_count: usize) -> Vec<LumaFrame> {
        (0..frame_count)
            .map(|frame| {
                let samples = (0..height)
                    .flat_map(|y| (0..width).map(move |x| moving_level(x, y, frame)))
                    .collect();
                LumaFrame {
                    width,
                    height,
                    samples,
                }
            })
            .collect()
    }

    /// A still background: the sawtooth without the drift.
    fn still_clip(width: usize, height: usize, frame_count: usize) -> Vec<LumaFrame> {
        let samples = (0..height)
            .flat_map(|y| (0..width).map(move |x| (100 + ((x * 7 + y * 13) % 90)) as u8))
            .collect();
        vec![
            LumaFrame {
                width,
                height,
                samples,
            };
            frame_count
        ]
    }

    /// A smooth still background whose ripple is narrow enough that the
    /// diffusion around a hole lands close to the truth.
    fn smooth_level(x: usize, y: usize) -> u8 {
        (110 + (x % 7) * 6 + (y % 5) * 4) as u8
    }

    fn smooth_clip(width: usize, height: usize, frame_count: usize) -> Vec<LumaFrame> {
        let samples = (0..height)
            .flat_map(|y| (0..width).map(move |x| smooth_level(x, y)))
            .collect();
        vec![
            LumaFrame {
                width,
                height,
                samples,
            };
            frame_count
        ]
    }

    /// The level a layer of the given opacity lays over an observed sample.
    fn blend(observed: u8, level: u8, opacity: f64) -> u8 {
        (opacity * level as f64 + (1.0 - opacity) * observed as f64).round() as u8
    }

    #[test]
    fn an_opaque_corner_bug_over_moving_content_is_detected_and_removed() {
        let width = 64;
        let height = 48;
        let frame_count = 12;
        let mut frames = moving_clip(width, height, frame_count);
        let (bug_x0, bug_y0, bug_x1, bug_y1) = (0usize, 0usize, 15usize, 9usize);
        for frame in &mut frames {
            for y in bug_y0..=bug_y1 {
                for x in bug_x0..=bug_x1 {
                    frame.samples[y * width + x] = 200;
                }
            }
        }
        let settings = Settings::default();
        let clip = detect(&frames, &settings).unwrap();
        assert_eq!(
            clip.regions.len(),
            1,
            "the clip carries one overlay, found {}",
            clip.regions.len()
        );
        let region = &clip.regions[0];
        assert_eq!(region.kind, RegionKind::Bug);
        assert!(
            region.opacity >= 240,
            "an opaque bug must answer at least 240, got {}",
            region.opacity
        );
        assert!(region.bounds.x0 <= bug_x0 && region.bounds.y0 <= bug_y0);
        assert!(region.bounds.x1 >= bug_x1 && region.bounds.y1 >= bug_y1);
        assert!(region.pixel_count >= (bug_x1 - bug_x0 + 1) * (bug_y1 - bug_y0 + 1));

        let out = reconstruct(&frames, &clip, &settings).unwrap();
        let mut before = 0.0f64;
        let mut after = 0.0f64;
        for (index, frame) in frames.iter().enumerate() {
            for y in 0..height {
                for x in 0..width {
                    let p = y * width + x;
                    let truth = moving_level(x, y, index) as f64;
                    if x >= bug_x0 && x <= bug_x1 && y >= bug_y0 && y <= bug_y1 {
                        before += (frame.samples[p] as f64 - truth).abs();
                        after += (out[index].samples[p] as f64 - truth).abs();
                    } else {
                        assert_eq!(
                            out[index].samples[p],
                            frame.samples[p],
                            "a pixel outside the bug moved at {x},{y}"
                        );
                    }
                }
            }
        }
        assert!(
            after < 0.6 * before,
            "the refill went from {before} to {after}"
        );
    }

    #[test]
    fn a_semi_transparent_bug_reports_its_measured_opacity() {
        let width = 64;
        let height = 48;
        let frame_count = 12;
        let mut frames = moving_clip(width, height, frame_count);
        let (bug_x0, bug_y0, bug_x1, bug_y1) = (2usize, 2usize, 17usize, 11usize);
        for frame in &mut frames {
            for y in bug_y0..=bug_y1 {
                for x in bug_x0..=bug_x1 {
                    let p = y * width + x;
                    frame.samples[p] = blend(frame.samples[p], 200, 0.45);
                }
            }
        }
        let settings = Settings::default();
        let clip = detect(&frames, &settings).unwrap();
        assert_eq!(
            clip.regions.len(),
            1,
            "the clip carries one overlay, found {}",
            clip.regions.len()
        );
        let region = &clip.regions[0];
        assert_eq!(region.kind, RegionKind::Bug);
        assert!(
            (100..=130).contains(&region.opacity),
            "a layer of 0.45 must answer near 115, got {}",
            region.opacity
        );

        // The unmixing gives the layer back and improves the pixels under it.
        let out = reconstruct(&frames, &clip, &settings).unwrap();
        let mut before = 0.0f64;
        let mut after = 0.0f64;
        for (index, frame) in frames.iter().enumerate() {
            for y in bug_y0..=bug_y1 {
                for x in bug_x0..=bug_x1 {
                    let p = y * width + x;
                    let truth = moving_level(x, y, index) as f64;
                    before += (frame.samples[p] as f64 - truth).abs();
                    after += (out[index].samples[p] as f64 - truth).abs();
                }
            }
        }
        assert!(
            after < before,
            "the unmixing went from {before} to {after}"
        );
    }

    #[test]
    fn an_intermittent_overlay_is_recovered_from_the_clean_frames() {
        let width = 64;
        let height = 48;
        let frame_count = 10;
        let mut frames = still_clip(width, height, frame_count);
        let (x0, y0, x1, y1) = (4usize, 4usize, 17usize, 13usize);
        let covered = [3usize, 4, 5, 6];
        for frame_index in covered {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    frames[frame_index].samples[y * width + x] = 230;
                }
            }
        }
        let settings = Settings::default();
        let clip = detect(&frames, &settings).unwrap();
        assert_eq!(
            clip.regions.len(),
            1,
            "the clip carries one overlay, found {}",
            clip.regions.len()
        );
        let region = &clip.regions[0];
        assert_eq!(region.kind, RegionKind::Bug);
        assert_eq!(region.opacity, 255);
        assert_eq!(region.bounds, Bounds { x0, y0, x1, y1 });
        assert_eq!(region.pixel_count, (x1 - x0 + 1) * (y1 - y0 + 1));

        // Presence is exactly the covered frames over the rectangle.
        for frame_index in 0..frame_count {
            for y in 0..height {
                for x in 0..width {
                    let expected = covered.contains(&frame_index)
                        && x >= x0
                        && x <= x1
                        && y >= y0
                        && y <= y1;
                    assert_eq!(
                        clip.is_overlay(frame_index, x, y),
                        expected,
                        "presence at {frame_index},{x},{y}"
                    );
                }
            }
        }

        // The covered frames come back from the clean frames, to the level.
        let out = reconstruct(&frames, &clip, &settings).unwrap();
        for frame_index in covered {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let p = y * width + x;
                    let truth = frames[0].samples[p] as i32;
                    assert!(
                        (out[frame_index].samples[p] as i32 - truth).abs() <= 1,
                        "the refill at {frame_index},{x},{y} carried {}",
                        out[frame_index].samples[p]
                    );
                }
            }
        }
        for frame_index in 0..frame_count {
            if covered.contains(&frame_index) {
                continue;
            }
            assert_eq!(out[frame_index].samples, frames[frame_index].samples);
        }
    }

    #[test]
    fn a_scrolling_bottom_ticker_is_detected_and_refilled() {
        let width = 64;
        let height = 48;
        let frame_count = 12;
        let mut frames = smooth_clip(width, height, frame_count);
        let band_y0 = 42usize;
        let band_y1 = 47usize;
        for (frame_index, frame) in frames.iter_mut().enumerate() {
            for y in band_y0..=band_y1 {
                for x in 0..width {
                    frame.samples[y * width + x] =
                        if (x * 13 + y * 29 + frame_index * 17) % 5 < 2 {
                            235
                        } else {
                            30
                        };
                }
            }
        }
        let settings = Settings::default();
        let clip = detect(&frames, &settings).unwrap();
        assert_eq!(
            clip.regions.len(),
            1,
            "the clip carries one overlay, found {}",
            clip.regions.len()
        );
        let region = &clip.regions[0];
        assert_eq!(region.kind, RegionKind::Ticker);
        assert_eq!(region.opacity, 255);
        assert_eq!(
            region.bounds,
            Bounds {
                x0: 0,
                y0: band_y0,
                x1: width - 1,
                y1: band_y1
            }
        );
        assert_eq!(region.pixel_count, width * (band_y1 - band_y0 + 1));

        let out = reconstruct(&frames, &clip, &settings).unwrap();
        let mut before = 0.0f64;
        let mut after = 0.0f64;
        for (index, frame) in frames.iter().enumerate() {
            for y in 0..height {
                for x in 0..width {
                    let p = y * width + x;
                    let truth = smooth_level(x, y) as f64;
                    if y >= band_y0 {
                        before += (frame.samples[p] as f64 - truth).abs();
                        after += (out[index].samples[p] as f64 - truth).abs();
                    } else {
                        assert_eq!(
                            out[index].samples[p],
                            frame.samples[p],
                            "a pixel above the band moved at {x},{y}"
                        );
                    }
                }
            }
        }
        assert!(
            after < 0.5 * before,
            "the refill went from {before} to {after}"
        );
    }

    #[test]
    fn a_vertical_side_ticker_is_detected() {
        let width = 64;
        let height = 48;
        let frame_count = 12;
        let mut frames = smooth_clip(width, height, frame_count);
        let band_x0 = 0usize;
        let band_x1 = 4usize;
        for (frame_index, frame) in frames.iter_mut().enumerate() {
            for y in 0..height {
                for x in band_x0..=band_x1 {
                    frame.samples[y * width + x] =
                        if (x * 13 + y * 29 + frame_index * 17) % 5 < 2 {
                            235
                        } else {
                            30
                        };
                }
            }
        }
        let settings = Settings::default();
        let clip = detect(&frames, &settings).unwrap();
        assert_eq!(
            clip.regions.len(),
            1,
            "the clip carries one overlay, found {}",
            clip.regions.len()
        );
        let region = &clip.regions[0];
        assert_eq!(region.kind, RegionKind::Ticker);
        assert_eq!(
            region.bounds,
            Bounds {
                x0: band_x0,
                y0: 0,
                x1: band_x1,
                y1: height - 1
            }
        );
        assert_eq!(region.pixel_count, (band_x1 - band_x0 + 1) * height);

        let out = reconstruct(&frames, &clip, &settings).unwrap();
        let mut before = 0.0f64;
        let mut after = 0.0f64;
        for (index, frame) in frames.iter().enumerate() {
            for y in 0..height {
                for x in 0..width {
                    let p = y * width + x;
                    let truth = smooth_level(x, y) as f64;
                    if x <= band_x1 {
                        before += (frame.samples[p] as f64 - truth).abs();
                        after += (out[index].samples[p] as f64 - truth).abs();
                    } else {
                        assert_eq!(
                            out[index].samples[p],
                            frame.samples[p],
                            "a pixel beside the band moved at {x},{y}"
                        );
                    }
                }
            }
        }
        assert!(
            after < 0.5 * before,
            "the refill went from {before} to {after}"
        );
    }

    #[test]
    fn a_centred_static_element_is_classified_as_a_hud() {
        let width = 64;
        let height = 48;
        let frame_count = 12;
        let mut frames = moving_clip(width, height, frame_count);
        let (x0, y0, x1, y1) = (26usize, 20usize, 38usize, 28usize);
        for frame in &mut frames {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    frame.samples[y * width + x] = 60;
                }
            }
        }
        let settings = Settings::default();
        let clip = detect(&frames, &settings).unwrap();
        assert_eq!(
            clip.regions.len(),
            1,
            "the clip carries one overlay, found {}",
            clip.regions.len()
        );
        let region = &clip.regions[0];
        assert_eq!(region.kind, RegionKind::Hud);
        assert!(region.opacity >= 240);

        let out = reconstruct(&frames, &clip, &settings).unwrap();
        let mut before = 0.0f64;
        let mut after = 0.0f64;
        for (index, frame) in frames.iter().enumerate() {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let p = y * width + x;
                    let truth = moving_level(x, y, index) as f64;
                    before += (frame.samples[p] as f64 - truth).abs();
                    after += (out[index].samples[p] as f64 - truth).abs();
                }
            }
        }
        assert!(
            after < before,
            "the refill went from {before} to {after}"
        );
    }

    #[test]
    fn a_fully_static_clip_reports_no_regions() {
        let frames = still_clip(32, 24, 8);
        let settings = Settings::default();
        let clip = detect(&frames, &settings).unwrap();
        assert!(
            clip.regions.is_empty(),
            "the static clip carried {} regions",
            clip.regions.len()
        );
        let out = reconstruct(&frames, &clip, &settings).unwrap();
        for (index, frame) in frames.iter().enumerate() {
            assert_eq!(out[index].samples, frame.samples);
        }
    }

    #[test]
    fn an_all_covered_frame_falls_back_to_the_temporal_mean() {
        let width = 8;
        let height = 8;
        let frames = vec![
            LumaFrame::solid(width, height, 100),
            LumaFrame::solid(width, height, 140),
        ];
        let count = width * height;
        let clip = OverlayClip {
            width,
            height,
            regions: vec![Region {
                kind: RegionKind::Hud,
                bounds: Bounds {
                    x0: 0,
                    y0: 0,
                    x1: width - 1,
                    y1: height - 1,
                },
                opacity: 255,
                pixel_count: count,
                mean_change: 0.0,
                ring_change: 0.0,
            }],
            region_of_pixel: vec![0; count],
            present_in_frame: vec![vec![true; count]; 2],
        };
        let out = reconstruct(&frames, &clip, &Settings::default()).unwrap();
        for frame in &out {
            for p in 0..count {
                assert!(
                    (frame.samples[p] as i32 - 120).abs() <= 1,
                    "the fallback carried {}",
                    frame.samples[p]
                );
            }
        }
    }

    #[test]
    fn the_same_input_always_produces_the_same_output() {
        let width = 64;
        let height = 48;
        let frame_count = 12;
        let mut frames = moving_clip(width, height, frame_count);
        for (index, frame) in frames.iter_mut().enumerate() {
            for y in 2..=11 {
                for x in 2..=17 {
                    frame.samples[y * width + x] = 200;
                }
            }
            for y in 42..=47 {
                for x in 0..width {
                    frame.samples[y * width + x] =
                        if (x * 13 + y * 29 + index * 17) % 5 < 2 {
                            235
                        } else {
                            30
                        };
                }
            }
        }
        let settings = Settings::default();
        let first = remove_overlays(&frames, &settings).unwrap();
        let second = remove_overlays(&frames, &settings).unwrap();
        assert_eq!(first.clip, second.clip);
        assert_eq!(first.frames, second.frames);
        assert_ne!(first.frames[0].samples, frames[0].samples);
    }

    #[test]
    fn the_measurement_helpers_agree_with_hand_computed_values() {
        // The opacity read: half the variance through is half the layer.
        let alpha = opacity_from_spreads(15.5, 31.0, 2.0);
        assert!(
            (alpha - 0.5).abs() < 0.01,
            "the measured alpha was {alpha}"
        );
        assert_eq!(opacity_from_spreads(0.0, 31.0, 2.0), 1.0);
        assert_eq!(opacity_from_spreads(40.0, 31.0, 2.0), 0.0);
        // A ring below the floor answers the opaque end.
        assert_eq!(opacity_from_spreads(5.0, 1.0, 2.0), 1.0);

        // The population spread of two levels.
        let pair = vec![
            LumaFrame {
                width: 1,
                height: 1,
                samples: vec![100],
            },
            LumaFrame {
                width: 1,
                height: 1,
                samples: vec![200],
            },
        ];
        let stats = temporal_stats_source(FrameSource::Luma(&pair), &SerialExec).unwrap();
        assert!((stats.mean[0] - 150.0).abs() < 1e-9);
        assert!((stats.std[0] - 50.0).abs() < 1e-9);

        // The densest cluster reads the majority level, not the extremes.
        let mut values: Vec<u8> = vec![10, 10, 10, 200, 201, 202];
        let (cluster, count) = densest_cluster(&mut values, 3.0);
        assert!((cluster - 10.0).abs() < 1e-9, "the cluster carried {cluster}");
        assert_eq!(count, 3);
        let mut spread: Vec<u8> = vec![10, 12, 14, 200];
        let (cluster, count) = densest_cluster(&mut spread, 3.0);
        assert!((cluster - 12.0).abs() < 1e-9, "the cluster carried {cluster}");
        assert_eq!(count, 3);

        // The median holds its middle and the mean its balance.
        assert_eq!(median_of(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median_of(&[]), 0.0);
        assert_eq!(mean_of([10.0f64, 20.0, 30.0]), 20.0);
        let none: Vec<f64> = Vec::new();
        assert_eq!(mean_of(none), 0.0);

        // The kind read: a corner is a bug, the centre is a hud.
        let settings = Settings::default();
        let corner = Bounds {
            x0: 2,
            y0: 2,
            x1: 20,
            y1: 14,
        };
        assert_eq!(classify_kind(&corner, 64, 48, &settings), RegionKind::Bug);
        let centre = Bounds {
            x0: 26,
            y0: 20,
            x1: 38,
            y1: 28,
        };
        assert_eq!(classify_kind(&centre, 64, 48, &settings), RegionKind::Hud);
    }

    #[test]
    fn the_morphology_grows_and_shrinks_a_mask_by_the_radius() {
        let width = 9;
        let height = 9;
        let mut mask = vec![false; width * height];
        for y in 3..=5 {
            for x in 3..=5 {
                mask[y * width + x] = true;
            }
        }
        let grown = dilate(&mask, width, height, 2);
        let mut grown_count = 0usize;
        for y in 0..height {
            for x in 0..width {
                let expected = x >= 1 && x <= 7 && y >= 1 && y <= 7;
                assert_eq!(grown[y * width + x], expected, "the dilate at {x},{y}");
                if grown[y * width + x] {
                    grown_count += 1;
                }
            }
        }
        assert_eq!(grown_count, 49);
        let shrunk = erode(&grown, width, height, 2);
        assert_eq!(shrunk, mask);

        // The close bridges a one-pixel gap and leaves the outer shape alone.
        let mut gapped = vec![false; width * height];
        for y in 3..=5 {
            for x in 2..=3 {
                gapped[y * width + x] = true;
            }
            for x in 5..=6 {
                gapped[y * width + x] = true;
            }
        }
        let closed = close(&gapped, width, height, 1);
        for y in 0..height {
            for x in 0..width {
                let expected = x >= 2 && x <= 6 && y >= 3 && y <= 5;
                assert_eq!(closed[y * width + x], expected, "the close at {x},{y}");
            }
        }

        // The open deletes an isolated noise pixel and leaves a solid region
        // of its outer shape alone.
        let mut specked = vec![false; width * height];
        for y in 3..=5 {
            for x in 3..=5 {
                specked[y * width + x] = true;
            }
        }
        specked[0] = true;
        let opened = open(&specked, width, height, 1);
        assert!(!opened[0], "the open deletes the isolated pixel");
        for y in 3..=5 {
            for x in 3..=5 {
                assert!(opened[y * width + x], "the open keeps the solid block at {x},{y}");
            }
        }
        assert_eq!(
            opened.iter().filter(|v| **v).count(),
            9,
            "the open leaves only the solid block"
        );
    }

    #[test]
    fn the_component_scan_separates_and_bounds_each_blob() {
        let width = 8;
        let height = 8;
        let mut mask = vec![false; width * height];
        for y in 1..=2 {
            for x in 1..=2 {
                mask[y * width + x] = true;
            }
        }
        for y in 5..=6 {
            for x in 5..=6 {
                mask[y * width + x] = true;
            }
        }
        let found = components(&mask, width, height);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].len(), 4);
        assert_eq!(found[1].len(), 4);
        let bounds_a = bounds_of(&found[0], width);
        assert_eq!(
            bounds_a,
            Bounds {
                x0: 1,
                y0: 1,
                x1: 2,
                y1: 2
            }
        );
        let bounds_b = bounds_of(&found[1], width);
        assert_eq!(
            bounds_b,
            Bounds {
                x0: 5,
                y0: 5,
                x1: 6,
                y1: 6
            }
        );

        // Two pixels that touch only at a corner stay apart.
        let mut diagonal = vec![false; width * height];
        diagonal[1 * width + 1] = true;
        diagonal[2 * width + 2] = true;
        assert_eq!(components(&diagonal, width, height).len(), 2);
    }

    #[test]
    fn the_edge_band_finds_the_run_that_touches_the_edge() {
        let settings = Settings {
            ticker_activity: 16.0,
            ticker_min_rows: 2,
            ticker_max_height_fraction: 0.5,
            ..Settings::default()
        };
        let activity = [30.0, 30.0, 20.0, 5.0, 0.0, 0.0];
        assert_eq!(edge_band(&activity, 6, &settings, false), Some((0, 2)));
        // A quiet edge answers nothing.
        assert_eq!(edge_band(&[30.0, 30.0, 0.0], 3, &settings, true), None);
        // The cap holds the band inside the largest fraction.
        let busy = [30.0; 10];
        assert_eq!(edge_band(&busy, 10, &settings, false), Some((0, 4)));
    }

    #[test]
    fn degenerate_geometries_and_settings_are_refused() {
        let width = 8;
        let height = 6;
        let frames = vec![
            LumaFrame::solid(width, height, 128),
            LumaFrame::solid(width, height, 128),
        ];

        // A single frame carries no temporal evidence.
        let error = detect(&frames[..1], &Settings::default()).unwrap_err();
        assert!(error.contains("at least 2 frames"), "{error}");
        // An empty clip is refused.
        let error = detect(&[], &Settings::default()).unwrap_err();
        assert!(error.contains("no frames"), "{error}");
        // Frames that disagree on geometry are refused.
        let mut mismatched = frames.clone();
        mismatched.push(LumaFrame::solid(width + 1, height, 128));
        let error = detect(&mismatched, &Settings::default()).unwrap_err();
        assert!(error.contains("disagree on geometry"), "{error}");
        // A plane of the wrong size is refused.
        let mut short = frames.clone();
        short[0].samples.pop();
        let error = detect(&short, &Settings::default()).unwrap_err();
        assert!(error.contains("luma plane"), "{error}");
        // A frame with no pixels is refused.
        let empty = LumaFrame::new(0, 0);
        assert!(empty.validate().is_err());
        let error = detect(&[empty.clone(), empty], &Settings::default()).unwrap_err();
        assert!(error.contains("at least one pixel"), "{error}");

        // The setting gates.
        let mut settings = Settings::default();
        settings.change_threshold = -1.0;
        assert!(settings
            .validate()
            .unwrap_err()
            .contains("change_threshold"));
        settings = Settings::default();
        settings.relative_change = 1.5;
        assert!(settings.validate().unwrap_err().contains("relative_change"));
        settings = Settings::default();
        settings.min_region_area = 0;
        assert!(settings.validate().unwrap_err().contains("min_region_area"));
        settings = Settings::default();
        settings.max_region_fraction = 0.0;
        assert!(settings.validate().unwrap_err().contains("max_region_fraction"));
        settings = Settings::default();
        settings.temporal_half_life = 0.0;
        assert!(settings
            .validate()
            .unwrap_err()
            .contains("temporal_half_life"));
        settings = Settings::default();
        settings.inpaint_radius = 0;
        assert!(settings.validate().unwrap_err().contains("inpaint_radius"));
        settings = Settings::default();
        settings.inpaint_radius = MAX_INPAINT_RADIUS + 1;
        assert!(settings.validate().unwrap_err().contains("inpaint_radius"));
        settings = Settings::default();
        settings.inpaint_iterations = MAX_INPAINT_ITERATIONS + 1;
        assert!(settings.validate().unwrap_err().contains("inpaint_iterations"));
        settings = Settings::default();
        settings.ring_margin = MAX_RING_MARGIN + 1;
        assert!(settings.validate().unwrap_err().contains("ring_margin"));

        // A map that does not match the clip is refused.
        let mut clip = detect(&frames, &Settings::default()).unwrap();
        clip.width = width + 1;
        assert!(reconstruct(&frames, &clip, &Settings::default())
            .unwrap_err()
            .contains("overlay map"));
        clip = detect(&frames, &Settings::default()).unwrap();
        clip.present_in_frame.pop();
        assert!(reconstruct(&frames, &clip, &Settings::default())
            .unwrap_err()
            .contains("presence planes"));

        // A one-pixel picture survives the whole path.
        let tiny = vec![
            LumaFrame::solid(1, 1, 10),
            LumaFrame::solid(1, 1, 200),
        ];
        let clip = detect(&tiny, &Settings::default()).unwrap();
        assert!(clip.regions.is_empty());
        let out = reconstruct(&tiny, &clip, &Settings::default()).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].samples.len(), 1);
    }

    #[test]
    fn the_presets_validate_and_the_tape_one_relaxes_the_noise_gates() {
        let screen = Settings::screen_capture();
        let tape = Settings::tape_restoration();
        screen.validate().unwrap();
        tape.validate().unwrap();
        assert_eq!(screen.change_threshold, Settings::default().change_threshold);
        assert_eq!(screen.inpaint_radius, Settings::default().inpaint_radius);
        assert!(tape.change_threshold > screen.change_threshold);
        assert!(tape.ring_noise_floor > screen.ring_noise_floor);
        assert!(tape.inpaint_radius > screen.inpaint_radius);
        assert!(tape.inpaint_iterations > screen.inpaint_iterations);
        assert!(tape.temporal_half_life > screen.temporal_half_life);
    }

    #[test]
    fn the_module_holds_no_unsafe_and_launches_no_external_program() {
        let source = include_str!("overlay_removal.rs");
        let product = source
            .split_once("#[cfg(test)]")
            .map(|(head, _tail)| head)
            .unwrap_or(source);
        for needle in [
            "unsafe {",
            "unsafe fn",
            "unsafe impl",
            "process::",
            "Command",
            "extern crate",
            "use crate::",
            "std::thread",
            "HashMap",
        ] {
            assert!(
                !product.contains(needle),
                "the product section carries {needle:?}"
            );
        }
    }
}