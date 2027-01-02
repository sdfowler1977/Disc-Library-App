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
        refuse("dilate_radius", self.dilate_radius > 64)?;
        refuse("ring_margin", self.ring_margin < 1)?;
        refuse("corner_margin_fraction", !(self.corner_margin_fraction.is_finite() && self.corner_margin_fraction > 0.0 && self.corner_margin_fraction < 1.0))?;
        refuse("ticker_activity", !(self.ticker_activity.is_finite() && self.ticker_activity >= 0.0))?;
        refuse("ticker_min_rows", self.ticker_min_rows < 1)?;
        refuse("ticker_max_height_fraction", !(self.ticker_max_height_fraction.is_finite() && self.ticker_max_height_fraction > 0.0 && self.ticker_max_height_fraction <= 1.0))?;
        refuse("intermittent_shift", !(self.intermittent_shift.is_finite() && self.intermittent_shift >= 1.0))?;
        refuse("intermittent_band", !(self.intermittent_band.is_finite() && self.intermittent_band >= 0.5))?;
        refuse("intermittent_min_frames", self.intermittent_min_frames < 2)?;
        refuse("temporal_half_life", !(self.temporal_half_life.is_finite() && self.temporal_half_life > 0.0))?;
        refuse("inpaint_radius", self.inpaint_radius < 1)?;
        refuse("inpaint_iterations", self.inpaint_iterations < 1)?;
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

fn temporal_stats(frames: &[LumaFrame]) -> TemporalStats {
    let width = frames[0].width;
    let height = frames[0].height;
    let count = width.saturating_mul(height);
    let mut mean = vec![0.0f64; count];
    let mut m2 = vec![0.0f64; count];
    for (index, frame) in frames.iter().enumerate() {
        let n = (index + 1) as f64;
        for p in 0..count {
            let v = frame.samples[p] as f64;
            let d = v - mean[p];
            mean[p] += d / n;
            m2[p] += d * (v - mean[p]);
        }
    }
    let std = m2
        .iter()
        .map(|v| (v.max(0.0) / frames.len() as f64).sqrt())
        .collect();
    TemporalStats { mean, std }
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
    settings.validate()?;
    let (width, height) = check_frames(frames, 2, "the overlay detection")?;
    let count = width.saturating_mul(height);
    let frames_total = frames.len();
    let stats = temporal_stats(frames);

    let mut regions: Vec<Region> = Vec::new();
    let mut region_of_pixel = vec![NO_REGION; count];
    let mut present_in_frame = vec![vec![false; count]; frames_total];

    // The quiet-region pass: a pixel is a candidate when its temporal
    // spread sits at or below the absolute threshold, or at or below the
    // clip-wide median scaled by the relative gate. A layer of opacity `a`
    // over moving content lets `(1 - a)` of the variance through, so the
    // relative gate is what catches the semi-transparent layers.
    let clip_median_std = median_of(&stats.std);
    let mut candidate = vec![false; count];
    for p in 0..count {
        candidate[p] = stats.std[p] <= settings.change_threshold
            || stats.std[p] <= settings.relative_change * clip_median_std;
    }
    let closed = close(&candidate, width, height, settings.dilate_radius);
    for pixels in components(&closed, width, height) {
        if pixels.len() < settings.min_region_area {
            continue;
        }
        if (pixels.len() as f64) > settings.max_region_fraction * (count as f64) {
            continue;
        }
        let mut mask = vec![false; count];
        for p in &pixels {
            mask[*p] = true;
        }
        let ring_mask = dilate(&mask, width, height, settings.ring_margin);
        let ring: Vec<usize> = (0..count)
            .filter(|p| ring_mask[*p] && !mask[*p])
            .collect();
        let core: Vec<usize> = pixels.iter().copied().filter(|p| candidate[*p]).collect();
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
        let alpha = opacity_from_spreads(region_std, ring_std, settings.ring_noise_floor);
        let bounds = bounds_of(&pixels, width);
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
    // and claim the active bands anchored to the top and bottom edges.
    let mut row_acc = vec![0.0f64; height];
    for pair in 1..frames_total {
        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                let delta = (frames[pair].samples[row + x] as f64
                    - frames[pair - 1].samples[row + x] as f64)
                    .abs();
                row_acc[y] += delta;
            }
        }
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
    let mut col_acc_free = vec![0.0f64; width];
    let mut col_counts = vec![0usize; width];
    for pair in 1..frames_total {
        for y in 0..height {
            if claimed_rows[y] {
                continue;
            }
            let row = y * width;
            for x in 0..width {
                let delta = (frames[pair].samples[row + x] as f64
                    - frames[pair - 1].samples[row + x] as f64)
                    .abs();
                col_acc_free[x] += delta;
                col_counts[x] += 1;
            }
        }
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
    // overlay covers.
    let mut cluster_mean = vec![0.0f64; count];
    let mut intermittent_candidate = vec![false; count];
    for p in 0..count {
        let mut column: Vec<u8> = frames.iter().map(|f| f.samples[p]).collect();
        let (cluster, _) = densest_cluster(&mut column, settings.intermittent_band);
        cluster_mean[p] = cluster;
        let shift = (stats.mean[p] - cluster).abs();
        let mut outliers = 0usize;
        for frame in frames {
            if (frame.samples[p] as f64 - cluster).abs() >= settings.intermittent_shift {
                outliers += 1;
            }
        }
        let clean = frames_total - outliers;
        intermittent_candidate[p] = shift >= settings.intermittent_shift
            && outliers >= settings.intermittent_min_frames
            && outliers < clean
            && clean >= 2;
    }
    let closed_intermittent =
        close(&intermittent_candidate, width, height, settings.dilate_radius);
    for pixels in components(&closed_intermittent, width, height) {
        if pixels.len() < settings.min_region_area {
            continue;
        }
        let mut claimed_pixels = Vec::new();
        let id = regions.len() as u32;
        for p in &pixels {
            if region_of_pixel[*p] != NO_REGION {
                continue;
            }
            region_of_pixel[*p] = id;
            claimed_pixels.push(*p);
        }
        if claimed_pixels.is_empty() {
            continue;
        }
        for t in 0..frames_total {
            for p in &claimed_pixels {
                if (frames[t].samples[*p] as f64 - cluster_mean[*p]).abs()
                    >= settings.intermittent_shift
                {
                    present_in_frame[t][*p] = true;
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
        let bounds = bounds_of(&pixels, width);
        let kind = classify_kind(&bounds, width, height, settings);
        regions.push(Region {
            kind,
            bounds,
            opacity: 255,
            pixel_count: claimed_pixels.len(),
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

/// Refills every pixel the known mask leaves out by an edge-aware
/// diffusion: each pass moves every open pixel towards the weighted mean of
/// its neighbourhood, with the weights falling off with distance and cut by
/// the gradient at the neighbour, so the fill stops at strong edges instead
/// of smearing across them. The sweep direction alternates every pass, which
/// keeps the result independent of where the fill started.
fn diffuse(
    values: &mut [f64],
    known: &[bool],
    width: usize,
    height: usize,
    settings: &Settings,
) {
    let count = width.saturating_mul(height);
    // Seed every open pixel with the nearest known value so the first sweep
    // has something to read even deep inside a large hole.
    let mut seed = vec![usize::MAX; count];
    for p in 0..count {
        if known[p] {
            seed[p] = p;
        }
    }
    for y in 0..height {
        for x in 0..width {
            let p = y * width + x;
            if known[p] {
                continue;
            }
            if y > 0 && seed[p - width] != usize::MAX {
                seed[p] = seed[p - width];
            } else if x > 0 && seed[p - 1] != usize::MAX {
                seed[p] = seed[p - 1];
            }
        }
    }
    for y in (0..height).rev() {
        for x in (0..width).rev() {
            let p = y * width + x;
            if known[p] || seed[p] != usize::MAX {
                continue;
            }
            if y + 1 < height && seed[p + width] != usize::MAX {
                seed[p] = seed[p + width];
            } else if x + 1 < width && seed[p + 1] != usize::MAX {
                seed[p] = seed[p + 1];
            }
        }
    }
    for p in 0..count {
        if known[p] || seed[p] != usize::MAX {
            continue;
        }
        // A pixel no sweep reached: brute-force the nearest known one.
        let px = (p % width) as i64;
        let py = (p / width) as i64;
        let mut best = usize::MAX;
        let mut best_dist = f64::MAX;
        for q in 0..count {
            if !known[q] {
                continue;
            }
            let dx = (q % width) as i64 - px;
            let dy = (q / width) as i64 - py;
            let dist = (dx * dx + dy * dy) as f64;
            if dist < best_dist {
                best_dist = dist;
                best = q;
            }
        }
        seed[p] = best;
    }
    for p in 0..count {
        if !known[p] && seed[p] != usize::MAX {
            values[p] = values[seed[p]];
        }
    }

    let radius = settings.inpaint_radius as i64;
    let radius_f = settings.inpaint_radius as f64;
    let sigma2 = radius_f * radius_f * 0.5;
    let conductance2 = settings.inpaint_conductance * settings.inpaint_conductance;
    for pass in 0..settings.inpaint_iterations {
        let backward = pass % 2 == 1;
        let mut max_delta = 0.0f64;
        let y_range: Vec<usize> = if backward {
            (0..height).rev().collect()
        } else {
            (0..height).collect()
        };
        for y in y_range {
            let x_range: Vec<usize> = if backward {
                (0..width).rev().collect()
            } else {
                (0..width).collect()
            };
            for x in x_range {
                let p = y * width + x;
                if known[p] {
                    continue;
                }
                let mut acc = 0.0f64;
                let mut total = 0.0f64;
                for dy in -radius..=radius {
                    let ny = y as i64 + dy;
                    if ny < 0 || ny >= height as i64 {
                        continue;
                    }
                    let nyu = ny as usize;
                    for dx in -radius..=radius {
                        let nx = x as i64 + dx;
                        if nx < 0 || nx >= width as i64 {
                            continue;
                        }
                        let d2 = (dx * dx + dy * dy) as f64;
                        if d2 > radius_f * radius_f {
                            continue;
                        }
                        let nxu = nx as usize;
                        let q = nyu * width + nxu;
                        // The gradient at the neighbour, central differences
                        // clamped at the picture edge.
                        let xm = if nx > 0 { nx - 1 } else { 0 } as usize;
                        let xp = if nx + 1 < width as i64 { nx + 1 } else { width as i64 - 1 } as usize;
                        let ym = if ny > 0 { ny - 1 } else { 0 } as usize;
                        let yp = if ny + 1 < height as i64 { ny + 1 } else { height as i64 - 1 } as usize;
                        let gx = (values[nyu * width + xp] - values[nyu * width + xm]) * 0.5;
                        let gy = (values[yp * width + nxu] - values[ym * width + nxu]) * 0.5;
                        let g2 = gx * gx + gy * gy;
                        let conductance = conductance2 / (conductance2 + g2);
                        let weight = (-d2 / sigma2).exp() * conductance;
                        acc += weight * values[q];
                        total += weight;
                    }
                }
                if total > 0.0 {
                    let next = acc / total;
                    max_delta = max_delta.max((next - values[p]).abs());
                    values[p] = next;
                }
            }
        }
        if max_delta < settings.inpaint_epsilon {
            break;
        }
    }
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
    // layer itself carries, read from the mean the region shows against the
    // mean of the ring that surrounds it.
    let mut unmix_overlay: Vec<Vec<f64>> = vec![Vec::new(); clip.regions.len()];
    for (index, region) in clip.regions.iter().enumerate() {
        let alpha = region.opacity as f64 / 255.0;
        if !(0.02..0.98).contains(&alpha) {
            continue;
        }
        let mut mask = vec![false; count];
        for p in 0..count {
            if clip.region_of_pixel[p] == index as u32 {
                mask[p] = true;
            }
        }
        let ring_mask = dilate(&mask, width, height, settings.ring_margin);
        let ring_mean = mean_of(
            (0..count)
                .filter(|p| ring_mask[*p] && !mask[*p])
                .map(|p| temporal_mean[p]),
        );
        let mut overlay = vec![0.0f64; count];
        for p in 0..count {
            if mask[p] {
                overlay[p] = ((temporal_mean[p] - (1.0 - alpha) * ring_mean) / alpha).clamp(0.0, 255.0);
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
            let alpha = clip.regions[id as usize].opacity as f64 / 255.0;
            if (0.02..0.98).contains(&alpha) {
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

