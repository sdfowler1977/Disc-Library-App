//! Deterministic framing for pictures: black-bar measurement, multi-display
//! capture bounds and an optional peer refinement of the crop.
//!
//! The measurement is the authority. It reads one luma plane, finds the
//! black bars a picture carries, aligns every cropped side to even pixels
//! and returns the content rectangle the crop leaves. A desktop layout is
//! measured the same way: every display scales by its own density and the
//! capture bounds never cover a display that carries no picture.
//!
//! A configured peer may tighten the crop, inside the bounds the engine
//! sets, and only that: the engine executes what it measures. With no peer
//! configured the product frames every picture exactly as it measures, and
//! the answer says the AI door is closed.
use base64::{engine::general_purpose::STANDARD as B64, Engine};
use crate::ai_providers;
use crate::autopilot::{Advisor, AiRouter, DecisionSource, VerifiedProposal};
use crate::disc::R;
use crate::scene_qc::{label_of, pictures_of, Borders, CropKind, Picture};
use serde_json::{json, Value as V};
use std::fs;
use std::path::{Path, PathBuf};

/// A borrowed picture the measurement reads: one luma plane.
#[derive(Clone, Copy)]
pub struct Frame<'a> {
    width: u32,
    height: u32,
    luma: &'a [u8],
}

impl<'a> Frame<'a> {
    /// A frame view over a luma plane, checked against its claimed size.
    pub fn new(width: u32, height: u32, luma: &'a [u8]) -> R<Self> {
        if width == 0 || height == 0 {
            return Err("The picture has no size".to_owned());
        }
        if luma.len() != width as usize * height as usize {
            return Err("The luma plane does not match the picture size".to_owned());
        }
        Ok(Self {
            width,
            height,
            luma,
        })
    }

    /// The frame view of a decoded picture.
    pub fn of_picture(picture: &'a Picture) -> R<Self> {
        Self::new(picture.width, picture.height, &picture.luma)
    }

    /// The width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The sum and luma spread of one row.
    fn row_stats(&self, y: u32) -> (u64, u16) {
        let start = y as usize * self.width as usize;
        sum_spread(&self.luma[start..start + self.width as usize])
    }

    /// The sum and luma spread of one column.
    fn column_stats(&self, x: u32) -> (u64, u16) {
        let mut sum = 0u64;
        let mut min = u8::MAX;
        let mut max = 0u8;
        let step = self.width as usize;
        let mut index = x as usize;
        for _ in 0..self.height {
            let value = self.luma[index];
            sum += u64::from(value);
            if value < min {
                min = value;
            }
            if value > max {
                max = value;
            }
            index += step;
        }
        (sum, u16::from(max) - u16::from(min))
    }
}

/// The sum and luma spread of one luma line.
fn sum_spread(line: &[u8]) -> (u64, u16) {
    let mut sum = 0u64;
    let mut min = u8::MAX;
    let mut max = 0u8;
    for &value in line {
        sum += u64::from(value);
        if value < min {
            min = value;
        }
        if value > max {
            max = value;
        }
    }
    (sum, u16::from(max) - u16::from(min))
}

/// The measured knobs of the framing pass. Every value is a limit the
/// measurement applies; none of them is a guess about the content.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The mean luma at or below which a line counts as black.
    pub black_luma: u8,
    /// The widest luma spread a black line may carry.
    pub black_spread: u8,
    /// The shortest bar that counts, in pixels.
    pub min_bar: u32,
    /// The largest share of one side a bar may take, in percent.
    pub max_bar_percent: u32,
    /// The largest total share of one dimension a peer may give up, in percent.
    pub peer_max_shrink_percent: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            black_luma: 24,
            black_spread: 12,
            min_bar: 2,
            max_bar_percent: 45,
            peer_max_shrink_percent: 50,
        }
    }
}

/// A rectangle in pixels, even on every edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureBounds {
    /// The left edge.
    pub x: i32,
    /// The top edge.
    pub y: i32,
    /// The width.
    pub width: u32,
    /// The height.
    pub height: u32,
}

impl CaptureBounds {
    /// The area in pixels.
    pub fn area(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    /// Whether a point lies inside the rectangle.
    pub fn holds(&self, point: (i32, i32)) -> bool {
        let (x, y) = point;
        x >= self.x
            && y >= self.y
            && (x - self.x) < self.width as i32
            && (y - self.y) < self.height as i32
    }

    /// The rectangle as JSON.
    pub fn to_value(&self) -> V {
        json!({"x": self.x, "y": self.y, "width": self.width, "height": self.height})
    }
}

/// One display in the desktop layout, as the system reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Display {
    /// The left edge in logical desktop coordinates.
    pub x: i32,
    /// The top edge in logical desktop coordinates.
    pub y: i32,
    /// The width in logical pixels.
    pub width: u32,
    /// The height in logical pixels.
    pub height: u32,
    /// The density scale as a percentage; 100 carries no scaling.
    pub scale_percent: u32,
}

impl Display {
    /// The display's rectangle as the desktop reports it, aligned to even
    /// pixels.
    ///
    /// A desktop that reports the pixels of each display needs no scaling:
    /// measuring it a second time would move it away from where it stands
    /// and open a hole between two displays of different densities. The
    /// near edge rounds down and the far edge rounds down as well, so the
    /// rectangle stays inside the display it measures.
    pub fn reported(&self) -> CaptureBounds {
        let left = i64::from(self.x) & !1;
        let top = i64::from(self.y) & !1;
        let width = (i64::from(self.width) & !1).max(0) as u32;
        let height = (i64::from(self.height) & !1).max(0) as u32;
        CaptureBounds {
            x: left as i32,
            y: top as i32,
            width,
            height,
        }
    }

    /// The display's rectangle in physical pixels.
    ///
    /// Each edge is scaled by the display's own density and aligned to
    /// even pixels: the near edges round up and the far edges round down,
    /// so the rectangle never reaches past the display's own pixels and
    /// every edge stays on the even grid. A display whose scaled size
    /// collapses, or whose density is zero, carries no rectangle.
    pub fn physical(&self) -> Option<CaptureBounds> {
        let scale = i64::from(self.scale_percent);
        if scale == 0 {
            return None;
        }
        let left = scale_edge(i64::from(self.x) * scale, true);
        let right = scale_edge((i64::from(self.x) + i64::from(self.width)) * scale, false);
        let top = scale_edge(i64::from(self.y) * scale, true);
        let bottom = scale_edge((i64::from(self.y) + i64::from(self.height)) * scale, false);
        if right <= left || bottom <= top {
            return None;
        }
        let width = right - left;
        let height = bottom - top;
        if width > u32::MAX as i64 || height > u32::MAX as i64 {
            return None;
        }
        Some(CaptureBounds {
            x: left as i32,
            y: top as i32,
            width: width as u32,
            height: height as u32,
        })
    }
}

/// One scaled edge, aligned to even pixels. The near edge rounds up and
/// the far edge rounds down, so a scaled rectangle stays inside the
/// display it measures.
fn scale_edge(value: i64, near: bool) -> i64 {
    let scaled = if near {
        div_ceil(value, 100)
    } else {
        div_floor(value, 100)
    };
    if near {
        (scaled + 1) & !1
    } else {
        scaled & !1
    }
}

/// Division rounded up, for any sign.
fn div_ceil(value: i64, divisor: i64) -> i64 {
    let quotient = value.div_euclid(divisor);
    if value.rem_euclid(divisor) == 0 {
        quotient
    } else {
        quotient + 1
    }
}

/// Division rounded down, for any sign.
fn div_floor(value: i64, divisor: i64) -> i64 {
    value.div_euclid(divisor)
}

/// The display that carries a point in logical desktop coordinates —
/// the focus selector of the layout.
///
/// The first display in the layout carries the point when displays
/// overlap. A point outside every display carries nothing.
pub fn display_at(displays: &[Display], x: i32, y: i32) -> Option<usize> {
    displays.iter().position(|display| {
        let dx = i64::from(x) - i64::from(display.x);
        let dy = i64::from(y) - i64::from(display.y);
        dx >= 0 && dy >= 0 && dx < i64::from(display.width) && dy < i64::from(display.height)
    })
}

/// The capture bounds of a layout: the largest rectangle that carries no
/// black display, measured in the space the layout is measured in.
///
/// A display that is not active carries no picture, and the rectangle
/// never covers one: every part of it lies on a display that is active.
/// The result is the largest such rectangle; when several measure the
/// same, the one closest to the top left wins. A layout whose active list
/// disagrees with the displays, or whose active displays carry no
/// rectangle at all, is an error.
pub fn capture_bounds(
    displays: &[Display],
    space: CoordinateSpace,
    active: &[bool],
) -> R<CaptureBounds> {
    let layout = DisplayLayout::new(displays, space);
    layout.capture_bounds(active)
}

/// The space the desktop of this platform reports its bounds in.
///
/// A desktop that is per monitor aware hands the bounds of a display out in
/// the pixels of that display, so they are measured as they stand and a
/// desktop with two densities has one gapless picture. A desktop that
/// hands them out in the units of the screen that draws them is measured by
/// the density of each display.
pub fn desktop_space() -> CoordinateSpace {
    if crate::screen_capture::basic::display_bounds_are_physical() {
        CoordinateSpace::Physical
    } else {
        CoordinateSpace::Scaled
    }
}

/// The largest rectangle that lies on the given displays and on nothing
/// else.
///
/// The rectangle never covers a display that carries no picture: every part
/// of it lies on a display that does. The result is the largest such
/// rectangle; when several measure the same, the one closest to the top
/// left wins.
fn bounds_over(rects: &[CaptureBounds]) -> R<CaptureBounds> {
    if rects.is_empty() {
        return Err("No display carries a picture".to_owned());
    }
    let mut xs: Vec<i64> = Vec::new();
    let mut ys: Vec<i64> = Vec::new();
    for rect in rects {
        xs.push(i64::from(rect.x));
        xs.push(i64::from(rect.x) + i64::from(rect.width));
        ys.push(i64::from(rect.y));
        ys.push(i64::from(rect.y) + i64::from(rect.height));
    }
    xs.sort_unstable();
    xs.dedup();
    ys.sort_unstable();
    ys.dedup();
    let nx = xs.len() - 1;
    let ny = ys.len() - 1;
    // One covered cell for every grid cell that lies inside an active
    // display.
    let mut covered = vec![false; nx * ny];
    for rect in rects {
        let left = i64::from(rect.x);
        let right = left + i64::from(rect.width);
        let top = i64::from(rect.y);
        let bottom = top + i64::from(rect.height);
        for (i, &x) in xs.iter().enumerate().take(nx) {
            if x < left || x >= right {
                continue;
            }
            for (j, &y) in ys.iter().enumerate().take(ny) {
                if y >= top && y < bottom {
                    covered[i * ny + j] = true;
                }
            }
        }
    }
    // Prefix sums of the covered cells, so every candidate rectangle can
    // be checked in constant time. The sums are signed: the inclusion
    // step subtracts before it adds.
    let mut prefix = vec![0i64; (nx + 1) * (ny + 1)];
    for i in 0..nx {
        for j in 0..ny {
            prefix[(i + 1) * (ny + 1) + (j + 1)] = prefix[i * (ny + 1) + (j + 1)]
                + prefix[(i + 1) * (ny + 1) + j]
                - prefix[i * (ny + 1) + j]
                + i64::from(covered[i * ny + j]);
        }
    }
    let mut best: Option<CaptureBounds> = None;
    let mut best_area = 0u64;
    for (i1, &x1) in xs.iter().enumerate() {
        for (i2, &x2) in xs.iter().enumerate().skip(i1 + 1) {
            let span = x2 - x1;
            if span > u32::MAX as i64 || x1 > i32::MAX as i64 {
                continue;
            }
            for (j1, &y1) in ys.iter().enumerate() {
                for (j2, &y2) in ys.iter().enumerate().skip(j1 + 1) {
                    let drop = y2 - y1;
                    if drop > u32::MAX as i64 || y1 > i32::MAX as i64 {
                        continue;
                    }
                    let cells = (i2 - i1) * (j2 - j1);
                    let hit = prefix[i2 * (ny + 1) + j2]
                        - prefix[i1 * (ny + 1) + j2]
                        - prefix[i2 * (ny + 1) + j1]
                        + prefix[i1 * (ny + 1) + j1];
                    if hit != cells as i64 {
                        continue;
                    }
                    let bounds = CaptureBounds {
                        x: x1 as i32,
                        y: y1 as i32,
                        width: span as u32,
                        height: drop as u32,
                    };
                    let area = bounds.area();
                    let better = match best {
                        None => true,
                        Some(current) => {
                            area > best_area
                                || (area == best_area
                                    && (bounds.x < current.x
                                        || (bounds.x == current.x && bounds.y < current.y)))
                        }
                    };
                    if better {
                        best = Some(bounds);
                        best_area = area;
                    }
                }
            }
        }
    }
    best.ok_or_else(|| "No display carries a picture".to_owned())
}

/// How the bounds of a layout are measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoordinateSpace {
    /// The bounds are the pixels of the display they belong to. A desktop
    /// that reports the bounds per monitor hands them out this way.
    Physical,
    /// The bounds are the units of the screen that draws them, and every
    /// display scales them by its own density.
    Scaled,
}

/// One display of a layout, measured in physical pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalDisplay {
    /// The display's rectangle in physical pixels, when the display has one.
    pub bounds: Option<CaptureBounds>,
    /// The density the display is measured at, as a percentage.
    pub scale_percent: u32,
}

/// The desktop layout, locked to physical pixels.
///
/// The layout measures every display once. A display whose bounds are the
/// pixels of the display itself is measured as it stands; a display whose
/// bounds are the units of the screen that draws them is measured by its own
/// density. A desktop with two densities has one gapless picture: the
/// physical one, where the displays sit side by side without a hole between
/// them and the capture carries no black padding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplayLayout {
    displays: Vec<PhysicalDisplay>,
}

impl DisplayLayout {
    /// The layout of a desktop, measured in the space its bounds come in.
    ///
    /// The physical space needs no scaling: the bounds are the pixels of
    /// the display they belong to. The scaled space measures every display
    /// by its own density, which is what a desktop that hands out the units
    /// of the screen that draws them asks for.
    pub fn new(displays: &[Display], space: CoordinateSpace) -> DisplayLayout {
        let measured = displays
            .iter()
            .map(|display| PhysicalDisplay {
                bounds: match space {
                    CoordinateSpace::Physical => Some(display.reported()),
                    CoordinateSpace::Scaled => display.physical(),
                },
                scale_percent: display.scale_percent,
            })
            .collect();
        DisplayLayout { displays: measured }
    }

    /// The measured displays, in the order the desktop reports them.
    pub fn displays(&self) -> &[PhysicalDisplay] {
        &self.displays
    }

    /// The capture bounds of the layout: the largest rectangle that carries
    /// no display without a picture, measured in physical pixels.
    ///
    /// A display that is not active carries no picture, and the rectangle
    /// never covers one: every part of it lies on a display that is active.
    /// A layout whose active list disagrees with the displays, or whose
    /// active displays carry no rectangle at all, is an error.
    pub fn capture_bounds(&self, active: &[bool]) -> R<CaptureBounds> {
        if active.len() != self.displays.len() {
            return Err("The layout and the active list disagree".to_owned());
        }
        let rects: Vec<CaptureBounds> = self
            .displays
            .iter()
            .zip(active)
            .filter(|(_, on)| **on)
            .filter_map(|(display, _)| display.bounds)
            .collect();
        bounds_over(&rects)
    }
}

/// The energy each display of a layout carries between two pictures.
///
/// The energy of a display is the sum of the luma differences between two
/// pictures inside the display's own rectangle. A display that carries a
/// playing picture moves and carries energy; one that stands still carries
/// none. The measurement needs two pictures of the same size to say so.
pub fn display_energy(
    layout: &DisplayLayout,
    current: &Frame<'_>,
    previous: &Frame<'_>,
    picture: CaptureBounds,
) -> R<Vec<u64>> {
    if current.width() != previous.width() || current.height() != previous.height() {
        return Err("The two pictures differ in size".to_owned());
    }
    let width = current.width() as usize;
    let height = current.height() as usize;
    let mut energy = vec![0u64; layout.displays().len()];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let index = row + x;
            let delta = u64::from(current.luma[index].abs_diff(previous.luma[index]));
            if delta == 0 {
                continue;
            }
            // The picture is the part of the desktop the capture covers, so
            // a pixel of the picture names a point of the desktop.
            let point = (picture.x + x as i32, picture.y + y as i32);
            for (slot, display) in layout.displays().iter().enumerate() {
                let Some(bounds) = display.bounds else {
                    continue;
                };
                if bounds.holds(point) {
                    energy[slot] += delta;
                }
            }
        }
    }
    Ok(energy)
}

/// The share of the picture's energy a display must carry to count as the
/// display that holds the picture, in percent.
const MOVING_SHARE_PERCENT: u64 = 1;

/// The displays of a layout that carry a moving picture.
///
/// The measurement replaces the hand-written active list: a display that
/// carries a picture that moves is active, and one that stands still is
/// not. A picture that stands still as a whole says nothing about where
/// the picture is, so every display stays active.
pub fn moving_displays(energy: &[u64]) -> Vec<bool> {
    let total: u64 = energy.iter().sum();
    if total == 0 {
        return vec![true; energy.len()];
    }
    energy
        .iter()
        .map(|value| value * 100 >= total * MOVING_SHARE_PERCENT)
        .collect()
}

/// The measured crop of one picture: the bars it carries and the content
/// rectangle the crop leaves.
#[derive(Clone, Debug, PartialEq)]
pub struct Crop {
    /// The bars, even on every side.
    pub borders: Borders,
    /// The content rectangle the crop leaves, in picture pixels.
    pub content: CaptureBounds,
}

impl Crop {
    /// Recheck an explicitly accepted rectangle against this source and
    /// the current limits. A previous suggestion never authorizes a write.
    pub(crate) fn accepted_bounds(&self, text: &str, settings: &Settings) -> R<CaptureBounds> {
        let invalid = "accepted_crop needs four even pixel values (x,y,width,height)";
        let mut values = text.split(',').map(|n| n.trim().parse::<u32>());
        let mut next = || values.next().ok_or(invalid)?.map_err(|_| invalid);
        let (x, y, width, height) = (next()?, next()?, next()?, next()?);
        if values.next().is_some() || (x | y | width | height) & 1 != 0 || width == 0 || height == 0 {
            return Err(invalid.into());
        }
        let measured = self.content;
        let allowed = |start: u32, extent: u32, origin: i32, size: u32| {
            let offset = i64::from(start) - i64::from(origin);
            offset >= 0
                && offset + i64::from(extent) <= i64::from(size)
                && u64::from(size - extent) * 100
                    <= u64::from(size) * u64::from(settings.peer_max_shrink_percent)
        };
        if !allowed(x, width, measured.x, measured.width)
            || !allowed(y, height, measured.y, measured.height)
        {
            return Err("accepted_crop exceeds the measured content or the shrink limit".into());
        }
        Ok(CaptureBounds {
            x: i32::try_from(x).map_err(|_| invalid)?,
            y: i32::try_from(y).map_err(|_| invalid)?,
            width,
            height,
        })
    }

    /// The shape of the crop.
    pub fn kind(&self) -> CropKind {
        self.borders.kind()
    }

    /// The crop as JSON.
    pub fn to_value(&self) -> V {
        json!({
            "borders": self.borders.to_value(),
            "kind": self.kind().name(),
            "content": self.content.to_value(),
        })
    }
}

/// The maximum number of frames temporally sampled across a clip during
/// multi-frame bar detection.
pub const MAX_TEMPORAL_SAMPLES: usize = 64;

/// A single-frame measurement paired with its black-frame and luma summary.
#[derive(Clone, Debug, PartialEq)]
struct FrameMeasure {
    index: usize,
    crop: Crop,
    is_black: bool,
    mean_luma: f64,
}

/// The full-frame, zero-border crop for a picture of `(width, height)`.
fn full_frame_crop(width: u32, height: u32) -> Crop {
    Crop {
        borders: Borders::default(),
        content: CaptureBounds {
            x: 0,
            y: 0,
            width: width & !1,
            height: height & !1,
        },
    }
}

/// Measure one picture, returning its borders, whether the whole picture is
/// black or flat dark without a verifiable picture boundary, and its mean luma.
fn measure_frame(index: usize, frame: &Frame<'_>, settings: &Settings) -> FrameMeasure {
    let width = frame.width();
    let height = frame.height();
    let col_is_black = |x: u32| -> bool {
        let (sum, spread) = frame.column_stats(x);
        sum <= u64::from(settings.black_luma) * u64::from(height)
            && u64::from(spread) <= u64::from(settings.black_spread)
    };

    let pixels = (width as usize).saturating_mul(height as usize);
    let (row_flags, col_flags, sum_luma, peak_luma) = if pixels >= 65_536 {
        let topology = crate::media_pipeline::active_topology(
            crate::overrides::accelerators_enabled(),
        );
        let row_indices: Vec<u32> = (0..height).collect();
        let (row_info, _) = crate::media_pipeline::compute::parallel_map(
            &topology,
            "frame_crop_rows",
            &row_indices,
            |&y| {
                let start = y as usize * width as usize;
                let line = &frame.luma[start..start + width as usize];
                let mut sum = 0u64;
                let mut min = u8::MAX;
                let mut max = 0u8;
                for &value in line {
                    sum += u64::from(value);
                    if value < min {
                        min = value;
                    }
                    if value > max {
                        max = value;
                    }
                }
                let spread = u16::from(max) - u16::from(min);
                let black = sum <= u64::from(settings.black_luma) * u64::from(width)
                    && u64::from(spread) <= u64::from(settings.black_spread);
                (black, sum, max)
            },
        );
        let col_indices: Vec<u32> = (0..width).collect();
        let (col_flags, _) = crate::media_pipeline::compute::parallel_map(
            &topology,
            "frame_crop_cols",
            &col_indices,
            |&x| col_is_black(x),
        );
        let mut row_flags = Vec::with_capacity(height as usize);
        let mut sum_luma = 0u64;
        let mut peak_luma = 0u8;
        for (black, sum, max) in row_info {
            row_flags.push(black);
            sum_luma += sum;
            peak_luma = peak_luma.max(max);
        }
        (row_flags, col_flags, sum_luma, peak_luma)
    } else {
        let mut row_flags = Vec::with_capacity(height as usize);
        let mut sum_luma = 0u64;
        let mut peak_luma = 0u8;
        for y in 0..height {
            let start = y as usize * width as usize;
            let line = &frame.luma[start..start + width as usize];
            let mut sum = 0u64;
            let mut min = u8::MAX;
            let mut max = 0u8;
            for &value in line {
                sum += u64::from(value);
                if value < min {
                    min = value;
                }
                if value > max {
                    max = value;
                }
            }
            let spread = u16::from(max) - u16::from(min);
            let black = sum <= u64::from(settings.black_luma) * u64::from(width)
                && u64::from(spread) <= u64::from(settings.black_spread);
            row_flags.push(black);
            sum_luma += sum;
            peak_luma = peak_luma.max(max);
        }
        let col_flags: Vec<bool> = (0..width).map(col_is_black).collect();
        (row_flags, col_flags, sum_luma, peak_luma)
    };

    let mean_luma = if pixels > 0 {
        sum_luma as f64 / pixels as f64
    } else {
        0.0
    };
    let mut top = 0u32;
    while top < height && row_flags[top as usize] {
        top += 1;
    }
    let mut bottom = 0u32;
    while bottom < height && row_flags[(height - 1 - bottom) as usize] {
        bottom += 1;
    }
    let mut left = 0u32;
    while left < width && col_flags[left as usize] {
        left += 1;
    }
    let mut right = 0u32;
    while right < width && col_flags[(width - 1 - right) as usize] {
        right += 1;
    }

    // An all-black or flat dark picture carries no visible content boundary.
    // Treating it as four 45% bars would destroy nearly the whole picture.
    let dark_ceiling = settings.black_luma.saturating_add(settings.black_spread);
    let is_black = top >= height
        || bottom >= height
        || left >= width
        || right >= width
        || top.saturating_add(bottom) >= height
        || left.saturating_add(right) >= width
        || peak_luma <= dark_ceiling;
    if is_black {
        return FrameMeasure {
            index,
            crop: full_frame_crop(width, height),
            is_black: true,
            mean_luma,
        };
    }

    let row_cap = u64::from(height) * u64::from(settings.max_bar_percent) / 100;
    let column_cap = u64::from(width) * u64::from(settings.max_bar_percent) / 100;
    let bar = |count: u32, cap: u64| -> u32 {
        if count < settings.min_bar {
            return 0;
        }
        (u64::from(count).min(cap) as u32) & !1
    };
    let borders = Borders {
        top: bar(top, row_cap),
        bottom: bar(bottom, row_cap),
        left: bar(left, column_cap),
        right: bar(right, column_cap),
    };
    let content_width = width.saturating_sub(borders.left + borders.right) & !1;
    let content_height = height.saturating_sub(borders.top + borders.bottom) & !1;
    let crop = if content_width == 0 || content_height == 0 {
        full_frame_crop(width, height)
    } else {
        Crop {
            borders,
            content: CaptureBounds {
                x: borders.left as i32,
                y: borders.top as i32,
                width: content_width,
                height: content_height,
            },
        }
    };
    FrameMeasure {
        index,
        crop,
        is_black: false,
        mean_luma,
    }
}

/// The bars of one picture, measured deterministically.
///
/// A line counts as a bar line when its mean luma is at or below the
/// setting and its luma spread is no wider than the setting allows. The
/// bars are the runs of bar lines that reach the four edges. An all-black
/// picture carries no verifiable boundary and returns the full picture with
/// zero bars instead of collapsing to the bar-share ceiling. A bar shorter
/// than the minimum does not count, and a bar wider than the largest share
/// is cut down to that share. Every bar is then aligned down to an even
/// count, so every cropped side stays on the even grid, and a picture with
/// an odd size leaves an odd content row or column that the crop drops as
/// well. The same picture always measures the same.
pub fn detect(frame: &Frame<'_>, settings: &Settings) -> Crop {
    measure_frame(0, frame, settings).crop
}

/// Whether one picture is all black or flat dark without a verifiable picture
/// boundary under `settings`.
pub fn is_frame_black(frame: &Frame<'_>, settings: &Settings) -> bool {
    measure_frame(0, frame, settings).is_black
}

/// Temporal clip measurement: the conservative union crop across visible
/// scenes, paired with sampling counts, scene segmentation, and confidence.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipCrop {
    /// Measured content rectangle preserving active picture across scenes.
    pub crop: Crop,
    /// Total frames in the source clip.
    pub total_frames: usize,
    /// Number of frames temporally sampled across the clip.
    pub sampled_frames: usize,
    /// Number of sampled frames with visible non-black picture content.
    pub informative_frames: usize,
    /// Number of sampled frames excluded as all-black or dark fades.
    pub black_frames: usize,
    /// Distinct scene segments observed across sampled informative frames.
    pub scene_count: usize,
    /// Cross-frame and cross-scene border agreement confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// True when informative scenes disagree on aspect borders by at least 8 px.
    pub mixed_aspect: bool,
    /// True when no sampled frame carried visible non-black picture content.
    pub all_black: bool,
    /// True when automatic cropping must not proceed without an explicit
    /// reviewed `accepted_crop`.
    pub ambiguous: bool,
    /// Source frame index of the clearest informative frame for advisor review.
    pub representative_frame: usize,
    /// CPU worker count used during parallel frame scanning.
    pub workers_used: usize,
    /// Measured accelerator / SIMD / scalar compute execution receipt (R4/R20).
    pub compute_receipt: disc_os_ffi::crop_accel::CropComputeReceipt,
}

impl ClipCrop {
    /// Summary metadata serialized into CLI, MCP, and panel responses.
    pub fn to_summary_value(&self) -> V {
        json!({
            "sampled_frames": self.sampled_frames,
            "informative_frames": self.informative_frames,
            "black_frames": self.black_frames,
            "scene_count": self.scene_count,
            "confidence": (self.confidence * 10_000.0).round() / 10_000.0,
            "mixed_aspect": self.mixed_aspect,
            "all_black": self.all_black,
            "ambiguous": self.ambiguous,
            "representative_frame": self.representative_frame,
        })
    }
}

/// Choose up to `max_samples` evenly spaced frame indices across a clip of
/// `total_frames`, always covering both ends when `total_frames >= 2`.
pub fn sample_frame_indices(total_frames: usize, max_samples: usize) -> Vec<usize> {
    if total_frames == 0 || max_samples == 0 {
        return Vec::new();
    }
    if total_frames <= max_samples {
        return (0..total_frames).collect();
    }
    if max_samples == 1 {
        return vec![0];
    }
    let last = total_frames - 1;
    let span = max_samples - 1;
    let mut out = Vec::with_capacity(max_samples);
    for step in 0..max_samples {
        let idx = (step * last) / span;
        if out.last().copied() != Some(idx) {
            out.push(idx);
        }
    }
    out
}

fn max_border_diff(a: Borders, b: Borders) -> u32 {
    a.top
        .abs_diff(b.top)
        .max(a.bottom.abs_diff(b.bottom))
        .max(a.left.abs_diff(b.left))
        .max(a.right.abs_diff(b.right))
}

fn aggregate_clip_measures(
    width: u32,
    height: u32,
    total_frames: usize,
    measures: &[FrameMeasure],
    workers_used: usize,
    compute_receipt: disc_os_ffi::crop_accel::CropComputeReceipt,
    settings: &Settings,
) -> ClipCrop {
    let sampled_frames = measures.len();
    let informative: Vec<&FrameMeasure> = measures.iter().filter(|m| !m.is_black).collect();
    let informative_frames = informative.len();
    let black_frames = sampled_frames.saturating_sub(informative_frames);

    if informative.is_empty() {
        return ClipCrop {
            crop: full_frame_crop(width, height),
            total_frames,
            sampled_frames,
            informative_frames: 0,
            black_frames,
            scene_count: 0,
            confidence: 0.0,
            mixed_aspect: false,
            all_black: true,
            ambiguous: true,
            representative_frame: 0,
            workers_used,
            compute_receipt,
        };
    }

    let mut scene_count = 1usize;
    for pair in informative.windows(2) {
        let prev = pair[0];
        let curr = pair[1];
        if (curr.mean_luma - prev.mean_luma).abs() > 24.0
            || max_border_diff(prev.crop.borders, curr.crop.borders) >= 8
        {
            scene_count += 1;
        }
    }

    let min_side = |extract: fn(&Borders) -> u32| -> u32 {
        let raw = informative
            .iter()
            .map(|m| extract(&m.crop.borders))
            .min()
            .unwrap_or(0)
            & !1;
        if raw < settings.min_bar {
            0
        } else {
            raw
        }
    };
    let max_side = |extract: fn(&Borders) -> u32| -> u32 {
        informative
            .iter()
            .map(|m| extract(&m.crop.borders))
            .max()
            .unwrap_or(0)
    };

    let borders = Borders {
        top: min_side(|b| b.top),
        bottom: min_side(|b| b.bottom),
        left: min_side(|b| b.left),
        right: min_side(|b| b.right),
    };
    let max_spread = max_side(|b| b.top)
        .saturating_sub(borders.top)
        .max(max_side(|b| b.bottom).saturating_sub(borders.bottom))
        .max(max_side(|b| b.left).saturating_sub(borders.left))
        .max(max_side(|b| b.right).saturating_sub(borders.right));
    let mixed_aspect = max_spread >= 8;

    let content_width = width.saturating_sub(borders.left + borders.right) & !1;
    let content_height = height.saturating_sub(borders.top + borders.bottom) & !1;
    let crop = if content_width == 0 || content_height == 0 {
        full_frame_crop(width, height)
    } else {
        Crop {
            borders,
            content: CaptureBounds {
                x: borders.left as i32,
                y: borders.top as i32,
                width: content_width,
                height: content_height,
            },
        }
    };

    let agree_count = informative
        .iter()
        .filter(|m| max_border_diff(m.crop.borders, borders) <= 2)
        .count();
    let agreement = agree_count as f64 / informative_frames as f64;
    let informative_ratio = informative_frames as f64 / sampled_frames.max(1) as f64;

    let (confidence, ambiguous) = if total_frames == 1 {
        (1.0, false)
    } else {
        let mut score = agreement * (0.75 + 0.25 * informative_ratio);
        if mixed_aspect {
            score *= 0.65;
        }
        if informative_frames == 1 && sampled_frames >= 4 {
            score = score.min(0.45);
        }
        let confidence = score.clamp(0.0, 1.0);
        let has_crop = borders.top > 0 || borders.bottom > 0 || borders.left > 0 || borders.right > 0;
        let ambiguous = confidence < 0.50 || (mixed_aspect && has_crop && agreement < 0.70);
        (confidence, ambiguous)
    };

    let representative_frame = informative
        .iter()
        .filter(|m| max_border_diff(m.crop.borders, borders) <= 2)
        .max_by(|a, b| {
            a.mean_luma
                .partial_cmp(&b.mean_luma)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.index.cmp(&a.index))
        })
        .or_else(|| {
            informative.iter().max_by(|a, b| {
                a.mean_luma
                    .partial_cmp(&b.mean_luma)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.index.cmp(&a.index))
            })
        })
        .map(|m| m.index)
        .unwrap_or(0);

    ClipCrop {
        crop,
        total_frames,
        sampled_frames,
        informative_frames,
        black_frames,
        scene_count,
        confidence,
        mixed_aspect,
        all_black: false,
        ambiguous,
        representative_frame,
        workers_used,
        compute_receipt,
    }
}

/// Measure bars across a sequence of luma frames with temporal sampling,
/// bounded multicore scanning, black-leader rejection, and scene-aware
/// confidence.
pub fn detect_clip(frames: &[Frame<'_>], settings: &Settings) -> R<ClipCrop> {
    let first = frames
        .first()
        .ok_or_else(|| "The clip carries no pictures".to_owned())?;
    let (width, height) = (first.width(), first.height());
    for frame in frames.iter().skip(1) {
        if frame.width() != width || frame.height() != height {
            return Err("Pictures in the clip disagree on size".to_owned());
        }
    }
    let indices = sample_frame_indices(frames.len(), MAX_TEMPORAL_SAMPLES);
    let topology = crate::media_pipeline::active_topology(
        crate::overrides::accelerators_enabled(),
    );
    let (measures, receipt) = crate::media_pipeline::compute::parallel_map(
        &topology,
        "frame_crop_detect",
        &indices,
        |&idx| measure_frame(idx, &frames[idx], settings),
    );
    let compute_receipt = disc_os_ffi::crop_accel::CropComputeReceipt {
        device_id: "cpu:0".to_owned(),
        device_name: "CPU multicore luma".to_owned(),
        engine: "cpu-multicore",
        simd_isa: "scalar",
        gpu_attempted: false,
        gpu_executed: false,
        fallback_reason: None,
        residency_bytes: (u64::from(width) * u64::from(height)) * (indices.len() as u64),
        transfer_bytes: 0,
        elapsed_us: receipt.elapsed_us,
    };
    Ok(aggregate_clip_measures(
        width,
        height,
        frames.len(),
        &measures,
        receipt.threads,
        compute_receipt,
        settings,
    ))
}

/// Convert one packed RGB24 picture into an 8-bit BT.601 luma plane through
/// the runtime-dispatched hardware GPU / CPU SIMD (`AVX2`/`SSE2`/`NEON`) /
/// scalar kernel in `disc_os_ffi::crop_accel`.
fn rgb24_to_luma_plane(
    rgb: &[u8],
    width: u32,
    height: u32,
    accelerators_enabled: bool,
) -> (Vec<u8>, disc_os_ffi::crop_accel::CropComputeReceipt) {
    disc_os_ffi::crop_accel::rgb24_to_luma_dispatched(rgb, width, height, accelerators_enabled)
}

/// Measure bars across packed RGB24 frames without materializing luma planes
/// for unsampled frames. Only the temporally sampled subset is converted and
/// scanned in parallel across CPU cores and enabled accelerators.
pub fn detect_clip_rgb(
    rgb_frames: &[Vec<u8>],
    width: u32,
    height: u32,
    settings: &Settings,
) -> R<ClipCrop> {
    if rgb_frames.is_empty() {
        return Err("The clip carries no pictures".to_owned());
    }
    if width == 0 || height == 0 {
        return Err("The picture has no size".to_owned());
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| "Picture dimensions overflow".to_owned())?;
    let indices = sample_frame_indices(rgb_frames.len(), MAX_TEMPORAL_SAMPLES);
    for &idx in &indices {
        if rgb_frames[idx].len() != expected {
            return Err("A source picture has an invalid RGB24 length".to_owned());
        }
    }
    let topology = crate::media_pipeline::active_topology(
        crate::overrides::accelerators_enabled(),
    );
    let (results, receipt) = crate::media_pipeline::compute::parallel_map(
        &topology,
        "frame_crop_detect_rgb",
        &indices,
        |&idx| {
            let rgb = &rgb_frames[idx];
            let (luma, frame_receipt) =
                rgb24_to_luma_plane(rgb, width, height, topology.accelerators_enabled);
            let view = Frame {
                width,
                height,
                luma: &luma,
            };
            (measure_frame(idx, &view, settings), frame_receipt)
        },
    );
    let mut measures = Vec::with_capacity(results.len());
    let mut combined = disc_os_ffi::crop_accel::CropComputeReceipt::default();
    let mut saw_first = false;
    for (measure, frame_rec) in results {
        measures.push(measure);
        if !saw_first {
            combined = frame_rec;
            saw_first = true;
        } else {
            combined.gpu_attempted |= frame_rec.gpu_attempted;
            combined.gpu_executed |= frame_rec.gpu_executed;
            if frame_rec.gpu_executed {
                combined.device_id = frame_rec.device_id;
                combined.device_name = frame_rec.device_name;
                combined.engine = frame_rec.engine;
                combined.simd_isa = frame_rec.simd_isa;
                combined.fallback_reason = None;
            }
            combined.residency_bytes = combined.residency_bytes.max(frame_rec.residency_bytes);
            combined.transfer_bytes = combined.transfer_bytes.saturating_add(frame_rec.transfer_bytes);
            combined.elapsed_us = combined.elapsed_us.saturating_add(frame_rec.elapsed_us);
        }
    }
    Ok(aggregate_clip_measures(
        width,
        height,
        rgb_frames.len(),
        &measures,
        receipt.threads,
        combined,
        settings,
    ))
}

/// The measured facts a peer may refine. The settings travel with the
/// facts so the engine's bound reaches the refinement.
#[derive(Clone, Debug)]
pub struct FramingFacts {
    /// The picture's width in pixels.
    pub width: u32,
    /// The picture's height in pixels.
    pub height: u32,
    /// The measured crop.
    pub crop: Crop,
    /// The settings the measurement ran under.
    pub settings: Settings,
    /// The picture as a data URL, when the engine sends it to a peer.
    pub picture: Option<String>,
}

/// The framing advisor. The measured crop is the baseline and stands
/// complete on its own; a peer may only tighten it, inside the bounds the
/// engine sets, and the engine executes what it measures.
pub struct FramingAdvisor;

impl Advisor<FramingFacts, Crop> for FramingAdvisor {
    fn propose_deterministic(facts: &FramingFacts) -> Crop {
        facts.crop.clone()
    }

    fn refine_with_ai(
        facts: &FramingFacts,
        baseline: Crop,
        ai: &AiRouter<'_>,
    ) -> VerifiedProposal<Crop> {
        let peers = match choose(ai.registry()) {
            Ok(peers) => peers,
            Err((_, note)) => return keep(baseline, note),
        };
        let mut task = ai_providers::Task::new(GOAL).with_context(&context(facts, &baseline));
        if let Some(picture) = &facts.picture {
            task.image = Some(picture.clone());
        }
        let mut reason = "The peer gave no answer".to_owned();
        let mut candidates = vec![peers.primary];
        candidates.extend(peers.fallback);
        for peer in candidates {
            match peer.call(&task, ai.transport()) {
                Ok(reply) => match tighten(&baseline, &reply.text, &facts.settings) {
                    Ok(crop) => {
                        return VerifiedProposal {
                            proposal: crop,
                            source: DecisionSource::Refined,
                            fallback: None,
                        }
                    }
                    Err(fault) => reason = fault,
                },
                Err(fault) => reason = fault,
            }
        }
        keep(baseline, reason)
    }
}

/// The capabilities the framing asks a peer for, in order of preference.
const NEEDS: [ai_providers::Capability; 2] =
    [ai_providers::Capability::Vision, ai_providers::Capability::Text];

/// The peers that can answer, the chosen one first.
fn choose(
    registry: &ai_providers::Registry,
) -> Result<ai_providers::Plan, (ai_providers::Reason, String)> {
    let mut last = (
        ai_providers::Reason::NoCapability,
        "No provider offers the request".to_owned(),
    );
    for need in NEEDS {
        match registry.select(need) {
            ai_providers::Selection::Ready(plan) => return Ok(plan),
            ai_providers::Selection::Unavailable { reason, note } => last = (reason, note),
        }
    }
    Err(last)
}

/// The baseline in force when a peer could not improve it.
fn keep(baseline: Crop, reason: String) -> VerifiedProposal<Crop> {
    VerifiedProposal {
        proposal: baseline,
        source: DecisionSource::Deterministic,
        fallback: Some(reason),
    }
}

/// The way to the chosen peer. The registry decides who answers; the
/// transport matches the peer the registry chose.
fn transport_for(registry: &ai_providers::Registry) -> R<Box<dyn ai_providers::Transport>> {
    let mut last = "No provider offers the request".to_owned();
    for need in NEEDS {
        match registry.select(need) {
            ai_providers::Selection::Ready(plan) => {
                return Ok(match &plan.primary.endpoint {
                    ai_providers::Endpoint::Http { .. } => Box::new(ai_providers::HttpTransport),
                    ai_providers::Endpoint::Stdio { .. } => {
                        Box::new(ai_providers::StdioTransport::new())
                    }
                });
            }
            ai_providers::Selection::Unavailable { note, .. } => last = note,
        }
    }
    Err(last)
}

/// What the framing asks a peer for.
const GOAL: &str = "Frame this picture as tightly as the picture allows.";

/// The request the framing sends a peer. It carries the measurements and
/// no local path.
fn context(facts: &FramingFacts, baseline: &Crop) -> String {
    format!(
        "Answer with one JSON object and nothing else. \
         The keys are top, bottom, left and right. Each key is a whole \
         number from 0 to 25: the share of the measured content that side \
         of the crop gives up. Give up nothing when the measured crop is \
         the best framing. \
         The picture measures {} by {} pixels. \
         The measured content sits at x={} y={} with width={} height={}. \
         The measured borders are top={} bottom={} left={} right={}.",
        facts.width,
        facts.height,
        baseline.content.x,
        baseline.content.y,
        baseline.content.width,
        baseline.content.height,
        baseline.borders.top,
        baseline.borders.bottom,
        baseline.borders.left,
        baseline.borders.right,
    )
}

/// The largest share of one dimension a peer may give up on one side.
const PEER_SIDE_MAX_PERCENT: u32 = 25;

/// One tightened crop from a peer's answer.
///
/// The answer must carry a JSON object. Every side it names must be a
/// whole number from 0 to 25 — the share of the measured content that
/// side gives up — and a side it leaves out gives up nothing. A share
/// outside the range or a malformed answer is refused whole.
fn tighten(baseline: &Crop, answer: &str, settings: &Settings) -> R<Crop> {
    let object = json_object(answer)?;
    let share = |key: &str| -> R<u32> {
        match object.get(key) {
            None => Ok(0),
            Some(value) => {
                let number = value
                    .as_f64()
                    .ok_or_else(|| format!("The {key} share is not a number"))?;
                if !number.is_finite()
                    || number < 0.0
                    || number > f64::from(PEER_SIDE_MAX_PERCENT)
                    || number.fract() != 0.0
                {
                    return Err(format!(
                        "The {key} share is outside 0 to {PEER_SIDE_MAX_PERCENT}"
                    ));
                }
                Ok(number as u32)
            }
        }
    };
    let top = share("top")?;
    let bottom = share("bottom")?;
    let left = share("left")?;
    let right = share("right")?;
    Ok(apply(baseline, top, bottom, left, right, settings))
}

/// The first JSON object an answer carries.
///
/// Models sometimes wrap the object in prose or code fences. The first
/// balanced span from the first brace is taken; a truncated object is
/// never guessed.
fn json_object(answer: &str) -> R<serde_json::Map<String, V>> {
    let start = answer
        .find('{')
        .ok_or_else(|| "Expected a JSON object".to_owned())?;
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;
    let mut end = None;
    for (offset, &byte) in answer.as_bytes().iter().enumerate().skip(start) {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    end = Some(offset + 1);
                    break;
                }
            }
            _ => {}
        }
    }
    match end {
        Some(end) => serde_json::from_str(&answer[start..end]).map_err(|e| e.to_string()),
        None => Err("The answer carries no complete JSON object".to_owned()),
    }
}

/// The tightened crop the engine computes from a peer's shares.
///
/// The engine holds the bound: the total a dimension gives up never
/// exceeds the configured share, the measured bars are never touched, and
/// every resulting edge stays on the even grid.
fn apply(
    baseline: &Crop,
    top: u32,
    bottom: u32,
    left: u32,
    right: u32,
    settings: &Settings,
) -> Crop {
    let content = baseline.content;
    let shrink = |extent: u32, first: u32, second: u32| -> (u32, u32) {
        let budget = (u64::from(extent) * u64::from(settings.peer_max_shrink_percent) / 100)
            .min(u64::from(extent));
        let extra = |percent: u32| -> u64 {
            (u64::from(extent) * u64::from(percent) / 100) & !1
        };
        let first_extra = extra(first);
        let second_extra = extra(second);
        let total = first_extra + second_extra;
        if total == 0 || total <= budget {
            return (first_extra as u32, second_extra as u32);
        }
        let scaled = |value: u64| -> u32 { (((value * budget) / total) as u32) & !1 };
        (scaled(first_extra), scaled(second_extra))
    };
    let (top_shrink, bottom_shrink) = shrink(content.height, top, bottom);
    let (left_shrink, right_shrink) = shrink(content.width, left, right);
    Crop {
        borders: baseline.borders,
        content: CaptureBounds {
            x: content.x + left_shrink as i32,
            y: content.y + top_shrink as i32,
            width: content.width - left_shrink - right_shrink,
            height: content.height - top_shrink - bottom_shrink,
        },
    }
}

/// The picture as a data URL a peer can read.
fn data_url(frame: &Frame<'_>) -> String {
    let pixels: Vec<u32> = frame
        .luma
        .iter()
        .map(|&value| {
            let luma = u32::from(value);
            (luma << 16) | (luma << 8) | luma
        })
        .collect();
    let png =
        crate::snapshot_png::encode(frame.width() as usize, frame.height() as usize, &pixels, &[]);
    format!("data:image/png;base64,{}", B64.encode(&png))
}

/// The framing the product executes for one picture against an already-measured
/// clip baseline, so peer refinement uses the temporal clip crop rather than a
/// single transient frame.
pub fn frame_with_baseline(
    frame: &Frame<'_>,
    baseline_crop: Crop,
    settings: &Settings,
) -> VerifiedProposal<Crop> {
    let mut facts = FramingFacts {
        width: frame.width(),
        height: frame.height(),
        crop: baseline_crop,
        settings: settings.clone(),
        picture: None,
    };
    let baseline = FramingAdvisor::propose_deterministic(&facts);
    let home = crate::queue::home();
    let registry = match ai_providers::Registry::read(&ai_providers::config_path(&home)) {
        Ok(registry) => registry,
        Err(fault) => return keep(baseline, fault),
    };
    let transport = match transport_for(&registry) {
        Ok(transport) => transport,
        Err(fault) => return keep(baseline, fault),
    };
    facts.picture = Some(data_url(frame));
    let ai = AiRouter::new(&registry, transport.as_ref());
    FramingAdvisor::refine_with_ai(&facts, baseline, &ai)
}

/// The framing the product executes for one picture.
///
/// The measurement is the baseline and always complete. When a peer is
/// configured it may tighten the crop inside the engine's bounds; when no
/// peer is configured, or none answers, the measured crop stands and the
/// answer says so.
pub fn frame(frame: &Frame<'_>, settings: &Settings) -> VerifiedProposal<Crop> {
    let crop = detect(frame, settings);
    frame_with_baseline(frame, crop, settings)
}

/// A desktop layout read from a file.
struct Layout {
    displays: Vec<Display>,
    active: Vec<bool>,
    point: Option<(i32, i32)>,
    space: Option<CoordinateSpace>,
    picture: Option<PathBuf>,
}

/// The layout file, read and checked.
fn layout_of(path: &Path) -> R<Layout> {
    let text = fs::read_to_string(path).map_err(|e| format!("Cannot read the layout: {e}"))?;
    let value: V = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let list = value["displays"]
        .as_array()
        .ok_or("The layout has no display list")?;
    let mut displays = Vec::new();
    for item in list {
        displays.push(Display {
            x: member_i32(item, "x")?,
            y: member_i32(item, "y")?,
            width: member_u32(item, "width")?,
            height: member_u32(item, "height")?,
            scale_percent: item["scale_percent"]
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(100),
        });
    }
    let active = match value["active"].as_array() {
        Some(items) => {
            let mut flags = Vec::new();
            for item in items {
                flags.push(item.as_bool().ok_or("An active entry is not a flag")?);
            }
            if flags.len() != displays.len() {
                return Err("The active list disagrees with the display list".to_owned());
            }
            flags
        }
        None => vec![true; displays.len()],
    };
    let point = match value["point"].as_array() {
        Some(items) if items.len() == 2 => Some((
            items[0]
                .as_i64()
                .and_then(|v| i32::try_from(v).ok())
                .ok_or("The point needs an x")?,
            items[1]
                .as_i64()
                .and_then(|v| i32::try_from(v).ok())
                .ok_or("The point needs a y")?,
        )),
        Some(_) => return Err("The point needs two numbers".to_owned()),
        None => None,
    };
    // The space the bounds come in: a desktop that reports the pixels of
    // each display says so, and its displays are then measured as they
    // stand. A layout that names no space is measured the way this
    // platform reports its bounds.
    let space = match value["space"].as_str() {
        Some("physical") => Some(CoordinateSpace::Physical),
        Some("scaled") => Some(CoordinateSpace::Scaled),
        Some(other) => return Err(format!("The space {other} is not one this engine measures")),
        None => None,
    };
    // The picture the energy is measured on, when the layout names one.
    let picture = match value["picture"].as_str() {
        Some(path) => Some(PathBuf::from(path)),
        None => None,
    };
    Ok(Layout {
        displays,
        active,
        point,
        space,
        picture,
    })
}

fn member_i32(value: &V, key: &str) -> R<i32> {
    value[key]
        .as_i64()
        .and_then(|v| i32::try_from(v).ok())
        .ok_or_else(|| format!("A display needs a {key}"))
}

fn member_u32(value: &V, key: &str) -> R<u32> {
    value[key]
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| format!("A display needs a {key}"))
}

/// The layout report a layout file measures, for the command line and the
/// framing operation alike.
pub fn layout_value(path: &Path) -> R<V> {
    let layout = layout_of(path)?;
    let space = layout.space.unwrap_or_else(desktop_space);
    let measured = DisplayLayout::new(&layout.displays, space);
    let mut report = json!({
        "space": match space {
            CoordinateSpace::Physical => "physical",
            CoordinateSpace::Scaled => "scaled",
        },
        "displays": measured
            .displays()
            .iter()
            .map(|display| display.bounds.map(|rect| rect.to_value()))
            .collect::<Vec<_>>(),
    });
    match capture_bounds(&layout.displays, space, &layout.active) {
        Ok(bounds) => report["bounds"] = bounds.to_value(),
        Err(fault) => report["bounds"] = json!({"error": fault}),
    }
    // The energy between two pictures of the source says which display
    // carries the picture.
    if let Some(picture) = layout.picture.as_ref() {
        report["energy"] = energy_report(&measured, picture);
    }
    if let Some((x, y)) = layout.point {
        report["focus"] = match display_at(&layout.displays, x, y) {
            Some(index) => json!(index),
            None => V::Null,
        };
    }
    Ok(report)
}

/// The layout report the command line answers with.
fn layout_report(a: &[String]) -> String {
    if a.len() > 4 {
        return json!({"error": "Unexpected extra or duplicate argument"}).to_string();
    }
    let path = match a.get(3) {
        Some(path) if !path.trim().is_empty() && !path.starts_with("--") => PathBuf::from(path),
        _ => return json!({"error": "Name a layout"}).to_string(),
    };
    match layout_value(&path) {
        Ok(report) => report.to_string(),
        Err(fault) => json!({"error": fault}).to_string(),
    }
}

/// The energy each display of a layout carries between the first two
/// pictures of a source, and the displays that carry a moving picture.
///
/// The source carries the whole desktop: a pixel of the first picture names
/// the point of the desktop the display it belongs to stands on, so the
/// picture is read as the part of the desktop the capture covers.
fn energy_report(layout: &DisplayLayout, path: &Path) -> V {
    let pictures = match pictures_of(path, 2) {
        Ok(pictures) => pictures,
        Err(fault) => return json!({"error": fault}),
    };
    if pictures.len() < 2 {
        return json!({"error": "The source carries fewer than two pictures"});
    }
    let current = match Frame::of_picture(&pictures[0]) {
        Ok(frame) => frame,
        Err(fault) => return json!({"error": fault}),
    };
    let previous = match Frame::of_picture(&pictures[1]) {
        Ok(frame) => frame,
        Err(fault) => return json!({"error": fault}),
    };
    let every = vec![true; layout.displays().len()];
    let bounds = match layout.capture_bounds(&every) {
        Ok(bounds) => bounds,
        Err(fault) => return json!({"error": fault}),
    };
    let energy = match display_energy(layout, &current, &previous, bounds) {
        Ok(energy) => energy,
        Err(fault) => return json!({"error": fault}),
    };
    json!({
        "energy": energy,
        "moving": moving_displays(&energy),
    })
}

/// The command line entry for the framing pass.
///
/// `--frame-crop <source>` temporally samples pictures of a source, frames
/// it and answers with one JSON object that carries the measurement, the
/// crop in force and the record of where it came from.
/// `--frame-crop --layout <path>` measures a desktop layout file and
/// answers with the capture bounds and the display under a point.
pub fn cli(a: &[String]) -> Option<String> {
    if a.get(1).map(|s| s.as_str()) != Some("--frame-crop") {
        return None;
    }
    if a.get(2).map(|s| s.as_str()) == Some("--layout") {
        return Some(layout_report(a));
    }
    if a.len() > 3 {
        return Some(json!({"error": "Unexpected extra or duplicate argument"}).to_string());
    }
    let path = match a.get(2) {
        Some(path) if !path.trim().is_empty() && !path.starts_with("--") => PathBuf::from(path),
        _ => return Some(json!({"error": "Name a source"}).to_string()),
    };
    let settings = match crate::engine_cli::crop_defaults() {
        Ok(settings) => settings,
        Err(fault) => return Some(json!({"error": fault}).to_string()),
    };
    let pictures = pictures_of(&path, MAX_TEMPORAL_SAMPLES);
    let fallback_planes: Vec<Vec<u8>>;
    let (width, height, clip_crop, representative_luma) =
        if let Some(pics) = pictures.as_ref().ok().filter(|p| !p.is_empty()) {
            let views: R<Vec<Frame<'_>>> = pics.iter().map(Frame::of_picture).collect();
            let views = match views {
                Ok(v) => v,
                Err(fault) => return Some(json!({"error": fault}).to_string()),
            };
            let measured = match detect_clip(&views, &settings) {
                Ok(m) => m,
                Err(fault) => return Some(json!({"error": fault}).to_string()),
            };
            let rep = measured.representative_frame.min(pics.len() - 1);
            (pics[0].width, pics[0].height, measured, pics[rep].luma.clone())
        } else {
            match crate::engine_cli::crop_source_sampled_luma(&path, MAX_TEMPORAL_SAMPLES) {
                Ok((width, height, planes)) => {
                    fallback_planes = planes;
                    let views: R<Vec<Frame<'_>>> = fallback_planes
                        .iter()
                        .map(|plane| Frame::new(width, height, plane))
                        .collect();
                    let views = match views {
                        Ok(v) => v,
                        Err(fault) => return Some(json!({"error": fault}).to_string()),
                    };
                    let measured = match detect_clip(&views, &settings) {
                        Ok(m) => m,
                        Err(fault) => return Some(json!({"error": fault}).to_string()),
                    };
                    let rep = measured
                        .representative_frame
                        .min(fallback_planes.len().saturating_sub(1));
                    (width, height, measured, fallback_planes[rep].clone())
                }
                Err(fault) => return Some(json!({"error": fault}).to_string()),
            }
        };
    let rep_view = match Frame::new(width, height, &representative_luma) {
        Ok(view) => view,
        Err(fault) => return Some(json!({"error": fault}).to_string()),
    };
    let measured = clip_crop.crop.clone();
    let proposal = if clip_crop.all_black {
        keep(
            measured.clone(),
            "Source frames are all black; skipping advisor refinement".to_owned(),
        )
    } else {
        frame_with_baseline(&rep_view, measured.clone(), &settings)
    };
    Some(
        json!({
            "label": label_of(&path),
            "size": [width, height],
            "measured": measured.to_value(),
            "crop": proposal.proposal.to_value(),
            "confidence": (clip_crop.confidence * 10_000.0).round() / 10_000.0,
            "sampled_frames": clip_crop.sampled_frames,
            "informative_frames": clip_crop.informative_frames,
            "black_frames": clip_crop.black_frames,
            "scene_count": clip_crop.scene_count,
            "mixed_aspect": clip_crop.mixed_aspect,
            "all_black": clip_crop.all_black,
            "ambiguous": clip_crop.ambiguous,
            "source": match proposal.source {
                DecisionSource::Deterministic => "deterministic",
                DecisionSource::Refined => "refined",
            },
            "fallback": proposal.fallback,
        })
        .to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai_providers::{
        Auth, Capability, Endpoint, Provider, ProviderKind, Registry, Request, Transport,
    };
    use std::sync::{Arc, Mutex};

    const WIDTH: u32 = 720;
    const HEIGHT: u32 = 480;

    /// A solid frame of one luma value.
    fn solid(luma: u8) -> Vec<u8> {
        vec![luma; WIDTH as usize * HEIGHT as usize]
    }

    /// A frame with black bars: `top` and `bottom` black rows, `left` and
    /// `right` black columns, the rest at 128.
    fn framed(top: u32, bottom: u32, left: u32, right: u32) -> Vec<u8> {
        let mut luma = solid(128);
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                if y < top || y >= HEIGHT - bottom || x < left || x >= WIDTH - right {
                    luma[y as usize * WIDTH as usize + x as usize] = 0;
                }
            }
        }
        luma
    }

    fn frame_of(luma: &[u8]) -> Frame<'_> {
        Frame::new(WIDTH, HEIGHT, luma).unwrap()
    }

    // The physical layout.

    /// Two displays side by side: the first at 100%, the second at 150%.
    fn mixed_density() -> [Display; 2] {
        [
            Display {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
                scale_percent: 100,
            },
            Display {
                x: 1920,
                y: 0,
                width: 2560,
                height: 1080,
                scale_percent: 150,
            },
        ]
    }

    #[test]
    fn a_physical_layout_measures_a_mixed_density_desktop_without_a_hole() {
        let displays = mixed_density();
        let layout = DisplayLayout::new(&displays, CoordinateSpace::Physical);
        // The bounds of a desktop that reports the pixels of each display
        // are the pixels of each display: the second one is measured once
        // and is not scaled a second time.
        let measured = layout.displays();
        assert_eq!(measured.len(), 2);
        assert_eq!(
            measured[0].bounds,
            Some(CaptureBounds {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080
            })
        );
        assert_eq!(
            measured[1].bounds,
            Some(CaptureBounds {
                x: 1920,
                y: 0,
                width: 2560,
                height: 1080
            })
        );
        // The capture covers both displays and the hole between them is
        // not there: the picture carries no black padding.
        let bounds = layout.capture_bounds(&[true, true]).unwrap();
        assert_eq!(bounds.x, 0);
        assert_eq!(bounds.width, 1920 + 2560);
        assert_eq!(bounds.height, 1080);
    }

    #[test]
    fn a_scaled_layout_measures_every_display_by_its_own_density() {
        let displays = mixed_density();
        let layout = DisplayLayout::new(&displays, CoordinateSpace::Scaled);
        // The second display is measured at its own density, which puts it
        // away from the first one: the scaled picture has a hole between
        // them, and the capture covers the larger display alone.
        let measured = layout.displays();
        assert_eq!(
            measured[0].bounds,
            Some(CaptureBounds {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080
            })
        );
        assert_eq!(
            measured[1].bounds,
            Some(CaptureBounds {
                x: 2880,
                y: 0,
                width: 3840,
                height: 1620
            })
        );
        let bounds = layout.capture_bounds(&[true, true]).unwrap();
        assert_eq!(bounds.x, 2880);
        assert_eq!(bounds.width, 3840);
        assert_eq!(bounds.height, 1620);
    }

    #[test]
    fn a_physical_layout_covers_the_height_two_displays_share() {
        // The second display stands taller than the first one, so the two
        // do not share one rectangle. The capture takes the band they both
        // carry and never opens a strip of pixels that carries no display.
        let displays = [
            Display {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
                scale_percent: 100,
            },
            Display {
                x: 1920,
                y: 0,
                width: 2560,
                height: 1440,
                scale_percent: 150,
            },
        ];
        let layout = DisplayLayout::new(&displays, CoordinateSpace::Physical);
        let bounds = layout.capture_bounds(&[true, true]).unwrap();
        assert_eq!(bounds.x, 0);
        assert_eq!(bounds.width, 1920 + 2560);
        assert_eq!(bounds.height, 1080);
    }

    #[test]
    fn a_layout_refuses_an_active_list_that_disagrees_with_it() {
        let displays = mixed_density();
        let layout = DisplayLayout::new(&displays, CoordinateSpace::Physical);
        assert!(layout.capture_bounds(&[true]).is_err());
        assert!(layout.capture_bounds(&[false, false]).is_err());
        assert!(layout.capture_bounds(&[false, true]).is_ok());
    }

    // The temporal energy.

    /// Two displays side by side, each half of the picture wide.
    fn two_displays() -> [Display; 2] {
        [
            Display {
                x: 0,
                y: 0,
                width: 360,
                height: 480,
                scale_percent: 100,
            },
            Display {
                x: 360,
                y: 0,
                width: 360,
                height: 480,
                scale_percent: 100,
            },
        ]
    }

    /// A luma plane whose right half carries a moving pattern.
    fn moving_plane(width: u32, height: u32) -> Vec<u8> {
        let mut luma = vec![128u8; (width * height) as usize];
        for y in 0..height {
            for x in (width / 2)..width {
                luma[y as usize * width as usize + x as usize] = (y % 200) as u8;
            }
        }
        luma
    }

    #[test]
    fn the_display_that_moves_carries_the_energy() {
        let layout = DisplayLayout::new(&two_displays(), CoordinateSpace::Physical);
        let bounds = layout.capture_bounds(&[true, true]).unwrap();
        let still = solid(128);
        let moving = moving_plane(WIDTH, HEIGHT);
        let previous = frame_of(&still);
        let current = frame_of(&moving);
        let energy = display_energy(&layout, &current, &previous, bounds).unwrap();
        assert_eq!(energy.len(), 2);
        assert_eq!(energy[0], 0);
        assert!(energy[1] > 0);
        assert_eq!(moving_displays(&energy), vec![false, true]);
    }

    #[test]
    fn the_energy_follows_the_part_of_the_desktop_the_picture_covers() {
        let layout = DisplayLayout::new(&two_displays(), CoordinateSpace::Physical);
        // The picture covers the right display alone, so its pixels name
        // the points of the desktop that display stands on.
        let picture = CaptureBounds { x: 360, y: 0, width: 360, height: 480 };
        let still = vec![128u8; 360 * 480];
        let moving = moving_plane(360, 480);
        let previous = Frame::new(360, 480, &still).unwrap();
        let current = Frame::new(360, 480, &moving).unwrap();
        let energy = display_energy(&layout, &current, &previous, picture).unwrap();
        assert_eq!(energy[0], 0);
        assert!(energy[1] > 0);
    }

    #[test]
    fn a_picture_that_stands_still_says_nothing() {
        let layout = DisplayLayout::new(&two_displays(), CoordinateSpace::Physical);
        let bounds = layout.capture_bounds(&[true, true]).unwrap();
        let still = solid(128);
        let previous = frame_of(&still);
        let current = frame_of(&still);
        let energy = display_energy(&layout, &current, &previous, bounds).unwrap();
        assert_eq!(energy, vec![0, 0]);
        // Nothing moved, so every display stays in the picture.
        assert_eq!(moving_displays(&energy), vec![true, true]);
    }

    #[test]
    fn two_pictures_of_different_sizes_carry_no_energy() {
        let layout = DisplayLayout::new(&two_displays(), CoordinateSpace::Physical);
        let bounds = layout.capture_bounds(&[true, true]).unwrap();
        let still = solid(128);
        let previous = frame_of(&still);
        let smaller = Frame::new(WIDTH, HEIGHT - 1, &still[..(WIDTH * (HEIGHT - 1)) as usize]).unwrap();
        assert!(display_energy(&layout, &smaller, &previous, bounds).is_err());
    }

    // The frame view.

    #[test]
    fn a_frame_view_is_checked_against_its_plane() {
        let luma = solid(128);
        let frame = Frame::new(WIDTH, HEIGHT, &luma).unwrap();
        assert_eq!(frame.width(), WIDTH);
        assert_eq!(frame.height(), HEIGHT);
        assert!(Frame::new(0, HEIGHT, &luma).is_err());
        assert!(Frame::new(WIDTH, 0, &luma).is_err());
        assert!(Frame::new(WIDTH, HEIGHT, &luma[..luma.len() - 1]).is_err());
        assert!(Frame::new(WIDTH, HEIGHT, &[128u8; 4]).is_err());
    }

    #[test]
    fn a_picture_gives_its_frame() {
        let picture = Picture::new(
            WIDTH,
            HEIGHT,
            solid(128),
            vec![128; (WIDTH * HEIGHT) as usize / 4],
            vec![128; (WIDTH * HEIGHT) as usize / 4],
        )
        .unwrap();
        let frame = Frame::of_picture(&picture).unwrap();
        assert_eq!(frame.width(), WIDTH);
        assert_eq!(frame.height(), HEIGHT);
        assert_eq!(frame.luma.len(), picture.luma.len());
    }

    // The bar measurement.

    #[test]
    fn a_clean_frame_carries_no_bars() {
        let luma = solid(128);
        let frame = frame_of(&luma);
        let crop = detect(&frame, &Settings::default());
        assert_eq!(crop.kind(), CropKind::None);
        assert_eq!(crop.borders.top, 0);
        assert_eq!(crop.borders.bottom, 0);
        assert_eq!(crop.borders.left, 0);
        assert_eq!(crop.borders.right, 0);
        assert_eq!(crop.content, CaptureBounds { x: 0, y: 0, width: WIDTH, height: HEIGHT });
    }

    #[test]
    fn letterbox_bars_are_measured() {
        let luma = framed(48, 48, 0, 0);
        let frame = frame_of(&luma);
        let crop = detect(&frame, &Settings::default());
        assert_eq!(crop.kind(), CropKind::Letterbox);
        assert_eq!(crop.borders.top, 48);
        assert_eq!(crop.borders.bottom, 48);
        assert_eq!(crop.borders.left, 0);
        assert_eq!(crop.borders.right, 0);
        assert_eq!(crop.content, CaptureBounds { x: 0, y: 48, width: WIDTH, height: 384 });
    }

    #[test]
    fn pillarbox_bars_are_measured() {
        let luma = framed(0, 0, 64, 64);
        let frame = frame_of(&luma);
        let crop = detect(&frame, &Settings::default());
        assert_eq!(crop.kind(), CropKind::Pillarbox);
        assert_eq!(crop.borders.left, 64);
        assert_eq!(crop.borders.right, 64);
        assert_eq!(crop.content, CaptureBounds { x: 64, y: 0, width: 592, height: HEIGHT });
    }

    #[test]
    fn both_shapes_are_measured_together() {
        let luma = framed(48, 48, 64, 64);
        let frame = frame_of(&luma);
        let crop = detect(&frame, &Settings::default());
        assert_eq!(crop.kind(), CropKind::LetterboxAndPillarbox);
        assert_eq!(crop.content, CaptureBounds { x: 64, y: 48, width: 592, height: 384 });
    }

    #[test]
    fn odd_bars_are_aligned_down_to_even() {
        let luma = framed(49, 0, 65, 0);
        let frame = frame_of(&luma);
        let crop = detect(&frame, &Settings::default());
        assert_eq!(crop.borders.top, 48);
        assert_eq!(crop.borders.left, 64);
        assert_eq!(crop.borders.bottom, 0);
        assert_eq!(crop.borders.right, 0);
    }

    #[test]
    fn a_one_pixel_bar_does_not_count() {
        let luma = framed(1, 0, 1, 0);
        let frame = frame_of(&luma);
        let crop = detect(&frame, &Settings::default());
        assert_eq!(crop.kind(), CropKind::None);
    }

    #[test]
    fn a_bright_pixel_inside_a_bar_breaks_it() {
        let mut luma = framed(48, 48, 0, 0);
        luma[10 * WIDTH as usize + 300] = 235;
        let frame = frame_of(&luma);
        let crop = detect(&frame, &Settings::default());
        // The bar stops at the bright row: ten rows remain above it.
        assert_eq!(crop.borders.top, 10);
        assert_eq!(crop.borders.bottom, 48);
    }

    #[test]
    fn a_bar_over_the_share_is_cut_to_the_share() {
        let luma = framed(300, 0, 0, 0);
        let frame = frame_of(&luma);
        let crop = detect(&frame, &Settings::default());
        // 480 * 45 / 100 = 216, already even.
        assert_eq!(crop.borders.top, 216);
        assert_eq!(crop.content.height, 264);
    }

    #[test]
    fn an_all_black_frame_keeps_a_content_band() {
        let luma = solid(0);
        let frame = frame_of(&luma);
        let crop = detect(&frame, &Settings::default());
        assert_eq!(crop.kind(), CropKind::None);
        assert_eq!(crop.borders.top, 0);
        assert_eq!(crop.borders.bottom, 0);
        assert_eq!(crop.borders.left, 0);
        assert_eq!(crop.borders.right, 0);
        assert_eq!(
            crop.content,
            CaptureBounds {
                x: 0,
                y: 0,
                width: WIDTH,
                height: HEIGHT
            }
        );
        assert!(is_frame_black(&frame, &Settings::default()));
    }

    #[test]
    fn black_leader_and_fade_do_not_corrupt_temporal_clip_crop() {
        let black = solid(0);
        let dark_fade = solid(18);
        let letterbox = framed(48, 48, 0, 0);
        let planes = vec![
            black.clone(),
            black.clone(),
            dark_fade,
            letterbox.clone(),
            letterbox.clone(),
            letterbox.clone(),
            letterbox.clone(),
            letterbox,
        ];
        let views: Vec<Frame<'_>> = planes.iter().map(|p| frame_of(p)).collect();
        let clip = detect_clip(&views, &Settings::default()).unwrap();
        assert!(!clip.all_black);
        assert!(!clip.ambiguous);
        assert!(!clip.mixed_aspect);
        assert_eq!(clip.black_frames, 3);
        assert_eq!(clip.informative_frames, 5);
        assert!(clip.confidence >= 0.75, "confidence={}", clip.confidence);
        assert_eq!(clip.crop.borders.top, 48);
        assert_eq!(clip.crop.borders.bottom, 48);
        assert_eq!(clip.crop.content.height, 384);
        assert!(clip.representative_frame >= 3);
    }

    #[test]
    fn mixed_aspect_scenes_preserve_full_union_and_flag_mixed_aspect() {
        let scope = framed(80, 80, 0, 0);
        let full = solid(140);
        let planes = vec![
            scope.clone(),
            scope.clone(),
            scope,
            full.clone(),
            full.clone(),
            full,
        ];
        let views: Vec<Frame<'_>> = planes.iter().map(|p| frame_of(p)).collect();
        let clip = detect_clip(&views, &Settings::default()).unwrap();
        assert!(!clip.all_black);
        assert!(clip.mixed_aspect);
        assert!(clip.scene_count >= 2);
        assert_eq!(clip.crop.borders.top, 0);
        assert_eq!(clip.crop.borders.bottom, 0);
        assert_eq!(clip.crop.content.height, HEIGHT);
    }

    #[test]
    fn all_black_clip_is_ambiguous_and_non_destructive() {
        let black = solid(0);
        let planes = vec![black.clone(), black.clone(), black.clone(), black];
        let views: Vec<Frame<'_>> = planes.iter().map(|p| frame_of(p)).collect();
        let clip = detect_clip(&views, &Settings::default()).unwrap();
        assert!(clip.all_black);
        assert!(clip.ambiguous);
        assert_eq!(clip.confidence, 0.0);
        assert_eq!(clip.informative_frames, 0);
        assert_eq!(clip.black_frames, 4);
        assert_eq!(clip.crop.borders, Borders::default());
        assert_eq!(clip.crop.content.width, WIDTH);
        assert_eq!(clip.crop.content.height, HEIGHT);
    }

    #[test]
    fn an_odd_picture_keeps_even_content() {
        let width = 721u32;
        let height = 481u32;
        let mut luma = vec![128u8; (width * height) as usize];
        for y in 0..height {
            for x in 0..width {
                if y < 48 || y >= height - 48 || x < 64 || x >= width - 64 {
                    luma[y as usize * width as usize + x as usize] = 0;
                }
            }
        }
        let frame = Frame::new(width, height, &luma).unwrap();
        let crop = detect(&frame, &Settings::default());
        assert_eq!(crop.borders.top, 48);
        assert_eq!(crop.borders.left, 64);
        // 721 - 128 = 593 and 481 - 96 = 385: the odd remainders drop.
        assert_eq!(crop.content.width, 592);
        assert_eq!(crop.content.height, 384);
    }

    #[test]
    fn the_mean_boundary_counts_as_black() {
        let mut luma = solid(128);
        for y in 0..2 {
            for x in 0..WIDTH {
                luma[y as usize * WIDTH as usize + x as usize] = 24;
            }
        }
        let frame = frame_of(&luma);
        assert_eq!(detect(&frame, &Settings::default()).borders.top, 2);
        for y in 0..2 {
            for x in 0..WIDTH {
                luma[y as usize * WIDTH as usize + x as usize] = 25;
            }
        }
        let frame = frame_of(&luma);
        assert_eq!(detect(&frame, &Settings::default()).borders.top, 0);
    }

    #[test]
    fn the_crop_reports_its_shape_and_json() {
        let luma = framed(48, 48, 0, 0);
        let frame = frame_of(&luma);
        let crop = detect(&frame, &Settings::default());
        let value = crop.to_value();
        assert_eq!(value["kind"], "letterbox");
        assert_eq!(value["borders"]["top"], 48);
        assert_eq!(value["content"]["height"], 384);
        assert_eq!(crop.kind().name(), "letterbox");
    }

    // The display scaling.

    #[test]
    fn a_display_scales_to_even_physical_pixels() {
        let plain = Display { x: 0, y: 0, width: 1920, height: 1080, scale_percent: 100 };
        assert_eq!(
            plain.physical(),
            Some(CaptureBounds { x: 0, y: 0, width: 1920, height: 1080 })
        );
        let doubled = Display { x: 0, y: 0, width: 1920, height: 1080, scale_percent: 200 };
        assert_eq!(
            doubled.physical(),
            Some(CaptureBounds { x: 0, y: 0, width: 3840, height: 2160 })
        );
        let scaled = Display { x: 0, y: 0, width: 1000, height: 1000, scale_percent: 125 };
        assert_eq!(
            scaled.physical(),
            Some(CaptureBounds { x: 0, y: 0, width: 1250, height: 1250 })
        );
    }

    #[test]
    fn odd_edges_stay_inside_the_display() {
        let display = Display { x: 1, y: 1, width: 100, height: 100, scale_percent: 100 };
        assert_eq!(
            display.physical(),
            Some(CaptureBounds { x: 2, y: 2, width: 98, height: 98 })
        );
        let scaled = Display { x: 1, y: 1, width: 99, height: 99, scale_percent: 125 };
        let rect = scaled.physical().unwrap();
        assert_eq!(rect.x % 2, 0);
        assert_eq!(rect.y % 2, 0);
        assert_eq!(rect.width % 2, 0);
        assert_eq!(rect.height % 2, 0);
        assert!(rect.x >= 1);
        // The far logical edge is 100; at 125 percent it lands at 125.
        assert!(i64::from(rect.x) + i64::from(rect.width) <= 125);
    }

    #[test]
    fn a_negative_origin_survives_scaling() {
        let left = Display { x: -1920, y: 0, width: 1920, height: 1080, scale_percent: 100 };
        assert_eq!(
            left.physical(),
            Some(CaptureBounds { x: -1920, y: 0, width: 1920, height: 1080 })
        );
        let scaled = Display { x: -100, y: 0, width: 100, height: 100, scale_percent: 200 };
        assert_eq!(
            scaled.physical(),
            Some(CaptureBounds { x: -200, y: 0, width: 200, height: 200 })
        );
        let odd = Display { x: -101, y: 0, width: 100, height: 100, scale_percent: 100 };
        assert_eq!(
            odd.physical(),
            Some(CaptureBounds { x: -100, y: 0, width: 98, height: 100 })
        );
    }

    #[test]
    fn a_collapsed_display_carries_no_rectangle() {
        let zero_scale = Display { x: 0, y: 0, width: 1920, height: 1080, scale_percent: 0 };
        assert_eq!(zero_scale.physical(), None);
        let zero_width = Display { x: 0, y: 0, width: 0, height: 1080, scale_percent: 100 };
        assert_eq!(zero_width.physical(), None);
        let zero_height = Display { x: 0, y: 0, width: 1920, height: 0, scale_percent: 100 };
        assert_eq!(zero_height.physical(), None);
    }

    // The layout measurement.

    fn display(x: i32, y: i32, width: u32, height: u32, scale: u32) -> Display {
        Display { x, y, width, height, scale_percent: scale }
    }

    #[test]
    fn two_adjacent_active_displays_capture_together() {
        let displays = [
            display(0, 0, 1920, 1080, 100),
            display(1920, 0, 1920, 1080, 100),
        ];
        let bounds = capture_bounds(&displays, CoordinateSpace::Scaled, &[true, true]).unwrap();
        assert_eq!(bounds, CaptureBounds { x: 0, y: 0, width: 3840, height: 1080 });
    }

    #[test]
    fn a_black_display_between_two_active_ones_is_never_covered() {
        let displays = [
            display(0, 0, 1000, 1000, 100),
            display(1000, 0, 1000, 1000, 100),
            display(2000, 0, 1000, 1000, 100),
        ];
        let bounds = capture_bounds(&displays, CoordinateSpace::Scaled, &[true, false, true]).unwrap();
        // The two active arms measure the same; the top left wins.
        assert_eq!(bounds, CaptureBounds { x: 0, y: 0, width: 1000, height: 1000 });
    }

    #[test]
    fn an_l_shaped_layout_captures_one_arm() {
        let displays = [display(0, 0, 1000, 1000, 100), display(1000, 1000, 1000, 1000, 100)];
        let bounds = capture_bounds(&displays, CoordinateSpace::Scaled, &[true, true]).unwrap();
        assert_eq!(bounds, CaptureBounds { x: 0, y: 0, width: 1000, height: 1000 });
    }

    #[test]
    fn overlapping_displays_still_cover_their_union() {
        let displays = [display(0, 0, 2000, 1000, 100), display(1000, 0, 2000, 1000, 100)];
        let bounds = capture_bounds(&displays, CoordinateSpace::Scaled, &[true, true]).unwrap();
        assert_eq!(bounds, CaptureBounds { x: 0, y: 0, width: 3000, height: 1000 });
    }

    #[test]
    fn a_mixed_density_gap_is_never_crossed() {
        let displays = [display(0, 0, 1920, 1080, 100), display(1920, 0, 1920, 1080, 200)];
        let bounds = capture_bounds(&displays, CoordinateSpace::Scaled, &[true, true]).unwrap();
        // The second display scales to twice its logical size, leaving a
        // gap the bounds never cross; the larger arm wins.
        assert_eq!(bounds, CaptureBounds { x: 3840, y: 0, width: 3840, height: 2160 });
    }

    #[test]
    fn the_desktop_of_this_platform_names_the_space_it_reports() {
        // A desktop that is per monitor aware hands the bounds of a display
        // out in the pixels of that display; a desktop that scales hands
        // them out in the units it draws them in. Each one is measured in
        // the space it reports.
        let displays = [display(0, 0, 1920, 1080, 100), display(1920, 0, 1920, 1080, 200)];
        let space = desktop_space();
        let bounds = capture_bounds(&displays, space, &[true, true]).unwrap();
        if crate::screen_capture::basic::display_bounds_are_physical() {
            assert_eq!(space, CoordinateSpace::Physical);
            // The displays stand side by side: the capture has no hole.
            assert_eq!(bounds, CaptureBounds { x: 0, y: 0, width: 3840, height: 1080 });
        } else {
            assert_eq!(space, CoordinateSpace::Scaled);
            // The second display scales to twice its logical size, leaving a
            // gap the bounds never cross; the larger arm wins.
            assert_eq!(bounds, CaptureBounds { x: 3840, y: 0, width: 3840, height: 2160 });
        }
    }

    #[test]
    fn a_layout_with_no_active_display_is_an_error() {
        let displays = [display(0, 0, 1920, 1080, 100)];
        assert!(capture_bounds(&displays, CoordinateSpace::Scaled, &[false]).is_err());
        assert!(capture_bounds(&[], CoordinateSpace::Scaled, &[]).is_err());
    }

    #[test]
    fn a_mismatched_active_list_is_an_error() {
        let displays = [display(0, 0, 1920, 1080, 100), display(1920, 0, 1920, 1080, 100)];
        assert!(capture_bounds(&displays, CoordinateSpace::Scaled, &[true]).is_err());
        assert!(capture_bounds(&displays, CoordinateSpace::Scaled, &[true, true, true]).is_err());
    }

    #[test]
    fn every_edge_of_the_bounds_is_even() {
        let displays = [
            display(0, 0, 1920, 1080, 100),
            display(1920, 0, 1921, 1081, 125),
            display(0, 1080, 1920, 1080, 150),
        ];
        let bounds = capture_bounds(&displays, CoordinateSpace::Scaled, &[true, true, true]).unwrap();
        assert_eq!(bounds.x % 2, 0);
        assert_eq!(bounds.y % 2, 0);
        assert_eq!(bounds.width % 2, 0);
        assert_eq!(bounds.height % 2, 0);
    }

    #[test]
    fn the_focus_selector_finds_the_display_under_a_point() {
        let displays = [display(0, 0, 1920, 1080, 100), display(1920, 0, 1920, 1080, 100)];
        assert_eq!(display_at(&displays, 100, 100), Some(0));
        assert_eq!(display_at(&displays, 1920, 500), Some(1));
        assert_eq!(display_at(&displays, 0, 0), Some(0));
        assert_eq!(display_at(&displays, 3840, 500), None);
        assert_eq!(display_at(&displays, -1, 0), None);
        assert_eq!(display_at(&displays, 1919, 1079), Some(0));
        assert_eq!(display_at(&displays, 1919, 1080), None);
    }

    #[test]
    fn the_focus_selector_overlaps_resolve_to_the_first_display() {
        let displays = [display(0, 0, 2000, 2000, 100), display(1000, 1000, 2000, 2000, 100)];
        assert_eq!(display_at(&displays, 1500, 1500), Some(0));
        assert_eq!(display_at(&displays, 2500, 1500), Some(1));
    }

    // The peer refinement.

    /// A peer that answers with a fixed body and records what it was asked.
    struct Peer {
        body: String,
        seen: Arc<Mutex<Vec<String>>>,
    }

    impl Peer {
        fn new(body: &str) -> (Self, Arc<Mutex<Vec<String>>>) {
            let seen = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    body: body.to_owned(),
                    seen: seen.clone(),
                },
                seen,
            )
        }
    }

    impl Transport for Peer {
        fn send(&self, _provider: &Provider, request: &Request) -> R<Vec<u8>> {
            self.seen
                .lock()
                .unwrap()
                .push(String::from_utf8_lossy(&request.body).into_owned());
            Ok(self.body.clone().into_bytes())
        }
    }

    fn chat(text: &str) -> String {
        json!({"choices": [{"message": {"content": text}}]}).to_string()
    }

    fn peer_provider(capabilities: &[Capability]) -> Provider {
        Provider {
            id: "peer".to_owned(),
            kind: ProviderKind::Chat,
            endpoint: Endpoint::Http {
                url: "http://127.0.0.1:9/peer".to_owned(),
                path: "/v1/chat/completions".to_owned(),
            },
            auth: Auth::None,
            model: None,
            capabilities: capabilities.to_vec(),
            priority: 0,
            enabled: true,
            protocols: Vec::new(),
            oauth: Default::default(),
        }
    }

    fn registry_with(capabilities: &[Capability]) -> Registry {
        Registry {
            enabled: true,
            providers: vec![peer_provider(capabilities)],
        }
    }

    /// A letterboxed baseline: 48 rows top and bottom, content 720 by 384.
    fn letterboxed() -> Crop {
        let luma = framed(48, 48, 0, 0);
        let frame = frame_of(&luma);
        detect(&frame, &Settings::default())
    }

    fn facts_for(crop: &Crop, settings: Settings) -> FramingFacts {
        FramingFacts {
            width: WIDTH,
            height: HEIGHT,
            crop: crop.clone(),
            settings,
            picture: None,
        }
    }

    #[test]
    fn the_deterministic_baseline_is_the_measured_crop() {
        let crop = letterboxed();
        let facts = facts_for(&crop, Settings::default());
        let baseline = FramingAdvisor::propose_deterministic(&facts);
        assert_eq!(baseline, crop);
    }

    #[test]
    fn a_peer_tightens_the_crop() {
        let baseline = letterboxed();
        let facts = facts_for(&baseline, Settings::default());
        let (peer, seen) = Peer::new(&chat(
            r#"{"top": 10, "bottom": 10, "left": 10, "right": 10}"#,
        ));
        let registry = registry_with(&[Capability::Vision]);
        let ai = AiRouter::new(&registry, &peer);
        let proposal = FramingAdvisor::refine_with_ai(&facts, baseline.clone(), &ai);
        assert_eq!(proposal.source, DecisionSource::Refined);
        assert_eq!(proposal.fallback, None);
        // 384 * 10 / 100 = 38 per side; 720 * 10 / 100 = 72 per side.
        assert_eq!(
            proposal.proposal.content,
            CaptureBounds { x: 72, y: 86, width: 576, height: 308 }
        );
        assert_eq!(proposal.proposal.borders, baseline.borders);
        let asked = seen.lock().unwrap();
        assert_eq!(asked.len(), 1);
        assert!(asked[0].contains("720"));
        assert!(asked[0].contains("384"));
    }

    #[test]
    fn a_missing_side_gives_up_nothing() {
        let baseline = letterboxed();
        let facts = facts_for(&baseline, Settings::default());
        let (peer, _seen) = Peer::new(&chat(r#"{"top": 5}"#));
        let registry = registry_with(&[Capability::Vision]);
        let ai = AiRouter::new(&registry, &peer);
        let proposal = FramingAdvisor::refine_with_ai(&facts, baseline.clone(), &ai);
        assert_eq!(proposal.source, DecisionSource::Refined);
        // 384 * 5 / 100 = 19, aligned down to 18.
        assert_eq!(
            proposal.proposal.content,
            CaptureBounds { x: 0, y: 66, width: WIDTH, height: 366 }
        );
    }

    #[test]
    fn a_share_outside_the_range_is_refused() {
        for answer in [
            r#"{"top": 30}"#,
            r#"{"top": -1}"#,
            r#"{"top": 2.5}"#,
            r#"{"top": "x"}"#,
        ] {
            let baseline = letterboxed();
            let facts = facts_for(&baseline, Settings::default());
            let (peer, _seen) = Peer::new(&chat(answer));
            let registry = registry_with(&[Capability::Vision]);
            let ai = AiRouter::new(&registry, &peer);
            let proposal = FramingAdvisor::refine_with_ai(&facts, baseline.clone(), &ai);
            assert_eq!(proposal.source, DecisionSource::Deterministic, "{answer}");
            assert!(proposal.fallback.is_some(), "{answer}");
            assert_eq!(proposal.proposal, baseline);
        }
    }

    #[test]
    fn an_answer_without_an_object_is_refused() {
        for answer in ["no braces here", r#"{"top": "#, "{}" ] {
            let baseline = letterboxed();
            let facts = facts_for(&baseline, Settings::default());
            let (peer, _seen) = Peer::new(&chat(answer));
            let registry = registry_with(&[Capability::Vision]);
            let ai = AiRouter::new(&registry, &peer);
            let proposal = FramingAdvisor::refine_with_ai(&facts, baseline.clone(), &ai);
            if answer == "{}" {
                // An empty object is a valid answer: every side gives up nothing.
                assert_eq!(proposal.source, DecisionSource::Refined);
                assert_eq!(proposal.proposal, baseline);
            } else {
                assert_eq!(proposal.source, DecisionSource::Deterministic, "{answer}");
                assert_eq!(proposal.proposal, baseline);
            }
        }
    }

    #[test]
    fn a_fenced_answer_still_carries_its_object() {
        let baseline = letterboxed();
        let facts = facts_for(&baseline, Settings::default());
        let (peer, _seen) = Peer::new(&chat("```json\n{\"top\": 4}\n```"));
        let registry = registry_with(&[Capability::Vision]);
        let ai = AiRouter::new(&registry, &peer);
        let proposal = FramingAdvisor::refine_with_ai(&facts, baseline, &ai);
        assert_eq!(proposal.source, DecisionSource::Refined);
        // 384 * 4 / 100 = 15, aligned down to 14.
        assert_eq!(proposal.proposal.content.y, 48 + 14);
        assert_eq!(proposal.proposal.content.height, 384 - 14);
    }

    #[test]
    fn a_peer_that_fails_leaves_the_baseline() {
        struct Down;
        impl Transport for Down {
            fn send(&self, _provider: &Provider, _request: &Request) -> R<Vec<u8>> {
                Err("the peer is down".to_owned())
            }
        }
        let baseline = letterboxed();
        let facts = facts_for(&baseline, Settings::default());
        let registry = registry_with(&[Capability::Vision]);
        let ai = AiRouter::new(&registry, &Down);
        let proposal = FramingAdvisor::refine_with_ai(&facts, baseline.clone(), &ai);
        assert_eq!(proposal.source, DecisionSource::Deterministic);
        assert_eq!(proposal.fallback.as_deref(), Some("the peer is down"));
        assert_eq!(proposal.proposal, baseline);
    }

    #[test]
    fn a_registry_without_the_capability_leaves_the_baseline() {
        let baseline = letterboxed();
        let facts = facts_for(&baseline, Settings::default());
        let (peer, _seen) = Peer::new(&chat(r#"{"top": 10}"#));
        let registry = registry_with(&[Capability::Plan]);
        let ai = AiRouter::new(&registry, &peer);
        let proposal = FramingAdvisor::refine_with_ai(&facts, baseline.clone(), &ai);
        assert_eq!(proposal.source, DecisionSource::Deterministic);
        assert!(proposal.fallback.is_some());
        assert_eq!(proposal.proposal, baseline);
    }

    #[test]
    fn the_shrink_budget_holds() {
        let baseline = letterboxed();
        let mut settings = Settings::default();
        settings.peer_max_shrink_percent = 20;
        let facts = facts_for(&baseline, settings);
        let (peer, _seen) = Peer::new(&chat(r#"{"top": 25, "bottom": 25}"#));
        let registry = registry_with(&[Capability::Vision]);
        let ai = AiRouter::new(&registry, &peer);
        let proposal = FramingAdvisor::refine_with_ai(&facts, baseline, &ai);
        assert_eq!(proposal.source, DecisionSource::Refined);
        // The budget is 384 * 20 / 100 = 76; the two 96-pixel sides are
        // scaled down to 38 each.
        assert_eq!(proposal.proposal.content.height, 384 - 76);
        assert_eq!(proposal.proposal.content.y, 48 + 38);
    }

    // The end-to-end frame entry.

    /// A fresh data folder for one test, with the old one restored.
    struct DataDir {
        path: PathBuf,
        saved: Option<std::ffi::OsString>,
    }

    impl DataDir {
        fn fresh(name: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("frame-crop-{}-{name}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            let saved = std::env::var_os("DISC_LIBRARY_DATA");
            std::env::set_var("DISC_LIBRARY_DATA", &path);
            Self { path, saved }
        }
    }

    impl Drop for DataDir {
        fn drop(&mut self) {
            match &self.saved {
                Some(value) => std::env::set_var("DISC_LIBRARY_DATA", value),
                None => std::env::remove_var("DISC_LIBRARY_DATA"),
            }
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn frame_runs_end_to_end_with_the_ai_door_closed() {
        let _lock = crate::overrides::test_env_lock();
        let data = DataDir::fresh("closed");
        let luma = framed(48, 48, 0, 0);
        let view = frame_of(&luma);
        let proposal = frame(&view, &Settings::default());
        assert_eq!(proposal.source, DecisionSource::Deterministic);
        // A missing registry file leaves the AI door closed.
        assert_eq!(proposal.fallback.as_deref(), Some("AI is switched off"));
        assert_eq!(proposal.proposal, detect(&view, &Settings::default()));
        drop(data);
    }

    #[test]
    fn frame_runs_end_to_end_with_a_configured_peer() {
        let _lock = crate::overrides::test_env_lock();
        let data = DataDir::fresh("configured");
        fs::write(
            data.path.join("providers.json"),
            json!({
                "enabled": true,
                "providers": [{
                    "id": "local-peer",
                    "kind": "chat",
                    "url": "http://127.0.0.1:9/chat",
                    "capabilities": ["vision"],
                }],
            })
            .to_string(),
        )
        .unwrap();
        let luma = framed(48, 48, 0, 0);
        let view = frame_of(&luma);
        let proposal = frame(&view, &Settings::default());
        // The configured peer cannot be reached, so the measured crop
        // stands and the answer says why.
        assert_eq!(proposal.source, DecisionSource::Deterministic);
        assert!(proposal.fallback.is_some());
        assert_eq!(proposal.proposal, detect(&view, &Settings::default()));
        drop(data);
    }

    // The command line.

    #[test]
    fn the_command_line_names_a_source() {
        let answer = cli(&["disc-library".to_owned(), "--frame-crop".to_owned()]).unwrap();
        assert_eq!(serde_json::from_str::<V>(&answer).unwrap()["error"], "Name a source");
        assert_eq!(cli(&["disc-library".to_owned(), "--scene-qc".to_owned()]), None);
        assert_eq!(cli(&["disc-library".to_owned()]), None);
        assert_eq!(cli(&[]), None);
    }

    #[test]
    fn the_command_line_reads_a_missing_source() {
        let answer =
            cli(&["disc-library".to_owned(), "--frame-crop".to_owned(), "/no/such/source.m2v".to_owned()])
                .unwrap();
        let value = serde_json::from_str::<V>(&answer).unwrap();
        assert!(value["error"].as_str().is_some());
    }

    #[test]
    fn the_command_line_names_a_layout() {
        let answer =
            cli(&["disc-library".to_owned(), "--frame-crop".to_owned(), "--layout".to_owned()])
                .unwrap();
        assert_eq!(serde_json::from_str::<V>(&answer).unwrap()["error"], "Name a layout");
    }

    #[test]
    fn the_command_line_reports_a_layout() {
        let path = std::env::temp_dir().join(format!("frame-crop-{}-layout.json", std::process::id()));
        fs::write(
            &path,
            json!({
                "displays": [
                    {"x": 0, "y": 0, "width": 1920, "height": 1080, "scale_percent": 100},
                    {"x": 1920, "y": 0, "width": 1920, "height": 1080, "scale_percent": 125},
                ],
                "active": [true, true],
                "point": [2000, 500],
                "space": "scaled",
            })
            .to_string(),
        )
        .unwrap();
        let answer = cli(&[
            "disc-library".to_owned(),
            "--frame-crop".to_owned(),
            "--layout".to_owned(),
            path.display().to_string(),
        ])
        .unwrap();
        let value = serde_json::from_str::<V>(&answer).unwrap();
        // The second display scales to 125 percent, leaving a gap the
        // bounds never cross; the larger arm wins.
        assert_eq!(value["space"], "scaled");
        assert_eq!(value["bounds"]["x"], 2400);
        assert_eq!(value["bounds"]["width"], 2400);
        assert_eq!(value["bounds"]["height"], 1350);
        assert_eq!(value["focus"], 1);
        assert!(value["displays"][0]["width"] == 1920);
        fs::remove_file(&path).ok();
    }

    #[test]
    fn the_command_line_reports_a_physical_layout_without_a_hole() {
        let path = std::env::temp_dir().join(format!("frame-crop-{}-physical.json", std::process::id()));
        fs::write(
            &path,
            json!({
                "displays": [
                    {"x": 0, "y": 0, "width": 1920, "height": 1080, "scale_percent": 100},
                    {"x": 1920, "y": 0, "width": 1920, "height": 1080, "scale_percent": 125},
                ],
                "active": [true, true],
                "space": "physical",
            })
            .to_string(),
        )
        .unwrap();
        let answer = cli(&[
            "disc-library".to_owned(),
            "--frame-crop".to_owned(),
            "--layout".to_owned(),
            path.display().to_string(),
        ])
        .unwrap();
        let value = serde_json::from_str::<V>(&answer).unwrap();
        // The bounds of a desktop that reports the pixels of each display
        // are the pixels of each display: the two stand side by side and
        // the picture carries no black padding.
        assert_eq!(value["space"], "physical");
        assert_eq!(value["bounds"]["x"], 0);
        assert_eq!(value["bounds"]["width"], 3840);
        assert_eq!(value["bounds"]["height"], 1080);
        assert_eq!(value["displays"][1]["x"], 1920);
        assert_eq!(value["displays"][1]["width"], 1920);
        fs::remove_file(&path).ok();
    }

    #[test]
    fn the_command_line_reports_a_broken_layout() {
        let path = std::env::temp_dir().join(format!("frame-crop-{}-broken.json", std::process::id()));
        fs::write(&path, "{ not json").unwrap();
        let answer = cli(&[
            "disc-library".to_owned(),
            "--frame-crop".to_owned(),
            "--layout".to_owned(),
            path.display().to_string(),
        ])
        .unwrap();
        assert!(serde_json::from_str::<V>(&answer).unwrap()["error"]
            .as_str()
            .is_some());
        fs::remove_file(&path).ok();
    }

    // The module's own closure.

    #[test]
    fn the_module_starts_no_external_program_and_holds_no_unsafe() {
        // The module is one file, so the scan list is the file itself.
        // The test module is cut off first: it names the very needles it
        // looks for, and those names are test text, not product code.
        let source = include_str!("frame_crop.rs");
        let product = source.split("#[cfg(test)]").next().unwrap();
        for needle in [
            "Command",
            "process::Command",
            "unsafe {",
            "unsafe fn",
            "unsafe impl",
            "unsafe extern",
        ] {
            assert!(!product.contains(needle), "{needle} must not appear");
        }
    }

    #[test]
    fn product_text_carries_no_hype_naming_tokens() {
        let source = include_str!("frame_crop.rs");
        let product = source.split("#[cfg(test)]").next().unwrap().to_lowercase();
        for token in [
            "native",
            "sota",
            "frontier",
            "elite",
            "ultimate",
            "advanced",
            "enhanced",
            "next-gen",
            "smart",
            "premium",
            "turbo",
            "robust",
            "seamless",
        ] {
            assert!(!product.contains(token), "the naming token {token:?} must not appear");
        }
    }

    #[test]
    fn product_names_carry_no_version_labels() {
        let source = include_str!("frame_crop.rs");
        let product = source.split("#[cfg(test)]").next().unwrap();
        for word in product.split(|c: char| !c.is_ascii_alphanumeric()) {
            let low = word.to_ascii_lowercase();
            let labeled =
                low.len() >= 2 && low.starts_with('v') && low[1..].bytes().all(|c| c.is_ascii_digit());
            assert!(!labeled, "the version label {word:?} must not appear");
        }
    }
}
