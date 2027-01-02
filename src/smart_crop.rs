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

/// The bars of one picture, measured deterministically.
///
/// A line counts as a bar line when its mean luma is at or below the
/// setting and its luma spread is no wider than the setting allows. The
/// bars are the runs of bar lines that reach the four edges. A bar shorter
/// than the minimum does not count, and a bar wider than the largest share
/// is cut down to that share. Every bar is then aligned down to an even
/// count, so every cropped side stays on the even grid, and a picture with
/// an odd size leaves an odd content row or column that the crop drops as
/// well. The same picture always measures the same.
pub fn detect(frame: &Frame<'_>, settings: &Settings) -> Crop {
    let width = frame.width();
    let height = frame.height();
    let row_black = |y: u32| -> bool {
        let (sum, spread) = frame.row_stats(y);
        sum <= u64::from(settings.black_luma) * u64::from(width)
            && u64::from(spread) <= u64::from(settings.black_spread)
    };
    let column_black = |x: u32| -> bool {
        let (sum, spread) = frame.column_stats(x);
        sum <= u64::from(settings.black_luma) * u64::from(height)
            && u64::from(spread) <= u64::from(settings.black_spread)
    };
    let mut top = 0;
    while top < height && row_black(top) {
        top += 1;
    }
    let mut bottom = 0;
    while bottom < height && row_black(height - 1 - bottom) {
        bottom += 1;
    }
    let mut left = 0;
    while left < width && column_black(left) {
        left += 1;
    }
    let mut right = 0;
    while right < width && column_black(width - 1 - right) {
        right += 1;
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
    Crop {
        borders,
        content: CaptureBounds {
            x: borders.left as i32,
            y: borders.top as i32,
            width: content_width,
            height: content_height,
        },
    }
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

/// The framing the product executes for one picture.
///
/// The measurement is the baseline and always complete. When a peer is
/// configured it may tighten the crop inside the engine's bounds; when no
/// peer is configured, or none answers, the measured crop stands and the
/// answer says so.
pub fn frame(frame: &Frame<'_>, settings: &Settings) -> VerifiedProposal<Crop> {
    let crop = detect(frame, settings);
    let mut facts = FramingFacts {
        width: frame.width(),
        height: frame.height(),
        crop: crop.clone(),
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

/// The layout report the command line answers with.
fn layout_report(a: &[String]) -> String {
    let path = match a.get(3) {
        Some(path) => PathBuf::from(path),
        None => return json!({"error": "Name a layout"}).to_string(),
    };
    let layout = match layout_of(&path) {
        Ok(layout) => layout,
        Err(fault) => return json!({"error": fault}).to_string(),
    };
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
    report.to_string()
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
/// `--smart-crop <source>` measures the first picture of a source, frames
/// it and answers with one JSON object that carries the measurement, the
/// crop in force and the record of where it came from.
/// `--smart-crop --layout <path>` measures a desktop layout file and
/// answers with the capture bounds and the display under a point.
pub fn cli(a: &[String]) -> Option<String> {
    if a.get(1).map(|s| s.as_str()) != Some("--smart-crop") {
        return None;
    }
    if a.get(2).map(|s| s.as_str()) == Some("--layout") {
        return Some(layout_report(a));
    }
    let path = match a.get(2) {
        Some(path) => PathBuf::from(path),
        None => return Some(json!({"error": "Name a source"}).to_string()),
    };
    let pictures = match pictures_of(&path, 1) {
        Ok(pictures) => pictures,
        Err(fault) => return Some(json!({"error": fault}).to_string()),
    };
    let picture = match pictures.first() {
        Some(picture) => picture,
        None => return Some(json!({"error": "The source carries no picture"}).to_string()),
    };
    let view = match Frame::of_picture(picture) {
        Ok(view) => view,
        Err(fault) => return Some(json!({"error": fault}).to_string()),
    };
    let measured = detect(&view, &Settings::default());
    let proposal = frame(&view, &Settings::default());
    Some(
        json!({
            "label": label_of(&path),
            "size": [view.width(), view.height()],
            "measured": measured.to_value(),
            "crop": proposal.proposal.to_value(),
            "source": match proposal.source {
                DecisionSource::Deterministic => "deterministic",
                DecisionSource::Refined => "refined",
            },
            "fallback": proposal.fallback,
        })
        .to_string(),
    )
}

