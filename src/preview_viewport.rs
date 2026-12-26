//! Preview viewport: picture geometry that follows the display scale, the
//! scrub and seek transport, frame stepping and the before/after split view.
//!
//! The viewport is declared once, in
//! `design/widgets/viewport.disc-library.preview.dzv3`, and that declaration is
//! what fixes its geometry, its controls and its labels: the numbers and the
//! control inventory below are read from it, never restated here. The Preview
//! page keeps one [`PreviewView`], forwards pointer events to it and paints
//! what [`PreviewView::draw`] returns. The picture is fitted to the area the
//! page hands it instead of a fixed size, so it grows and shrinks with the
//! window and is sampled at the display resolution when the scale changes.

use crate::design_widgets;
use crate::native::Canvas;
use crate::paint::{CYAN, LINE, MUTED, SOFT, WHITE};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Colour behind the picture while no frame has arrived.
const BACKDROP: u32 = 0x03070c;

/// The geometry the preview viewport declaration declares.
///
/// Every number here is read from the declaration; none of them is restated in
/// this file, so changing the declaration changes the viewport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    /// Smallest picture the viewport draws, measured on its longest side.
    pub minimum_picture: i32,
    /// Largest picture the viewport draws, measured on its longest side.
    pub maximum_picture: i32,
    /// Height of the transport row.
    pub transport_height: i32,
    /// Space between the picture and the transport row, and between two of its
    /// controls.
    pub transport_gap: i32,
    /// Height of the scrub track.
    pub scrub_track: i32,
    /// How far a press reaches from the scrub track and still scrubs.
    pub scrub_grab: i32,
    /// Width of the playhead drawn on the scrub track.
    pub playhead_width: i32,
    /// Radius of the corners of a control.
    pub corner_radius: i32,
    /// How much of the picture the divider keeps at each end, as a fraction.
    pub split_edge: f64,
    /// Width of the divider handle.
    pub split_handle: i32,
    /// Space between the transport row and the position readout.
    pub status_offset: i32,
    /// Height of the position readout.
    pub status_height: i32,
    /// Smallest pointer target the declaration gives every control.
    pub pointer_target: i32,
}

impl Geometry {
    fn read(declaration: &design_widgets::Declaration) -> Result<Self, String> {
        let token = |path: &str| declaration.token(path).map(|value| value as i32);
        Ok(Self {
            minimum_picture: token("scene.disc-library.preview.viewport/minimum_width_dip")?,
            maximum_picture: token("scene.disc-library.preview.viewport/maximum_picture_dip")?,
            transport_height: token("controls.disc-library.preview.transport/minimum_height_dip")?,
            transport_gap: token("controls.disc-library.preview.transport/gap_dip")?,
            scrub_track: token("control.disc-library.preview.scrub/minimum_height_dip")?,
            scrub_grab: token("control.disc-library.preview.scrub/grab_dip")?,
            playhead_width: token("control.disc-library.preview.scrub/playhead_width_dip")?,
            corner_radius: token("controls.disc-library.preview.transport/corner_radius_dip")?,
            split_edge: token("overlays.disc-library.preview.comparison/minimum_edge_percent")?
                as f64
                / 100.0,
            split_handle: token("overlays.disc-library.preview.comparison/minimum_width_dip")?,
            status_offset: token("status.disc-library.preview.position/offset_dip")?,
            status_height: token("status.disc-library.preview.position/minimum_height_dip")?,
            pointer_target: token("widget.disc-library.preview.viewport/pointer_target_min_dip")?,
        })
    }
}

/// The geometry the preview viewport draws with.
pub fn geometry() -> &'static Geometry {
    static GEOMETRY: OnceLock<Geometry> = OnceLock::new();
    GEOMETRY.get_or_init(|| {
        Geometry::read(design_widgets::viewport()).unwrap_or_else(|error| {
            panic!("the preview viewport declaration is incomplete: {error}")
        })
    })
}

/// Where a control of the transport row sits in the row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Anchor {
    /// The control is placed from the left of the row.
    Leading,
    /// The control is placed from the right of the row.
    Trailing,
    /// The control takes the space the other controls leave.
    Fill,
}

/// One control of the transport row, as the declaration declares it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControlSpec {
    /// The command the control runs.
    pub command: &'static str,
    /// The label the declaration gives the control.
    pub label: &'static str,
    /// The icon the declaration gives the control, when it declares one.
    pub icon: Option<&'static str>,
    /// Where the control sits in the row.
    pub anchor: Anchor,
    /// Smallest width the control declares for itself.
    pub width: i32,
    /// Smallest height the control declares for itself.
    pub height: i32,
}

fn anchor_of(declared: &str) -> Result<Anchor, String> {
    match declared {
        "leading" => Ok(Anchor::Leading),
        "trailing" => Ok(Anchor::Trailing),
        "fill" => Ok(Anchor::Fill),
        other => Err(format!("the declaration anchors a control at {other}")),
    }
}

/// The controls of the transport row, in the order the declaration declares
/// them. The row is laid out from these, so a control the declaration adds or
/// removes appears in the row without a change here.
pub fn controls() -> &'static [ControlSpec] {
    static CONTROLS: OnceLock<Vec<ControlSpec>> = OnceLock::new();
    CONTROLS.get_or_init(|| {
        let declaration = design_widgets::viewport();
        let transport = declaration
            .slot_children("controls")
            .into_iter()
            .next()
            .expect("the viewport declares a transport");
        let index = index_of(declaration, &transport.id);
        declaration
            .children(index)
            .iter()
            .map(|control| {
                let at = index_of(declaration, &control.id);
                let node = &declaration.nodes[at];
                ControlSpec {
                    command: hold(control.text("command").unwrap_or("")),
                    label: hold(control.text("label").unwrap_or("")),
                    icon: control.text("icon").map(hold),
                    anchor: anchor_of(control.text("anchor").unwrap_or("fill"))
                        .unwrap_or_else(|error| panic!("{error}")),
                    width: node.minimum_width.unwrap_or(0) as i32,
                    height: node.minimum_height.unwrap_or(0) as i32,
                }
            })
            .collect()
    })
}

/// The index of a node in the declaration's tree.
fn index_of(declaration: &design_widgets::Declaration, id: &str) -> usize {
    declaration
        .nodes
        .iter()
        .position(|node| node.id == id)
        .unwrap_or(declaration.root)
}

/// Hold a declared string for as long as the program runs.
fn hold(text: &str) -> &'static str {
    Box::leak(text.to_owned().into_boxed_str())
}

/// A picture size in pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Size {
    pub width: u32,
    pub height: u32,
}

impl Size {
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }
    pub const fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }
    /// Display width over display height. An empty picture reports one so
    /// callers can divide without a special case.
    pub fn ratio(&self) -> f64 {
        if self.is_empty() {
            1.0
        } else {
            self.width as f64 / self.height as f64
        }
    }
}

/// A rectangle in logical pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl Rect {
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }
    pub const fn right(&self) -> i32 {
        self.x + self.w
    }
    pub const fn bottom(&self) -> i32 {
        self.y + self.h
    }
    pub const fn contains(&self, x: i32, y: i32) -> bool {
        x >= self.x && x < self.right() && y >= self.y && y < self.bottom()
    }
    /// The rectangle grown by `n` logical pixels on every side.
    pub fn grow(&self, n: i32) -> Self {
        Self::new(self.x - n, self.y - n, self.w + 2 * n, self.h + 2 * n)
    }
}

/// Picture cadence kept as an exact frames-per-second fraction.
///
/// Discs report 23.976 and 29.97 frames per second as ratios, so the numerator
/// and the denominator stay apart instead of being rounded into one float.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cadence {
    pub numerator: u32,
    pub denominator: u32,
}

impl Cadence {
    /// Cadence used when a disc reports nothing usable.
    pub const FALLBACK: Cadence = Cadence {
        numerator: 24,
        denominator: 1,
    };
    /// Highest cadence the transport steps through.
    pub const MAX_HERTZ: u32 = 240;

    /// Exact cadence from a frames-per-second ratio.
    pub const fn from_parts(numerator: u32, denominator: u32) -> Self {
        if numerator == 0 || denominator == 0 {
            Self::FALLBACK
        } else {
            Self {
                numerator,
                denominator,
            }
        }
    }
    /// Frames per second.
    pub fn hertz(&self) -> f64 {
        self.numerator as f64 / self.denominator as f64
    }
    /// Length of one frame in whole microseconds.
    pub fn frame_micros(&self) -> u64 {
        let (n, d) = (self.numerator as u64, self.denominator as u64);
        (d * 1_000_000 + n / 2) / n
    }
    /// Index of the frame that holds a timestamp.
    pub fn frame_at(&self, ms: u64) -> u64 {
        let (n, d) = (self.numerator as u128, self.denominator as u128);
        ((ms as u128 * n) / (d * 1_000)) as u64
    }
    /// Timestamp at the start of a frame, rounded up so the timestamp always
    /// falls inside its own frame and [`Cadence::frame_at`] reads it back as
    /// the same frame.
    pub fn time_at(&self, frame: u64) -> u64 {
        let (n, d) = (self.numerator as u128, self.denominator as u128);
        let t = frame as u128 * d * 1_000;
        ((t + n - 1) / n) as u64
    }
}

/// A preview position: the frame on screen and its timestamp.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Position {
    pub frame: u64,
    pub ms: u64,
}

/// A decoded picture the viewport can show.
#[derive(Clone, Copy, Debug)]
pub struct Picture {
    pub size: Size,
    pub pixel_aspect: (u32, u32),
    pub duration_ms: u64,
    pub cadence: Cadence,
}

impl Picture {
    /// A picture with no decoded frame yet.
    pub fn empty() -> Self {
        Self {
            size: Size::default(),
            pixel_aspect: (1, 1),
            duration_ms: 0,
            cadence: Cadence::FALLBACK,
        }
    }
}

/// Where the picture lands on the canvas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    /// Logical rectangle inside the preview area.
    pub rect: Rect,
    /// The same rectangle at the canvas scale, which is the size the picture is
    /// sampled into.
    pub device: Rect,
}

/// Picture geometry for one preview.
#[derive(Clone, Copy, Debug)]
pub struct Viewport {
    /// Space the preview may use, in logical pixels.
    pub area: Rect,
    /// Size of the decoded picture.
    pub size: Size,
    /// Pixel aspect ratio of the decoded picture.
    pub pixel_aspect: (u32, u32),
}

impl Viewport {
    pub fn new(area: Rect) -> Self {
        Self {
            area,
            size: Size::default(),
            pixel_aspect: (1, 1),
        }
    }

    /// Display width over display height of the picture, pixel aspect included.
    pub fn ratio(&self) -> f64 {
        let par = match self.pixel_aspect {
            (0, _) | (_, 0) => 1.0,
            (w, h) => w as f64 / h as f64,
        };
        self.size.ratio() * par
    }

    /// Where the picture lands at the canvas scale.
    ///
    /// The picture keeps its display ratio and is centred in the area, so the
    /// logical rectangle is the same on every display. The device rectangle is
    /// that rectangle at the canvas scale and is what the picture is sampled
    /// into, which keeps it sharp when the display scale changes. A picture
    /// whose longest side would fall outside the picture bounds is scaled to
    /// the nearest bound and then overflows the area, which the blit clips.
    pub fn place(&self, canvas: &Canvas) -> Placement {
        let area_w = self.area.w.max(0) as f64;
        let area_h = self.area.h.max(0) as f64;
        let ratio = self.ratio();
        let (w, h) = if ratio * area_h >= area_w {
            (area_w, area_w / ratio)
        } else {
            (area_h * ratio, area_h)
        };
        let long = w.max(h).max(1.0);
        let geometry = geometry();
        let bound = if long > geometry.maximum_picture as f64 {
            geometry.maximum_picture as f64 / long
        } else if long < geometry.minimum_picture as f64 {
            geometry.minimum_picture as f64 / long
        } else {
            1.0
        };
        let w = (w * bound).round().max(1.0) as i32;
        let h = (h * bound).round().max(1.0) as i32;
        let rect = Rect::new(
            self.area.x + (self.area.w - w) / 2,
            self.area.y + (self.area.h - h) / 2,
            w,
            h,
        );
        Placement {
            rect,
            device: Rect::new(
                canvas.px(rect.x),
                canvas.px(rect.y),
                canvas.px(rect.w),
                canvas.px(rect.h),
            ),
        }
    }
}

/// Sample a decoded frame into a placement.
///
/// Pixels are taken from the nearest source pixel, so a picture scaled up by
/// the display scale is sampled at the display resolution instead of being
/// stretched out of a fixed size buffer. Pixels a frame is short of are black.
pub fn blit(canvas: &mut Canvas, frame: &[u32], size: Size, placement: &Placement) {
    let width = canvas.w;
    let height = canvas.h;
    let sw = size.width.max(1) as u64;
    let sh = size.height.max(1) as u64;
    let dw = placement.device.w.max(0) as u64;
    let dh = placement.device.h.max(0) as u64;
    if dw == 0 || dh == 0 {
        return;
    }
    let data = canvas.data();
    for row in 0..dh {
        let y = placement.device.y + row as i32;
        if y < 0 || y >= height {
            continue;
        }
        let source_row = row * sh / dh;
        let base = y as usize * width as usize;
        for column in 0..dw {
            let x = placement.device.x + column as i32;
            if x < 0 || x >= width {
                continue;
            }
            let source = source_row * sw + column * sw / dw;
            data[base + x as usize] = frame.get(source as usize).copied().unwrap_or(0);
        }
    }
}

/// Playback transport for the preview: scrub, seek, frame step and play.
#[derive(Clone, Debug)]
pub struct Transport {
    /// Cadence of the picture being previewed.
    pub cadence: Cadence,
    /// Length of the preview in milliseconds.
    pub duration_ms: u64,
    /// Where the preview stands.
    pub position: Position,
    /// Whether the preview is advancing on its own.
    pub playing: bool,
    /// Rectangle of the scrub bar as it was last drawn.
    pub bar: Rect,
    /// Whether the playhead is being dragged.
    pub scrubbing: bool,
}

impl Transport {
    pub fn new(cadence: Cadence, duration_ms: u64, bar: Rect) -> Self {
        Self {
            cadence,
            duration_ms,
            position: Position::default(),
            playing: false,
            bar,
            scrubbing: false,
        }
    }

    /// Frames the preview holds, at least one.
    pub fn frame_count(&self) -> u64 {
        self.cadence.frame_at(self.duration_ms.saturating_sub(1)) + 1
    }

    /// Move to a position, clamped to the preview. The timestamp always becomes
    /// the start of the frame the position lands on.
    pub fn seek(&mut self, position: Position) -> Position {
        let frame = position.frame.min(self.frame_count() - 1);
        self.position = Position {
            frame,
            ms: self.cadence.time_at(frame),
        };
        self.position
    }

    /// Move to the frame that holds a timestamp.
    pub fn seek_ms(&mut self, ms: u64) -> Position {
        let frame = self.cadence.frame_at(ms.min(self.duration_ms));
        self.seek(Position { frame, ms })
    }

    /// Move to a frame index.
    pub fn seek_frame(&mut self, frame: u64) -> Position {
        self.seek(Position { frame, ms: 0 })
    }

    /// Step a number of frames, clamped to the preview.
    pub fn step(&mut self, frames: i64) -> Position {
        let last = self.frame_count() as i64 - 1;
        let frame = (self.position.frame as i64 + frames).clamp(0, last);
        self.seek(Position {
            frame: frame as u64,
            ms: 0,
        })
    }

    /// Play the preview, restarting from the beginning once it has ended.
    pub fn play(&mut self) -> Position {
        if self.position.frame + 1 >= self.frame_count() {
            self.seek(Position::default());
        }
        self.playing = true;
        self.position
    }

    /// Stop the preview where it stands.
    pub fn pause(&mut self) {
        self.playing = false;
    }

    /// Move the preview forward while it plays. Reaching the end stops it.
    pub fn advance(&mut self, elapsed_ms: u64) -> Position {
        if !self.playing {
            return self.position;
        }
        let ms = self.position.ms.saturating_add(elapsed_ms);
        if ms >= self.duration_ms {
            self.playing = false;
        }
        self.seek_ms(ms)
    }

    /// The position under a point on the scrub bar.
    pub fn position_at(&self, x: i32) -> Position {
        let span = self.bar.w.max(1) as f64;
        let t = ((x - self.bar.x) as f64 / span).clamp(0.0, 1.0);
        let ms = (t * self.duration_ms as f64).round() as u64;
        let frame = self.cadence.frame_at(ms).min(self.frame_count() - 1);
        Position {
            frame,
            ms: self.cadence.time_at(frame),
        }
    }

    /// Press on the scrub bar. Returns the position when the press landed on it.
    pub fn press(&mut self, x: i32, y: i32) -> Option<Position> {
        if !self.bar.grow(geometry().scrub_grab).contains(x, y) {
            return None;
        }
        self.scrubbing = true;
        self.playing = false;
        Some(self.seek(self.position_at(x)))
    }

    /// Drag the playhead. The bar is horizontal, so only the x coordinate is
    /// read. Returns the position while a drag is running.
    pub fn drag(&mut self, x: i32, _y: i32) -> Option<Position> {
        if !self.scrubbing {
            return None;
        }
        Some(self.seek(self.position_at(x)))
    }

    /// Release the playhead.
    pub fn release(&mut self) -> Option<Position> {
        if !self.scrubbing {
            return None;
        }
        self.scrubbing = false;
        Some(self.position)
    }

    /// How far through the preview the position is, from zero to one.
    pub fn fraction(&self) -> f64 {
        if self.duration_ms == 0 {
            return 0.0;
        }
        (self.position.ms as f64 / self.duration_ms as f64).clamp(0.0, 1.0)
    }

    /// Rectangle of the playhead on the bar.
    pub fn playhead(&self) -> Rect {
        let geometry = geometry();
        let x = self.bar.x + (self.fraction() * self.bar.w as f64).round() as i32;
        Rect::new(
            x,
            self.bar.y - 2,
            geometry.playhead_width,
            self.bar.h + 4,
        )
    }
}

/// The transport row under the picture.
///
/// The row is laid out from the controls the viewport declaration declares:
/// the controls anchored at the leading edge are placed from the left, the
/// ones anchored at the trailing edge from the right, and the control that
/// fills takes what they leave. A control the declaration adds appears here
/// without a change to this file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransportRow {
    /// Rectangle of the control that steps one frame back.
    pub back: Rect,
    /// Rectangle of the scrub track.
    pub bar: Rect,
    /// Rectangle of the control that steps one frame forward.
    pub forward: Rect,
    /// Rectangle of the control that switches the split view.
    pub compare: Rect,
}

impl TransportRow {
    /// The row that sits under a picture rectangle.
    pub fn below(rect: Rect) -> Self {
        let geometry = geometry();
        let row = Rect::new(
            rect.x,
            rect.bottom() + geometry.transport_gap,
            rect.w,
            geometry.transport_height,
        );
        let target = geometry.pointer_target;
        let placed = |spec: &ControlSpec, x: i32| {
            Rect::new(x, row.y, spec.width.max(target), row.h)
        };
        let mut back = Rect::default();
        let mut forward = Rect::default();
        let mut compare = Rect::default();

        let mut leading_right = row.x;
        for spec in controls().iter().filter(|spec| spec.anchor == Anchor::Leading) {
            let control = placed(spec, leading_right);
            if spec.command == "step_back" {
                back = control;
            }
            leading_right = control.right() + geometry.transport_gap;
        }
        let trailing: Vec<&ControlSpec> = controls()
            .iter()
            .filter(|spec| spec.anchor == Anchor::Trailing)
            .collect();
        let cluster: i32 = trailing
            .iter()
            .map(|spec| spec.width.max(target))
            .sum::<i32>()
            + geometry.transport_gap * trailing.len().saturating_sub(1) as i32;
        let trailing_left = row.right() - cluster;
        let mut cursor = trailing_left;
        for spec in trailing {
            let control = placed(spec, cursor);
            if spec.command == "step_forward" {
                forward = control;
            }
            if spec.command == "compare_split" {
                compare = control;
            }
            cursor = control.right() + geometry.transport_gap;
        }

        let bar = Rect::new(
            leading_right,
            row.y + (row.h - geometry.scrub_track) / 2,
            (trailing_left - geometry.transport_gap - leading_right).max(0),
            geometry.scrub_track,
        );
        Self {
            back,
            bar,
            forward,
            compare,
        }
    }
}

/// Before/after split view: the untouched picture stays on one side of the
/// divider and the processed picture on the other.
#[derive(Clone, Copy, Debug)]
pub struct Comparison {
    /// Whether the split view is showing.
    pub enabled: bool,
    /// Divider position as a fraction of the picture width.
    pub divider: f64,
    /// Whether the divider is being dragged.
    pub dragging: bool,
}

impl Comparison {
    pub fn new() -> Self {
        Self {
            enabled: false,
            divider: 0.5,
            dragging: false,
        }
    }

    /// Switch the split view. Returns whether it is showing.
    pub fn toggle(&mut self) -> bool {
        self.enabled = !self.enabled;
        self.enabled
    }

    /// Divider x, in logical pixels, for a picture rectangle.
    pub fn split_x(&self, rect: Rect) -> i32 {
        let edge = geometry().split_edge;
        let t = self.divider.clamp(edge, 1.0 - edge);
        rect.x + (t * rect.w as f64).round() as i32
    }

    /// The untouched and the processed side of a picture rectangle.
    pub fn sides(&self, rect: Rect) -> (Rect, Rect) {
        let split = self.split_x(rect);
        (
            Rect::new(rect.x, rect.y, (split - rect.x).max(0), rect.h),
            Rect::new(split, rect.y, (rect.right() - split).max(0), rect.h),
        )
    }

    /// Rectangle of the divider handle.
    pub fn handle(&self, rect: Rect) -> Rect {
        let handle = geometry().split_handle;
        let split = self.split_x(rect);
        Rect::new(split - handle / 2, rect.y, handle, rect.h)
    }

    /// Press on the divider. Returns whether the press landed on the handle.
    pub fn press(&mut self, x: i32, y: i32, rect: Rect) -> bool {
        if !self.enabled || !self.handle(rect).contains(x, y) {
            return false;
        }
        self.dragging = true;
        true
    }

    /// Drag the divider. Returns its new position.
    pub fn drag_to(&mut self, x: i32, rect: Rect) -> f64 {
        let span = rect.w.max(1) as f64;
        let edge = geometry().split_edge;
        self.divider = ((x - rect.x) as f64 / span).clamp(edge, 1.0 - edge);
        self.divider
    }

    /// Release the divider.
    pub fn release(&mut self) {
        self.dragging = false;
    }
}

/// Merge two pictures of the same size across the divider: the untouched
/// picture keeps the left of the divider and the processed picture the right.
///
/// Pixels a picture is short of are black.
pub fn composite(before: &[u32], after: &[u32], size: Size, divider: f64) -> Vec<u32> {
    let width = size.width as usize;
    let height = size.height as usize;
    let edge = geometry().split_edge;
    let t = divider.clamp(edge, 1.0 - edge);
    let split = (t * size.width as f64).round() as usize;
    let split = split.min(width);
    let mut out = vec![0u32; width * height];
    for (row, line) in out.chunks_mut(width).enumerate() {
        for (column, pixel) in line.iter_mut().enumerate() {
            let source = if column < split { before } else { after };
            let index = row * width + column;
            *pixel = source.get(index).copied().unwrap_or(0);
        }
    }
    out
}

/// A control the preview viewport owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    /// The scrub bar.
    Scrub,
    /// Step one frame back.
    StepBack,
    /// Step one frame forward.
    StepForward,
    /// The control that switches the split view.
    Compare,
    /// The split divider.
    Split,
}

impl Control {
    /// The control a command declared in the viewport declaration runs.
    pub fn from_command(command: &str) -> Option<Control> {
        match command {
            "scrub" => Some(Control::Scrub),
            "step_back" => Some(Control::StepBack),
            "step_forward" => Some(Control::StepForward),
            "compare_split" => Some(Control::Compare),
            _ => None,
        }
    }

    /// The command the viewport declaration gives this control.
    pub fn command(self) -> &'static str {
        match self {
            Control::Scrub => "scrub",
            Control::StepBack => "step_back",
            Control::StepForward => "step_forward",
            Control::Compare => "compare_split",
            Control::Split => "compare_split",
        }
    }
}

/// Everything the preview viewport owns: picture geometry, transport and split.
///
/// The Preview page keeps one of these, forwards pointer events to it and
/// paints what [`PreviewView::draw`] returns.
pub struct PreviewView {
    /// Picture geometry for the preview area.
    pub viewport: Viewport,
    /// Playback transport for the preview.
    pub transport: Transport,
    /// Before/after split view.
    pub comparison: Comparison,
    /// Shown in place of the picture while no frame has arrived.
    pub message: String,
}

impl PreviewView {
    pub fn new(area: Rect) -> Self {
        Self {
            viewport: Viewport::new(area),
            transport: Transport::new(Cadence::FALLBACK, 0, Rect::default()),
            comparison: Comparison::new(),
            message: String::new(),
        }
    }

    /// Point the viewport at a decoded picture and reset the transport.
    pub fn set_picture(&mut self, picture: Picture) {
        self.viewport.size = picture.size;
        self.viewport.pixel_aspect = picture.pixel_aspect;
        self.transport = Transport::new(picture.cadence, picture.duration_ms, Rect::default());
    }

    /// Where the picture lands at the canvas scale.
    pub fn place(&self, canvas: &Canvas) -> Placement {
        self.viewport.place(canvas)
    }

    /// The transport row for a picture rectangle.
    pub fn row(&self, canvas: &Canvas) -> TransportRow {
        TransportRow::below(self.viewport.place(canvas).rect)
    }

    /// The label the declaration gives a control, for an announcement.
    pub fn label(&self, control: Control) -> &'static str {
        controls()
            .iter()
            .find(|spec| spec.command == control.command())
            .map_or("", |spec| spec.label)
    }

    /// Forward a pointer press. Returns the control it landed on and moves the
    /// preview to match: a press on the scrub bar seeks, a press on a step
    /// button steps one frame, a press on the comparison switch switches the
    /// split view.
    pub fn press(&mut self, canvas: &Canvas, x: i32, y: i32) -> Option<Control> {
        let placement = self.viewport.place(canvas);
        let row = TransportRow::below(placement.rect);
        self.transport.bar = row.bar;
        if self.comparison.press(x, y, placement.rect) {
            return Some(Control::Split);
        }
        if row.back.contains(x, y) {
            self.transport.playing = false;
            self.transport.step(-1);
            return Some(Control::StepBack);
        }
        if row.forward.contains(x, y) {
            self.transport.playing = false;
            self.transport.step(1);
            return Some(Control::StepForward);
        }
        if row.compare.w > 0 && row.compare.contains(x, y) {
            self.comparison.toggle();
            return Some(Control::Compare);
        }
        if self.transport.press(x, y).is_some() {
            return Some(Control::Scrub);
        }
        None
    }

    /// Forward a pointer move. The bar and the divider are both horizontal, so
    /// only the x coordinate is read. Returns the control being dragged, if any.
    pub fn drag(&mut self, canvas: &Canvas, x: i32, _y: i32) -> Option<Control> {
        let placement = self.viewport.place(canvas);
        if self.transport.scrubbing {
            self.transport.seek(self.transport.position_at(x));
            return Some(Control::Scrub);
        }
        if self.comparison.dragging {
            self.comparison.drag_to(x, placement.rect);
            return Some(Control::Split);
        }
        None
    }

    /// Forward a pointer release. Returns the control that was held, if any.
    pub fn release(&mut self) -> Option<Control> {
        if self.transport.scrubbing {
            self.transport.release();
            return Some(Control::Scrub);
        }
        if self.comparison.dragging {
            self.comparison.release();
            return Some(Control::Split);
        }
        None
    }

    /// Paint the picture, the transport row and the split handle.
    ///
    /// Returns the rectangle of every control the viewport owns so the page can
    /// bind pointer events to them. The transport bar is measured from the
    /// picture, so a press before the first draw lands on nothing.
    pub fn draw(
        &mut self,
        canvas: &mut Canvas,
        before: Option<&[u32]>,
        after: Option<&[u32]>,
    ) -> Vec<(Control, Rect)> {
        let placement = self.viewport.place(canvas);
        let row = TransportRow::below(placement.rect);
        self.transport.bar = row.bar;
        let mut regions = Vec::with_capacity(4);
        canvas.panel(
            placement.rect.x,
            placement.rect.y,
            placement.rect.w,
            placement.rect.h,
            0,
            BACKDROP,
            BACKDROP,
        );
        let frames = match (before, after, self.comparison.enabled) {
            (Some(b), Some(a), true) => composite(b, a, self.viewport.size, self.comparison.divider),
            (Some(b), _, _) => b.to_vec(),
            (_, Some(a), _) => a.to_vec(),
            _ => Vec::new(),
        };
        if frames.is_empty() {
            canvas.center(
                placement.rect.x,
                placement.rect.y + placement.rect.h / 2 - 22,
                placement.rect.w,
                44,
                &self.message,
                15,
                false,
                SOFT,
            );
        } else {
            blit(canvas, &frames, self.viewport.size, &placement);
        }
        if self.comparison.enabled {
            let (left, right) = self.comparison.sides(placement.rect);
            let labels = self.comparison_labels();
            canvas.line(left.right() - 1, left.y, left.right() - 1, left.bottom(), 2., WHITE);
            canvas.txt(left.x + 6, left.y + 6, 96, labels.0, 12, true, WHITE);
            canvas.txt(right.x + 6, right.y + 6, 96, labels.1, 12, true, WHITE);
        }
        let radius = geometry().corner_radius;
        for spec in controls() {
            let control = match spec.command {
                "step_back" => row.back,
                "step_forward" => row.forward,
                "compare_split" => row.compare,
                _ => continue,
            };
            if control.w <= 0 || control.h <= 0 {
                continue;
            }
            let face = if spec.command == "compare_split" && self.comparison.enabled {
                CYAN
            } else {
                LINE
            };
            canvas.panel(control.x, control.y, control.w, control.h, radius, face, face);
            if let Some(icon) = spec.icon {
                canvas.icon(control.x + control.w / 2, control.y + control.h / 2, icon, WHITE);
            }
        }
        canvas.panel(row.bar.x, row.bar.y, row.bar.w, row.bar.h, 2, LINE, LINE);
        let played = (self.transport.fraction() * row.bar.w as f64).round() as i32;
        if played > 0 {
            canvas.panel(row.bar.x, row.bar.y, played, row.bar.h, 2, CYAN, CYAN);
        }
        let head = self.transport.playhead();
        canvas.panel(head.x, head.y, head.w, head.h, 1, WHITE, WHITE);
        let stamp = |ms: u64| {
            format!(
                "{}:{:02}",
                ms / 60_000,
                (ms / 1_000) % 60
            )
        };
        canvas.txt(
            row.bar.x,
            row.bar.bottom() + geometry().status_offset,
            220,
            &format!(
                "{} / {}",
                stamp(self.transport.position.ms),
                stamp(self.transport.duration_ms)
            ),
            12,
            false,
            MUTED,
        );
        for spec in controls() {
            let control = match spec.command {
                "scrub" => row.bar.grow(geometry().scrub_grab),
                "step_back" => row.back,
                "step_forward" => row.forward,
                "compare_split" => row.compare,
                _ => Rect::default(),
            };
            if control.w <= 0 || control.h <= 0 {
                continue;
            }
            if let Some(found) = Control::from_command(spec.command) {
                regions.push((found, control));
            }
        }
        if self.comparison.enabled {
            regions.push((Control::Split, self.comparison.handle(placement.rect)));
        }
        regions
    }

    /// The labels the declaration gives the two sides of the split view.
    fn comparison_labels(&self) -> (&'static str, &'static str) {
        let declaration = design_widgets::viewport();
        let overlay = declaration
            .slot_children("overlays")
            .into_iter()
            .next()
            .expect("the viewport declares a comparison overlay");
        let at = index_of(declaration, &overlay.id);
        let node = &declaration.nodes[at];
        (
            hold(node.text("before_label").unwrap_or("Before")),
            hold(node.text("after_label").unwrap_or("After")),
        )
    }
}

// ---------------------------------------------------------------------------
// The headless operation
// ---------------------------------------------------------------------------

/// One picture the operation sampled from disk.
pub struct FrameData {
    /// The picture width in pixels.
    pub width: u32,
    /// The picture height in pixels.
    pub height: u32,
    /// The picture samples, row major, three bytes per pixel.
    pub rgb: Vec<u8>,
}

/// A pixel offset in viewport or frame coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Offset {
    /// The horizontal offset in pixels.
    pub x: i32,
    /// The vertical offset in pixels.
    pub y: i32,
}

/// The framing one transform applies to a picture inside a viewport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Framing {
    /// The viewport the picture is framed in, in pixels.
    pub viewport: Size,
    /// Where the picture lands inside the viewport, in viewport pixels. A
    /// fill framing reaches past the viewport, which renders it cropped.
    pub rect: Rect,
    /// Which picture pixels the viewport exposes, in picture pixels. An empty
    /// rectangle means the picture does not reach the viewport.
    pub source_rect: Rect,
    /// Viewport pixels per picture pixel, horizontally and vertically.
    pub scale: (f64, f64),
    /// The pan the placement clamped to, in viewport pixels.
    pub pan: Offset,
}

/// The broadcast guides computed for one frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuideSet {
    /// The title safe rectangle: eighty percent of the frame, centred.
    pub title_safe: Rect,
    /// The action safe rectangle: ninety percent of the frame, centred.
    pub action_safe: Rect,
    /// The rule of thirds lines, in frame pixel coordinates.
    pub thirds_vertical: [i32; 2],
    /// The rule of thirds lines, in frame pixel coordinates.
    pub thirds_horizontal: [i32; 2],
    /// The centre crosshair, in frame pixel coordinates.
    pub crosshair: Offset,
    /// The largest sixteen by nine rectangle centred in the frame.
    pub matte_sixteen_by_nine: Rect,
    /// The largest four by three rectangle centred in the frame.
    pub matte_four_by_three: Rect,
}

/// The settings and request fields one operation run resolves up front.
struct RunSettings {
    /// The framing a request that names none applies.
    default_fit: String,
    /// Whether rendered previews carry the safe area guides.
    show_guides: bool,
    /// The A/B divider position a request that names none uses.
    split_ratio: f64,
    /// The percentage one zoom step adds or removes.
    zoom_step: i64,
    /// Whether a rendered preview paints the checkerboard behind uncovered
    /// pixels.
    checkerboard: bool,
}

/// The framing modes the viewport offers.
const FIT_MODES: [&str; 4] = ["fit", "fill", "actual", "aspect"];

/// The compare presentations.
const COMPARE_MODES: [&str; 2] = ["split", "wipe"];

/// Request fields used by each action, shared with the Operations panel.
pub fn accepts_field(action: &str, key: &str) -> bool {
    match key {
        "action"
        | "default_fit_mode"
        | "show_safe_guides"
        | "split_compare_ratio"
        | "zoom_step_percent"
        | "checkerboard_alpha" => true,
        "source" | "width" | "height" => matches!(action, "inspect" | "transform" | "guides"),
        "fit" | "zoom" | "zoom_steps" | "pan_x" | "pan_y" => {
            matches!(action, "inspect" | "transform")
        }
        "source_a" | "source_b" | "compare_mode" | "split_ratio" => action == "compare",
        "output" => matches!(action, "transform" | "compare"),
        _ => false,
    }
}

/// Only reusable parameters belong in saved defaults. File names and the
/// action belong to the current request, including for a paired comparison.
pub fn validate_defaults(fields: &serde_json::Map<String, Value>) -> Result<(), String> {
    for key in fields.keys() {
        if matches!(
            key.as_str(),
            "action" | "source" | "source_a" | "source_b" | "output"
        ) || !(accepts_field("transform", key) || accepts_field("compare", key))
        {
            return Err(format!("Invalid preview_viewport default field {key:?}"));
        }
    }
    let input = Value::Object(fields.clone());
    validate_parameters(&input)?;
    if fields.contains_key("width") || fields.contains_key("height") {
        viewport_area(&input, None, "default framing")?;
    }
    Ok(())
}

fn validate_parameters(input: &Value) -> Result<RunSettings, String> {
    let fields = input
        .as_object()
        .ok_or("Expected a preview viewport object")?;
    if let Some((key, _)) = fields.iter().find(|(_, value)| value.is_null()) {
        return Err(format!("The {key} must not be null"));
    }
    let settings = RunSettings {
        default_fit: field_text(input, "default_fit_mode", "fit")?,
        show_guides: field_bool(input, "show_safe_guides", true)?,
        split_ratio: field_float(input, "split_compare_ratio", 0.5)?,
        zoom_step: field_int(input, "zoom_step_percent", 25)?,
        checkerboard: field_bool(input, "checkerboard_alpha", false)?,
    };
    for key in ["fit", "default_fit_mode"] {
        let fit = field_text(input, key, "fit")?;
        if !FIT_MODES.contains(&fit.as_str()) {
            return Err(format!("Unknown framing {fit:?} for {key}"));
        }
    }
    let mode = field_text(input, "compare_mode", "split")?;
    if !COMPARE_MODES.contains(&mode.as_str()) {
        return Err(format!("Unknown compare mode {mode:?}"));
    }
    for key in ["split_ratio", "split_compare_ratio"] {
        if !(0.0..=1.0).contains(&field_float(input, key, 0.5)?) {
            return Err(format!("The {key} must be a fraction from 0 to 1"));
        }
    }
    if settings.zoom_step <= 0 {
        return Err("The zoom_step_percent must be positive".into());
    }
    let zoom = field_float(input, "zoom", 100.0)?;
    if !zoom.is_finite() || zoom <= 0.0 {
        return Err("The zoom must be finite and positive".into());
    }
    for key in ["pan_x", "pan_y", "zoom_steps"] {
        field_int(input, key, 0)?;
    }
    Ok(settings)
}

/// The checkerboard cell size in pixels and the two grey levels it
/// alternates between.
const CHECKERBOARD_CELL: u32 = 8;
const CHECKERBOARD_DARK: u8 = 64;
const CHECKERBOARD_LIGHT: u8 = 128;

/// The guide overlay colours: title safe yellow, action safe white.
const TITLE_SAFE_COLOR: [u8; 3] = [255, 255, 0];
const ACTION_SAFE_COLOR: [u8; 3] = [255, 255, 255];

fn ppm_token<'a>(bytes: &'a [u8], at: &mut usize) -> Result<&'a str, String> {
    while *at < bytes.len() {
        if bytes[*at] == b'#' {
            while *at < bytes.len() && bytes[*at] != b'\n' {
                *at += 1;
            }
        } else if bytes[*at].is_ascii_whitespace() {
            *at += 1;
        } else {
            break;
        }
    }
    let start = *at;
    while *at < bytes.len() && !bytes[*at].is_ascii_whitespace() {
        *at += 1;
    }
    if start == *at {
        return Err("Truncated PPM header".into());
    }
    std::str::from_utf8(&bytes[start..*at]).map_err(|e| e.to_string())
}

/// Account for source pixels that stay resident during a comparison or render.
fn picture_buffer(len: usize, resident: usize) -> Result<Vec<u8>, String> {
    let needed = len.checked_add(resident).ok_or("Picture size overflow")?;
    let budget = crate::memory_budget::shared_status();
    if !budget.mode.is_yolo() && needed as u64 > budget.headroom_system {
        return Err(format!(
            "Preview needs {needed} bytes, exceeding the available memory budget"
        ));
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|e| format!("Cannot allocate preview: {e}"))?;
    bytes.resize(len, 0);
    Ok(bytes)
}

fn read_ppm(path: &Path, resident: usize) -> Result<FrameData, String> {
    let io_error = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut file = std::fs::File::open(path).map_err(io_error)?;
    let metadata = file.metadata().map_err(io_error)?;
    if !metadata.is_file() {
        return Err(format!("Expected a picture file at {}", path.display()));
    }
    let mut bytes = picture_buffer(
        usize::try_from(metadata.len()).map_err(|_| "Picture file is too large")?,
        resident,
    )?;
    file.read_exact(&mut bytes).map_err(io_error)?;
    let mut at = 0;
    if ppm_token(&bytes, &mut at)? != "P6" {
        return Err(format!(
            "{}: only binary P6 PPM is supported",
            path.display()
        ));
    }
    let width = ppm_token(&bytes, &mut at)?
        .parse::<u32>()
        .map_err(|_| format!("{}: invalid picture width", path.display()))?;
    let height = ppm_token(&bytes, &mut at)?
        .parse::<u32>()
        .map_err(|_| format!("{}: invalid picture height", path.display()))?;
    if ppm_token(&bytes, &mut at)? != "255" {
        return Err(format!("{}: only 8-bit PPM is supported", path.display()));
    }
    if width == 0 || height == 0 || width > i32::MAX as u32 || height > i32::MAX as u32 {
        return Err(format!("{}: invalid picture dimensions", path.display()));
    }
    let len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| format!("{}: the picture is too large", path.display()))?;
    if bytes.get(at).is_none_or(|b| !b.is_ascii_whitespace()) {
        return Err(format!("{}: invalid PPM data separator", path.display()));
    }
    // Treat CRLF as one separator only when both bytes precede the raster.
    // A first sample of space, newline or '#' is picture data.
    if bytes[at..].starts_with(b"\r\n") && bytes.len() - at - 2 == len {
        at += 2;
    } else {
        at += 1;
    }
    if bytes.len() - at != len {
        return Err(format!("{}: PPM pixel count mismatch", path.display()));
    }
    bytes.copy_within(at.., 0);
    bytes.truncate(len);
    Ok(FrameData {
        width,
        height,
        rgb: bytes,
    })
}

/// Write one binary P6 PPM picture. The file is created, never overwritten:
/// a rendered preview is a new receipt, like every other picture this
/// program writes.
fn write_ppm(path: &Path, width: u32, height: u32, rgb: &[u8]) -> Result<(), String> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let result = write!(file, "P6\n{width} {height}\n255\n")
        .and_then(|_| file.write_all(rgb))
        .and_then(|_| file.sync_all());
    if let Err(error) = result {
        drop(file);
        let _ = std::fs::remove_file(path);
        return Err(format!("{}: {error}", path.display()));
    }
    Ok(())
}

/// Compute the framing one transform applies: where the picture lands inside
/// the viewport and which picture pixels the viewport exposes.
///
/// `fit` contains the picture, `fill` covers the viewport, `actual` renders
/// one viewport pixel per picture pixel at the given zoom, and `aspect`
/// fits the picture width to the viewport width. Zoom scales every framing
/// and pan shifts the centred placement; both clamp so the placement stays
/// anchored to the viewport: a picture larger than the viewport never leaves
/// it, a smaller one never leaves the viewport.
fn frame(area: Size, picture: Size, fit: &str, zoom: f64, pan: Offset) -> Result<Framing, String> {
    if !FIT_MODES.contains(&fit) {
        return Err(format!(
            "Unknown framing {fit:?}: expected one of {}",
            FIT_MODES.join(", ")
        ));
    }
    if !zoom.is_finite() || zoom <= 0.0 {
        return Err(format!(
            "The zoom must be a number larger than zero, got {zoom}"
        ));
    }
    if area.width == 0 || area.height == 0 || picture.width == 0 || picture.height == 0 {
        return Err("The viewport and the picture must both be larger than zero".into());
    }
    let (area_w, area_h) = (area.width as f64, area.height as f64);
    let (pic_w, pic_h) = (picture.width as f64, picture.height as f64);
    let scale = match fit {
        "fill" => (area_w / pic_w).max(area_h / pic_h),
        "actual" => 1.0,
        "aspect" => area_w / pic_w,
        _ => (area_w / pic_w).min(area_h / pic_h),
    } * zoom
        / 100.0;
    if !scale.is_finite() {
        return Err("The zoom is too large for the viewport".into());
    }
    let scaled_w = pic_w * scale;
    let scaled_h = pic_h * scale;
    if scaled_w > i32::MAX as f64 || scaled_h > i32::MAX as f64 {
        return Err("The zoom is too large for the viewport".into());
    }
    let place = |span: f64, extent: u32, shift: i32| {
        let size = span.round().max(1.0) as i32;
        let gap = extent as i32 - size;
        let center = (gap as f64 / 2.0).round() as i32;
        let origin = center.saturating_add(shift).clamp(gap.min(0), gap.max(0));
        (origin, size, origin - center)
    };
    let (x, w, dx) = place(scaled_w, area.width, pan.x);
    let (y, h, dy) = place(scaled_h, area.height, pan.y);
    let rect = Rect::new(x, y, w, h);
    let pan = Offset { x: dx, y: dy };
    let source_rect = {
        let (ix0, iy0) = (rect.x.max(0), rect.y.max(0));
        let (ix1, iy1) = (
            (rect.x + rect.w).min(area.width as i32),
            (rect.y + rect.h).min(area.height as i32),
        );
        if ix1 <= ix0 || iy1 <= iy0 {
            Rect::new(0, 0, 0, 0)
        } else {
            let map = |from: i32, origin: i32, span: i32, full: u32, round_up: bool| {
                let value = (from - origin) as f64 * full as f64 / span.max(1) as f64;
                let value = if round_up {
                    value.ceil()
                } else {
                    value.floor()
                };
                (value.max(0.0) as u32).min(full)
            };
            let x0 = map(ix0, rect.x, rect.w, picture.width, false);
            let x1 = map(ix1, rect.x, rect.w, picture.width, true);
            let y0 = map(iy0, rect.y, rect.h, picture.height, false);
            let y1 = map(iy1, rect.y, rect.h, picture.height, true);
            if x1 > x0 && y1 > y0 {
                Rect::new(x0 as i32, y0 as i32, (x1 - x0) as i32, (y1 - y0) as i32)
            } else {
                Rect::new(0, 0, 0, 0)
            }
        }
    };
    Ok(Framing {
        viewport: area,
        rect,
        source_rect,
        scale: (scale, scale),
        pan,
    })
}

/// Split a raster into disjoint row bands on the shared CPU pool. Each band
/// owns its pixels for the entire job, and reductions stay in row order.
fn row_bands<T: Send>(
    rgb: &mut [u8],
    stride: usize,
    work: impl Fn(usize, &mut [u8]) -> T + Sync,
) -> Vec<T> {
    use std::sync::Mutex;
    let rows = rgb.len() / stride;
    let count = crate::memory_budget::host_cpu_cores().min(rows).max(1);
    if count == 1 {
        return vec![work(0, rgb)];
    }
    let height = rows.div_ceil(count);
    let bands: Vec<_> = rgb
        .chunks_mut(height * stride)
        .map(|pixels| Mutex::new((pixels, None)))
        .collect();
    crate::media_pipeline::compute::parallel_for(bands.len(), |i| {
        let mut band = bands[i].lock().unwrap();
        band.1 = Some(work(i * height, band.0));
    });
    bands
        .into_iter()
        .map(|band| band.into_inner().unwrap().1.unwrap())
        .collect()
}

fn render_framed(
    area: Size,
    picture: &FrameData,
    framing: &Framing,
    checkerboard: bool,
) -> Result<Vec<u8>, String> {
    let stride = (area.width as usize)
        .checked_mul(3)
        .ok_or("Viewport width overflow")?;
    let len = stride
        .checked_mul(area.height as usize)
        .ok_or("Viewport size overflow")?;
    let mut rgb = picture_buffer(len, picture.rgb.capacity())?;
    let rect = framing.rect;
    row_bands(&mut rgb, stride, |start, band| {
        for (row, pixels) in band.chunks_exact_mut(stride).enumerate() {
            let y = (start + row) as i32;
            for (x, pixel) in pixels.chunks_exact_mut(3).enumerate() {
                if rect.contains(x as i32, y) {
                    let sx = ((x as i64 - rect.x as i64) * picture.width as i64 / rect.w as i64)
                        as usize;
                    let sy = ((y as i64 - rect.y as i64) * picture.height as i64 / rect.h as i64)
                        as usize;
                    let from = (sy * picture.width as usize + sx) * 3;
                    pixel.copy_from_slice(&picture.rgb[from..from + 3]);
                } else if checkerboard {
                    let parity = (x as u32 / CHECKERBOARD_CELL + y as u32 / CHECKERBOARD_CELL) % 2;
                    pixel.fill(if parity == 0 {
                        CHECKERBOARD_DARK
                    } else {
                        CHECKERBOARD_LIGHT
                    });
                }
            }
        }
    });
    Ok(rgb)
}

/// Draw the safe area guides over a rendered frame: the title safe
/// rectangle in yellow and the action safe rectangle in white, one pixel
/// wide and clipped to the frame.
fn draw_safe_guides(rgb: &mut [u8], area: Size, guides: &GuideSet) {
    let put = |rgb: &mut [u8], x: i64, y: i64, color: [u8; 3]| {
        if x < 0 || y < 0 || x >= area.width as i64 || y >= area.height as i64 {
            return;
        }
        let index = ((y * area.width as i64 + x) as usize) * 3;
        rgb[index] = color[0];
        rgb[index + 1] = color[1];
        rgb[index + 2] = color[2];
    };
    let outline = |rgb: &mut [u8], rect: Rect, color: [u8; 3]| {
        let (x0, y0) = (rect.x as i64, rect.y as i64);
        let (x1, y1) = (
            rect.x as i64 + rect.w as i64 - 1,
            rect.y as i64 + rect.h as i64 - 1,
        );
        for x in x0..=x1 {
            put(rgb, x, y0, color);
            put(rgb, x, y1, color);
        }
        for y in (y0 + 1)..y1 {
            put(rgb, x0, y, color);
            put(rgb, x1, y, color);
        }
    };
    outline(rgb, guides.title_safe, TITLE_SAFE_COLOR);
    outline(rgb, guides.action_safe, ACTION_SAFE_COLOR);
}

/// Compute the broadcast guides for a frame of the given size: the title
/// safe and action safe rectangles, the rule of thirds lines, the centre
/// crosshair, and the largest sixteen by nine and four by three mattes
/// centred in the frame.
pub fn guides_for(width: u32, height: u32) -> GuideSet {
    let (w, h) = (width as f64, height as f64);
    let centered = |mw: f64, mh: f64| {
        let mw = mw.round().max(1.0).min(w);
        let mh = mh.round().max(1.0).min(h);
        Rect::new(
            ((w - mw) / 2.0).floor() as i32,
            ((h - mh) / 2.0).floor() as i32,
            mw as i32,
            mh as i32,
        )
    };
    let safe = |fraction: f64| centered(w * fraction, h * fraction);
    let matte = |ratio_w: f64, ratio_h: f64| {
        let scale = (w / ratio_w).min(h / ratio_h);
        centered(ratio_w * scale, ratio_h * scale)
    };
    GuideSet {
        title_safe: safe(0.8),
        action_safe: safe(0.9),
        thirds_vertical: [(w / 3.0).round() as i32, (w * 2.0 / 3.0).round() as i32],
        thirds_horizontal: [(h / 3.0).round() as i32, (h * 2.0 / 3.0).round() as i32],
        crosshair: Offset {
            x: (w / 2.0).floor() as i32,
            y: (h / 2.0).floor() as i32,
        },
        matte_sixteen_by_nine: matte(16.0, 9.0),
        matte_four_by_three: matte(4.0, 3.0),
    }
}

/// Measure every original sample before replacing the selected side in place.
/// Integer sums keep the result independent of the host's worker count.
fn compare_pixels(
    before: &mut FrameData,
    after: &FrameData,
    split_x: u32,
    wipe: bool,
) -> (f64, f64) {
    let stride = before.width as usize * 3;
    let split = split_x as usize * 3;
    let totals = row_bands(&mut before.rgb, stride, |start, band| {
        let mut absolute = 0u128;
        let mut squared = 0u128;
        for (row, left) in band.chunks_exact_mut(stride).enumerate() {
            let offset = (start + row) * stride;
            let right = &after.rgb[offset..offset + stride];
            for (a, b) in left.iter().zip(right) {
                let delta = a.abs_diff(*b) as u128;
                absolute += delta;
                squared += delta * delta;
            }
            if wipe {
                left[..split].copy_from_slice(&right[..split]);
            } else {
                left[split..].copy_from_slice(&right[split..]);
            }
        }
        (absolute, squared)
    });
    let (absolute, squared) = totals
        .into_iter()
        .fold((0, 0), |(a, b), (x, y)| (a + x, b + y));
    let samples = before.rgb.len() as f64;
    let mse = squared as f64 / samples;
    // An exact match has infinite PSNR, represented by null in JSON.
    (
        absolute as f64 / samples,
        10.0 * (255.0 * 255.0 / mse).log10(),
    )
}

fn field_text(input: &Value, key: &str, default: &str) -> Result<String, String> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(default.to_owned()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(other) => Err(format!("The {key} must be a string, got {other}")),
    }
}

fn field_bool(input: &Value, key: &str, default: bool) -> Result<bool, String> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(value)) => Ok(*value),
        Some(Value::String(text)) => match text.trim() {
            "true" => Ok(true),
            "false" => Ok(false),
            _ => Err(format!("The {key} must be true or false, got {text:?}")),
        },
        Some(other) => Err(format!("The {key} must be true or false, got {other}")),
    }
}

fn field_float(input: &Value, key: &str, default: f64) -> Result<f64, String> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(number)) => number
            .as_f64()
            .ok_or_else(|| format!("The {key} must be a number")),
        Some(Value::String(text)) => text
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("The {key} must be a number, got {text:?}")),
        Some(other) => Err(format!("The {key} must be a number, got {other}")),
    }
}

fn field_int(input: &Value, key: &str, default: i64) -> Result<i64, String> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(number)) => number
            .as_i64()
            .ok_or_else(|| format!("The {key} must be a whole number")),
        Some(Value::String(text)) => text
            .trim()
            .parse::<i64>()
            .map_err(|_| format!("The {key} must be a whole number, got {text:?}")),
        Some(other) => Err(format!("The {key} must be a whole number, got {other}")),
    }
}

fn field_uint(input: &Value, key: &str) -> Result<u32, String> {
    match input.get(key) {
        Some(Value::Number(number)) => number
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| format!("The {key} must be a whole number")),
        Some(Value::String(text)) => text
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("The {key} must be a whole number, got {text:?}")),
        Some(other) => Err(format!("The {key} must be a whole number, got {other}")),
        None => Err(format!("The {key} is required")),
    }
}

fn option_path(input: &Value, key: &str) -> Result<Option<PathBuf>, String> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let text = value
                .as_str()
                .ok_or_else(|| format!("The {key} must be a path, got {value}"))?
                .trim();
            if text.is_empty() {
                Ok(None)
            } else {
                Ok(Some(PathBuf::from(text)))
            }
        }
    }
}

fn required_path(input: &Value, key: &str) -> Result<PathBuf, String> {
    option_path(input, key)?.ok_or_else(|| format!("The {key} is required"))
}

/// The output path a request carries, validated: a rendered preview is a
/// PPM picture and nothing else.
fn output_path(input: &Value) -> Result<Option<PathBuf>, String> {
    match option_path(input, "output")? {
        None => Ok(None),
        Some(path) => match path.extension().and_then(|e| e.to_str()) {
            Some(extension) if extension.eq_ignore_ascii_case("ppm") => Ok(Some(path)),
            Some(extension) => Err(format!(
                "The preview output must have a .ppm extension, got .{extension}"
            )),
            None => Err("The preview output must have a .ppm extension".into()),
        },
    }
}

fn rect_json(rect: Rect) -> Value {
    json!({
        "x": rect.x,
        "y": rect.y,
        "width": rect.w,
        "height": rect.h,
    })
}

fn guides_json(guides: &GuideSet) -> Value {
    json!({
        "title_safe": rect_json(guides.title_safe),
        "action_safe": rect_json(guides.action_safe),
        "thirds": {
            "vertical": guides.thirds_vertical,
            "horizontal": guides.thirds_horizontal,
        },
        "crosshair": {
            "x": guides.crosshair.x,
            "y": guides.crosshair.y,
        },
        "mattes": {
            "sixteen_by_nine": rect_json(guides.matte_sixteen_by_nine),
            "four_by_three": rect_json(guides.matte_four_by_three),
        },
    })
}

fn settings_json(settings: &RunSettings) -> Value {
    json!({
        "default_fit_mode": settings.default_fit,
        "show_safe_guides": settings.show_guides,
        "split_compare_ratio": settings.split_ratio,
        "zoom_step_percent": settings.zoom_step,
        "checkerboard_alpha": settings.checkerboard,
    })
}

/// The viewport size, framing, zoom and pan one request asks for, with the
/// settings it falls back to.
fn framing_request(input: &Value, settings: &RunSettings) -> Result<(String, f64, Offset), String> {
    let fit = field_text(input, "fit", &settings.default_fit)?;
    let zoom = field_float(input, "zoom", 100.0)?;
    let steps = field_int(input, "zoom_steps", 0)?;
    let zoom = zoom + steps as f64 * settings.zoom_step as f64;
    let pan = Offset {
        x: field_int(input, "pan_x", 0)?.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
        y: field_int(input, "pan_y", 0)?.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
    };
    Ok((fit, zoom, pan))
}

/// The viewport area one request frames into: the size it names, or the size
/// of the picture it samples.
fn viewport_area(input: &Value, picture: Option<&FrameData>, what: &str) -> Result<Size, String> {
    let (width, height) = match (input.get("width"), input.get("height")) {
        (Some(_), Some(_)) => (field_uint(input, "width")?, field_uint(input, "height")?),
        (None, None) => match picture {
            Some(picture) => (picture.width, picture.height),
            None => {
                return Err(format!(
                    "The {what} needs a viewport size: provide width and height or a source picture"
                ))
            }
        },
        _ => return Err("Provide both width and height for the viewport".into()),
    };
    if width > i32::MAX as u32 || height > i32::MAX as u32 {
        return Err("The viewport dimensions exceed the coordinate range".into());
    }
    if width == 0 || height == 0 {
        return Err("The viewport dimensions must be larger than zero".into());
    }
    Ok(Size { width, height })
}

fn inspect(input: &Value, settings: &RunSettings) -> Result<Value, String> {
    let source = option_path(input, "source")?;
    let picture = match &source {
        Some(path) => Some(read_ppm(path, 0)?),
        None => None,
    };
    let area = viewport_area(input, picture.as_ref(), "inspect")?;
    let picture_size = match &picture {
        Some(picture) => Size {
            width: picture.width,
            height: picture.height,
        },
        None => area,
    };
    let (fit, zoom, pan) = framing_request(input, settings)?;
    let framing = frame(area, picture_size, &fit, zoom, pan)?;
    let guides = guides_for(area.width, area.height);
    let mut result = json!({
        "action": "inspect",
        "viewport": {
            "width": area.width,
            "height": area.height,
        },
        "picture": Value::Null,
        "framing": {
            "fit": fit,
            "zoom": zoom,
            "pan": {
                "x": framing.pan.x,
                "y": framing.pan.y,
            },
            "scale": [framing.scale.0, framing.scale.1],
            "rect": rect_json(framing.rect),
            "source_rect": rect_json(framing.source_rect),
        },
        "safe_guides": {
            "title_safe": rect_json(guides.title_safe),
            "action_safe": rect_json(guides.action_safe),
        },
        "split": {
            "ratio": settings.split_ratio,
            "x": (settings.split_ratio * area.width as f64).round() as i32,
        },
        "settings": settings_json(settings),
    });
    if let Some(picture) = &picture {
        result["picture"] = json!({
            "width": picture.width,
            "height": picture.height,
        });
    }
    Ok(result)
}

fn transform(input: &Value, settings: &RunSettings) -> Result<(Value, FrameData), String> {
    let source = required_path(input, "source")?;
    let picture = read_ppm(&source, 0)?;
    let area = viewport_area(input, Some(&picture), "transform")?;
    let (fit, zoom, pan) = framing_request(input, settings)?;
    let framing = frame(
        area,
        Size {
            width: picture.width,
            height: picture.height,
        },
        &fit,
        zoom,
        pan,
    )?;
    let guides = guides_for(area.width, area.height);
    let mut rgb = render_framed(area, &picture, &framing, settings.checkerboard)?;
    if settings.show_guides {
        draw_safe_guides(&mut rgb, area, &guides);
    }
    let result = json!({
        "action": "transform",
        "viewport": {
            "width": area.width,
            "height": area.height,
        },
        "picture": {
            "width": picture.width,
            "height": picture.height,
        },
        "framing": {
            "fit": fit,
            "zoom": zoom,
            "pan": {
                "x": framing.pan.x,
                "y": framing.pan.y,
            },
            "scale": [framing.scale.0, framing.scale.1],
            "rect": rect_json(framing.rect),
            "source_rect": rect_json(framing.source_rect),
        },
        "safe_guides": {
            "title_safe": rect_json(guides.title_safe),
            "action_safe": rect_json(guides.action_safe),
        },
        "settings": settings_json(settings),
        "frames": 1,
    });
    Ok((
        result,
        FrameData {
            width: area.width,
            height: area.height,
            rgb,
        },
    ))
}

fn compare(input: &Value, settings: &RunSettings) -> Result<(Value, FrameData), String> {
    let before_path = required_path(input, "source_a")?;
    let after_path = required_path(input, "source_b")?;
    let mut before = read_ppm(&before_path, 0)?;
    let after = read_ppm(&after_path, before.rgb.capacity())?;
    if before.width != after.width || before.height != after.height {
        return Err(format!(
            "The two pictures must have the same dimensions: {}x{} and {}x{}",
            before.width, before.height, after.width, after.height
        ));
    }
    let area = Size {
        width: before.width,
        height: before.height,
    };
    let mode = field_text(input, "compare_mode", "split")?;
    let ratio = field_float(input, "split_ratio", settings.split_ratio)?;
    let split_x = (ratio * area.width as f64).round() as u32;
    let (mae, psnr) = compare_pixels(&mut before, &after, split_x, mode == "wipe");
    let mut rgb = before.rgb;
    let guides = guides_for(area.width, area.height);
    if settings.show_guides {
        draw_safe_guides(&mut rgb, area, &guides);
    }
    let result = json!({
        "action": "compare",
        "compare_mode": mode,
        "picture": {
            "width": area.width,
            "height": area.height,
        },
        "split": {
            "ratio": ratio,
            "x": split_x,
        },
        "metrics": {
            "mae": mae,
            "psnr_db": psnr,
        },
        "safe_guides": {
            "title_safe": rect_json(guides.title_safe),
            "action_safe": rect_json(guides.action_safe),
        },
        "settings": settings_json(settings),
        "frames": 1,
    });
    Ok((
        result,
        FrameData {
            width: area.width,
            height: area.height,
            rgb,
        },
    ))
}

fn guides_action(input: &Value) -> Result<Value, String> {
    let source = option_path(input, "source")?;
    let picture = match &source {
        Some(path) => Some(read_ppm(path, 0)?),
        None => None,
    };
    let area = viewport_area(input, picture.as_ref(), "guides")?;
    let guides = guides_for(area.width, area.height);
    Ok(json!({
        "action": "guides",
        "picture": {
            "width": area.width,
            "height": area.height,
        },
        "guides": guides_json(&guides),
        "frames": 1,
    }))
}

/// Run the preview viewport operation: inspect the viewport geometry, frame
/// a picture into it, compare two pictures across a divider, or compute the
/// broadcast guides. Every action works on real picture data sampled from
/// disk, and every `preview_viewport.*` setting the operation honours is
/// resolved by the dispatcher - environment override, saved value, built in
/// default - into the input before this runs.
pub fn operation(input: &Value) -> Result<Value, String> {
    operation_with_frame(input).map(|(result, _)| result)
}

/// Keep rendered samples for the desktop without rereading an output or
/// requiring a scratch picture when the user only wants a preview.
pub fn operation_with_frame(input: &Value) -> Result<(Value, Option<FrameData>), String> {
    let action = field_text(input, "action", "inspect")?;
    let action = action.trim();
    if !matches!(action, "inspect" | "transform" | "compare" | "guides") {
        return Err(format!("Unknown preview viewport action {action:?}: expected inspect, transform, compare or guides"));
    }
    let fields = input
        .as_object()
        .ok_or("Expected a preview viewport object")?;
    for key in fields.keys() {
        if !accepts_field(action, key) {
            return Err(format!(
                "Unknown preview_viewport field {key:?} for {action}"
            ));
        }
    }
    let settings = validate_parameters(input)?;
    let output = output_path(input)?;
    let (mut result, picture) = match action {
        "inspect" => return inspect(input, &settings).map(|result| (result, None)),
        "guides" => return guides_action(input).map(|result| (result, None)),
        "transform" => transform(input, &settings)?,
        "compare" => compare(input, &settings)?,
        _ => unreachable!(),
    };
    result["guides_drawn"] = json!(settings.show_guides);
    if let Some(path) = output {
        write_ppm(&path, picture.width, picture.height, &picture.rgb)?;
        result["output"] = json!(path);
        result["format"] = json!("ppm");
    }
    Ok((result, Some(picture)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canvas() -> Canvas {
        Canvas::new(1200, 750)
    }

    fn frame(w: u32, h: u32, value: u32) -> Vec<u32> {
        vec![value; (w * h) as usize]
    }

    #[test]
    fn matte_and_pan_rectangles_stay_inside_their_pixel_bounds() {
        for (width, height) in [(1, 1), (7, 5), (5, 11), (1280, 720), (720, 480)] {
            let g = guides_for(width, height);
            for r in [g.title_safe, g.action_safe, g.matte_four_by_three, g.matte_sixteen_by_nine] {
                assert!(r.x >= 0 && r.y >= 0 && r.w > 0 && r.h > 0);
                assert!(r.right() <= width as i32 && r.bottom() <= height as i32);
            }
        }
        assert_eq!(guides_for(720, 480).matte_sixteen_by_nine, Rect::new(0, 37, 720, 405));
        for shift in [i32::MIN, i32::MAX] {
            let request = json!({"width":7, "height":5, "fit":"actual", "zoom":200,
                "pan_x":shift,"pan_y":shift});
            let result = operation(&request).unwrap();
            let origin = &result["framing"]["rect"];
            assert_eq!(origin["x"], if shift < 0 { -7 } else { 0 });
            assert_eq!(origin["y"], if shift < 0 { -5 } else { 0 });
        }
    }

    #[test]
    fn size_and_rect_helpers() {
        assert!(Size::default().is_empty());
        assert!(!Size::new(640, 360).is_empty());
        assert_eq!(Size::default().ratio(), 1.0);
        assert!((Size::new(1920, 1080).ratio() - 16.0 / 9.0).abs() < 1e-9);
        let r = Rect::new(10, 20, 100, 50);
        assert_eq!(r.right(), 110);
        assert_eq!(r.bottom(), 70);
        assert!(r.contains(10, 20));
        assert!(r.contains(109, 69));
        assert!(!r.contains(110, 20));
        assert!(!r.contains(10, 70));
        assert_eq!(r.grow(5), Rect::new(5, 15, 110, 60));
    }

    #[test]
    fn cadence_keeps_exact_disc_ratios() {
        let pull = Cadence::from_parts(24_000, 1_001);
        assert!((pull.hertz() - 23.976023976).abs() < 1e-9);
        assert_eq!(pull.frame_micros(), 41_708);
        let ntsc = Cadence::from_parts(30_000, 1_001);
        assert!((ntsc.hertz() - 29.97).abs() < 1e-3);
        assert_eq!(ntsc.frame_micros(), 33_367);
        assert_eq!(Cadence::from_parts(0, 24), Cadence::FALLBACK);
        assert_eq!(Cadence::from_parts(24, 0), Cadence::FALLBACK);
        assert_eq!(Cadence::from_parts(25, 1).frame_micros(), 40_000);
    }

    #[test]
    fn cadence_frame_and_time_are_inverses() {
        for cadence in [
            Cadence::from_parts(24, 1),
            Cadence::from_parts(25, 1),
            Cadence::from_parts(30, 1),
            Cadence::from_parts(24_000, 1_001),
            Cadence::from_parts(30_000, 1_001),
        ] {
            for frame in 0..500u64 {
                let ms = cadence.time_at(frame);
                assert_eq!(cadence.frame_at(ms), frame, "{cadence:?} frame {frame}");
            }
            assert_eq!(cadence.frame_at(0), 0);
            assert!(cadence.frame_at(u64::MAX / 2) <= cadence.frame_at(u64::MAX / 2));
        }
    }

    #[test]
    fn picture_fits_the_area_and_keeps_its_ratio() {
        let c = canvas();
        let area = Rect::new(100, 100, 640, 360);
        let mut v = Viewport::new(area);
        v.size = Size::new(1920, 1080);
        let placed = v.place(&c);
        assert_eq!(placed.rect, Rect::new(100, 100, 640, 360));
        assert_eq!(placed.device, placed.rect);

        // A taller picture is centred with the spare width on both sides.
        v.size = Size::new(1440, 1080);
        let placed = v.place(&c);
        assert_eq!(placed.rect.h, 360);
        assert_eq!(placed.rect.w, 480);
        assert_eq!(placed.rect.x, 100 + (640 - 480) / 2);
        assert_eq!(placed.rect.y, 100);

        // An anamorphic picture keeps its display ratio.
        v.size = Size::new(720, 480);
        v.pixel_aspect = (2, 1);
        let placed = v.place(&c);
        assert!((placed.rect.w as f64 / placed.rect.h as f64 - 3.0).abs() < 0.01);
        assert_eq!(placed.rect.h, 213);
    }

    #[test]
    fn picture_bounds_are_clamped_and_centred() {
        let c = canvas();
        let mut v = Viewport::new(Rect::new(0, 0, 4000, 3000));
        v.size = Size::new(640, 360);
        let placed = v.place(&c);
        assert_eq!(placed.rect.w, geometry().maximum_picture);
        assert_eq!(placed.rect.h, 720);
        assert_eq!(placed.rect.x, (4000 - geometry().maximum_picture) / 2);
        assert_eq!(placed.rect.y, (3000 - 720) / 2);

        // A tiny area still yields the smallest usable picture.
        v = Viewport::new(Rect::new(0, 0, 40, 20));
        v.size = Size::new(640, 360);
        let placed = v.place(&c);
        assert_eq!(placed.rect.w, geometry().minimum_picture);
        assert_eq!(placed.rect.h, 90);

        // An empty picture reports a square instead of dividing by zero.
        v = Viewport::new(Rect::new(0, 0, 320, 180));
        assert_eq!(v.ratio(), 1.0);
        let placed = v.place(&c);
        assert_eq!(placed.rect, Rect::new(70, 0, 180, 180));
    }

    #[test]
    fn device_rectangle_follows_the_display_scale() {
        let mut v = Viewport::new(Rect::new(0, 0, 640, 360));
        v.size = Size::new(640, 360);
        let one = Canvas::new(1200, 750);
        let two = Canvas::new(2400, 1500);
        assert_eq!(one.scale, 1.0);
        assert_eq!(two.scale, 2.0);
        let at_one = v.place(&one);
        let at_two = v.place(&two);
        assert_eq!(at_one.rect, at_two.rect);
        assert_eq!(at_two.device, Rect::new(0, 0, 1280, 720));
        assert_eq!(at_one.device, at_one.rect);
    }

    #[test]
    fn blit_samples_at_the_display_resolution() {
        let source: Vec<u32> = (0..8).map(|i| 0x100000 + i).collect();
        let one = Placement {
            rect: Rect::new(0, 0, 4, 2),
            device: Rect::new(0, 0, 4, 2),
        };
        let mut c = Canvas::new(1200, 750);
        blit(&mut c, &source, Size::new(4, 2), &one);
        let data = c.data();
        assert_eq!(&data[0..4], &[0x100000, 0x100001, 0x100002, 0x100003]);
        assert_eq!(&data[1200..1204], &[0x100004, 0x100005, 0x100006, 0x100007]);

        // The same picture scaled up is sampled into more device pixels, one
        // source pixel per destination pixel pair.
        let two = Placement {
            rect: Rect::new(0, 0, 4, 2),
            device: Rect::new(0, 0, 8, 4),
        };
        let mut c = Canvas::new(2400, 1500);
        blit(&mut c, &source, Size::new(4, 2), &two);
        let data = c.data();
        assert_eq!(&data[0..4], &[0x100000, 0x100000, 0x100001, 0x100001]);
        assert_eq!(data[2400], 0x100000);
        assert_eq!(data[4800], 0x100004);
        assert_eq!(data[2400 + 8], 0);

        // A frame short of its declared size leaves the rest black.
        let mut c = Canvas::new(1200, 750);
        blit(&mut c, &[0xabcdef; 3], Size::new(4, 2), &one);
        let data = c.data();
        assert_eq!(data[0], 0xabcdef);
        assert_eq!(data[3], 0);
    }

    #[test]
    fn transport_seek_clamps_and_snaps_to_frames() {
        let cadence = Cadence::from_parts(24, 1);
        let mut t = Transport::new(cadence, 1_000, Rect::new(0, 0, 480, 6));
        assert_eq!(t.frame_count(), 24);
        assert_eq!(t.seek_ms(500), Position { frame: 12, ms: 500 });
        assert_eq!(t.position.ms, 500);
        assert_eq!(t.seek_ms(9_999), Position { frame: 23, ms: 959 });
        assert_eq!(t.seek_frame(99), Position { frame: 23, ms: 959 });
        assert_eq!(t.seek_ms(0), Position { frame: 0, ms: 0 });
        assert_eq!(t.position.frame, 0);
    }

    #[test]
    fn transport_frame_step_stops_at_both_ends() {
        let mut t = Transport::new(Cadence::from_parts(24, 1), 1_000, Rect::default());
        assert_eq!(t.step(-5), Position { frame: 0, ms: 0 });
        assert_eq!(t.step(3), Position { frame: 3, ms: 125 });
        assert_eq!(t.step(1_000), Position { frame: 23, ms: 959 });
        assert_eq!(t.step(-1_000), Position { frame: 0, ms: 0 });
        assert_eq!(t.frame_count(), 24);
    }

    #[test]
    fn transport_play_advances_and_stops_at_the_end() {
        let mut t = Transport::new(Cadence::from_parts(24, 1), 1_000, Rect::default());
        assert_eq!(t.advance(100), Position::default());
        t.play();
        assert!(t.playing);
        assert_eq!(t.advance(100), Position { frame: 2, ms: 84 });
        t.pause();
        assert!(!t.playing);
        assert_eq!(t.advance(100), Position { frame: 2, ms: 84 });
        t.play();
        for _ in 0..40 {
            t.advance(100);
        }
        assert!(!t.playing);
        assert_eq!(t.position, Position { frame: 23, ms: 959 });
        // Playing again restarts from the beginning.
        t.play();
        assert_eq!(t.position, Position::default());
        assert!(t.playing);
    }

    #[test]
    fn transport_scrub_maps_the_bar_and_drags() {
        let mut t = Transport::new(Cadence::from_parts(24, 1), 1_000, Rect::new(100, 50, 480, 6));
        assert_eq!(t.position_at(100), Position { frame: 0, ms: 0 });
        assert_eq!(t.position_at(340), Position { frame: 12, ms: 500 });
        assert_eq!(t.position_at(580), Position { frame: 23, ms: 959 });
        assert_eq!(t.position_at(0), Position { frame: 0, ms: 0 });
        assert_eq!(t.position_at(9_999), Position { frame: 23, ms: 959 });

        assert!(t.press(80, 50).is_none());
        assert!(t.press(340, 80).is_none());
        assert_eq!(t.press(340, 53), Some(Position { frame: 12, ms: 500 }));
        assert!(t.scrubbing);
        assert_eq!(t.drag(100, 53), Some(Position::default()));
        assert_eq!(t.drag(9_999, 53), Some(Position { frame: 23, ms: 959 }));
        assert_eq!(t.release(), Some(Position { frame: 23, ms: 959 }));
        assert!(!t.scrubbing);
        assert!(t.release().is_none());

        let head = t.playhead();
        assert!(head.x >= t.bar.x && head.x < t.bar.right());
        assert_eq!(head.h, t.bar.h + 4);
        assert_eq!(t.fraction(), 0.959);
        t.seek_ms(0);
        assert_eq!(t.playhead().x, t.bar.x);
        assert_eq!(t.fraction(), 0.0);
    }

    #[test]
    fn comparison_splits_and_clamps_the_divider() {
        let mut c = Comparison::new();
        let rect = Rect::new(100, 100, 640, 360);
        assert!(!c.enabled);
        assert!(c.toggle());
        assert!(!c.toggle());
        assert!(c.toggle());
        assert_eq!(c.split_x(rect), 420);
        let (left, right) = c.sides(rect);
        assert_eq!(left, Rect::new(100, 100, 320, 360));
        assert_eq!(right, Rect::new(420, 100, 320, 360));
        assert_eq!(left.w + right.w, rect.w);

        assert!(c.press(415, 200, rect));
        assert!(c.dragging);
        assert!((c.drag_to(260, rect) - 0.25).abs() < 1e-9);
        assert_eq!(c.split_x(rect), 260);
        assert!((c.drag_to(0, rect) - geometry().split_edge).abs() < 1e-9);
        assert!((c.drag_to(9_999, rect) - (1.0 - geometry().split_edge)).abs() < 1e-9);
        assert!(!c.press(10, 200, rect));
        c.release();
        assert!(!c.dragging);
        assert_eq!(c.handle(rect).w, 16);
    }

    #[test]
    fn composite_takes_each_side_from_its_picture() {
        let mut before = frame(8, 4, 0x111111);
        let mut after = frame(8, 4, 0x222222);
        before[0] = 0x333333;
        after[31] = 0x444444;
        let merged = composite(&before, &after, Size::new(8, 4), 0.5);
        assert_eq!(merged.len(), 32);
        assert_eq!(merged[0], 0x333333);
        assert_eq!(merged[3], 0x111111);
        assert_eq!(merged[4], 0x222222);
        assert_eq!(merged[31], 0x444444);

        // A short picture leaves the pixels it is missing black.
        let merged = composite(&before, &[], Size::new(8, 4), 0.5);
        assert_eq!(merged[0], 0x333333);
        assert_eq!(merged[4], 0);

        // The divider is clamped to the same travel as the handle, so the
        // untouched picture always keeps at least the first column.
        let merged = composite(&before, &after, Size::new(8, 4), 0.0);
        assert_eq!(merged[0], 0x333333);
        assert_eq!(merged[1], 0x222222);
        let merged = composite(&before, &after, Size::new(8, 4), 1.0);
        assert_eq!(merged[0], 0x333333);
        assert_eq!(merged[7], 0x222222);
    }

    #[test]
    fn preview_view_draws_and_reports_its_controls() {
        let mut c = Canvas::new(1200, 750);
        let mut view = PreviewView::new(Rect::new(40, 40, 640, 360));
        view.set_picture(Picture {
            size: Size::new(640, 360),
            pixel_aspect: (1, 1),
            duration_ms: 1_000,
            cadence: Cadence::from_parts(24, 1),
        });
        view.message = "Opening video…".into();
        let regions = view.draw(&mut c, None, None);
        assert!(!regions.is_empty());
        assert_eq!(regions.len(), 4);
        assert_eq!(
            regions.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
            vec![
                Control::StepBack,
                Control::Scrub,
                Control::StepForward,
                Control::Compare
            ]
        );
        for (_, r) in &regions {
            assert!(r.w > 0 && r.h > 0);
            assert!(c.px(r.x) >= 0 && c.px(r.right()) <= 1200);
            assert!(c.px(r.bottom()) <= 750);
        }

        let source = frame(640, 360, 0x0a0b0c);
        let regions = view.draw(&mut c, Some(&source), None);
        assert_eq!(regions.len(), 4);
        let placement = view.place(&c);
        let data = c.data();
        assert_eq!(
            data[(placement.device.y * 1200 + placement.device.x) as usize],
            0x0a0b0c
        );

        // The split view adds the divider as a control of its own.
        view.comparison.toggle();
        let regions = view.draw(&mut c, Some(&source), Some(&source));
        assert_eq!(regions.len(), 5);
        assert_eq!(regions[4].0, Control::Split);
    }

    #[test]
    fn preview_view_forwards_pointer_events() {
        let c = Canvas::new(1200, 750);
        let mut view = PreviewView::new(Rect::new(40, 40, 640, 360));
        view.set_picture(Picture {
            size: Size::new(640, 360),
            pixel_aspect: (1, 1),
            duration_ms: 1_000,
            cadence: Cadence::from_parts(24, 1),
        });
        let row = view.row(&c);
        view.transport.bar = row.bar;
        assert!(view.press(&c, 10, 10).is_none());
        assert_eq!(view.press(&c, row.back.x + 4, row.back.y + 4), Some(Control::StepBack));
        assert_eq!(view.transport.position.frame, 0);
        assert_eq!(view.press(&c, row.forward.x + 4, row.forward.y + 4), Some(Control::StepForward));
        assert_eq!(view.transport.position.frame, 1);
        let mid = row.bar.x + row.bar.w / 2;
        assert_eq!(view.press(&c, mid, row.bar.y + 3), Some(Control::Scrub));
        assert_eq!(view.transport.position.frame, 12);
        assert_eq!(view.drag(&c, row.bar.x, row.bar.y + 3), Some(Control::Scrub));
        assert_eq!(view.transport.position.frame, 0);
        assert_eq!(view.release(), Some(Control::Scrub));
        assert!(view.release().is_none());

        // The divider only answers while the split view is showing.
        view.comparison.toggle();
        let placement = view.place(&c);
        let handle = view.comparison.handle(placement.rect);
        assert_eq!(view.press(&c, handle.x + 2, handle.y + 2), Some(Control::Split));
        assert_eq!(view.drag(&c, placement.rect.x + 100, placement.rect.y + 2), Some(Control::Split));
        assert!((view.comparison.divider - 100.0 / 640.0).abs() < 1e-9);
        assert_eq!(view.release(), Some(Control::Split));
    }

    #[test]
    fn transport_row_sits_under_the_picture() {
        let geometry = geometry();
        let rect = Rect::new(40, 40, 640, 360);
        let row = TransportRow::below(rect);
        assert_eq!(row.back.y, rect.bottom() + geometry.transport_gap);
        assert_eq!(row.back.h, geometry.transport_height);
        assert_eq!(row.back.w, geometry.pointer_target.max(36));
        // The comparison switch is the rightmost control of the row.
        assert_eq!(row.compare.right(), rect.right());
        assert!(row.forward.right() < row.compare.x);
        assert_eq!(row.bar.h, geometry.scrub_track);
        assert!(row.bar.x > row.back.right());
        assert!(row.bar.right() < row.forward.x);
        // Every control clears the pointer target the declaration declares.
        for control in [row.back, row.forward, row.compare] {
            assert!(control.w >= geometry.pointer_target);
            assert!(control.h >= geometry.pointer_target);
        }
    }

    #[test]
    fn the_viewport_draws_from_the_declaration_it_is_given() {
        let declaration = design_widgets::viewport();
        let geometry = geometry();
        // The geometry is the declaration's, read by the path it is declared at.
        assert_eq!(
            geometry.minimum_picture,
            declaration
                .token("scene.disc-library.preview.viewport/minimum_width_dip")
                .unwrap() as i32
        );
        assert_eq!(
            geometry.transport_gap,
            declaration
                .token("controls.disc-library.preview.transport/gap_dip")
                .unwrap() as i32
        );
        assert_eq!(
            geometry.split_edge,
            declaration
                .token("overlays.disc-library.preview.comparison/minimum_edge_percent")
                .unwrap() as f64
                / 100.0
        );
        // The controls are the declaration's, in the order it declares them.
        let declared: Vec<&str> = controls()
            .iter()
            .map(|spec| spec.command)
            .collect();
        assert_eq!(declared, vec!["step_back", "scrub", "step_forward", "compare_split"]);
        for spec in controls() {
            assert!(!spec.label.is_empty());
            assert!(spec.width >= geometry.pointer_target || spec.anchor == Anchor::Fill);
            assert!(spec.height >= geometry.pointer_target || spec.anchor == Anchor::Fill);
        }
        // The labels the page announces are the declared ones.
        let view = PreviewView::new(Rect::new(0, 0, 640, 360));
        assert_eq!(view.label(Control::StepBack), "Step back");
        assert_eq!(view.label(Control::StepForward), "Step forward");
        assert_eq!(view.label(Control::Compare), "Split");
        assert_eq!(view.label(Control::Scrub), "Scrub");
    }

    #[test]
    fn the_comparison_switch_toggles_the_split_view() {
        let c = Canvas::new(1200, 750);
        let mut view = PreviewView::new(Rect::new(40, 40, 640, 360));
        view.set_picture(Picture {
            size: Size::new(640, 360),
            pixel_aspect: (1, 1),
            duration_ms: 1_000,
            cadence: Cadence::from_parts(24, 1),
        });
        let row = view.row(&c);
        assert!(!view.comparison.enabled);
        assert_eq!(
            view.press(&c, row.compare.x + 4, row.compare.y + 4),
            Some(Control::Compare)
        );
        assert!(view.comparison.enabled);
        assert_eq!(
            view.press(&c, row.compare.x + 4, row.compare.y + 4),
            Some(Control::Compare)
        );
        assert!(!view.comparison.enabled);
    }
}
