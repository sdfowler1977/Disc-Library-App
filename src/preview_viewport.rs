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
use crate::hdr_color::{ColourSpace, PictureSettings, ToneMapper, TransferFunction};
use crate::native::Canvas;
use crate::paint::{AMBER, CYAN, LINE, MUTED, SOFT, WHITE};
use crate::playback_loops::{self, LoopAdvance, LoopClock, LoopMark};
pub use crate::preview_media_io::{
    decode_preview_timeline, decode_preview_timeline_with_checkerboard, format_smpte_timecode,
    parse_smpte_timecode, read_source_frame, validate_smpte_timecode_syntax, ColorMetadata,
    FrameData, FrameSelector, MediaMetadata, OutputFormat,
};
use crate::preview_media_io::{
    read_source_frame_with_chunk, reserve_preview_memory, reserve_u16_buffer, rgba16_to_rgb8_into,
    validate_decode_chunk_bytes, write_output_frame, LeasedU16, LeasedU32,
    DEFAULT_PREVIEW_DECODE_CHUNK_BYTES,
};
use disc_os_ffi::simd_kernels::{
    active_vector_backend, composite_over_opaque_bg_rgba16, detected_cpu_isa, diff_metrics_rgba16,
    resample_horizontal_rgba_f32, resample_vertical_rgba_f32, RowDiffAccum,
};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Instant;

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
    /// The rectangle grown by `n` logical pixels vertically while keeping its
    /// horizontal bounds untouched so adjacent controls in a row never overlap.
    pub fn grow_vertical(&self, n: i32) -> Self {
        Self::new(self.x, self.y - n, self.w, self.h + 2 * n)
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
    blit_pair(canvas, frame, None, size, placement);
}

// Sample both source surfaces directly. A moving wipe does not allocate
// another full-resolution picture on every pointer event.
fn blit_pair(canvas:&mut Canvas, frame:&[u32], other:Option<(&[u32],usize)>,size:Size, placement:&Placement) {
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
            let pixels=match other {
                Some((second,split)) if (column * sw / dw) as usize >= split=>second,
                _=>frame,
            };
            data[base + x as usize] = pixels.get(source as usize).copied().unwrap_or(0);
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
    /// The clock of the A-B loop armed on the preview, when one is armed.
    loop_clock: Option<LoopClock>,
    /// The loop start mark, when one is held or set.
    loop_mark_a: Option<u64>,
    /// The loop end mark, when one is held or set.
    loop_mark_b: Option<u64>,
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
            loop_clock: None,
            loop_mark_a: None,
            loop_mark_b: None,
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
    /// With a loop armed, playback that stands at or past the loop end
    /// restarts from the loop start and the repeat budget counts anew.
    pub fn play(&mut self) -> Position {
        let frames = self.frame_count();
        let restart = if let Some(clock) = self.loop_clock.as_ref() {
            clock.finished() || self.position.ms >= clock.spec().1
        } else {
            self.position.frame + 1 >= frames
        };
        if restart {
            let start = self.loop_clock.as_ref().map_or(0, |clock| clock.spec().0);
            self.seek_ms(start);
            if let Some(clock) = self.loop_clock.as_mut() {
                clock.reset();
            }
        }
        self.playing = true;
        self.position
    }

    /// Stop the preview where it stands.
    pub fn pause(&mut self) {
        self.playing = false;
    }

    /// Move the preview forward while it plays. Reaching the end stops it;
    /// with a loop armed, reaching the loop end hands the decision to the
    /// loop clock, which wraps the playhead or spends the budget.
    pub fn advance(&mut self, elapsed_ms: u64) -> Position {
        if !self.playing {
            return self.position;
        }
        let ms = self.position.ms.saturating_add(elapsed_ms);
        if self
            .loop_clock
            .as_ref()
            .is_some_and(|clock| ms >= clock.spec().1)
        {
            self.loop_wrap(ms);
            return self.position;
        }
        if ms >= self.duration_ms {
            self.playing = false;
        }
        self.seek_ms(ms)
    }

    /// Arm a loop over a span of the preview. The start must fall before the
    /// end and the end must stay inside the picture.
    pub fn set_loop(&mut self, start_ms: u64, end_ms: u64, repeats: u64) -> Result<(), String> {
        playback_loops::validate_span(start_ms, end_ms, Some(self.duration_ms))?;
        self.loop_clock = Some(LoopClock::new(start_ms, end_ms, repeats));
        self.loop_mark_a = Some(start_ms);
        self.loop_mark_b = Some(end_ms);
        Ok(())
    }

    /// Disarm the loop and release both marks.
    pub fn clear_loop(&mut self) {
        self.loop_clock = None;
        self.loop_mark_a = None;
        self.loop_mark_b = None;
    }

    /// The span and repeat budget of the armed loop, when one is armed.
    pub fn loop_spec(&self) -> Option<(u64, u64, u64)> {
        self.loop_clock.as_ref().map(|clock| clock.spec())
    }

    /// The loop marks held or set on the preview, for the paint.
    pub fn loop_marks(&self) -> (Option<u64>, Option<u64>) {
        (self.loop_mark_a, self.loop_mark_b)
    }

    /// How many passes of the armed loop completed, when one is armed.
    pub fn loop_completed(&self) -> u64 {
        self.loop_clock.as_ref().map_or(0, |clock| clock.completed())
    }

    /// Mark the start of a loop at the playhead. The mark snaps onto the
    /// marking grid. When the end is already marked past the new start the
    /// loop arms; otherwise the mark stays held until the end is marked.
    pub fn mark_start(&mut self, snap_ms: u64, repeats: u64) -> LoopMark {
        self.mark(true, snap_ms, repeats)
    }

    /// Mark the end of a loop at the playhead. The mark snaps onto the
    /// marking grid. When the start is already marked before the new end the
    /// loop arms; otherwise the mark stays held until the start is marked.
    pub fn mark_end(&mut self, snap_ms: u64, repeats: u64) -> LoopMark {
        self.mark(false, snap_ms, repeats)
    }

    fn mark(&mut self, start: bool, snap_ms: u64, repeats: u64) -> LoopMark {
        let at = playback_loops::snap(self.position.ms, snap_ms);
        if at > self.duration_ms {
            return LoopMark::OutsideMedia { at_ms: at, duration_ms: self.duration_ms };
        }
        if start {
            self.loop_mark_a = Some(at);
        } else {
            self.loop_mark_b = Some(at);
        }
        if let (Some(start_ms), Some(end_ms)) = self.loop_marks() {
            let armed = self.loop_clock.is_some();
            if self.set_loop(start_ms, end_ms, repeats).is_ok() {
                return if armed {
                    LoopMark::Moved { start_ms, end_ms }
                } else {
                    LoopMark::Set { start_ms, end_ms }
                };
            }
        }
        self.loop_clock = None;
        LoopMark::Held { at_ms: at }
    }

    /// The loop decision for a position that reached the loop end. Returns
    /// `None` while the position stays inside the loop. A decision moves the
    /// playhead: a wrap resumes inside the span carrying the overshoot, and a
    /// spent budget stops the preview at the loop end.
    pub fn loop_wrap(&mut self, position_ms: u64) -> Option<LoopAdvance> {
        let end = self.loop_clock.as_ref()?.spec().1;
        if position_ms < end {
            return None;
        }
        let advance = self.loop_clock.as_mut()?.advance(position_ms);
        let at_ms = match advance {
            LoopAdvance::Continue { at_ms } | LoopAdvance::Finished { at_ms } => at_ms,
        };
        if matches!(advance, LoopAdvance::Finished { .. }) {
            self.playing = false;
        }
        self.seek_ms(at_ms);
        Some(advance)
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
        if !self.bar.grow_vertical(geometry().scrub_grab).contains(x, y) {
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
    /// Rectangle of the control that marks the loop start.
    pub mark_a: Rect,
    /// Rectangle of the scrub track.
    pub bar: Rect,
    /// Rectangle of the control that marks the loop end.
    pub mark_b: Rect,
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
        let mut mark_a = Rect::default();
        let mut forward = Rect::default();
        let mut mark_b = Rect::default();
        let mut compare = Rect::default();

        let mut leading_right = row.x;
        for spec in controls().iter().filter(|spec| spec.anchor == Anchor::Leading) {
            let control = placed(spec, leading_right);
            if spec.command == "step_back" {
                back = control;
            }
            if spec.command == "mark_a" {
                mark_a = control;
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
            if spec.command == "mark_b" {
                mark_b = control;
            }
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
            mark_a,
            bar,
            mark_b,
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
    /// Mark the start of the loop at the playhead.
    MarkA,
    /// Mark the end of the loop at the playhead.
    MarkB,
}

impl Control {
    /// The control a command declared in the viewport declaration runs.
    pub fn from_command(command: &str) -> Option<Control> {
        match command {
            "scrub" => Some(Control::Scrub),
            "step_back" => Some(Control::StepBack),
            "step_forward" => Some(Control::StepForward),
            "compare_split" => Some(Control::Compare),
            "mark_a" => Some(Control::MarkA),
            "mark_b" => Some(Control::MarkB),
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
            Control::MarkA => "mark_a",
            Control::MarkB => "mark_b",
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
    /// Loop feedback beside the time, including marks rejected during playback.
    pub loop_message: String,
}

impl PreviewView {
    pub fn new(area: Rect) -> Self {
        Self {
            viewport: Viewport::new(area),
            transport: Transport::new(Cadence::FALLBACK, 0, Rect::default()),
            comparison: Comparison::new(),
            message: String::new(),
            loop_message: String::new(),
        }
    }

    /// Point the viewport at a decoded picture and reset the transport.
    pub fn set_picture(&mut self, picture: Picture) {
        self.viewport.size = picture.size;
        self.viewport.pixel_aspect = picture.pixel_aspect;
        self.transport = Transport::new(picture.cadence, picture.duration_ms, Rect::default());
        self.loop_message.clear();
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
        if row.mark_a.w > 0 && row.mark_a.contains(x, y) {
            return Some(Control::MarkA);
        }
        if row.mark_b.w > 0 && row.mark_b.contains(x, y) {
            return Some(Control::MarkB);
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
        self.draw_labeled(canvas,before,after,None)
    }

    pub fn draw_labeled(&mut self, canvas:&mut Canvas,before:Option<&[u32]>,after:Option<&[u32]>,labels:Option<(&str,&str)>)->Vec<(Control,Rect)>{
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
        if let Some(frame)=before.or(after).filter(|f|!f.is_empty()) {
            let edge=geometry().split_edge;
            let split=(self.comparison.divider.clamp(edge,1.-edge)*self.viewport.size.width as f64).round() as usize;
            let other=after.filter(|_|self.comparison.enabled && before.is_some()).map(|pixels|(pixels,split));
            blit_pair(canvas,frame,other,self.viewport.size,&placement);
        } else {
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
        }
        if self.comparison.enabled {
            let (left, right) = self.comparison.sides(placement.rect);
            let labels = labels.unwrap_or_else(||self.comparison_labels());
            canvas.line(left.right() - 1, left.y, left.right() - 1, left.bottom(), 2., WHITE);
            canvas.txt(left.x + 6, left.y + 6, 96, labels.0, 12, true, WHITE);
            canvas.txt(right.x + 6, right.y + 6, 96, labels.1, 12, true, WHITE);
        }
        let radius = geometry().corner_radius;
        let (mark_a, mark_b) = self.transport.loop_marks();
        for spec in controls() {
            let control = match spec.command {
                "step_back" => row.back,
                "mark_a" => row.mark_a,
                "step_forward" => row.forward,
                "mark_b" => row.mark_b,
                "compare_split" => row.compare,
                _ => continue,
            };
            if control.w <= 0 || control.h <= 0 {
                continue;
            }
            let held = (spec.command == "mark_a" && mark_a.is_some())
                || (spec.command == "mark_b" && mark_b.is_some());
            let face = if (spec.command == "compare_split" && self.comparison.enabled) || held {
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
        if let Some((start, end, _)) = self.transport.loop_spec() {
            let span = self.transport.duration_ms.max(1) as f64;
            for mark in [start, end] {
                let x = row.bar.x + ((mark as f64 / span) * row.bar.w as f64).round() as i32;
                canvas.panel(x, row.bar.y, 2, row.bar.h, 1, AMBER, AMBER);
            }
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
        let time = format!(
            "{} / {}",
            stamp(self.transport.position.ms),
            stamp(self.transport.duration_ms)
        );
        let offset = geometry().status_offset;
        if self.loop_message.is_empty() {
            canvas.txt(row.bar.x, row.bar.bottom() + offset, 220, &time, 12, false, MUTED);
        } else {
            canvas.txt(
                self.viewport.area.x,
                row.back.bottom() + offset,
                self.viewport.area.w,
                &format!("{time}  ·  {}", self.loop_message),
                12,
                false,
                SOFT,
            );
        }
        for spec in controls() {
            let control = match spec.command {
                "scrub" => row.bar.grow_vertical(geometry().scrub_grab),
                "step_back" => row.back,
                "mark_a" => row.mark_a,
                "step_forward" => row.forward,
                "mark_b" => row.mark_b,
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
// The headless and desktop preview operation
// ---------------------------------------------------------------------------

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

/// Complete output of one preview viewport run for interactive desktop surfaces.
pub struct PreviewOperationOutput {
    /// Structured JSON report returned to CLI/RPC/UI callers.
    pub receipt: Value,
    /// Final rendered viewport frame (for `transform` and `compare`).
    pub rendered: Option<FrameData>,
    /// Source / untouched comparison frame (when available for split comparison).
    pub before: Option<FrameData>,
    /// Processed / second comparison frame (when available for split comparison).
    pub after: Option<FrameData>,
}

/// Default maximum cached preview frames in Standard and Performance modes.
/// Lifted in R16 YOLO mode and runtime-configurable via `preview_viewport.cache_max_frames`.
pub const DEFAULT_PREVIEW_CACHE_MAX_FRAMES: usize = 240;

/// One cached XRGB preview frame retained for live playback and scrubbing,
/// paired with RAII R16 host memory leases for the full lifetime of its
/// retained display buffers.
#[derive(Debug)]
pub struct CachedPreviewFrame {
    /// Exact zero-based source frame index when decoded by frame selector
    /// (`None` for unindexed live stream frames).
    pub frame_index: Option<u64>,
    /// Presentation timestamp in milliseconds.
    pub ms: i64,
    /// Decoded picture dimensions in pixels.
    pub size: Size,
    /// Whether alpha was composited over a checkerboard grid.
    pub checkerboard: bool,
    /// Primary/before XRGB display buffer (`0x00RRGGBB`).
    pub before: Vec<u32>,
    /// Optional comparison/after XRGB display buffer (`0x00RRGGBB`).
    pub after: Option<Vec<u32>>,
    /// RAII reservation covering `before` while retained in cache or display state.
    before_lease: Option<crate::memory_budget::HostMemoryLease>,
    /// RAII reservation covering `after` while retained in cache or display state.
    after_lease: Option<crate::memory_budget::HostMemoryLease>,
}

impl CachedPreviewFrame {
    /// Construct a cached preview frame entry with exact byte accounting.
    pub fn new(
        frame_index: Option<u64>,
        ms: i64,
        size: Size,
        checkerboard: bool,
        before: Vec<u32>,
        after: Option<Vec<u32>>,
    ) -> Self {
        Self {
            frame_index,
            ms,
            size,
            checkerboard,
            before,
            after,
            before_lease: None,
            after_lease: None,
        }
    }

    /// Construct a cached preview frame by transferring already-leased XRGB
    /// display buffers directly without cloning or releasing their leases.
    pub fn from_leased(
        frame_index: Option<u64>,
        ms: i64,
        size: Size,
        checkerboard: bool,
        before: LeasedU32,
        after: Option<LeasedU32>,
    ) -> Self {
        let (before_data, before_lease) = before.into_parts();
        let (after_data, after_lease) = match after {
            Some(buf) => {
                let (d, l) = buf.into_parts();
                (Some(d), Some(l))
            }
            None => (None, None),
        };
        Self {
            frame_index,
            ms,
            size,
            checkerboard,
            before: before_data,
            after: after_data,
            before_lease: Some(before_lease),
            after_lease,
        }
    }

    /// Total pixel buffer bytes retained by this cached entry.
    pub fn retained_bytes(&self) -> usize {
        self.before
            .len()
            .saturating_mul(std::mem::size_of::<u32>())
            .saturating_add(
                self.after
                    .as_ref()
                    .map_or(0, |buf| buf.len().saturating_mul(std::mem::size_of::<u32>())),
            )
    }

    /// Total bytes of this entry currently backed by live RAII R16 leases.
    pub fn leased_bytes(&self) -> usize {
        self.before_lease
            .as_ref()
            .map_or(0, |l| l.bytes() as usize)
            .saturating_add(
                self.after_lease
                    .as_ref()
                    .map_or(0, |l| l.bytes() as usize),
            )
    }

    /// Bytes of this entry not yet covered by a live RAII R16 lease.
    pub fn unreserved_bytes(&self) -> usize {
        self.retained_bytes().saturating_sub(self.leased_bytes())
    }

    /// Atomically acquire RAII R16 memory leases for any unleased pixel buffers
    /// held by this entry (uncapped in YOLO mode).
    pub fn ensure_leased(&mut self, unreserved_resident: usize) -> Result<(), String> {
        if self.before_lease.is_none() && !self.before.is_empty() {
            let bytes = self
                .before
                .len()
                .saturating_mul(std::mem::size_of::<u32>());
            self.before_lease = Some(reserve_preview_memory(bytes, unreserved_resident)?);
        }
        if self.after_lease.is_none() {
            if let Some(ref after) = self.after {
                if !after.is_empty() {
                    let bytes = after.len().saturating_mul(std::mem::size_of::<u32>());
                    self.after_lease = Some(reserve_preview_memory(bytes, unreserved_resident)?);
                }
            }
        }
        Ok(())
    }
}

/// Byte-accounted, runtime-configurable preview frame cache.
///
/// In Standard and Performance modes, evicts oldest entries to respect both
/// `preview_viewport.cache_max_frames` (`0` = byte-budget only) and
/// `preview_viewport.cache_max_bytes` (`0` = automatic R16 headroom).
/// In R16 YOLO mode, both software frame-count and byte caps are lifted.
#[derive(Debug, Default)]
pub struct PreviewFrameCache {
    entries: Vec<CachedPreviewFrame>,
    retained_bytes: usize,
}

impl PreviewFrameCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.retained_bytes = 0;
    }

    /// Total heap pixel bytes currently retained across all cached frames.
    pub fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    /// Total bytes across all cached frames currently covered by live RAII R16 leases.
    pub fn leased_bytes(&self) -> usize {
        self.entries
            .iter()
            .fold(0usize, |sum, entry| sum.saturating_add(entry.leased_bytes()))
    }

    /// Total bytes across all cached frames not covered by a live RAII R16 lease.
    pub fn unreserved_bytes(&self) -> usize {
        self.entries.iter().fold(0usize, |sum, entry| {
            sum.saturating_add(entry.unreserved_bytes())
        })
    }

    pub fn entries(&self) -> &[CachedPreviewFrame] {
        &self.entries
    }

    /// Evict the oldest retained frame, updating retained byte accounting.
    pub fn pop_oldest(&mut self) -> Option<CachedPreviewFrame> {
        if self.entries.is_empty() {
            return None;
        }
        let removed = self.entries.remove(0);
        self.retained_bytes = self.retained_bytes.saturating_sub(removed.retained_bytes());
        Some(removed)
    }

    /// Resolve effective `(max_frames, max_bytes)` limits for the active R16 policy
    /// and runtime settings. Returns `(None, None)` in YOLO mode.
    pub fn effective_limits(
        policy: &crate::memory_budget::BudgetPolicy,
        available_headroom_bytes: u64,
        configured_max_frames: usize,
        configured_max_bytes: u64,
    ) -> (Option<usize>, Option<u64>) {
        if policy.mode.is_yolo() {
            return (None, None);
        }
        let max_frames = if configured_max_frames == 0 {
            None
        } else {
            Some(configured_max_frames)
        };
        let r16_cap = if policy.system_ceiling() == crate::memory_budget::UNBOUNDED_CEILING {
            None
        } else {
            Some(available_headroom_bytes)
        };
        let max_bytes = match (configured_max_bytes, r16_cap) {
            (0, r16) => r16,
            (cfg, Some(r16)) => Some(cfg.min(r16)),
            (cfg, None) => Some(cfg),
        };
        (max_frames, max_bytes)
    }

    /// Evict oldest entries until retained count and retained bytes fit within
    /// `(max_frames, max_bytes)` with room for `incoming_bytes` and `incoming_slots`.
    pub fn enforce_limits(
        &mut self,
        max_frames: Option<usize>,
        max_bytes: Option<u64>,
        incoming_bytes: usize,
        incoming_slots: usize,
    ) {
        while !self.entries.is_empty() {
            let over_frames = max_frames.is_some_and(|limit| {
                self.entries.len().saturating_add(incoming_slots) > limit
            });
            let over_bytes = max_bytes.is_some_and(|limit| {
                (self.retained_bytes as u64).saturating_add(incoming_bytes as u64) > limit
            });
            if !over_frames && !over_bytes {
                break;
            }
            self.pop_oldest();
        }
    }

    /// Trim existing entries to satisfy the active policy and runtime limits.
    pub fn enforce_policy(
        &mut self,
        policy: &crate::memory_budget::BudgetPolicy,
        available_headroom_bytes: u64,
        configured_max_frames: usize,
        configured_max_bytes: u64,
    ) {
        let (max_frames, max_bytes) = Self::effective_limits(
            policy,
            available_headroom_bytes,
            configured_max_frames,
            configured_max_bytes,
        );
        self.enforce_limits(max_frames, max_bytes, 0, 0);
    }

    /// Insert a cached preview frame by value without cloning, replacing any
    /// prior entry for the same exact frame index and enforcing byte and frame
    /// limits under `policy`. Returns `Ok(())` when retained in the cache, or
    /// `Err(entry)` if a single frame exceeded the active byte budget.
    pub fn try_push(
        &mut self,
        entry: CachedPreviewFrame,
        policy: &crate::memory_budget::BudgetPolicy,
        available_headroom_bytes: u64,
        configured_max_frames: usize,
        configured_max_bytes: u64,
    ) -> Result<(), CachedPreviewFrame> {
        if let Some(target_idx) = entry.frame_index {
            let mut i = 0;
            while i < self.entries.len() {
                if self.entries[i].frame_index == Some(target_idx) {
                    let removed = self.entries.remove(i);
                    self.retained_bytes =
                        self.retained_bytes.saturating_sub(removed.retained_bytes());
                } else {
                    i += 1;
                }
            }
        }
        let (max_frames, max_bytes) = Self::effective_limits(
            policy,
            available_headroom_bytes,
            configured_max_frames,
            configured_max_bytes,
        );
        let incoming = entry.retained_bytes();
        self.enforce_limits(max_frames, max_bytes, incoming, 1);
        if max_bytes
            .is_some_and(|limit| (self.retained_bytes as u64).saturating_add(incoming as u64) > limit)
        {
            return Err(entry);
        }
        self.retained_bytes = self.retained_bytes.saturating_add(incoming);
        self.entries.push(entry);
        Ok(())
    }

    /// Insert a cached preview frame, replacing any prior entry for the same exact
    /// frame index and enforcing byte and frame limits under `policy`.
    /// Returns `true` if retained in the cache, `false` if a single frame exceeded
    /// the active byte budget.
    pub fn push(
        &mut self,
        entry: CachedPreviewFrame,
        policy: &crate::memory_budget::BudgetPolicy,
        available_headroom_bytes: u64,
        configured_max_frames: usize,
        configured_max_bytes: u64,
    ) -> bool {
        self.try_push(
            entry,
            policy,
            available_headroom_bytes,
            configured_max_frames,
            configured_max_bytes,
        )
        .is_ok()
    }

    /// Find an exact cached frame matching both `frame_index` and `checkerboard`.
    pub fn find_exact(&self, frame_index: u64, checkerboard: bool) -> Option<&CachedPreviewFrame> {
        self.entries
            .iter()
            .rev()
            .find(|e| e.frame_index == Some(frame_index) && e.checkerboard == checkerboard)
    }

    /// Select the best frame to display for `(target_frame, target_ms)`:
    /// prefers an exact `frame_index` match (matching `checkerboard` first),
    /// falling back to nearest timestamp for unindexed live stream frames.
    pub fn select_for_display(
        &self,
        target_frame: u64,
        target_ms: i64,
        checkerboard: Option<bool>,
    ) -> Option<&CachedPreviewFrame> {
        if let Some(cb) = checkerboard {
            if let Some(exact) = self.find_exact(target_frame, cb) {
                return Some(exact);
            }
        }
        if let Some(exact) = self
            .entries
            .iter()
            .rev()
            .find(|e| e.frame_index == Some(target_frame))
        {
            return Some(exact);
        }
        self.entries
            .iter()
            .min_by_key(|e| (e.ms - target_ms).abs())
    }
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
    /// Whether a rendered preview composites transparent and uncovered pixels over a checkerboard.
    checkerboard: bool,
    /// Default scaling filter (`lanczos`, `bicubic`, `bilinear`, `nearest`).
    resampler: String,
    /// Default HDR tone mapping policy (`auto`, `bt2390`, `hable`, `reinhard`, `none`).
    tone_map: String,
    /// Default compute accelerator preference (`auto`, `gpu`, `npu`, `simd`, `cpu`).
    accelerator: String,
    /// Maximum cached preview frames in Standard/Performance (`0` = byte-budget only).
    cache_max_frames: i64,
    /// Maximum retained bytes for the preview frame cache (`0` = automatic R16 budget).
    cache_max_bytes: i64,
    /// Streaming decode I/O chunk size in bytes in Standard/Performance (`0` = automatic headroom; lifted in YOLO).
    decode_chunk_bytes: i64,
}

/// The framing modes the viewport offers.
const FIT_MODES: [&str; 4] = ["fit", "fill", "actual", "aspect"];

/// The resampling filters the viewport offers.
const RESAMPLERS: [&str; 4] = ["lanczos", "bicubic", "bilinear", "nearest"];

/// The compare presentations.
const COMPARE_MODES: [&str; 5] = ["split", "wipe", "side_by_side", "difference", "overlay"];

/// How compare handles inputs with different dimensions.
const COMPARE_ALIGNS: [&str; 5] = ["strict", "match_a", "match_b", "fit", "fill"];

/// Tone mapping modes for HDR-to-SDR / display conversion.
const TONE_MAP_MODES: [&str; 5] = ["auto", "bt2390", "hable", "reinhard", "none"];

/// Target display colour spaces.
const TARGET_COLOR_SPACES: [&str; 5] = ["source", "bt709", "srgb", "bt2020", "display_p3"];

/// Output bit depth choices.
const OUTPUT_BIT_DEPTHS: [&str; 3] = ["auto", "8", "16"];

/// Accelerator selection choices.
const ACCELERATORS: [&str; 5] = ["auto", "gpu", "npu", "simd", "cpu"];

/// Request fields used by each action, shared with the Operations panel.
pub fn accepts_field(action: &str, key: &str) -> bool {
    match key {
        "action"
        | "default_fit_mode"
        | "show_safe_guides"
        | "split_compare_ratio"
        | "zoom_step_percent"
        | "checkerboard_alpha"
        | "resampler"
        | "tone_map"
        | "target_color_space"
        | "display_peak_nits"
        | "output_bit_depth"
        | "accelerator"
        | "cache_max_frames"
        | "cache_max_bytes"
        | "decode_chunk_bytes"
        | "include_scopes" => true,
        "source" | "width" | "height" | "frame" | "time_ms" | "timecode" => {
            matches!(action, "inspect" | "transform" | "guides" | "scopes")
        }
        "fit" | "zoom" | "zoom_steps" | "pan_x" | "pan_y" => {
            matches!(action, "inspect" | "transform")
        }
        "source_a"
        | "source_b"
        | "compare_mode"
        | "compare_align"
        | "split_ratio"
        | "frame_a"
        | "frame_b"
        | "time_a_ms"
        | "time_b_ms"
        | "timecode_a"
        | "timecode_b" => action == "compare",
        "output" => matches!(action, "transform" | "compare"),
        _ => false,
    }
}

/// Validate a preview viewport request's action, field names, and parameter
/// domains without executing any media I/O.
pub fn validate_request_fields(input: &Value) -> Result<(), String> {
    let action = field_text(input, "action", "inspect")?;
    let action = action.trim();
    if !matches!(action, "inspect" | "transform" | "compare" | "guides" | "scopes") {
        return Err(format!(
            "Unknown preview viewport action {action:?}: expected inspect, transform, compare, guides or scopes"
        ));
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
    validate_parameters(input).map(|_| ())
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
        resampler: field_text(input, "resampler", "lanczos")?,
        tone_map: field_text(input, "tone_map", "auto")?,
        accelerator: field_text(input, "accelerator", "auto")?,
        cache_max_frames: field_int(input, "cache_max_frames", DEFAULT_PREVIEW_CACHE_MAX_FRAMES as i64)?,
        cache_max_bytes: field_int(input, "cache_max_bytes", 0)?,
        decode_chunk_bytes: field_int(
            input,
            "decode_chunk_bytes",
            DEFAULT_PREVIEW_DECODE_CHUNK_BYTES as i64,
        )?,
    };
    for key in ["fit", "default_fit_mode"] {
        let fit = field_text(input, key, "fit")?;
        if !FIT_MODES.contains(&fit.as_str()) {
            return Err(format!("Unknown framing {fit:?} for {key}"));
        }
    }
    if !RESAMPLERS.contains(&settings.resampler.as_str()) {
        return Err(format!("Unknown resampler {:?}", settings.resampler));
    }
    let mode = field_text(input, "compare_mode", "split")?;
    if !COMPARE_MODES.contains(&mode.as_str()) {
        return Err(format!("Unknown compare mode {mode:?}"));
    }
    let align = field_text(input, "compare_align", "strict")?;
    if !COMPARE_ALIGNS.contains(&align.as_str()) {
        return Err(format!("Unknown compare_align {align:?}"));
    }
    if !TONE_MAP_MODES.contains(&settings.tone_map.as_str()) {
        return Err(format!("Unknown tone_map {:?}", settings.tone_map));
    }
    let target_cs = field_text(input, "target_color_space", "source")?;
    if !TARGET_COLOR_SPACES.contains(&target_cs.as_str()) {
        return Err(format!("Unknown target_color_space {target_cs:?}"));
    }
    let depth = field_text_or_uint(input, "output_bit_depth", "auto")?;
    if !OUTPUT_BIT_DEPTHS.contains(&depth.as_str()) {
        return Err(format!("Unknown output_bit_depth {depth:?}"));
    }
    if !ACCELERATORS.contains(&settings.accelerator.as_str()) {
        return Err(format!("Unknown accelerator {:?}", settings.accelerator));
    }
    let display_peak = field_float(input, "display_peak_nits", 100.0)?;
    if !display_peak.is_finite() || display_peak < 10.0 || display_peak > 10_000.0 {
        return Err("The display_peak_nits must be between 10 and 10000".into());
    }
    field_bool(input, "include_scopes", false)?;
    for key in ["split_ratio", "split_compare_ratio"] {
        if !(0.0..=1.0).contains(&field_float(input, key, 0.5)?) {
            return Err(format!("The {key} must be a fraction from 0 to 1"));
        }
    }
    if settings.zoom_step <= 0 {
        return Err("The zoom_step_percent must be positive".into());
    }
    if settings.cache_max_frames < 0 {
        return Err("The cache_max_frames must not be negative".into());
    }
    if settings.cache_max_bytes < 0 {
        return Err("The cache_max_bytes must not be negative".into());
    }
    validate_decode_chunk_bytes(settings.decode_chunk_bytes)?;
    let zoom = field_float(input, "zoom", 100.0)?;
    if !zoom.is_finite() || zoom <= 0.0 {
        return Err("The zoom must be finite and positive".into());
    }
    for key in ["pan_x", "pan_y", "zoom_steps"] {
        field_int(input, key, 0)?;
    }
    for key in ["frame", "time_ms", "frame_a", "frame_b", "time_a_ms", "time_b_ms"] {
        if input.get(key).is_some() {
            field_u64(input, key)?;
        }
    }
    for key in ["timecode", "timecode_a", "timecode_b"] {
        if let Some(tc) = input.get(key) {
            let s = tc
                .as_str()
                .ok_or_else(|| format!("The {key} must be a string, got {tc}"))?;
            if !s.trim().is_empty() {
                validate_smpte_timecode_syntax(s)?;
            }
        }
    }
    Ok(settings)
}

/// The checkerboard cell size in pixels and the two grey levels it alternates between.
const CHECKERBOARD_CELL: u32 = 8;
const CHECKERBOARD_DARK: u8 = 64;
const CHECKERBOARD_LIGHT: u8 = 128;

/// The guide overlay colours: title safe yellow, action safe white (16-bit full scale).
const TITLE_SAFE_COLOR16: [u16; 3] = [65_535, 65_535, 0];
const ACTION_SAFE_COLOR16: [u16; 3] = [65_535, 65_535, 65_535];

/// Measured compute execution receipt for R4/R16/R20 transparency.
#[derive(Clone, Debug)]
struct ExecutionReceipt {
    requested: String,
    selected: String,
    device_name: String,
    device_class: String,
    cpu_isa: Vec<&'static str>,
    workers: usize,
    unified_memory: bool,
    resident_bytes: u64,
    transfer_bytes: u64,
    memory_mode: String,
    precision: String,
    elapsed_us: Option<u64>,
    decode_chunk_bytes: Option<usize>,
    fallback: Option<(String, String)>,
    discovered: Vec<Value>,
}

impl ExecutionReceipt {
    fn to_json(&self) -> Value {
        let mut obj = json!({
            "requested": self.requested,
            "selected": self.selected,
            "device_name": self.device_name,
            "device_class": self.device_class,
            "cpu_isa": self.cpu_isa,
            "workers": self.workers,
            "unified_memory": self.unified_memory,
            "resident_bytes": self.resident_bytes,
            "transfer_bytes": self.transfer_bytes,
            "memory_mode": self.memory_mode,
            "precision": self.precision,
            "fallback": self.fallback.as_ref().map(|(from, reason)| json!({
                "from": from,
                "reason": reason,
            })),
            "discovered_accelerators": self.discovered,
        });
        if let Some(us) = self.elapsed_us {
            obj["elapsed_us"] = json!(us);
        }
        if let Some(chunk) = self.decode_chunk_bytes {
            obj["decode_chunk_bytes"] = json!(chunk);
        }
        obj
    }
}

fn discover_accelerators_snapshot() -> (Vec<disc_os_ffi::accel::Accelerator>, Vec<Value>) {
    static CACHED: OnceLock<Vec<disc_os_ffi::accel::Accelerator>> = OnceLock::new();
    let accels = CACHED.get_or_init(|| {
        let mut found = disc_os_ffi::accel::accelerators();
        if found.is_empty() {
            let unified = cfg!(target_arch = "aarch64");
            for dev in disc_os_ffi::accel::probe() {
                found.push(disc_os_ffi::accel::Accelerator {
                    compute: dev.kind == disc_os_ffi::accel::Kind::Gpu,
                    device: dev,
                    dispatch_identity: None,
                    vendor_id: 0,
                    device_id: 0,
                    device_bytes: 0,
                    available_bytes: 0,
                    headroom_bytes: None,
                    backing: if unified {
                        disc_os_ffi::accel::MemoryBacking::System
                    } else {
                        disc_os_ffi::accel::MemoryBacking::Unknown
                    },
                    shared_bytes: 0,
                    vector_bytes: 0,
                    workgroup: (0, 0, 0),
                    unified,
                    preference: disc_os_ffi::accel::ComputePreference::Unspecified,
                    ml: None,
                });
            }
            if !found.iter().any(|a| a.device.kind == disc_os_ffi::accel::Kind::Gpu) {
                let report = disc_os_ffi::compute::probe_gpu_only();
                for d in report.devices {
                    let kind = if d.backend == "npu" {
                        disc_os_ffi::accel::Kind::Npu
                    } else if d.backend == "gpu" {
                        disc_os_ffi::accel::Kind::Gpu
                    } else {
                        continue;
                    };
                    if found.iter().any(|existing| existing.device.name == d.name) {
                        continue;
                    }
                    let device_bytes = d.dedicated_bytes.unwrap_or(0);
                    let is_unified = unified || device_bytes == 0;
                    let dispatch_identity = (!d.id.is_empty()).then(|| d.id.clone());
                    found.push(disc_os_ffi::accel::Accelerator {
                        compute: kind == disc_os_ffi::accel::Kind::Gpu,
                        device: disc_os_ffi::accel::Device {
                            kind,
                            name: d.name,
                            path: d.id,
                        },
                        dispatch_identity,
                        vendor_id: 0,
                        device_id: 0,
                        device_bytes,
                        available_bytes: 0,
                        headroom_bytes: None,
                        backing: if is_unified {
                            disc_os_ffi::accel::MemoryBacking::System
                        } else {
                            disc_os_ffi::accel::MemoryBacking::Device
                        },
                        shared_bytes: d.shared_bytes.unwrap_or(0),
                        vector_bytes: 0,
                        workgroup: (0, 0, 0),
                        unified: is_unified,
                        preference: disc_os_ffi::accel::ComputePreference::HighPerformance,
                        ml: None,
                    });
                }
            }
        }
        found.sort_by(|a, b| {
            (a.device.kind.label(), &a.device.name, &a.device.path)
                .cmp(&(b.device.kind.label(), &b.device.name, &b.device.path))
        });
        found
    });
    let json_list = accels
        .iter()
        .map(|a| {
            json!({
                "kind": a.device.kind.label().to_ascii_lowercase(),
                "name": a.device.name,
                "path": a.device.path,
                "unified": a.unified,
                "compute": a.compute,
                "device_bytes": a.device_bytes,
                "shared_bytes": a.shared_bytes,
                "ml_engines": a.ml.as_ref().map(|m| m.engines.len()).unwrap_or(0),
            })
        })
        .collect();
    (accels.clone(), json_list)
}

fn memory_mode_label() -> String {
    let status = crate::memory_budget::shared_status();
    if status.mode.is_yolo() {
        "yolo".to_owned()
    } else if status.mode == crate::memory_budget::ResourceMode::Performance {
        "performance".to_owned()
    } else {
        "standard".to_owned()
    }
}

fn make_cpu_receipt(
    requested: &str,
    workers: usize,
    resident_bytes: u64,
    elapsed_us: Option<u64>,
    fallback: Option<(String, String)>,
    accels: &[disc_os_ffi::accel::Accelerator],
    discovered: Vec<Value>,
) -> ExecutionReceipt {
    let allow_simd = requested != "cpu";
    let selected = active_vector_backend(allow_simd);
    let device_class = if selected == "cpu_scalar" {
        "cpu"
    } else {
        "cpu_vector"
    };
    let unified = cfg!(target_arch = "aarch64") || accels.iter().any(|a| a.unified);
    ExecutionReceipt {
        requested: requested.to_owned(),
        selected: selected.to_owned(),
        device_name: format!("Host CPU ({workers} threads, {selected})"),
        device_class: device_class.to_owned(),
        cpu_isa: detected_cpu_isa(),
        workers,
        unified_memory: unified,
        resident_bytes,
        transfer_bytes: 0,
        memory_mode: memory_mode_label(),
        precision: "rgba16_f64".to_owned(),
        elapsed_us,
        decode_chunk_bytes: None,
        fallback,
        discovered,
    }
}

/// Compute the framing one transform applies: where the picture lands inside
/// the viewport and which picture pixels the viewport exposes.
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

/// Split any mutable row-major slice into disjoint row bands on the shared CPU pool.
fn row_bands_generic<E: Send, T: Send>(
    slice: &mut [E],
    stride: usize,
    work: impl Fn(usize, &mut [E]) -> T + Sync,
) -> (Vec<T>, usize) {
    use std::sync::Mutex;
    if stride == 0 || slice.is_empty() {
        return (Vec::new(), 1);
    }
    let rows = slice.len() / stride;
    let count = crate::media_pipeline::compute::pool_workers().min(rows).max(1);
    if count == 1 {
        return (vec![work(0, slice)], 1);
    }
    let height = rows.div_ceil(count);
    let bands: Vec<_> = slice
        .chunks_mut(height * stride)
        .map(|pixels| Mutex::new((pixels, None)))
        .collect();
    let workers = bands.len();
    crate::media_pipeline::compute::parallel_for(workers, |i| {
        let mut band = bands[i].lock().unwrap();
        band.1 = Some(work(i * height, band.0));
    });
    let out = bands
        .into_iter()
        .map(|band| band.into_inner().unwrap().1.unwrap())
        .collect();
    (out, workers)
}

/// Apply HDR tone mapping and/or colour space conversion via [`crate::hdr_color`]
/// across the multicore CPU pool while preserving exact 16-bit alpha.
/// Returns `Ok(None)` without cloning when no conversion is required.
fn apply_color_management_if_needed(
    picture: &FrameData,
    tone_map_mode: &str,
    target_color_space: &str,
    display_peak_nits: f64,
) -> Result<Option<FrameData>, String> {
    let should_tone_map = picture.color.hdr && tone_map_mode != "none";
    let should_convert_space = target_color_space != "source"
        && target_color_space != picture.color.space;
    if !should_tone_map && !should_convert_space {
        return Ok(None);
    }
    let mapper = match tone_map_mode {
        "hable" => ToneMapper::Hable,
        "reinhard" => ToneMapper::Reinhard { white_point: 1.0 },
        _ => ToneMapper::Bt2390,
    };
    let source_settings = picture.color.to_picture_settings();
    let (target_space_name, target_transfer_name, target_settings) = match target_color_space {
        "bt2020" => (
            "bt2020",
            if picture.color.transfer == "hlg" { "hlg" } else if picture.color.transfer == "pq" { "pq" } else { "bt709" },
            PictureSettings {
                space: ColourSpace::WideGamut,
                transfer: match picture.color.transfer.as_str() {
                    "pq" => TransferFunction::PerceptualQuantiser,
                    "hlg" => TransferFunction::HybridLogarithmic,
                    _ => TransferFunction::HighDefinition,
                },
                content_peak: display_peak_nits,
                display_peak: display_peak_nits,
                white: if picture.color.hdr { 203.0 } else { 100.0 },
            },
        ),
        "display_p3" => (
            "display_p3",
            "srgb",
            PictureSettings {
                space: ColourSpace::HighDefinition,
                transfer: TransferFunction::HighDefinition,
                content_peak: display_peak_nits,
                display_peak: display_peak_nits,
                white: 100.0,
            },
        ),
        "bt709" => (
            "bt709",
            "bt709",
            PictureSettings {
                space: ColourSpace::HighDefinition,
                transfer: TransferFunction::HighDefinition,
                content_peak: display_peak_nits,
                display_peak: display_peak_nits,
                white: 100.0,
            },
        ),
        _ => (
            "srgb",
            "srgb",
            PictureSettings {
                space: ColourSpace::HighDefinition,
                transfer: TransferFunction::HighDefinition,
                content_peak: display_peak_nits,
                display_peak: display_peak_nits,
                white: 100.0,
            },
        ),
    };

    let src_unreserved = picture.unreserved_resident_bytes();
    let mut out_rgba16 = reserve_u16_buffer(picture.rgba16.len(), src_unreserved)?;
    let stride = (picture.width as usize) * 4;
    let src_ref = &picture.rgba16;
    let (results, _) = row_bands_generic(&mut out_rgba16, stride, |start_row, band| {
        let rows = band.len() / stride;
        let mut f32_buf = vec![0.0f32; (picture.width as usize) * 3];
        for r in 0..rows {
            let src_row = &src_ref[(start_row + r) * stride..(start_row + r + 1) * stride];
            let dst_row = &mut band[r * stride..(r + 1) * stride];
            for (col, px) in src_row.chunks_exact(4).enumerate() {
                f32_buf[col * 3] = f32::from(px[0]) / 65_535.0;
                f32_buf[col * 3 + 1] = f32::from(px[1]) / 65_535.0;
                f32_buf[col * 3 + 2] = f32::from(px[2]) / 65_535.0;
            }
            let mapped = crate::hdr_color::convert_picture(
                &f32_buf,
                source_settings,
                target_settings,
                mapper,
            )?;
            for col in 0..picture.width as usize {
                let d = col * 4;
                dst_row[d] = (mapped[col * 3].clamp(0.0, 1.0) * 65_535.0).round() as u16;
                dst_row[d + 1] = (mapped[col * 3 + 1].clamp(0.0, 1.0) * 65_535.0).round() as u16;
                dst_row[d + 2] = (mapped[col * 3 + 2].clamp(0.0, 1.0) * 65_535.0).round() as u16;
                dst_row[d + 3] = src_row[d + 3];
            }
        }
        Ok::<(), String>(())
    });
    for res in results {
        res?;
    }

    let mut color = picture.color.clone();
    color.tone_mapped = true;
    color.tone_map = match mapper {
        ToneMapper::Bt2390 => "bt2390",
        ToneMapper::Hable => "hable",
        ToneMapper::Reinhard { .. } => "reinhard",
    }
    .to_owned();
    color.display_peak_nits = display_peak_nits;
    color.target_space = target_space_name.to_owned();
    color.target_transfer = target_transfer_name.to_owned();
    FrameData::from_leased_rgba16(
        picture.width,
        picture.height,
        out_rgba16,
        picture.bit_depth,
        picture.has_alpha,
        color,
        picture.media.clone(),
        src_unreserved,
    )
    .map(Some)
}

/// Apply HDR tone mapping and/or colour space conversion by taking ownership of
/// `picture`, avoiding any clone when no conversion is required.
fn apply_color_management_owned(
    picture: FrameData,
    tone_map_mode: &str,
    target_color_space: &str,
    display_peak_nits: f64,
) -> Result<FrameData, String> {
    match apply_color_management_if_needed(
        &picture,
        tone_map_mode,
        target_color_space,
        display_peak_nits,
    )? {
        Some(mut converted) => {
            converted.decode.workers = converted.decode.workers.max(picture.decode.workers);
            converted.decode.peak_bytes = converted.decode.peak_bytes.max(picture.decode.peak_bytes);
            if converted.decode.chunk_bytes.is_none() {
                converted.decode.chunk_bytes = picture.decode.chunk_bytes;
            }
            Ok(converted)
        }
        None => Ok(picture),
    }
}

/// Filter weight kernel for high-precision resampling.
fn filter_weight(resampler: &str, x: f32) -> f32 {
    let ax = x.abs();
    match resampler {
        "nearest" => if ax <= 0.5 { 1.0 } else { 0.0 },
        "bilinear" => (1.0 - ax).max(0.0),
        "bicubic" => {
            if ax < 1.0 {
                let x2 = ax * ax;
                1.5 * x2 * ax - 2.5 * x2 + 1.0
            } else if ax < 2.0 {
                let x2 = ax * ax;
                -0.5 * x2 * ax + 2.5 * x2 - 4.0 * ax + 2.0
            } else {
                0.0
            }
        }
        _ => {
            // Lanczos-3
            if ax < 3.0 {
                let pi = std::f32::consts::PI;
                let s1 = if ax < 1e-4 { 1.0 } else { (pi * ax).sin() / (pi * ax) };
                let t = ax / 3.0;
                let s2 = if t < 1e-4 { 1.0 } else { (pi * t).sin() / (pi * t) };
                s1 * s2
            } else {
                0.0
            }
        }
    }
}

fn filter_radius(resampler: &str) -> usize {
    match resampler {
        "nearest" => 0,
        "bilinear" => 1,
        "bicubic" => 2,
        _ => 3,
    }
}

struct TapPlan {
    count: usize,
    indices: Vec<u32>,
    weights: Vec<f32>,
}

fn build_tap_plan(resampler: &str, src_len: usize, dst_len: usize) -> TapPlan {
    let max_i = src_len.saturating_sub(1);
    let scale = src_len as f32 / dst_len.max(1) as f32;
    let base_radius = filter_radius(resampler);
    if base_radius == 0 {
        let mut indices = Vec::with_capacity(dst_len);
        let weights = vec![1.0f32; dst_len];
        for d in 0..dst_len {
            let sx = ((d as u64) * (src_len as u64) / (dst_len.max(1) as u64))
                .min(max_i as u64) as u32;
            indices.push(sx);
        }
        return TapPlan {
            count: 1,
            indices,
            weights,
        };
    }
    // Expand kernel support cleanly when downscaling to prevent aliasing.
    let support_scale = scale.max(1.0);
    let radius = ((base_radius as f32) * support_scale).ceil() as usize;
    let radius = radius.min(12);
    let count = radius * 2 + 1;
    let mut indices = vec![0u32; dst_len * count];
    let mut weights = vec![0.0f32; dst_len * count];
    let mut row_w = vec![0.0f32; count];

    for d in 0..dst_len {
        let center = (d as f32 + 0.5) * scale - 0.5;
        let base = center.floor() as isize;
        let mut sum = 0.0f32;
        for (slot, offset) in (-(radius as isize)..=(radius as isize)).enumerate() {
            let sample = base + offset;
            let dist = (sample as f32 - center) / support_scale;
            let w = filter_weight(resampler, dist);
            indices[d * count + slot] = sample.clamp(0, max_i as isize) as u32;
            row_w[slot] = w;
            sum += w;
        }
        if sum.abs() > 1e-6 {
            for w in &mut row_w {
                *w /= sum;
            }
        } else {
            let nearest = center.round().clamp(0.0, max_i as f32) as u32;
            for slot in 0..count {
                indices[d * count + slot] = nearest;
                row_w[slot] = 0.0;
            }
            row_w[0] = 1.0;
        }
        weights[d * count..(d + 1) * count].copy_from_slice(&row_w);
    }
    TapPlan {
        count,
        indices,
        weights,
    }
}

/// Resample one full RGBA16 picture to `dst_w x dst_h` using hardware GPU/NPU
/// dispatch when eligible, or runtime-dispatched multicore SIMD/CPU kernels with
/// premultiplied alpha so transparent edges never pick up dark halos.
fn resample_rgba16(
    picture: &FrameData,
    dst_w: u32,
    dst_h: u32,
    resampler: &str,
    requested_accel: &str,
    unreserved_resident: usize,
) -> Result<(LeasedU16, ExecutionReceipt), String> {
    let started = Instant::now();
    let (accels, discovered) = discover_accelerators_snapshot();
    let sw = picture.width as usize;
    let sh = picture.height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let reported_pic_bytes = picture.retained_bytes();

    // 1:1 identity fast path: exact copy preserves every bit without ringing.
    if sw == dw && sh == dh {
        let mut out = reserve_u16_buffer(picture.rgba16.len(), unreserved_resident)?;
        out.copy_from_slice(&picture.rgba16);
        let bytes = (out.len() * std::mem::size_of::<u16>()) as u64;
        let id_fallback = if matches!(requested_accel, "gpu" | "npu") {
            Some((
                requested_accel.to_owned(),
                "Identity 1:1 frame copy executes zero-copy on CPU without device transfer"
                    .to_owned(),
            ))
        } else {
            None
        };
        let receipt = make_cpu_receipt(
            requested_accel,
            1,
            bytes + reported_pic_bytes as u64,
            Some(started.elapsed().as_micros() as u64),
            id_fallback,
            &accels,
            discovered,
        );
        return Ok((out, receipt));
    }

    // Check eligibility for real OS GPU/NPU hardware tile dispatch (`disc_os_ffi::compute::dispatch`).
    // Exact integer upscales (2x/3x/4x) run directly on GPU/NPU; fractional upscales (`dw > sw && dh > sh`)
    // use a hardware upscale stage (2x or 4x) followed by exact separable SIMD refinement.
    let int_scale = if dw % sw == 0 && dh % sh == 0 && dw / sw == dh / sh {
        let s = dw / sw;
        if (2..=4).contains(&s) { Some(s) } else { None }
    } else {
        None
    };
    let hw_stage_scale = if let Some(s) = int_scale {
        Some((s, false))
    } else if dw > sw && dh > sh {
        let stage = if dw > sw * 2 || dh > sh * 2 { 4 } else { 2 };
        Some((stage, true))
    } else {
        None
    };

    let mut fallback: Option<(String, String)> = None;
    let wants_hw = matches!(requested_accel, "auto" | "gpu" | "npu");
    if resampler == "nearest" {
        if matches!(requested_accel, "gpu" | "npu") {
            fallback = Some((
                requested_accel.to_owned(),
                "Nearest-neighbor pixel-exact scaling executes on runtime-dispatched CPU SIMD"
                    .to_owned(),
            ));
        }
    } else if let Some((scale, is_hybrid_fractional)) = hw_stage_scale {
        // On `auto`, run hardware directly for exact integer upscales (2x..=4x) or explicit >=1.5x fractional upscales.
        let use_hw_for_request = matches!(requested_accel, "gpu" | "npu")
            || (requested_accel == "auto"
                && (!is_hybrid_fractional || (dw * 2 >= sw * 3 && dh * 2 >= sh * 3)));
        if wants_hw && use_hw_for_request {
            let mut accels_live = accels.clone();
            let mut discovered_live = discovered.clone();
            if requested_accel == "npu"
                && !accels_live
                    .iter()
                    .any(|a| a.device.kind == disc_os_ffi::accel::Kind::Npu)
            {
                let full_probe = disc_os_ffi::compute::probe();
                for d in full_probe.devices {
                    if d.backend == "npu" {
                        let device_bytes = d.dedicated_bytes.unwrap_or(0);
                        let is_unified = cfg!(target_arch = "aarch64") || device_bytes == 0;
                        let accel = disc_os_ffi::accel::Accelerator {
                            compute: true,
                            device: disc_os_ffi::accel::Device {
                                kind: disc_os_ffi::accel::Kind::Npu,
                                name: d.name.clone(),
                                path: d.id.clone(),
                            },
                            dispatch_identity: (!d.id.is_empty()).then(|| d.id.clone()),
                            vendor_id: 0,
                            device_id: 0,
                            device_bytes,
                            available_bytes: 0,
                            headroom_bytes: None,
                            backing: if is_unified {
                                disc_os_ffi::accel::MemoryBacking::System
                            } else {
                                disc_os_ffi::accel::MemoryBacking::Device
                            },
                            shared_bytes: d.shared_bytes.unwrap_or(0),
                            vector_bytes: 0,
                            workgroup: (0, 0, 0),
                            unified: is_unified,
                            preference: disc_os_ffi::accel::ComputePreference::HighPerformance,
                            ml: None,
                        };
                        discovered_live.push(json!({
                            "kind": "npu",
                            "name": accel.device.name,
                            "path": accel.device.path,
                            "unified": accel.unified,
                            "compute": true,
                            "device_bytes": accel.device_bytes,
                            "shared_bytes": accel.shared_bytes,
                            "ml_engines": 1,
                        }));
                        accels_live.push(accel);
                    }
                }
            }
            let gpu_dev = accels_live
                .iter()
                .find(|a| a.device.kind == disc_os_ffi::accel::Kind::Gpu && a.compute);
            let npu_dev = accels_live
                .iter()
                .find(|a| a.device.kind == disc_os_ffi::accel::Kind::Npu);
            let chosen = match requested_accel {
                "npu" => npu_dev.map(|d| (true, d)),
                "gpu" => gpu_dev.map(|d| (false, d)),
                _ => gpu_dev.map(|d| (false, d)).or_else(|| npu_dev.map(|d| (true, d))),
            };
            if let Some((use_npu, device)) = chosen {
                let stage_w = sw * scale;
                let stage_h = sh * scale;
                let plane_pixels = sw * sh;
                let stage_pixels = stage_w * stage_h;
                let hw_working_bytes = (plane_pixels * 4 + stage_pixels * 4) * 4;
                let hw_resident = hw_working_bytes + reported_pic_bytes;
                if let Ok(_hw_lease) =
                    reserve_preview_memory(hw_working_bytes, unreserved_resident)
                {
                    let channels = if picture.has_alpha { 4 } else { 3 };
                    let mut planes_out: Vec<Vec<f32>> = Vec::with_capacity(channels);
                    let mut hw_err: Option<String> = None;
                    let _npu_scope = if use_npu {
                        Some(disc_os_ffi::compute::npu_session_scope())
                    } else {
                        None
                    };
                    for ch in 0..channels {
                        let plane: Vec<f32> = picture
                            .rgba16
                            .chunks_exact(4)
                            .map(|px| {
                                let v = f32::from(px[ch]) / 65_535.0;
                                if picture.has_alpha && ch < 3 {
                                    v * (f32::from(px[3]) / 65_535.0)
                                } else {
                                    v
                                }
                            })
                            .collect();
                        match disc_os_ffi::compute::dispatch(use_npu, &plane, sw, sh, scale) {
                            Ok(up)
                                if up.len() == stage_pixels && up.iter().all(|v| v.is_finite()) =>
                            {
                                planes_out.push(up);
                            }
                            Ok(_) => {
                                hw_err =
                                    Some("Accelerator returned malformed or non-finite tile".into());
                                break;
                            }
                            Err(err) => {
                                hw_err = Some(err);
                                break;
                            }
                        }
                    }
                    if hw_err.is_none() && planes_out.len() == channels {
                        let mut stage_out =
                            reserve_u16_buffer(stage_pixels * 4, unreserved_resident)?;
                        for i in 0..stage_pixels {
                            let a_f = if picture.has_alpha {
                                planes_out[3][i].clamp(0.0, 1.0)
                            } else {
                                1.0
                            };
                            let (r_f, g_f, b_f) = if picture.has_alpha && a_f > 1e-6 {
                                (
                                    (planes_out[0][i] / a_f).clamp(0.0, 1.0),
                                    (planes_out[1][i] / a_f).clamp(0.0, 1.0),
                                    (planes_out[2][i] / a_f).clamp(0.0, 1.0),
                                )
                            } else if picture.has_alpha {
                                (0.0, 0.0, 0.0)
                            } else {
                                (
                                    planes_out[0][i].clamp(0.0, 1.0),
                                    planes_out[1][i].clamp(0.0, 1.0),
                                    planes_out[2][i].clamp(0.0, 1.0),
                                )
                            };
                            let base = i * 4;
                            stage_out[base] = (r_f * 65_535.0).round() as u16;
                            stage_out[base + 1] = (g_f * 65_535.0).round() as u16;
                            stage_out[base + 2] = (b_f * 65_535.0).round() as u16;
                            stage_out[base + 3] = (a_f * 65_535.0).round() as u16;
                        }
                        drop(planes_out);
                        drop(_hw_lease);
                        let (final_out, selected_tag, extra_resident) = if !is_hybrid_fractional {
                            (
                                stage_out,
                                if use_npu { "npu_htp" } else { "gpu_directml" },
                                0usize,
                            )
                        } else {
                            let mid_frame = FrameData::from_leased_rgba16(
                                stage_w as u32,
                                stage_h as u32,
                                stage_out,
                                picture.bit_depth,
                                picture.has_alpha,
                                picture.color.clone(),
                                picture.media.clone(),
                                unreserved_resident,
                            )?;
                            let (refined, _) = resample_rgba16_cpu(
                                &mid_frame,
                                dst_w,
                                dst_h,
                                resampler,
                                true,
                                unreserved_resident,
                            )?;
                            let r_len = refined.len() * 2;
                            (
                                refined,
                                if use_npu {
                                    "npu_htp_hybrid"
                                } else {
                                    "gpu_directml_hybrid"
                                },
                                r_len,
                            )
                        };
                        let transfer = if device.unified {
                            0
                        } else {
                            ((plane_pixels + stage_pixels) * channels * 4) as u64
                        };
                        let receipt = ExecutionReceipt {
                            requested: requested_accel.to_owned(),
                            selected: selected_tag.to_owned(),
                            device_name: device.device.name.clone(),
                            device_class: device.device.kind.label().to_ascii_lowercase(),
                            cpu_isa: detected_cpu_isa(),
                            workers: 1,
                            unified_memory: device.unified,
                            resident_bytes: (hw_resident + extra_resident) as u64,
                            transfer_bytes: transfer,
                            memory_mode: memory_mode_label(),
                            precision: "rgba16_f32_hw".to_owned(),
                            elapsed_us: Some(started.elapsed().as_micros() as u64),
                            decode_chunk_bytes: None,
                            fallback: None,
                            discovered: discovered_live,
                        };
                        return Ok((final_out, receipt));
                    } else if let Some(reason) = hw_err {
                        fallback = Some((
                            if use_npu { "npu" } else { "gpu" }.to_owned(),
                            reason,
                        ));
                    }
                } else {
                    fallback = Some((
                        if use_npu { "npu" } else { "gpu" }.to_owned(),
                        "Hardware float working set exceeds active memory budget".to_owned(),
                    ));
                }
            } else if matches!(requested_accel, "gpu" | "npu") {
                fallback = Some((
                    requested_accel.to_owned(),
                    format!("No compatible {requested_accel} compute adapter discovered"),
                ));
            }
        }
    } else if matches!(requested_accel, "gpu" | "npu") {
        fallback = Some((
            requested_accel.to_owned(),
            "Downscaling uses exact anti-aliased premultiplied-alpha multicore SIMD resampler"
                .to_owned(),
        ));
    }

    // Runtime-dispatched multicore SIMD/CPU separable premultiplied-alpha resampling.
    let allow_simd = requested_accel != "cpu";
    let (out_rgba16, (workers, extra_bytes)) =
        resample_rgba16_cpu(picture, dst_w, dst_h, resampler, allow_simd, unreserved_resident)?;
    let total_resident = (reported_pic_bytes + extra_bytes) as u64;
    let receipt = make_cpu_receipt(
        requested_accel,
        workers,
        total_resident,
        Some(started.elapsed().as_micros() as u64),
        fallback,
        &accels,
        discovered,
    );
    Ok((out_rgba16, receipt))
}

fn resample_rgba16_cpu(
    picture: &FrameData,
    dst_w: u32,
    dst_h: u32,
    resampler: &str,
    allow_simd: bool,
    unreserved_resident: usize,
) -> Result<(LeasedU16, (usize, usize)), String> {
    let sw = picture.width as usize;
    let sh = picture.height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let h_plan = build_tap_plan(resampler, sw, dw);
    let v_plan = build_tap_plan(resampler, sh, dh);

    // Horizontal pass into `sh x dw` premultiplied RGBA f32 buffer.
    let horiz_samples = sh
        .checked_mul(dw)
        .and_then(|p| p.checked_mul(4))
        .ok_or("Resampler intermediate buffer overflow")?;
    let horiz_bytes = horiz_samples
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or("Resampler intermediate buffer overflow")?;
    let out_samples = dw
        .checked_mul(dh)
        .and_then(|p| p.checked_mul(4))
        .ok_or("Resampler output buffer overflow")?;
    let _horiz_lease = reserve_preview_memory(horiz_bytes, unreserved_resident)?;
    let mut out_rgba16 = reserve_u16_buffer(out_samples, unreserved_resident)?;
    let mut horiz = vec![0.0f32; horiz_samples];
    let src_rgba = &picture.rgba16;
    let has_alpha = picture.has_alpha;

    let (_, h_workers) = row_bands_generic(&mut horiz, dw * 4, |start_row, band| {
        let rows = band.len() / (dw * 4);
        let mut src_f = vec![0.0f32; sw * 4];
        for r in 0..rows {
            let sy = start_row + r;
            let src_row = &src_rgba[sy * sw * 4..(sy + 1) * sw * 4];
            for col in 0..sw {
                let s = col * 4;
                let a = if has_alpha {
                    f32::from(src_row[s + 3]) / 65_535.0
                } else {
                    1.0
                };
                src_f[s] = (f32::from(src_row[s]) / 65_535.0) * a;
                src_f[s + 1] = (f32::from(src_row[s + 1]) / 65_535.0) * a;
                src_f[s + 2] = (f32::from(src_row[s + 2]) / 65_535.0) * a;
                src_f[s + 3] = a;
            }
            let dst_row = &mut band[r * dw * 4..(r + 1) * dw * 4];
            resample_horizontal_rgba_f32(
                &src_f,
                sw,
                dst_row,
                h_plan.count,
                &h_plan.indices,
                &h_plan.weights,
                allow_simd,
            );
        }
    });

    // Vertical pass into final `dh x dw` unpremultiplied RGBA16 buffer.
    let horiz_ref = &horiz;
    let (_, v_workers) = row_bands_generic(&mut out_rgba16, dw * 4, |start_row, band| {
        let rows = band.len() / (dw * 4);
        let mut dst_f = vec![0.0f32; dw * 4];
        let mut row_slices: Vec<&[f32]> = Vec::with_capacity(v_plan.count);
        for r in 0..rows {
            let dy = start_row + r;
            let tap_base = dy * v_plan.count;
            row_slices.clear();
            for t in 0..v_plan.count {
                let sy = (v_plan.indices[tap_base + t] as usize).min(sh - 1);
                row_slices.push(&horiz_ref[sy * dw * 4..(sy + 1) * dw * 4]);
            }
            let weights = &v_plan.weights[tap_base..tap_base + v_plan.count];
            resample_vertical_rgba_f32(&row_slices, weights, &mut dst_f, allow_simd);
            let out_row = &mut band[r * dw * 4..(r + 1) * dw * 4];
            for col in 0..dw {
                let c = col * 4;
                let a = dst_f[c + 3].clamp(0.0, 1.0);
                let (rv, gv, bv) = if has_alpha && a > 1e-6 {
                    (
                        (dst_f[c] / a).clamp(0.0, 1.0),
                        (dst_f[c + 1] / a).clamp(0.0, 1.0),
                        (dst_f[c + 2] / a).clamp(0.0, 1.0),
                    )
                } else if has_alpha {
                    (0.0, 0.0, 0.0)
                } else {
                    (
                        dst_f[c].clamp(0.0, 1.0),
                        dst_f[c + 1].clamp(0.0, 1.0),
                        dst_f[c + 2].clamp(0.0, 1.0),
                    )
                };
                out_row[c] = (rv * 65_535.0).round() as u16;
                out_row[c + 1] = (gv * 65_535.0).round() as u16;
                out_row[c + 2] = (bv * 65_535.0).round() as u16;
                out_row[c + 3] = if has_alpha {
                    (a * 65_535.0).round() as u16
                } else {
                    65_535
                };
            }
        }
    });
    let extra = horiz_bytes + out_rgba16.len() * 2;
    Ok((out_rgba16, (h_workers.max(v_workers), extra)))
}

/// Render a framed viewport at full 16-bit RGBA precision with true Porter-Duff
/// Source-Over alpha compositing over checkerboard (when enabled) or transparent/black matte.
fn render_framed_rgba16(
    area: Size,
    picture: &FrameData,
    framing: &Framing,
    checkerboard: bool,
    resampler: &str,
    requested_accel: &str,
) -> Result<(LeasedU16, ExecutionReceipt), String> {
    let rect = framing.rect;
    let aw = area.width as usize;
    let ah = area.height as usize;
    let out_samples = aw
        .checked_mul(ah)
        .and_then(|p| p.checked_mul(4))
        .ok_or("Viewport size overflow")?;
    let pic_bytes = picture.retained_bytes();
    let pic_unreserved = picture.unreserved_resident_bytes();
    // Resample picture into its framed pixel dimensions first so intermediate
    // resampler buffers are released before allocating the output viewport buffer.
    let (scaled_rgba, mut receipt) = resample_rgba16(
        picture,
        rect.w.max(1) as u32,
        rect.h.max(1) as u32,
        resampler,
        requested_accel,
        pic_unreserved,
    )?;
    let scaled_bytes = scaled_rgba.len().saturating_mul(std::mem::size_of::<u16>());
    let mut out_rgba16 = reserve_u16_buffer(out_samples, pic_unreserved)?;
    let out_bytes = out_rgba16.len().saturating_mul(std::mem::size_of::<u16>());
    receipt.resident_bytes = receipt
        .resident_bytes
        .max(pic_bytes.saturating_add(scaled_bytes).saturating_add(out_bytes) as u64);

    let allow_simd = requested_accel != "cpu";
    let scaled_w = rect.w.max(1) as usize;
    let dark16 = u16::from(CHECKERBOARD_DARK) * 257;
    let light16 = u16::from(CHECKERBOARD_LIGHT) * 257;

    // Composite framed image onto viewport with real 16-bit alpha over checkerboard or matte.
    row_bands_generic(&mut out_rgba16, aw * 4, |start_row, band| {
        let rows = band.len() / (aw * 4);
        let mut src_row_buf = vec![0u16; aw * 4];
        let mut bg_row_buf = vec![0u16; aw * 3];
        for r in 0..rows {
            let y = (start_row + r) as i32;
            let dst_row = &mut band[r * aw * 4..(r + 1) * aw * 4];
            let inside_y = y >= rect.y && y < rect.bottom();
            let sy = if inside_y { (y - rect.y) as usize } else { 0 };

            if checkerboard {
                for x in 0..aw {
                    let parity = (x as u32 / CHECKERBOARD_CELL + y as u32 / CHECKERBOARD_CELL) % 2;
                    let c = if parity == 0 { dark16 } else { light16 };
                    let b = x * 3;
                    bg_row_buf[b] = c;
                    bg_row_buf[b + 1] = c;
                    bg_row_buf[b + 2] = c;
                    let s = x * 4;
                    if inside_y && (x as i32) >= rect.x && (x as i32) < rect.right() {
                        let sx = (x as i32 - rect.x) as usize;
                        let from = (sy * scaled_w + sx) * 4;
                        src_row_buf[s..s + 4].copy_from_slice(&scaled_rgba[from..from + 4]);
                    } else {
                        src_row_buf[s..s + 4].copy_from_slice(&[0, 0, 0, 0]);
                    }
                }
                composite_over_opaque_bg_rgba16(&src_row_buf, &bg_row_buf, dst_row, allow_simd);
            } else {
                for x in 0..aw {
                    let d = x * 4;
                    if inside_y && (x as i32) >= rect.x && (x as i32) < rect.right() {
                        let sx = (x as i32 - rect.x) as usize;
                        let from = (sy * scaled_w + sx) * 4;
                        dst_row[d..d + 4].copy_from_slice(&scaled_rgba[from..from + 4]);
                    } else {
                        dst_row[d..d + 4].copy_from_slice(&[0, 0, 0, 0]);
                    }
                }
            }
        }
    });

    Ok((out_rgba16, receipt))
}

/// Draw the safe area guides over a rendered 16-bit RGBA frame: title-safe
/// yellow and action-safe white, one pixel wide and clipped to the frame.
fn draw_safe_guides_rgba16(rgba16: &mut [u16], area: Size, guides: &GuideSet) {
    let put = |buf: &mut [u16], x: i64, y: i64, color: [u16; 3]| {
        if x < 0 || y < 0 || x >= area.width as i64 || y >= area.height as i64 {
            return;
        }
        let index = ((y * area.width as i64 + x) as usize) * 4;
        buf[index] = color[0];
        buf[index + 1] = color[1];
        buf[index + 2] = color[2];
        buf[index + 3] = 65_535;
    };
    let outline = |buf: &mut [u16], rect: Rect, color: [u16; 3]| {
        let (x0, y0) = (rect.x as i64, rect.y as i64);
        let (x1, y1) = (
            rect.x as i64 + rect.w as i64 - 1,
            rect.y as i64 + rect.h as i64 - 1,
        );
        for x in x0..=x1 {
            put(buf, x, y0, color);
            put(buf, x, y1, color);
        }
        for y in (y0 + 1)..y1 {
            put(buf, x0, y, color);
            put(buf, x1, y, color);
        }
    };
    outline(rgba16, guides.title_safe, TITLE_SAFE_COLOR16);
    outline(rgba16, guides.action_safe, ACTION_SAFE_COLOR16);
}

/// Compute the broadcast guides for a frame of the given size: title-safe,
/// action-safe, rule-of-thirds lines, centre crosshair, and 16:9 / 4:3 mattes.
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

/// Compute 16-bit broadcast scopes (RGB parade, luma waveform, vectorscope,
/// histogram) using [`crate::color_scopes`] across the multicore CPU pool.
fn scopes_report(picture: &FrameData) -> Result<Value, String> {
    let (frame, _scope_lease) = picture.to_scopes_frame_leased()?;
    let workers = crate::memory_budget::host_cpu_cores();
    let parade = crate::color_scopes::measure_parade(&frame, workers);
    let waveform = crate::color_scopes::measure_waveform(&frame, workers);
    let vectorscope = crate::color_scopes::measure_vectorscope(&frame, 32, workers)?;
    let histogram = crate::color_scopes::measure_histogram(&frame, 256, workers)?;

    let stat_json = |s: crate::color_scopes::ScopeStatistics| {
        let out_pct = if s.count > 0 {
            ((s.below + s.above) as f64 / s.count as f64) * 100.0
        } else {
            0.0
        };
        json!({
            "count": s.count,
            "low_16": s.low,
            "high_16": s.high,
            "mean_16": s.mean,
            "median_16": s.median,
            "low_ire": (f64::from(s.low) / 65_535.0) * 100.0,
            "high_ire": (f64::from(s.high) / 65_535.0) * 100.0,
            "mean_ire": (s.mean / 65_535.0) * 100.0,
            "below_legal": s.below,
            "above_legal": s.above,
            "out_of_range_percent": out_pct,
        })
    };
    let peak_bin = |bins: &[u64]| -> usize {
        bins.iter()
            .enumerate()
            .max_by_key(|&(_, count)| count)
            .map(|(idx, _)| idx)
            .unwrap_or(0)
    };
    Ok(json!({
        "precision_bits": 16,
        "parade": {
            "red": stat_json(parade.red.statistics),
            "green": stat_json(parade.green.statistics),
            "blue": stat_json(parade.blue.statistics),
        },
        "waveform": {
            "columns": waveform.traces.len(),
            "statistics": stat_json(waveform.statistics),
        },
        "vectorscope": {
            "cells": vectorscope.cells,
            "dominant_hue_deg": vectorscope.statistics.hue,
            "mean_chroma": vectorscope.statistics.chroma,
            "peak_chroma": vectorscope.statistics.peak,
            "gamut_excursions": vectorscope.statistics.outside,
        },
        "histogram": {
            "bins": histogram.bins,
            "red_peak_bin": peak_bin(&histogram.red),
            "green_peak_bin": peak_bin(&histogram.green),
            "blue_peak_bin": peak_bin(&histogram.blue),
            "luma_peak_bin": peak_bin(&histogram.luma),
        },
    }))
}

/// Compute luminance SSIM over 8x8 blocks (exact 1.0 for identical images).
fn compute_ssim_rgba16(a: &[u16], b: &[u16], width: usize, height: usize) -> f64 {
    let luma = |px: &[u16]| {
        (0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]))
            / 65_535.0
    };
    const C1: f64 = 0.01 * 0.01;
    const C2: f64 = 0.03 * 0.03;
    let bx = width.div_ceil(8).max(1);
    let by = height.div_ceil(8).max(1);
    let mut sum = 0.0f64;
    let mut blocks = 0usize;
    for gy in 0..by {
        let y0 = gy * 8;
        let y1 = (y0 + 8).min(height);
        for gx in 0..bx {
            let x0 = gx * 8;
            let x1 = (x0 + 8).min(width);
            let mut vals_a = Vec::with_capacity(64);
            let mut vals_b = Vec::with_capacity(64);
            let (mut sa, mut sb) = (0.0, 0.0);
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = (y * width + x) * 4;
                    let la = luma(&a[i..i + 4]);
                    let lb = luma(&b[i..i + 4]);
                    vals_a.push(la);
                    vals_b.push(lb);
                    sa += la;
                    sb += lb;
                }
            }
            let n = vals_a.len() as f64;
            if n > 0.0 {
                let ma = sa / n;
                let mb = sb / n;
                let (mut va, mut vb, mut cov) = (0.0, 0.0, 0.0);
                for (&la, &lb) in vals_a.iter().zip(vals_b.iter()) {
                    let da = la - ma;
                    let db = lb - mb;
                    va += da * da;
                    vb += db * db;
                    cov += da * db;
                }
                va /= n;
                vb /= n;
                cov /= n;
                let num = (2.0 * ma * mb + C1) * (2.0 * cov + C2);
                let den = (ma * ma + mb * mb + C1) * (va + vb + C2);
                sum += if den > 0.0 { (num / den).clamp(-1.0, 1.0) } else { 1.0 };
                blocks += 1;
            }
        }
    }
    if blocks > 0 { sum / blocks as f64 } else { 1.0 }
}

/// Measure 16-bit & 8-bit comparison metrics via runtime-dispatched SIMD across
/// the multicore CPU pool, then compose the requested comparison presentation.
fn compare_and_compose(
    before: &FrameData,
    after: &FrameData,
    mode: &str,
    ratio: f64,
    requested_accel: &str,
) -> Result<(FrameData, Value, u32, ExecutionReceipt), String> {
    let started = Instant::now();
    let (accels, discovered) = discover_accelerators_snapshot();
    let allow_simd = requested_accel != "cpu";
    let w = before.width as usize;
    let h = before.height as usize;
    let stride = w * 4;
    let before_rgba = &before.rgba16;
    let after_rgba = &after.rgba16;

    // Parallel row-band metric accumulation using runtime-dispatched SIMD kernels.
    let mut row_scratch = vec![0u8; h];
    let (partials, metric_workers) = row_bands_generic(&mut row_scratch, 1, |start_row, band| {
        let mut acc = RowDiffAccum::default();
        for r in 0..band.len() {
            let row = start_row + r;
            let part = diff_metrics_rgba16(
                &before_rgba[row * stride..(row + 1) * stride],
                &after_rgba[row * stride..(row + 1) * stride],
                allow_simd,
            );
            acc.abs_sum_16 += part.abs_sum_16;
            acc.sq_sum_16 += part.sq_sum_16;
            acc.abs_sum_8 += part.abs_sum_8;
            acc.sq_sum_8 += part.sq_sum_8;
            acc.max_delta_16 = acc.max_delta_16.max(part.max_delta_16);
            acc.changed_pixels += part.changed_pixels;
        }
        acc
    });
    let mut total = RowDiffAccum::default();
    for p in partials {
        total.abs_sum_16 += p.abs_sum_16;
        total.sq_sum_16 += p.sq_sum_16;
        total.abs_sum_8 += p.abs_sum_8;
        total.sq_sum_8 += p.sq_sum_8;
        total.max_delta_16 = total.max_delta_16.max(p.max_delta_16);
        total.changed_pixels += p.changed_pixels;
    }
    let samples = (w * h * 3) as f64;
    let pixels = (w * h) as f64;
    let mae_8 = total.abs_sum_8 as f64 / samples;
    let mae_16 = total.abs_sum_16 as f64 / samples;
    let mse_8 = total.sq_sum_8 as f64 / samples;
    let mse_16 = total.sq_sum_16 as f64 / samples;
    let rmse_8 = mse_8.sqrt();
    let psnr_db = if total.sq_sum_16 == 0 {
        f64::INFINITY
    } else {
        10.0 * (65_535.0 * 65_535.0 / mse_16).log10()
    };
    let ssim = if total.sq_sum_16 == 0 {
        1.0
    } else {
        compute_ssim_rgba16(before_rgba, after_rgba, w, h)
    };
    let changed_pct = if pixels > 0.0 {
        (total.changed_pixels as f64 / pixels) * 100.0
    } else {
        0.0
    };

    let inputs_bytes = before
        .retained_bytes()
        .saturating_add(after.retained_bytes());
    let inputs_unreserved = before
        .unreserved_resident_bytes()
        .saturating_add(after.unreserved_resident_bytes());
    let (out_w, out_h, split_x, out_rgba) = match mode {
        "side_by_side" => {
            let combined_w = before
                .width
                .checked_add(after.width)
                .ok_or("Side-by-side comparison width overflow")?;
            let mut out = reserve_u16_buffer((combined_w as usize) * h * 4, inputs_unreserved)?;
            let out_stride = (combined_w as usize) * 4;
            row_bands_generic(&mut out, out_stride, |start_row, band| {
                let rows = band.len() / out_stride;
                for r in 0..rows {
                    let row = start_row + r;
                    let dst = &mut band[r * out_stride..(r + 1) * out_stride];
                    dst[..stride].copy_from_slice(&before_rgba[row * stride..(row + 1) * stride]);
                    dst[stride..].copy_from_slice(&after_rgba[row * stride..(row + 1) * stride]);
                }
            });
            (combined_w, before.height, before.width, out)
        }
        "difference" => {
            let mut out = reserve_u16_buffer(before_rgba.len(), inputs_unreserved)?;
            row_bands_generic(&mut out, stride, |start_row, band| {
                let rows = band.len() / stride;
                for r in 0..rows {
                    let row = start_row + r;
                    let a_row = &before_rgba[row * stride..(row + 1) * stride];
                    let b_row = &after_rgba[row * stride..(row + 1) * stride];
                    let dst = &mut band[r * stride..(r + 1) * stride];
                    for col in 0..w {
                        let i = col * 4;
                        for ch in 0..3 {
                            let d = u32::from(a_row[i + ch].abs_diff(b_row[i + ch])) * 4;
                            dst[i + ch] = d.min(65_535) as u16;
                        }
                        dst[i + 3] = 65_535;
                    }
                }
            });
            (before.width, before.height, (ratio * before.width as f64).round() as u32, out)
        }
        "overlay" => {
            let alpha_b = ratio.clamp(0.0, 1.0);
            let alpha_a = 1.0 - alpha_b;
            let mut out = reserve_u16_buffer(before_rgba.len(), inputs_unreserved)?;
            row_bands_generic(&mut out, stride, |start_row, band| {
                let rows = band.len() / stride;
                for r in 0..rows {
                    let row = start_row + r;
                    let a_row = &before_rgba[row * stride..(row + 1) * stride];
                    let b_row = &after_rgba[row * stride..(row + 1) * stride];
                    let dst = &mut band[r * stride..(r + 1) * stride];
                    for col in 0..w {
                        let i = col * 4;
                        for ch in 0..4 {
                            dst[i + ch] = (f64::from(a_row[i + ch]) * alpha_a
                                + f64::from(b_row[i + ch]) * alpha_b)
                                .round()
                                .clamp(0.0, 65_535.0) as u16;
                        }
                    }
                }
            });
            (before.width, before.height, (ratio * before.width as f64).round() as u32, out)
        }
        _ => {
            let wipe = mode == "wipe";
            let split_x = (ratio * before.width as f64).round() as u32;
            let split = (split_x as usize).min(w) * 4;
            let mut out = reserve_u16_buffer(before_rgba.len(), inputs_unreserved)?;
            row_bands_generic(&mut out, stride, |start_row, band| {
                let rows = band.len() / stride;
                for r in 0..rows {
                    let row = start_row + r;
                    let a_row = &before_rgba[row * stride..(row + 1) * stride];
                    let b_row = &after_rgba[row * stride..(row + 1) * stride];
                    let dst = &mut band[r * stride..(r + 1) * stride];
                    if wipe {
                        dst[..split].copy_from_slice(&b_row[..split]);
                        dst[split..].copy_from_slice(&a_row[split..]);
                    } else {
                        dst[..split].copy_from_slice(&a_row[..split]);
                        dst[split..].copy_from_slice(&b_row[split..]);
                    }
                }
            });
            (before.width, before.height, split_x, out)
        }
    };

    let mut media = before.media.clone();
    media.has_alpha = before.has_alpha || after.has_alpha;
    let frame = FrameData::from_leased_rgba16(
        out_w,
        out_h,
        out_rgba,
        before.bit_depth.max(after.bit_depth),
        media.has_alpha,
        before.color.clone(),
        media,
        inputs_unreserved,
    )?;
    let metrics = json!({
        "mae": mae_8,
        "mae_16bit": mae_16,
        "rmse": rmse_8,
        "psnr_db": psnr_db,
        "ssim": ssim,
        "max_delta_16bit": total.max_delta_16,
        "changed_pixels_percent": changed_pct,
    });
    let resident = inputs_bytes.saturating_add(frame.retained_bytes()) as u64;
    let cmp_fallback = if matches!(requested_accel, "gpu" | "npu") {
        Some((
            requested_accel.to_owned(),
            "16-bit RGBA comparison metrics and compositing execute via runtime-dispatched multicore SIMD"
                .to_owned(),
        ))
    } else {
        None
    };
    let receipt = make_cpu_receipt(
        requested_accel,
        metric_workers,
        resident,
        Some(started.elapsed().as_micros() as u64),
        cmp_fallback,
        &accels,
        discovered,
    );
    Ok((frame, metrics, split_x, receipt))
}

fn field_text(input: &Value, key: &str, default: &str) -> Result<String, String> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(default.to_owned()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(other) => Err(format!("The {key} must be a string, got {other}")),
    }
}

fn field_text_or_uint(input: &Value, key: &str, default: &str) -> Result<String, String> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(default.to_owned()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Number(n)) => n
            .as_u64()
            .map(|v| v.to_string())
            .ok_or_else(|| format!("The {key} must be auto, 8, or 16")),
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

fn field_u64(input: &Value, key: &str) -> Result<u64, String> {
    match input.get(key) {
        Some(Value::Number(number)) => number
            .as_u64()
            .ok_or_else(|| format!("The {key} must be a non-negative whole number")),
        Some(Value::String(text)) => text
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("The {key} must be a non-negative whole number, got {text:?}")),
        Some(other) => Err(format!("The {key} must be a non-negative whole number, got {other}")),
        None => Err(format!("The {key} is required")),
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

fn selector_from_input(
    input: &Value,
    frame_key: &str,
    time_key: &str,
    timecode_key: &str,
) -> Result<FrameSelector, String> {
    let frame = if input.get(frame_key).is_some() {
        Some(field_u64(input, frame_key)?)
    } else {
        None
    };
    let time_ms = if input.get(time_key).is_some() {
        Some(field_u64(input, time_key)?)
    } else {
        None
    };
    let timecode = match input.get(timecode_key) {
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
        _ => None,
    };
    Ok(FrameSelector {
        frame,
        time_ms,
        timecode,
    })
}

/// Validate an optional output path (`.ppm`, `.pam`, `.png`, or `.bmp`).
fn output_path(input: &Value) -> Result<Option<(PathBuf, OutputFormat)>, String> {
    match option_path(input, "output")? {
        None => Ok(None),
        Some(path) => {
            if path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
            {
                return Err(format!(
                    "The preview output path {} must not contain parent directory traversal (..)",
                    path.display()
                ));
            }
            let fmt = OutputFormat::from_path(&path)?;
            Ok(Some((path, fmt)))
        }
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
        "resampler": settings.resampler,
        "tone_map": settings.tone_map,
        "accelerator": settings.accelerator,
        "cache_max_frames": settings.cache_max_frames,
        "cache_max_bytes": settings.cache_max_bytes,
        "decode_chunk_bytes": settings.decode_chunk_bytes,
    })
}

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

fn inspect(input: &Value, settings: &RunSettings) -> Result<PreviewOperationOutput, String> {
    let (accels, discovered) = discover_accelerators_snapshot();
    let source = option_path(input, "source")?;
    let selector = selector_from_input(input, "frame", "time_ms", "timecode")?;
    let decode_chunk = Some(settings.decode_chunk_bytes as usize);
    let picture = match &source {
        Some(path) => Some(read_source_frame_with_chunk(path, &selector, 0, decode_chunk)?),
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
    let include_scopes = field_bool(input, "include_scopes", false)?;
    let scopes_json = if include_scopes {
        match &picture {
            Some(pic) => Some(scopes_report(pic)?),
            None => None,
        }
    } else {
        None
    };
    let (workers, resident) = match &picture {
        Some(pic) => {
            let mut peak = pic.peak_resident_bytes();
            let mut active_workers = pic.decode_workers();
            if scopes_json.is_some() {
                let planes = if pic.has_alpha { 4usize } else { 3usize };
                let scope_bytes = (pic.width as usize)
                    .saturating_mul(pic.height as usize)
                    .saturating_mul(planes)
                    .saturating_mul(std::mem::size_of::<u16>());
                peak = peak.max(pic.retained_bytes().saturating_add(scope_bytes));
                active_workers = active_workers.max(crate::memory_budget::host_cpu_cores());
            }
            (active_workers, peak as u64)
        }
        None => (1, 0),
    };
    let inspect_fallback = if matches!(settings.accelerator.as_str(), "gpu" | "npu") {
        Some((
            settings.accelerator.clone(),
            "Viewport geometry and media metadata inspection executes directly on CPU".to_owned(),
        ))
    } else {
        None
    };
    let mut exec = make_cpu_receipt(
        &settings.accelerator,
        workers,
        resident,
        None,
        inspect_fallback,
        &accels,
        discovered,
    );
    exec.decode_chunk_bytes = picture.as_ref().and_then(|p| p.decode_chunk_bytes());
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
            "resampler": settings.resampler,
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
        "execution": exec.to_json(),
    });
    if let Some(picture) = &picture {
        result["picture"] = json!({
            "width": picture.width,
            "height": picture.height,
            "bit_depth": picture.bit_depth,
            "has_alpha": picture.has_alpha,
        });
        result["media"] = picture.media.to_json();
        result["color"] = picture.color.to_json();
        if let Some(scopes) = scopes_json {
            result["scopes"] = scopes;
        }
    }
    Ok(PreviewOperationOutput {
        receipt: result,
        rendered: None,
        before: picture,
        after: None,
    })
}

fn transform(input: &Value, settings: &RunSettings) -> Result<PreviewOperationOutput, String> {
    let source = required_path(input, "source")?;
    let selector = selector_from_input(input, "frame", "time_ms", "timecode")?;
    let raw_picture = read_source_frame_with_chunk(
        &source,
        &selector,
        0,
        Some(settings.decode_chunk_bytes as usize),
    )?;
    let target_cs = field_text(input, "target_color_space", "source")?;
    let display_peak = field_float(input, "display_peak_nits", 100.0)?;
    let managed_owned = apply_color_management_if_needed(
        &raw_picture,
        &settings.tone_map,
        &target_cs,
        display_peak,
    )?;
    let managed_picture = managed_owned.as_ref().unwrap_or(&raw_picture);
    let area = viewport_area(input, Some(&managed_picture), "transform")?;
    let (fit, zoom, pan) = framing_request(input, settings)?;
    let framing = frame(
        area,
        Size {
            width: managed_picture.width,
            height: managed_picture.height,
        },
        &fit,
        zoom,
        pan,
    )?;
    let guides = guides_for(area.width, area.height);
    let (mut rgba16, mut exec) = render_framed_rgba16(
        area,
        &managed_picture,
        &framing,
        settings.checkerboard,
        &settings.resampler,
        &settings.accelerator,
    )?;
    if settings.show_guides {
        draw_safe_guides_rgba16(&mut rgba16, area, &guides);
    }
    let managed_bytes = managed_picture.retained_bytes();
    let managed_unreserved = managed_picture.unreserved_resident_bytes();
    let out_frame = FrameData::from_leased_rgba16(
        area.width,
        area.height,
        rgba16,
        managed_picture.bit_depth,
        managed_picture.has_alpha && !settings.checkerboard,
        managed_picture.color.clone(),
        managed_picture.media.clone(),
        managed_unreserved,
    )?;
    exec.resident_bytes = exec
        .resident_bytes
        .max(raw_picture.peak_resident_bytes() as u64)
        .max(managed_bytes.saturating_add(out_frame.retained_bytes()) as u64);
    exec.workers = exec
        .workers
        .max(raw_picture.decode_workers())
        .max(out_frame.decode_workers());
    exec.decode_chunk_bytes = raw_picture.decode_chunk_bytes();
    let include_scopes = field_bool(input, "include_scopes", false)?;
    let mut result = json!({
        "action": "transform",
        "viewport": {
            "width": area.width,
            "height": area.height,
        },
        "picture": {
            "width": managed_picture.width,
            "height": managed_picture.height,
            "bit_depth": managed_picture.bit_depth,
            "has_alpha": managed_picture.has_alpha,
        },
        "media": managed_picture.media.to_json(),
        "color": managed_picture.color.to_json(),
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
            "resampler": settings.resampler,
        },
        "safe_guides": {
            "title_safe": rect_json(guides.title_safe),
            "action_safe": rect_json(guides.action_safe),
        },
        "settings": settings_json(settings),
        "execution": exec.to_json(),
        "frames": 1,
    });
    if include_scopes {
        result["scopes"] = scopes_report(&out_frame)?;
    }
    // Release any intermediate color-managed copy before reserving comparison views.
    drop(managed_owned);
    // Prepare aligned before/after frames when the raw picture was tone-mapped or scaled.
    let before_view = if raw_picture.width == area.width && raw_picture.height == area.height {
        Some(raw_picture)
    } else {
        let (before_rgba, _) = render_framed_rgba16(
            area,
            &raw_picture,
            &framing,
            settings.checkerboard,
            &settings.resampler,
            &settings.accelerator,
        )?;
        FrameData::from_leased_rgba16(
            area.width,
            area.height,
            before_rgba,
            raw_picture.bit_depth,
            raw_picture.has_alpha && !settings.checkerboard,
            raw_picture.color.clone(),
            raw_picture.media.clone(),
            raw_picture.unreserved_resident_bytes(),
        )
        .ok()
    };
    let after_view = out_frame.try_clone().ok();
    Ok(PreviewOperationOutput {
        receipt: result,
        rendered: Some(out_frame),
        before: before_view,
        after: after_view,
    })
}

fn align_frame_for_compare(
    source: FrameData,
    target: Size,
    fit_mode: &str,
    settings: &RunSettings,
) -> Result<FrameData, String> {
    if source.width == target.width && source.height == target.height {
        return Ok(source);
    }
    let framing = frame(
        target,
        Size::new(source.width, source.height),
        fit_mode,
        100.0,
        Offset { x: 0, y: 0 },
    )?;
    let (rgba16, _) = render_framed_rgba16(
        target,
        &source,
        &framing,
        settings.checkerboard,
        &settings.resampler,
        &settings.accelerator,
    )?;
    FrameData::from_leased_rgba16(
        target.width,
        target.height,
        rgba16,
        source.bit_depth,
        source.has_alpha && !settings.checkerboard,
        source.color.clone(),
        source.media.clone(),
        source.unreserved_resident_bytes(),
    )
}

fn compare(input: &Value, settings: &RunSettings) -> Result<PreviewOperationOutput, String> {
    let before_path = required_path(input, "source_a")?;
    let after_path = required_path(input, "source_b")?;
    let sel_a = selector_from_input(input, "frame_a", "time_a_ms", "timecode_a")?;
    let sel_b = selector_from_input(input, "frame_b", "time_b_ms", "timecode_b")?;
    let target_cs = field_text(input, "target_color_space", "source")?;
    let display_peak = field_float(input, "display_peak_nits", 100.0)?;
    let decode_chunk = Some(settings.decode_chunk_bytes as usize);
    let raw_before = read_source_frame_with_chunk(&before_path, &sel_a, 0, decode_chunk)?;
    let raw_after = read_source_frame_with_chunk(
        &after_path,
        &sel_b,
        raw_before.unreserved_resident_bytes(),
        decode_chunk,
    )?;
    let raw_before_w = raw_before.width;
    let raw_before_h = raw_before.height;
    let raw_before_media = raw_before.media.to_json();
    let raw_after_w = raw_after.width;
    let raw_after_h = raw_after.height;
    let raw_after_media = raw_after.media.to_json();
    let before_managed = apply_color_management_owned(
        raw_before,
        &settings.tone_map,
        &target_cs,
        display_peak,
    )?;
    let after_managed = apply_color_management_owned(
        raw_after,
        &settings.tone_map,
        &target_cs,
        display_peak,
    )?;

    let align = field_text(input, "compare_align", "strict")?;
    let (before_aligned, after_aligned) = if before_managed.width == after_managed.width
        && before_managed.height == after_managed.height
    {
        (before_managed, after_managed)
    } else {
        match align.as_str() {
            "strict" => {
                return Err(format!(
                    "The two pictures must have the same dimensions: {}x{} and {}x{} (set compare_align to match_a, match_b, fit, or fill to rescale)",
                    before_managed.width, before_managed.height, after_managed.width, after_managed.height
                ));
            }
            "match_a" => {
                let t = Size::new(before_managed.width, before_managed.height);
                let aligned_b = align_frame_for_compare(after_managed, t, "fit", settings)?;
                (before_managed, aligned_b)
            }
            "match_b" => {
                let t = Size::new(after_managed.width, after_managed.height);
                let aligned_a = align_frame_for_compare(before_managed, t, "fit", settings)?;
                (aligned_a, after_managed)
            }
            fit_mode => {
                let t = Size::new(
                    before_managed.width.max(after_managed.width),
                    before_managed.height.max(after_managed.height),
                );
                let aligned_a = align_frame_for_compare(before_managed, t, fit_mode, settings)?;
                let aligned_b = align_frame_for_compare(after_managed, t, fit_mode, settings)?;
                (aligned_a, aligned_b)
            }
        }
    };

    let mode = field_text(input, "compare_mode", "split")?;
    let ratio = field_float(input, "split_ratio", settings.split_ratio)?;
    let (mut composed, metrics, split_x, exec) = compare_and_compose(
        &before_aligned,
        &after_aligned,
        &mode,
        ratio,
        &settings.accelerator,
    )?;
    let area = Size::new(composed.width, composed.height);
    let guides = guides_for(area.width, area.height);
    if settings.show_guides {
        draw_safe_guides_rgba16(&mut composed.rgba16, area, &guides);
        let _ = rgba16_to_rgb8_into(&composed.rgba16, &mut composed.rgb);
    }
    let include_scopes = field_bool(input, "include_scopes", false)?;
    let mut result = json!({
        "action": "compare",
        "compare_mode": mode,
        "compare_align": align,
        "picture": {
            "width": area.width,
            "height": area.height,
            "bit_depth": composed.bit_depth,
            "has_alpha": composed.has_alpha,
        },
        "source_a": {
            "width": raw_before_w,
            "height": raw_before_h,
            "media": raw_before_media,
            "color": before_aligned.color.to_json(),
        },
        "source_b": {
            "width": raw_after_w,
            "height": raw_after_h,
            "media": raw_after_media,
            "color": after_aligned.color.to_json(),
        },
        "split": {
            "ratio": ratio,
            "x": split_x,
        },
        "metrics": metrics,
        "safe_guides": {
            "title_safe": rect_json(guides.title_safe),
            "action_safe": rect_json(guides.action_safe),
        },
        "settings": settings_json(settings),
        "execution": exec.to_json(),
        "frames": 1,
    });
    if include_scopes {
        result["scopes"] = scopes_report(&composed)?;
    }
    Ok(PreviewOperationOutput {
        receipt: result,
        rendered: Some(composed),
        before: Some(before_aligned),
        after: Some(after_aligned),
    })
}

fn guides_action(input: &Value, settings: &RunSettings) -> Result<PreviewOperationOutput, String> {
    let source = option_path(input, "source")?;
    let selector = selector_from_input(input, "frame", "time_ms", "timecode")?;
    let picture = match &source {
        Some(path) => Some(read_source_frame_with_chunk(
            path,
            &selector,
            0,
            Some(settings.decode_chunk_bytes as usize),
        )?),
        None => None,
    };
    let area = viewport_area(input, picture.as_ref(), "guides")?;
    let guides = guides_for(area.width, area.height);
    let mut receipt = json!({
        "action": "guides",
        "picture": {
            "width": area.width,
            "height": area.height,
        },
        "guides": guides_json(&guides),
        "frames": 1,
    });
    if let Some(p) = &picture {
        receipt["media"] = p.media.to_json();
        receipt["color"] = p.color.to_json();
    }
    Ok(PreviewOperationOutput {
        receipt,
        rendered: None,
        before: picture,
        after: None,
    })
}

fn scopes_action(input: &Value, settings: &RunSettings) -> Result<PreviewOperationOutput, String> {
    let started = Instant::now();
    let (accels, discovered) = discover_accelerators_snapshot();
    let source = required_path(input, "source")?;
    let selector = selector_from_input(input, "frame", "time_ms", "timecode")?;
    let raw = read_source_frame_with_chunk(
        &source,
        &selector,
        0,
        Some(settings.decode_chunk_bytes as usize),
    )?;
    let target_cs = field_text(input, "target_color_space", "source")?;
    let display_peak = field_float(input, "display_peak_nits", 100.0)?;
    let picture = apply_color_management_owned(raw, &settings.tone_map, &target_cs, display_peak)?;
    let scopes = scopes_report(&picture)?;
    let workers = crate::memory_budget::host_cpu_cores().max(picture.decode_workers());
    let scope_planes = if picture.has_alpha { 4usize } else { 3usize };
    let scope_bytes = (picture.width as usize)
        .saturating_mul(picture.height as usize)
        .saturating_mul(scope_planes)
        .saturating_mul(std::mem::size_of::<u16>());
    let resident_bytes = picture
        .peak_resident_bytes()
        .max(picture.retained_bytes().saturating_add(scope_bytes)) as u64;
    let scopes_fallback = if matches!(settings.accelerator.as_str(), "gpu" | "npu") {
        Some((
            settings.accelerator.clone(),
            "16-bit broadcast colour scopes execute via multicore CPU measurement kernels"
                .to_owned(),
        ))
    } else {
        None
    };
    let mut exec = make_cpu_receipt(
        &settings.accelerator,
        workers,
        resident_bytes,
        Some(started.elapsed().as_micros() as u64),
        scopes_fallback,
        &accels,
        discovered,
    );
    exec.decode_chunk_bytes = picture.decode_chunk_bytes();
    let receipt = json!({
        "action": "scopes",
        "picture": {
            "width": picture.width,
            "height": picture.height,
            "bit_depth": picture.bit_depth,
            "has_alpha": picture.has_alpha,
        },
        "media": picture.media.to_json(),
        "color": picture.color.to_json(),
        "scopes": scopes,
        "settings": settings_json(settings),
        "execution": exec.to_json(),
        "frames": 1,
    });
    Ok(PreviewOperationOutput {
        receipt,
        rendered: None,
        before: Some(picture),
        after: None,
    })
}

/// Run the preview viewport operation: inspect media/picture framing & metadata,
/// render colour-managed scaled previews with true alpha compositing, compare
/// pictures or video frames across multiple presentation modes, calculate
/// broadcast safe-area guides, or measure 16-bit broadcast colour scopes.
pub fn operation(input: &Value) -> Result<Value, String> {
    operation_with_views(input).map(|out| out.receipt)
}

/// Keep rendered samples for the desktop without rereading an output or
/// requiring a scratch file when the user only wants a preview.
pub fn operation_with_frame(input: &Value) -> Result<(Value, Option<FrameData>), String> {
    operation_with_views(input).map(|out| (out.receipt, out.rendered))
}

/// Run the preview viewport operation and also preserve aligned `before` and
/// `after` frames so native interactive [`PreviewView`] surfaces can scrub and
/// split-compare directly.
pub fn operation_with_views(input: &Value) -> Result<PreviewOperationOutput, String> {
    let action = field_text(input, "action", "inspect")?;
    let action = action.trim();
    if !matches!(action, "inspect" | "transform" | "compare" | "guides" | "scopes") {
        return Err(format!(
            "Unknown preview viewport action {action:?}: expected inspect, transform, compare, guides or scopes"
        ));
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
    let mut out = match action {
        "inspect" => return inspect(input, &settings),
        "guides" => return guides_action(input, &settings),
        "scopes" => return scopes_action(input, &settings),
        "transform" => transform(input, &settings)?,
        "compare" => compare(input, &settings)?,
        _ => unreachable!(),
    };
    out.receipt["guides_drawn"] = json!(settings.show_guides);
    if let (Some((path, _)), Some(picture)) = (output, out.rendered.as_ref()) {
        let depth_pref = field_text_or_uint(input, "output_bit_depth", "auto")?;
        let out_depth = match depth_pref.as_str() {
            "16" => 16u8,
            "8" => 8u8,
            _ => if picture.bit_depth > 8 { 16 } else { 8 },
        };
        let written_fmt = write_output_frame(&path, picture, out_depth)?;
        out.receipt["output"] = json!(path);
        out.receipt["format"] = json!(written_fmt.label());
        out.receipt["output_bit_depth"] = json!(out_depth);
    }
    Ok(out)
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
    fn transport_arms_a_loop_and_wraps_at_the_end() {
        let mut t = Transport::new(Cadence::from_parts(24, 1), 1_000, Rect::default());
        t.set_loop(200, 600, 0).expect("the span sits inside the picture");
        assert_eq!(t.loop_spec(), Some((200, 600, 0)));
        assert_eq!(t.loop_marks(), (Some(200), Some(600)));
        // Inside the span the loop clock keeps its hands off.
        assert!(t.loop_wrap(400).is_none());
        t.play();
        assert!(t.playing);
        // Reaching the loop end wraps and carries the overshoot into the pass.
        assert_eq!(t.loop_wrap(650), Some(LoopAdvance::Continue { at_ms: 250 }));
        assert_eq!(t.position, Position { frame: 6, ms: 250 });
        assert_eq!(t.loop_completed(), 1);
        assert!(t.playing);
        // An overshoot wider than the span clamps back to the loop start.
        assert_eq!(t.loop_wrap(5_000), Some(LoopAdvance::Continue { at_ms: 200 }));
        assert_eq!(t.position.frame, 4);
    }

    #[test]
    fn transport_loop_budget_stops_at_the_end_and_restarts_fresh() {
        let mut t = Transport::new(Cadence::from_parts(24, 1), 1_000, Rect::default());
        t.set_loop(200, 600, 2).expect("the span sits inside the picture");
        t.play();
        assert_eq!(t.loop_wrap(600), Some(LoopAdvance::Continue { at_ms: 200 }));
        assert!(t.playing);
        assert_eq!(t.loop_completed(), 1);
        assert_eq!(t.loop_wrap(600), Some(LoopAdvance::Continue { at_ms: 200 }));
        // Pausing during the last repeat must not replenish the budget.
        t.seek_ms(500);
        t.pause();
        t.play();
        assert_eq!(t.position.ms, 500);
        assert_eq!(t.loop_completed(), 2);
        assert_eq!(t.loop_wrap(600), Some(LoopAdvance::Finished { at_ms: 600 }));
        assert!(!t.playing);
        assert_eq!(t.loop_completed(), 3);
        assert_eq!(t.position.frame, 14);
        // Playing again restarts the loop with a fresh budget.
        t.play();
        assert_eq!(t.position, Position { frame: 4, ms: 167 });
        assert_eq!(t.loop_completed(), 0);
        assert!(t.playing);
    }

    #[test]
    fn transport_set_loop_refuses_flat_and_overlong_spans() {
        let mut t = Transport::new(Cadence::from_parts(24, 1), 1_000, Rect::default());
        assert!(t.set_loop(600, 600, 0).is_err());
        assert!(t.set_loop(700, 600, 0).is_err());
        assert!(t.set_loop(200, 1_001, 0).is_err());
        assert!(t.loop_spec().is_none());
        t.set_loop(200, 1_000, 0).expect("the end at the picture end stays inside");
        assert_eq!(t.loop_spec(), Some((200, 1_000, 0)));
        t.clear_loop();
        assert!(t.loop_spec().is_none());
        assert_eq!(t.loop_marks(), (None, None));
    }

    #[test]
    fn transport_marks_hold_then_arm_and_snap() {
        let mut t = Transport::new(Cadence::from_parts(24, 1), 1_000, Rect::default());
        t.seek_ms(250);
        assert_eq!(t.position.ms, 250);
        // The start mark snaps onto the marking grid and waits for the end.
        assert_eq!(t.mark_start(100, 3), LoopMark::Held { at_ms: 300 });
        assert!(t.loop_spec().is_none());
        t.seek_ms(750);
        assert_eq!(t.mark_end(0, 3), LoopMark::Set { start_ms: 300, end_ms: 750 });
        assert_eq!(t.loop_spec(), Some((300, 750, 3)));
        // Re-marking one end of a running loop moves that loop.
        t.seek_ms(500);
        assert_eq!(t.mark_start(0, 3), LoopMark::Moved { start_ms: 500, end_ms: 750 });
        assert_eq!(t.loop_spec(), Some((500, 750, 3)));
        // An end marked back before the start disarms the loop.
        t.seek_ms(250);
        assert_eq!(t.mark_end(0, 3), LoopMark::Held { at_ms: 250 });
        assert!(t.loop_spec().is_none());
        assert_eq!(t.loop_marks(), (Some(500), Some(250)));
    }

    #[test]
    fn transport_rejects_snapped_marks_past_the_media_in_either_order() {
        let mut t = Transport::new(Cadence::from_parts(24, 1), 1_000, Rect::default());
        t.seek_ms(950);
        t.mark_end(600, 1);
        assert_eq!(t.loop_marks(), (None, None));
        t.seek_ms(250);
        t.mark_start(0, 1);
        assert!(t.loop_spec().is_none());
        t.seek_ms(950);
        t.mark_end(600, 1);
        assert!(t.loop_spec().is_none());
        assert_eq!(t.loop_marks(), (Some(250), None));
        t.mark_end(500, 1);
        assert_eq!(t.loop_spec(), Some((250, 1_000, 1)));
        t.mark_start(600, 2);
        t.mark_end(600, 2);
        assert_eq!(t.loop_spec(), Some((250, 1_000, 1)));
        assert_eq!(t.loop_marks(), (Some(250), Some(1_000)));
    }

    #[test]
    fn transport_advance_wraps_on_the_loop_clock() {
        let mut t = Transport::new(Cadence::from_parts(24, 1), 1_000, Rect::default());
        t.set_loop(200, 600, 0).expect("the span sits inside the picture");
        t.seek_ms(500);
        t.play();
        let wrapped = t.advance(100);
        assert_eq!(wrapped, Position { frame: 4, ms: 167 });
        assert!(t.playing);
        // One repeat plays the span twice.
        t.set_loop(200, 600, 1).expect("the span sits inside the picture");
        t.seek_ms(500);
        t.play();
        assert_eq!(t.advance(100), wrapped);
        assert!(t.playing);
        t.seek_ms(500);
        let finished = t.advance(100);
        assert_eq!(finished.frame, 14);
        assert!(!t.playing);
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
        assert_eq!(regions.len(), 6);
        assert_eq!(
            regions.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
            vec![
                Control::StepBack,
                Control::MarkA,
                Control::Scrub,
                Control::MarkB,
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
        assert_eq!(regions.len(), 6);
        let placement = view.place(&c);
        let data = c.data();
        assert_eq!(
            data[(placement.device.y * 1200 + placement.device.x) as usize],
            0x0a0b0c
        );

        // The split view adds the divider as a control of its own.
        view.comparison.toggle();
        let regions = view.draw(&mut c, Some(&source), Some(&source));
        assert_eq!(regions.len(), 7);
        assert_eq!(regions[6].0, Control::Split);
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
        // The loop marks report their control without moving the playhead.
        let before = view.transport.position;
        assert_eq!(view.press(&c, row.mark_a.x + 4, row.mark_a.y + 4), Some(Control::MarkA));
        assert_eq!(view.press(&c, row.mark_b.x + 4, row.mark_b.y + 4), Some(Control::MarkB));
        assert_eq!(view.transport.position, before);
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
        // The loop marks sit between the step control and the scrub track:
        // the start mark on the leading side, the end mark on the trailing.
        assert!(row.mark_a.x > row.back.x);
        assert!(row.mark_a.right() < row.bar.x);
        assert!(row.mark_b.x > row.bar.right());
        assert!(row.mark_b.right() < row.forward.x);
        // Every control clears the pointer target the declaration declares.
        for control in [row.back, row.mark_a, row.mark_b, row.forward, row.compare] {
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
        assert_eq!(
            declared,
            vec![
                "step_back",
                "mark_a",
                "scrub",
                "mark_b",
                "step_forward",
                "compare_split"
            ]
        );
        for spec in controls() {
            assert!(!spec.label.is_empty());
            assert!(spec.width >= geometry.pointer_target || spec.anchor == Anchor::Fill);
            assert!(spec.height >= geometry.pointer_target || spec.anchor == Anchor::Fill);
        }
        // The labels the page announces are the declared ones.
        let view = PreviewView::new(Rect::new(0, 0, 640, 360));
        assert_eq!(view.label(Control::StepBack), "Step back");
        assert_eq!(view.label(Control::MarkA), "Mark loop start");
        assert_eq!(view.label(Control::StepForward), "Step forward");
        assert_eq!(view.label(Control::MarkB), "Mark loop end");
        assert_eq!(view.label(Control::Compare), "Split");
        assert_eq!(view.label(Control::Scrub), "Scrub");
        // The mark commands round-trip through the declaration vocabulary.
        assert_eq!(Control::from_command("mark_a"), Some(Control::MarkA));
        assert_eq!(Control::from_command("mark_b"), Some(Control::MarkB));
        assert_eq!(Control::MarkA.command(), "mark_a");
        assert_eq!(Control::MarkB.command(), "mark_b");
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

    #[test]
    fn smpte_timecode_round_trips_integer_and_drop_frame_rates() {
        for fps in [(24, 1), (25, 1), (30, 1), (30_000, 1_001), (60_000, 1_001)] {
            for frame in [0u64, 1, 23, 29, 1798, 1799, 1800, 1801, 18_000] {
                let tc = format_smpte_timecode(frame, fps);
                let back = parse_smpte_timecode(&tc, fps).expect("valid timecode");
                assert_eq!(back, frame, "fps={fps:?} frame={frame} tc={tc}");
            }
        }
        assert!(format_smpte_timecode(1800, (30_000, 1_001)).contains(';'));
        assert!(parse_smpte_timecode("not-a-timecode", (24, 1)).is_err());
    }

    #[test]
    fn hardware_fallback_receipt_always_explains_cpu_routing() {
        let img = FrameData::from_rgba16(
            16,
            16,
            vec![32_768u16; 16 * 16 * 4],
            16,
            false,
            ColorMetadata::default(),
            MediaMetadata::default(),
        )
        .unwrap();
        // 1:1 identity + explicit GPU request must record fallback reason.
        let (_, rec_id) = resample_rgba16(&img, 16, 16, "lanczos3", "gpu", 0).unwrap();
        assert!(rec_id.fallback.is_some(), "1:1 GPU fallback must be populated");
        // Integer 2x nearest + explicit NPU request must record fallback reason.
        let (_, rec_near) = resample_rgba16(&img, 32, 32, "nearest", "npu", 0).unwrap();
        assert!(
            rec_near.fallback.is_some(),
            "nearest GPU/NPU fallback must be populated"
        );
        // Downscaling + explicit GPU request must record fallback reason.
        let (_, rec_down) = resample_rgba16(&img, 8, 8, "lanczos3", "gpu", 0).unwrap();
        assert!(
            rec_down.fallback.is_some(),
            "downscale GPU fallback must be populated"
        );
        // Fractional upscale executes cleanly (either hybrid GPU or fallback with reason).
        let (frac_out, rec_frac) = resample_rgba16(&img, 24, 24, "lanczos3", "gpu", 0).unwrap();
        assert_eq!(frac_out.len(), 24 * 24 * 4);
        if rec_frac.selected.starts_with("cpu_") {
            assert!(
                rec_frac.fallback.is_some(),
                "fractional CPU fallback must explain why hardware was skipped"
            );
        }
        // Compare with explicit GPU request must record fallback reason.
        let (_, _, _, rec_cmp) = compare_and_compose(&img, &img, "split", 0.5, "gpu").unwrap();
        assert!(
            rec_cmp.fallback.is_some(),
            "compare GPU fallback must be populated"
        );
    }

    #[test]
    fn preview_frame_cache_accounts_for_bytes_honors_runtime_config_and_lifts_240_limit_in_yolo() {
        use crate::memory_budget::{BudgetPolicy, MemoryCapacity, ResourceMode};

        let cap = MemoryCapacity::new(32 << 30, 24 << 30, 0, 0, false);
        let std_policy = BudgetPolicy::new(ResourceMode::Standard, cap);
        let yolo_policy = BudgetPolicy::new(ResourceMode::Yolo, cap);
        let std_headroom = std_policy.system_ceiling();

        // 1. Byte budget accounting in Standard mode: each 16x16 XRGB frame is 1024 bytes.
        let mut cache = PreviewFrameCache::new();
        for idx in 0..10u64 {
            let entry = CachedPreviewFrame::new(
                Some(idx),
                (idx * 17) as i64,
                Size::new(16, 16),
                false,
                vec![idx as u32; 256],
                None,
            );
            assert_eq!(entry.retained_bytes(), 1024);
            // Frame cap disabled (0 = byte-budget only), explicit byte cap = 3072 (3 frames).
            assert!(cache.push(entry, &std_policy, std_headroom, 0, 3072));
            assert!(
                cache.retained_bytes() <= 3072,
                "retained bytes {} exceeded 3072",
                cache.retained_bytes()
            );
        }
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.retained_bytes(), 3072);
        assert_eq!(cache.entries()[0].frame_index, Some(7));
        assert_eq!(cache.entries()[2].frame_index, Some(9));

        // 2. Runtime reconfiguration trims immediately when cache_max_bytes shrinks.
        cache.enforce_policy(&std_policy, std_headroom, 0, 2048);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.retained_bytes(), 2048);
        assert_eq!(cache.entries()[0].frame_index, Some(8));

        // 3. R16 automatic headroom enforcement (cache_max_bytes = 0) prevents exceeding headroom.
        let mut r16_cache = PreviewFrameCache::new();
        for idx in 0..5u64 {
            let entry = CachedPreviewFrame::new(
                Some(idx),
                idx as i64,
                Size::new(16, 16),
                false,
                vec![idx as u32; 256],
                None,
            );
            assert!(r16_cache.push(entry, &std_policy, 2048, 240, 0));
        }
        assert_eq!(r16_cache.len(), 2);
        assert_eq!(r16_cache.retained_bytes(), 2048);

        // 4. YOLO lifts the fixed 240-frame limit and software byte caps.
        let mut yolo_cache = PreviewFrameCache::new();
        for idx in 0..265u64 {
            let entry = CachedPreviewFrame::new(
                Some(idx),
                (idx * 8) as i64,
                Size::new(4, 4),
                false,
                vec![idx as u32; 16],
                None,
            );
            assert!(yolo_cache.push(entry, &yolo_policy, 1024, 240, 1024));
        }
        assert_eq!(
            yolo_cache.len(),
            265,
            "YOLO must lift the 240-frame and byte cache caps"
        );
        assert_eq!(yolo_cache.retained_bytes(), 265 * 64);

        // 5. Exact frame lookup distinguishes 120 fps frames separated by < 20 ms.
        let f0 = yolo_cache.select_for_display(0, 0, Some(false)).unwrap();
        let f1 = yolo_cache.select_for_display(1, 8, Some(false)).unwrap();
        let f2 = yolo_cache.select_for_display(2, 16, Some(false)).unwrap();
        assert_eq!(f0.before[0], 0);
        assert_eq!(f1.before[0], 1);
        assert_eq!(f2.before[0], 2);
    }

    #[test]
    fn inspect_reports_actual_memory_and_multicore_workers_and_try_push_moves_without_cloning() {
        use crate::memory_budget::{BudgetPolicy, MemoryCapacity, ResourceMode};

        let tmp = std::env::temp_dir().join(format!(
            "disc_pv_inspect_workers_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);
        let ppm_path = tmp.join("sample.ppm");
        let w = 128u32;
        let h = 64u32;
        let pixels = (w * h) as usize;
        let mut bytes = format!("P6\n{w} {h}\n255\n").into_bytes();
        for i in 0..pixels {
            bytes.push((i % 256) as u8);
            bytes.push(((i * 3) % 256) as u8);
            bytes.push(((i * 5) % 256) as u8);
        }
        std::fs::write(&ppm_path, &bytes).unwrap();

        let report = operation(&json!({
            "action": "inspect",
            "source": ppm_path,
        }))
        .expect("inspect PPM succeeds");
        let expected_bytes = (pixels * 11) as u64; // RGBA16 (8B/px) + RGB8 (3B/px)
        let reported_bytes = report["execution"]["resident_bytes"].as_u64().unwrap();
        assert_eq!(
            reported_bytes, expected_bytes,
            "inspect must report actual RGBA16+RGB resident bytes (not RGBA16-only {})",
            pixels * 8
        );
        let reported_workers = report["execution"]["workers"].as_u64().unwrap() as usize;
        let cores = crate::memory_budget::host_cpu_cores();
        if cores > 1 {
            assert!(
                reported_workers > 1 && reported_workers <= cores,
                "default inspect decode must use multiple CPU workers (got {reported_workers} on {cores} cores)"
            );
        } else {
            assert_eq!(reported_workers, 1);
        }

        // Verify PreviewFrameCache::try_push moves buffers without cloning on both accept and reject.
        let cap = MemoryCapacity::new(32 << 30, 24 << 30, 0, 0, false);
        let std_policy = BudgetPolicy::new(ResourceMode::Standard, cap);
        let mut cache = PreviewFrameCache::new();
        let buf = vec![0x0011_2233u32; 256]; // 1024 bytes
        let orig_ptr = buf.as_ptr();
        let entry = CachedPreviewFrame::new(Some(0), 0, Size::new(16, 16), false, buf, None);
        let returned = cache
            .try_push(entry, &std_policy, 512, 10, 512)
            .expect_err("1024-byte entry exceeds 512-byte limit");
        assert_eq!(
            returned.before.as_ptr(),
            orig_ptr,
            "try_push must return the original buffer without cloning"
        );
        cache
            .try_push(returned, &std_policy, 2048, 10, 2048)
            .expect("1024-byte entry fits in 2048-byte limit");
        assert_eq!(
            cache.entries()[0].before.as_ptr(),
            orig_ptr,
            "try_push must move the original buffer into the cache without cloning"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
