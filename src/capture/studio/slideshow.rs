//! The image slideshow scene source.
//!
//! A slideshow shows ordered still pictures in a live scene. Every slide
//! holds for its own time, the slide that follows plays its own transition,
//! the deck loops, stops or bounces at its ends, and an operator can step
//! through a running deck by hand while it is on air.
//!
//! Decks are named JSON documents stored under `<data>/slideshows/`. The
//! command line (`--slideshow`), the served RPC/MCP surface (`slideshow` and
//! `source_switch`), and the Capture Studio UI all read and write the same
//! decks and issue live operator steps (`next`, `previous`, `goto`, `pause`,
//! `resume`) against running decks.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use super::super::frame::{Frame, R};
use super::sources::FrameSource;
use crate::scene_transitions::{Picture, SceneChange, Transition};

#[allow(unused_imports)]
pub use crate::slideshow_deck::{
    check_name, deck_from_folder, deck_path, decks_folder, delete_deck, is_picture, list_decks,
    live_control, live_decks, load_deck, operation, parse_colour, parse_transition,
    resolve_deck_spec, save_deck, transition_names, BrokenSlide, Control, Deck, FitMode, LoopMode,
    Slide, Status, Step, DECKS_FOLDER, DEFAULT_BACKGROUND, DEFAULT_DURATION_MS, DEFAULT_FIT,
    DEFAULT_LOOP, DEFAULT_TRANSITION, DEFAULT_TRANSITION_MS,
};

/// How many slide canvases a running deck holds in memory.
const CACHED_CANVASES: usize = 4;

// ---------------------------------------------------------------------------
// The source
// ---------------------------------------------------------------------------

/// The clock a source reads its time from.
type Clock = Arc<AtomicU64>;

/// A scene source that shows a deck of still pictures in order.
pub struct SlideshowSource {
    /// The deck the source plays.
    deck: Deck,
    /// The handle the operator reaches the source through.
    control: Control,
    /// Whether this instance published its handle to the live registry.
    published: bool,
    /// The clock the source reads its time from.
    clock: Clock,
    /// The clock reading of the last frame.
    last_ms: u64,
    /// The slide on screen.
    index: usize,
    /// The slide that was on screen before the current one.
    previous: Option<usize>,
    /// How long the current slide has been on screen.
    elapsed_ms: u64,
    /// The way the deck travels: one for forwards, minus one for backwards.
    direction: i32,
    /// The deck is held and will not move on.
    paused: bool,
    /// The deck reached its end and holds there.
    finished: bool,
    /// The width of the canvas the slides are drawn on.
    width: u32,
    /// The height of the canvas the slides are drawn on.
    height: u32,
    /// The slides drawn on the canvas, by slide index (BGRA order).
    canvas: HashMap<usize, Arc<Vec<u8>>>,
    /// The order the canvases were used in, the oldest first.
    order: VecDeque<usize>,
    /// The slides whose picture could not be read, formatted with failure reasons.
    broken: Vec<String>,
    /// Structured broken-slide diagnostics.
    broken_slides: Vec<BrokenSlide>,
}

impl SlideshowSource {
    /// A source that plays the given deck on a canvas of the given size and
    /// publishes its live operator handle.
    pub fn new(deck: Deck, clock: Clock, width: u32, height: u32) -> SlideshowSource {
        let control = Control::new(&deck.name);
        crate::slideshow_deck::publish(&control);
        let source = SlideshowSource {
            deck,
            control,
            published: true,
            clock,
            last_ms: 0,
            index: 0,
            previous: None,
            elapsed_ms: 0,
            direction: 1,
            paused: false,
            finished: false,
            width: width.max(1),
            height: height.max(1),
            canvas: HashMap::new(),
            order: VecDeque::new(),
            broken: Vec::new(),
            broken_slides: Vec::new(),
        };
        source.publish_status();
        source
    }

    /// A non-publishing snapshot source for preview/standby monitors and
    /// projector feeds. Does not overwrite or withdraw any live deck handle.
    pub fn new_preview(
        deck: Deck,
        clock: Clock,
        width: u32,
        height: u32,
        start_index: usize,
    ) -> SlideshowSource {
        let control = Control::new(&deck.name);
        let index = if deck.slides.is_empty() {
            0
        } else {
            start_index.min(deck.slides.len() - 1)
        };
        let source = SlideshowSource {
            deck,
            control,
            published: false,
            clock,
            last_ms: 0,
            index,
            previous: None,
            elapsed_ms: 0,
            direction: 1,
            paused: true,
            finished: false,
            width: width.max(1),
            height: height.max(1),
            canvas: HashMap::new(),
            order: VecDeque::new(),
            broken: Vec::new(),
            broken_slides: Vec::new(),
        };
        source.publish_status();
        source
    }

    /// The deck the source plays.
    pub fn deck(&self) -> &Deck {
        &self.deck
    }

    /// The handle the operator reaches the source through.
    pub fn control(&self) -> Control {
        self.control.clone()
    }

    /// The live state of the deck.
    pub fn status(&self) -> Status {
        self.control.status()
    }

    /// How the deck travels now: forwards, or backwards in a bouncing deck.
    fn travel(&self) -> i32 {
        match self.deck.loop_mode() {
            LoopMode::PingPong => self.direction,
            _ => 1,
        }
    }

    /// Move the deck one slide along. The answer tells whether the deck
    /// moved; a deck that holds at its end answers false.
    fn move_to(&mut self, step: i32) -> bool {
        let count = self.deck.slides.len();
        if count == 0 {
            return false;
        }
        let mut next = self.index as i32 + step;
        match self.deck.loop_mode() {
            LoopMode::Loop => next = next.rem_euclid(count as i32),
            LoopMode::Stop => {
                if next < 0 || next >= count as i32 {
                    if step > 0 {
                        self.finished = true;
                    }
                    return false;
                }
            }
            LoopMode::PingPong => {
                if next < 0 {
                    next = 0;
                    self.direction = 1;
                } else if next >= count as i32 {
                    next = count as i32 - 1;
                    self.direction = -1;
                }
            }
        }
        let next = next as usize;
        if next != self.index {
            self.previous = Some(self.index);
            self.index = next;
        }
        self.elapsed_ms = 0;
        true
    }

    /// Take the steps the operator asked for.
    fn take_steps(&mut self) {
        let steps = self.control.drain_steps();
        for step in steps {
            match step {
                Step::Next => {
                    self.finished = false;
                    self.move_to(1);
                }
                Step::Previous => {
                    self.finished = false;
                    self.move_to(-1);
                }
                Step::Goto(index) => {
                    if index < self.deck.slides.len() {
                        self.finished = false;
                        self.previous = Some(self.index);
                        self.index = index;
                        self.elapsed_ms = 0;
                    }
                }
                Step::Pause => self.paused = true,
                Step::Resume => {
                    self.paused = false;
                    self.finished = false;
                }
            }
        }
    }

    /// The canvas the slide at the given index is drawn on (in BGRA order).
    fn canvas_of(&mut self, index: usize) -> Arc<Vec<u8>> {
        if let Some(cached) = self.canvas.get(&index).cloned() {
            self.touch(index);
            return cached;
        }
        let slide = self.deck.slides.get(index).cloned();
        let composed = match slide {
            Some(slide) => match self.compose(&slide) {
                Ok(canvas) => canvas,
                Err(failure) => {
                    // A picture that cannot be read does not stop the show:
                    // the backdrop shows and the fault with its reason is reported.
                    let path_str = slide.path.display().to_string();
                    let prefix = format!("{path_str}: ");
                    let reason = failure
                        .strip_prefix(&prefix)
                        .unwrap_or(&failure)
                        .to_owned();
                    let summary = format!("{path_str}: {reason}");
                    if !self
                        .broken_slides
                        .iter()
                        .any(|entry| entry.index == index && entry.path == path_str)
                    {
                        self.broken_slides.push(BrokenSlide {
                            index,
                            path: path_str,
                            reason,
                        });
                    }
                    if !self.broken.contains(&summary) {
                        self.broken.push(summary);
                    }
                    self.backdrop()
                }
            },
            None => self.backdrop(),
        };
        let composed = Arc::new(composed);
        self.canvas.insert(index, composed.clone());
        self.touch(index);
        while self.canvas.len() > CACHED_CANVASES {
            match self.order.pop_front() {
                Some(oldest) => {
                    self.canvas.remove(&oldest);
                }
                None => break,
            }
        }
        composed
    }

    /// Note that a canvas was used, so the oldest one is dropped first.
    fn touch(&mut self, index: usize) {
        self.order.retain(|held| *held != index);
        self.order.push_back(index);
    }

    /// The backdrop the canvas shows when no slide covers it (in BGRA order).
    fn backdrop(&self) -> Vec<u8> {
        let colour = self.deck.background_rgba();
        let pixels = (self.width as usize) * (self.height as usize);
        let mut canvas = Vec::with_capacity(pixels * 4);
        for _ in 0..pixels {
            canvas.extend_from_slice(&[colour[2], colour[1], colour[0], colour[3]]);
        }
        canvas
    }

    /// Draw the slide on the canvas (in BGRA order): the picture is fitted onto
    /// the canvas and the backdrop shows at the sides.
    fn compose(&self, slide: &Slide) -> R<Vec<u8>> {
        let picture = crate::image_decode::decode_still_image(&slide.path)?;
        if picture.width == 0 || picture.height == 0 {
            return Err(format!(
                "{}: the picture carries no pixels",
                slide.path.display()
            ));
        }
        let source = Frame::from_bgra(
            picture.width,
            picture.height,
            0,
            rgba_to_bgra(&picture.rgba),
        )?;
        let (offset_x, offset_y, scaled_w, scaled_h) = fit_rect(
            picture.width,
            picture.height,
            self.width,
            self.height,
            self.deck.fit_mode(),
        );
        let scaled = super::resize_bgra_frame(&source, scaled_w, scaled_h, "lanczos")?;
        let mut canvas = self.backdrop();
        let canvas_w = self.width as usize;
        let canvas_h = self.height as usize;
        for row in 0..scaled_h as usize {
            let y = offset_y + row as i64;
            if y < 0 || y >= canvas_h as i64 {
                continue;
            }
            for column in 0..scaled_w as usize {
                let x = offset_x + column as i64;
                if x < 0 || x >= canvas_w as i64 {
                    continue;
                }
                let from = (row * scaled_w as usize + column) * 4;
                let to = (y as usize * canvas_w + x as usize) * 4;
                if from + 4 <= scaled.bgra.len() && to + 4 <= canvas.len() {
                    canvas[to..to + 4].copy_from_slice(&scaled.bgra[from..from + 4]);
                }
            }
        }
        Ok(canvas)
    }

    /// Publish the live state of the deck.
    fn publish_status(&self) {
        let status = Status {
            deck: self.deck.name.clone(),
            index: self.index,
            slides: self.deck.slides.len(),
            elapsed_ms: self.elapsed_ms,
            duration_ms: self.deck.duration_of(self.index),
            paused: self.paused,
            finished: self.finished,
            broken: self.broken.clone(),
            broken_slides: self.broken_slides.clone(),
        };
        self.control.set_status(status);
    }
}

impl Drop for SlideshowSource {
    fn drop(&mut self) {
        if self.published {
            crate::slideshow_deck::withdraw(&self.control);
        }
    }
}

impl FrameSource for SlideshowSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let pts = self.clock.load(Ordering::Relaxed);
        let elapsed = pts.saturating_sub(self.last_ms);
        self.last_ms = pts;

        // A hand takes precedence over the clock.
        self.take_steps();

        if !self.paused && !self.finished {
            self.elapsed_ms = self.elapsed_ms.saturating_add(elapsed);
        }
        // The deck moves on when the slide has held for its time.
        while !self.finished && self.elapsed_ms >= self.deck.duration_of(self.index) {
            let held = self.elapsed_ms - self.deck.duration_of(self.index);
            if !self.move_to(self.travel()) {
                break;
            }
            self.elapsed_ms = held;
        }

        let background = self.deck.background_rgba();
        let (kind, length) = self.deck.transition_of(self.index, background);
        let current = self.canvas_of(self.index);
        let bgra = match self.previous {
            Some(previous)
                if previous != self.index && length > 0 && self.elapsed_ms < length =>
            {
                let before = self.canvas_of(previous);
                let from = Picture::from_rgba8(
                    self.width,
                    self.height,
                    &bgra_to_rgba(&before),
                )?;
                let to = Picture::from_rgba8(
                    self.width,
                    self.height,
                    &bgra_to_rgba(&current),
                )?;
                let change = SceneChange::new(from, to, Transition::new(kind, length))?;
                // Transition renders RGBA; convert once to Frame's BGRA layout.
                rgba_to_bgra(&change.render(self.elapsed_ms).to_rgba8())
            }
            // Non-transition canvases are already composed in BGRA order.
            _ => current.as_ref().clone(),
        };
        let frame = Frame::from_bgra(self.width, self.height, pts, bgra)?;
        self.publish_status();
        Ok(Some(frame))
    }
}

/// Where a picture lands on the canvas: the offset of its top-left corner,
/// and the size it is drawn at.
fn fit_rect(
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    mode: FitMode,
) -> (i64, i64, u32, u32) {
    match mode {
        FitMode::Stretch => (0, 0, dst_w, dst_h),
        FitMode::Contain => {
            let scale = (dst_w as f64 / src_w as f64).min(dst_h as f64 / src_h as f64);
            let w = ((src_w as f64 * scale).round() as u32).clamp(1, dst_w);
            let h = ((src_h as f64 * scale).round() as u32).clamp(1, dst_h);
            (
                ((dst_w - w) / 2) as i64,
                ((dst_h - h) / 2) as i64,
                w,
                h,
            )
        }
        FitMode::Cover => {
            let scale = (dst_w as f64 / src_w as f64).max(dst_h as f64 / src_h as f64);
            let w = ((src_w as f64 * scale).round() as u32).max(dst_w);
            let h = ((src_h as f64 * scale).round() as u32).max(dst_h);
            (
                -(((w - dst_w) / 2) as i64),
                -(((h - dst_h) / 2) as i64),
                w,
                h,
            )
        }
    }
}

/// The pixels of a picture in the order the capture frames carry them.
fn rgba_to_bgra(rgba: &[u8]) -> Vec<u8> {
    let mut out = rgba.to_vec();
    for pixel in out.chunks_exact_mut(4) {
        pixel.swap(0, 2);
    }
    out
}

/// The pixels of a capture frame in the order the transition engine reads.
fn bgra_to_rgba(bgra: &[u8]) -> Vec<u8> {
    rgba_to_bgra(bgra)
}
