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

/// A cached slide entry: either a pre-composed single-frame canvas or an
/// animated GIF whose source-resolution frames are composed on demand as the
/// animation clock advances.
enum CachedSlide {
    Single(Arc<Vec<u8>>),
    Animated {
        frames: Vec<(Frame, u64)>,
        total_delay_ms: u64,
        rendered: Option<(usize, Arc<Vec<u8>>)>,
    },
}

/// A scene source that shows a deck of still or animated pictures in order.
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
    /// Animation playback clock for the current slide (used by animated GIFs).
    anim_elapsed_ms: u64,
    /// Frozen animation playback clock for the outgoing transition slide.
    prev_anim_elapsed_ms: u64,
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
    /// Cached slides by slide index.
    canvas: HashMap<usize, CachedSlide>,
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
            anim_elapsed_ms: 0,
            prev_anim_elapsed_ms: 0,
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
            anim_elapsed_ms: 0,
            prev_anim_elapsed_ms: 0,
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
            self.prev_anim_elapsed_ms = self.anim_elapsed_ms;
            self.index = next;
            self.anim_elapsed_ms = 0;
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
                        self.prev_anim_elapsed_ms = self.anim_elapsed_ms;
                        self.index = index;
                        self.elapsed_ms = 0;
                        self.anim_elapsed_ms = 0;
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

    /// Ensure the slide at `index` is decoded and cached.
    fn load_cached_slide(&mut self, index: usize) {
        if self.canvas.contains_key(&index) {
            self.touch(index);
            return;
        }
        let slide = self.deck.slides.get(index).cloned();
        let entry = match slide {
            Some(slide) => match self.decode_slide(&slide) {
                Ok(entry) => entry,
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
                    CachedSlide::Single(Arc::new(self.backdrop()))
                }
            },
            None => CachedSlide::Single(Arc::new(self.backdrop())),
        };
        self.canvas.insert(index, entry);
        self.touch(index);
        while self.canvas.len() > CACHED_CANVASES {
            match self.order.pop_front() {
                Some(oldest) => {
                    self.canvas.remove(&oldest);
                }
                None => break,
            }
        }
    }

    /// The canvas the slide at the given index is drawn on at `anim_ms` (in BGRA order).
    fn canvas_of(&mut self, index: usize, anim_ms: u64) -> Arc<Vec<u8>> {
        self.load_cached_slide(index);
        let width = self.width;
        let height = self.height;
        let fit_mode = self.deck.fit_mode();
        let bg = self.deck.background_rgba();
        match self.canvas.get_mut(&index) {
            Some(CachedSlide::Single(canvas)) => canvas.clone(),
            Some(CachedSlide::Animated {
                frames,
                total_delay_ms,
                rendered,
            }) => {
                let frame_idx = select_animation_frame(frames, *total_delay_ms, anim_ms);
                if let Some((cached_idx, cached_canvas)) = rendered.as_ref() {
                    if *cached_idx == frame_idx {
                        return cached_canvas.clone();
                    }
                }
                let composed = frames
                    .get(frame_idx)
                    .and_then(|(frame, _)| compose_bgra_frame(frame, width, height, fit_mode, bg).ok())
                    .unwrap_or_else(|| make_backdrop(width, height, bg));
                let arc = Arc::new(composed);
                *rendered = Some((frame_idx, arc.clone()));
                arc
            }
            None => Arc::new(self.backdrop()),
        }
    }

    /// Note that a canvas was used, so the oldest one is dropped first.
    fn touch(&mut self, index: usize) {
        self.order.retain(|held| *held != index);
        self.order.push_back(index);
    }

    /// The backdrop the canvas shows when no slide covers it (in BGRA order).
    fn backdrop(&self) -> Vec<u8> {
        make_backdrop(self.width, self.height, self.deck.background_rgba())
    }

    /// Decode a slide into either a pre-composed single frame or a timed
    /// multi-frame animation cache entry.
    fn decode_slide(&self, slide: &Slide) -> R<CachedSlide> {
        let picture = crate::image_decode::decode_picture(&slide.path)?;
        if picture.frames.is_empty() {
            return Err(format!(
                "{}: the picture carries no frames",
                slide.path.display()
            ));
        }
        if picture.frames.len() == 1 {
            let first = &picture.frames[0];
            if first.width == 0 || first.height == 0 {
                return Err(format!(
                    "{}: the picture carries no pixels",
                    slide.path.display()
                ));
            }
            let source = Frame::from_bgra(
                first.width,
                first.height,
                0,
                rgba_to_bgra(&first.rgba),
            )?;
            let canvas = compose_bgra_frame(
                &source,
                self.width,
                self.height,
                self.deck.fit_mode(),
                self.deck.background_rgba(),
            )?;
            return Ok(CachedSlide::Single(Arc::new(canvas)));
        }
        let mut frames = Vec::with_capacity(picture.frames.len());
        let mut total_delay_ms = 0u64;
        for frame in picture.frames {
            if frame.width == 0 || frame.height == 0 {
                return Err(format!(
                    "{}: an animation frame carries no pixels",
                    slide.path.display()
                ));
            }
            let delay = frame.delay_ms.max(1);
            let bgra = Frame::from_bgra(frame.width, frame.height, 0, rgba_to_bgra(&frame.rgba))?;
            total_delay_ms = total_delay_ms.saturating_add(delay);
            frames.push((bgra, delay));
        }
        Ok(CachedSlide::Animated {
            frames,
            total_delay_ms,
            rendered: None,
        })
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

        if !self.paused {
            self.anim_elapsed_ms = self.anim_elapsed_ms.saturating_add(elapsed);
            if !self.finished {
                self.elapsed_ms = self.elapsed_ms.saturating_add(elapsed);
            }
        }
        // The deck moves on when the slide has held for its time.
        while !self.finished && self.elapsed_ms >= self.deck.duration_of(self.index) {
            let held = self.elapsed_ms - self.deck.duration_of(self.index);
            let old_index = self.index;
            if !self.move_to(self.travel()) {
                break;
            }
            self.elapsed_ms = held;
            if self.index != old_index {
                self.anim_elapsed_ms = held;
            }
        }

        let background = self.deck.background_rgba();
        let (kind, length) = self.deck.transition_of(self.index, background);
        let current = self.canvas_of(self.index, self.anim_elapsed_ms);
        let bgra = match self.previous {
            Some(previous)
                if previous != self.index && length > 0 && self.elapsed_ms < length =>
            {
                let before = self.canvas_of(previous, self.prev_anim_elapsed_ms);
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

fn make_backdrop(width: u32, height: u32, colour: [u8; 4]) -> Vec<u8> {
    let pixels = (width as usize) * (height as usize);
    let mut canvas = Vec::with_capacity(pixels * 4);
    for _ in 0..pixels {
        canvas.extend_from_slice(&[colour[2], colour[1], colour[0], colour[3]]);
    }
    canvas
}

fn select_animation_frame(frames: &[(Frame, u64)], total_delay_ms: u64, anim_ms: u64) -> usize {
    if frames.len() <= 1 || total_delay_ms == 0 {
        return 0;
    }
    let mut pos = anim_ms % total_delay_ms;
    for (idx, (_, delay)) in frames.iter().enumerate() {
        let d = (*delay).max(1);
        if pos < d {
            return idx;
        }
        pos -= d;
    }
    0
}

fn compose_bgra_frame(
    source: &Frame,
    dst_w: u32,
    dst_h: u32,
    fit_mode: FitMode,
    background: [u8; 4],
) -> R<Vec<u8>> {
    let (offset_x, offset_y, scaled_w, scaled_h) = fit_rect(
        source.width,
        source.height,
        dst_w,
        dst_h,
        fit_mode,
    );
    let scaled = if scaled_w == source.width && scaled_h == source.height {
        source.clone()
    } else {
        super::resize_bgra_frame(source, scaled_w, scaled_h, "lanczos")?
    };
    let mut canvas = make_backdrop(dst_w, dst_h, background);
    let canvas_w = dst_w as usize;
    let canvas_h = dst_h as usize;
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
                let sa = scaled.bgra[from + 3] as u32;
                if sa == 255 {
                    canvas[to..to + 4].copy_from_slice(&scaled.bgra[from..from + 4]);
                } else if sa > 0 {
                    let inv = 255 - sa;
                    for ch in 0..3 {
                        canvas[to + ch] = ((scaled.bgra[from + ch] as u32 * sa
                            + canvas[to + ch] as u32 * inv
                            + 127)
                            / 255) as u8;
                    }
                    canvas[to + 3] = 255;
                }
            }
        }
    }
    Ok(canvas)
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
