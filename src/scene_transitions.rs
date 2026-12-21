//! The changes of scene between the pictures a program shows, at sixteen-bit
//! internal precision: every blend, wipe and stinger is computed inside the
//! sixteen-bit domain, and the picture handed back to the caller is the only
//! place the domain is ever touched.
//!
//! Four parts, each usable on its own:
//!
//! 1. *Pictures* — the sixteen-bit picture, the color, the lift of an
//!    eight-bit picture into the domain and the lowering back down, and the
//!    sampling a luma matte of another size needs.
//! 2. *Changes of scene* — the kinds a program can hold: the cut, the
//!    cross-fade, the directional swipe and slide, the luma matte wipe with
//!    its configurable soft edge, the fade into a color, and the stinger
//!    with its clip, the moment the scene changes under the clip, the
//!    envelope of the clip and the plan for the sound.
//! 3. *The engine* — the change of scene itself: how long it lasts, its
//!    progress at any moment, its picture at any moment and the gains of
//!    the two sounds at that moment.
//! 4. *Presets* — the library of named changes of scene, which holds as
//!    many presets as the program defines.
//!
//! # Boundaries
//!
//! Every change is exact at its ends: at the first moment the picture is
//! the first scene and at the last moment it is the second, for the
//! cross-fade, every wipe, the luma wipe soft or hard, the fade into a
//! color and the stinger whose envelope opens and closes inside the
//! change. The middle of every change blends the two scenes, and a cut is
//! the second scene at once.
//!
//! # Numbers
//!
//! Every bound the module applies is one the caller supplies: the length of
//! the change, the soft edge of the wipe and of the luma matte, the moment
//! the stinger changes the scene under its clip, the envelope of the clip
//! and the length of the sound steps. The numbers the module states itself
//! are the facts of the domain: the width of the sixteen-bit scale, the
//! arithmetic of the lift and the lowering, the weights the broadcast
//! standard gives red, green and blue, and the middle of the fade into a
//! color, where the dip into the color is full. Nothing here starts a
//! program and nothing here holds unsafe code.

use std::collections::BTreeMap;

/// The result of an operation the module can refuse.
pub type R<T> = Result<T, String>;

/// The full scale of the sixteen-bit domain. Every sample, gain and luma
/// value of the module lives between zero and this number. This is a fact
/// of the domain, not a setting of the program.
pub const FULL_SCALE: u16 = u16::MAX;

/// Lifts one eight-bit sample into the sixteen-bit domain. Each step of the
/// narrow scale stands for two hundred and fifty-seven steps of the wide
/// one, so the narrow scale sits exactly on the wide one and comes back
/// down without losing a step.
pub fn lift8(sample: u8) -> u16 {
    (sample as u16) * 257
}

/// Lowers one sixteen-bit sample back to the eight-bit domain, rounded to
/// the nearest step.
pub fn lower16(sample: u16) -> u8 {
    (((sample as u32) * 255 + 32768) / 65535) as u8
}

// ---------------------------------------------------------------------------
// Pictures and colors
// ---------------------------------------------------------------------------

/// One color at the full precision of the domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Color {
    /// The red, green, blue and alpha samples, each between zero and
    /// [`FULL_SCALE`].
    pub rgba: [u16; 4],
}

impl Color {
    /// A color from four samples.
    pub fn new(r: u16, g: u16, b: u16, a: u16) -> Color {
        Color { rgba: [r, g, b, a] }
    }

    /// A fully opaque color from three eight-bit samples.
    pub fn from_rgb8(r: u8, g: u8, b: u8) -> Color {
        Color {
            rgba: [lift8(r), lift8(g), lift8(b), FULL_SCALE],
        }
    }

    /// A color from four eight-bit samples.
    pub fn from_rgba8(rgba: [u8; 4]) -> Color {
        Color {
            rgba: [lift8(rgba[0]), lift8(rgba[1]), lift8(rgba[2]), lift8(rgba[3])],
        }
    }

    /// The color brought back down to the eight-bit domain.
    pub fn to_rgba8(self) -> [u8; 4] {
        [
            lower16(self.rgba[0]),
            lower16(self.rgba[1]),
            lower16(self.rgba[2]),
            lower16(self.rgba[3]),
        ]
    }
}

/// A picture in the internal domain: a width, a height and the RGBA samples
/// of every pixel, each between zero and [`FULL_SCALE`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    width: u32,
    height: u32,
    samples: Vec<u16>,
}

impl Picture {
    /// A picture from its width, its height and its samples in row order.
    /// The sample count must be four times the pixel count.
    pub fn new(width: u32, height: u32, samples: Vec<u16>) -> R<Picture> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| "the picture is too large for its samples".to_string())?;
        if samples.len() != expected {
            return Err(format!(
                "a {}x{} picture carries {} samples, but {} were given",
                width,
                height,
                expected,
                samples.len()
            ));
        }
        Ok(Picture {
            width,
            height,
            samples,
        })
    }

    /// A picture lifted from eight-bit RGBA samples.
    pub fn from_rgba8(width: u32, height: u32, samples: &[u8]) -> R<Picture> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| "the picture is too large for its samples".to_string())?;
        if samples.len() != expected {
            return Err(format!(
                "a {}x{} picture carries {} samples, but {} were given",
                width,
                height,
                expected,
                samples.len()
            ));
        }
        let lifted = samples.iter().map(|&sample| lift8(sample)).collect();
        Ok(Picture {
            width,
            height,
            samples: lifted,
        })
    }

    /// A picture of one color, every pixel the same.
    pub fn solid(width: u32, height: u32, color: Color) -> Picture {
        let pixels = (width as usize) * (height as usize);
        let mut samples = Vec::with_capacity(pixels * 4);
        for _ in 0..pixels {
            samples.extend_from_slice(&color.rgba);
        }
        Picture {
            width,
            height,
            samples,
        }
    }

    /// The width of the picture in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The height of the picture in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The four samples of one pixel, or `None` when the pixel is outside
    /// the picture.
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u16; 4]> {
        if x < self.width && y < self.height {
            let at = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
            Some([
                self.samples[at],
                self.samples[at + 1],
                self.samples[at + 2],
                self.samples[at + 3],
            ])
        } else {
            None
        }
    }

    /// Sets the four samples of one pixel.
    pub fn put_pixel(&mut self, x: u32, y: u32, rgba: [u16; 4]) -> R<()> {
        if x < self.width && y < self.height {
            let at = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
            self.samples[at..at + 4].copy_from_slice(&rgba);
            Ok(())
        } else {
            Err(format!(
                "the pixel {}x{} is outside a {}x{} picture",
                x, y, self.width, self.height
            ))
        }
    }

    /// The picture brought back down to eight-bit RGBA.
    pub fn to_rgba8(&self) -> Vec<u8> {
        self.samples.iter().map(|&sample| lower16(sample)).collect()
    }

    /// The picture sampled onto a new size, one step at a time: every pixel
    /// of the new picture takes the pixel it lands on from the old one. No
    /// smoothing, so the light of the old picture survives exactly.
    pub fn resize_nearest(&self, width: u32, height: u32) -> Picture {
        let mut samples = Vec::with_capacity((width as usize) * (height as usize) * 4);
        for y in 0..height {
            let source_y = if self.height > 0 {
                ((y as u64) * (self.height as u64)) / (height as u64)
            } else {
                0
            };
            for x in 0..width {
                let source_x = if self.width > 0 {
                    ((x as u64) * (self.width as u64)) / (width as u64)
                } else {
                    0
                };
                let pixel = self
                    .pixel(source_x as u32, source_y as u32)
                    .unwrap_or([0; 4]);
                samples.extend_from_slice(&pixel);
            }
        }
        Picture {
            width,
            height,
            samples,
        }
    }
}

/// The light of a pixel on the zero-to-full scale, by the weights the
/// broadcast standard gives red, green and blue. The weights are a fact of
/// the domain, not a setting of the program.
fn luma_of(rgba: [u16; 4]) -> u16 {
    quantize16(
        0.2126 * rgba[0] as f64 + 0.7152 * rgba[1] as f64 + 0.0722 * rgba[2] as f64,
    )
}

// ---------------------------------------------------------------------------
// The direction of a travel
// ---------------------------------------------------------------------------

/// The way a wipe or a slide travels across the canvas. The new scene takes
/// the side the travel starts from: it comes in from that side and the old
/// scene is pushed out at the far side.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Direction {
    /// The travel runs to the right; the new scene comes in from the left.
    #[default]
    Right,
    /// The travel runs to the left; the new scene comes in from the right.
    Left,
    /// The travel runs down; the new scene comes in from the top.
    Down,
    /// The travel runs up; the new scene comes in from the bottom.
    Up,
}

impl Direction {
    /// The name the program stores the direction under.
    pub fn name(self) -> &'static str {
        match self {
            Direction::Right => "right",
            Direction::Left => "left",
            Direction::Down => "down",
            Direction::Up => "up",
        }
    }

    /// The direction a stored name names, if it names one.
    pub fn parse(name: &str) -> Option<Direction> {
        Some(match name {
            "right" => Direction::Right,
            "left" => Direction::Left,
            "down" => Direction::Down,
            "up" => Direction::Up,
            _ => return None,
        })
    }

    /// True when the travel runs along the width of the canvas.
    pub fn is_horizontal(self) -> bool {
        matches!(self, Direction::Left | Direction::Right)
    }

    /// The distance of a pixel from the edge the travel starts at, in
    /// pixels. The pixel nearest that edge stands at zero. The pixel must
    /// be inside a picture of the given size.
    pub fn edge_distance(self, x: u32, y: u32, width: u32, height: u32) -> u32 {
        match self {
            Direction::Right => x,
            Direction::Left => width - 1 - x,
            Direction::Down => y,
            Direction::Up => height - 1 - y,
        }
    }
}

// ---------------------------------------------------------------------------
// The shapes and the plans of the sound
// ---------------------------------------------------------------------------

/// The shape an audio ramp follows. Every shape runs from full on the
/// falling side to full on the rising side; the shapes differ in the pace
/// of the crossing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AudioShape {
    /// The gain moves at a constant rate.
    #[default]
    Linear,
    /// The gain moves so the two sides together carry constant power.
    EqualPower,
    /// The gain eases into and out of the crossing.
    Smooth,
}

impl AudioShape {
    /// The name the program stores the shape under.
    pub fn name(self) -> &'static str {
        match self {
            AudioShape::Linear => "linear",
            AudioShape::EqualPower => "equal_power",
            AudioShape::Smooth => "smooth",
        }
    }

    /// The shape a stored name names, if it names one.
    pub fn parse(name: &str) -> Option<AudioShape> {
        Some(match name {
            "linear" => AudioShape::Linear,
            "equal_power" => AudioShape::EqualPower,
            "smooth" => AudioShape::Smooth,
            _ => return None,
        })
    }

    /// The gain of the falling side at the progress `p`, which runs from 0
    /// to 1, on the zero-to-one scale.
    pub fn fall(self, p: f64) -> f64 {
        let p = p.clamp(0.0, 1.0);
        match self {
            AudioShape::Linear => 1.0 - p,
            AudioShape::EqualPower => (p * std::f64::consts::FRAC_PI_2).cos(),
            AudioShape::Smooth => 1.0 - p * p * (3.0 - 2.0 * p),
        }
    }

    /// The gain of the rising side at the progress `p`, which runs from 0
    /// to 1, on the zero-to-one scale.
    pub fn rise(self, p: f64) -> f64 {
        let p = p.clamp(0.0, 1.0);
        match self {
            AudioShape::Linear => p,
            AudioShape::EqualPower => (p * std::f64::consts::FRAC_PI_2).sin(),
            AudioShape::Smooth => p * p * (3.0 - 2.0 * p),
        }
    }
}

/// The plan for the sound as one scene gives way to the next. The gains the
/// plan hands back are sixteen-bit: [`FULL_SCALE`] is full sound and zero
/// is silence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AudioPlan {
    /// The outgoing sound falls while the incoming sound rises at the same
    /// time, across the whole change.
    CrossFade(AudioShape),
    /// The outgoing sound falls to silence, then the incoming sound rises.
    /// Each step lasts the given time; when the two steps do not fill the
    /// change, the sound is silent or full between them.
    FadeOutFadeIn {
        /// The shape each step follows.
        shape: AudioShape,
        /// How long the outgoing sound takes to fall to silence.
        fade_out_ms: u64,
        /// How long the incoming sound takes to rise to full.
        fade_in_ms: u64,
    },
    /// The sound does not change; both sides keep their full gain.
    #[default]
    Hold,
}

impl AudioPlan {
    /// The gains of the outgoing and the incoming sound at the given moment
    /// of a change that lasts the given time, each between zero and
    /// [`FULL_SCALE`]. A moment before the start keeps the gain at its
    /// beginning and a moment after the end holds it at its end.
    pub fn gains(self, elapsed_ms: u64, duration_ms: u64) -> (u16, u16) {
        match self {
            AudioPlan::CrossFade(shape) => {
                let p = if duration_ms == 0 {
                    1.0
                } else {
                    (elapsed_ms as f64 / duration_ms as f64).clamp(0.0, 1.0)
                };
                (
                    quantize16(shape.fall(p) * FULL_SCALE as f64),
                    quantize16(shape.rise(p) * FULL_SCALE as f64),
                )
            }
            AudioPlan::FadeOutFadeIn {
                shape,
                fade_out_ms,
                fade_in_ms,
            } => {
                let elapsed = elapsed_ms as f64;
                let fade_out = fade_out_ms as f64;
                let fade_in = fade_in_ms as f64;
                let out = if fade_out == 0.0 || elapsed >= fade_out {
                    0.0
                } else {
                    shape.fall(elapsed / fade_out)
                };
                let rise = if elapsed < fade_out {
                    0.0
                } else if fade_in == 0.0 {
                    1.0
                } else if elapsed >= fade_out + fade_in {
                    1.0
                } else {
                    shape.rise((elapsed - fade_out) / fade_in)
                };
                (
                    quantize16(out * FULL_SCALE as f64),
                    quantize16(rise * FULL_SCALE as f64),
                )
            }
            AudioPlan::Hold => (FULL_SCALE, FULL_SCALE),
        }
    }
}

// ---------------------------------------------------------------------------
// The stinger
// ---------------------------------------------------------------------------

/// The clip a stinger plays over the change of scene: pictures shown one
/// after another, each for the same time. The clip carries its own length;
/// the change of scene lasts exactly as long as the clip.
#[derive(Clone, Debug, PartialEq)]
pub struct StingerClip {
    frames: Vec<Picture>,
    frame_duration_ms: u64,
    duration_ms: u64,
}

impl StingerClip {
    /// A clip from pictures shown one after another. The clip holds at
    /// least one picture, every picture lasts at least one millisecond and
    /// every picture carries the same size.
    pub fn new(frames: Vec<Picture>, frame_duration_ms: u64) -> R<StingerClip> {
        let Some(first) = frames.first() else {
            return Err("a stinger clip holds at least one picture".to_string());
        };
        if frame_duration_ms == 0 {
            return Err("a stinger picture lasts at least one millisecond".to_string());
        }
        for (index, frame) in frames.iter().enumerate().skip(1) {
            if frame.width() != first.width() || frame.height() != first.height() {
                return Err(format!(
                    "stinger picture {} is {}x{} but the first is {}x{}",
                    index,
                    frame.width(),
                    frame.height(),
                    first.width(),
                    first.height()
                ));
            }
        }
        let duration_ms = match (frames.len() as u64).checked_mul(frame_duration_ms) {
            Some(duration) => duration,
            None => return Err("the clip is longer than the clock can carry".to_string()),
        };
        Ok(StingerClip {
            frames,
            frame_duration_ms,
            duration_ms,
        })
    }

    /// The pictures of the clip, in order.
    pub fn frames(&self) -> &[Picture] {
        &self.frames
    }

    /// How long one picture of the clip is shown.
    pub fn frame_duration_ms(&self) -> u64 {
        self.frame_duration_ms
    }

    /// How long the whole clip lasts.
    pub fn duration_ms(&self) -> u64 {
        self.duration_ms
    }

    /// The index of the picture shown at the given moment of the clip. The
    /// last picture is held once the clip has run out.
    pub fn frame_index_at(&self, elapsed_ms: u64) -> usize {
        let index = elapsed_ms / self.frame_duration_ms();
        if index >= self.frames.len() as u64 {
            self.frames.len() - 1
        } else {
            index as usize
        }
    }
}

/// A stinger played over a change of scene: the clip, the moment the scene
/// changes under the clip, the envelope that lifts and lowers the clip and
/// the plan for the sound.
#[derive(Clone, Debug, PartialEq)]
pub struct StingerSettings {
    /// The clip played over the change.
    pub media: StingerClip,
    /// The moment of the change, in milliseconds from its start, at which
    /// the scene under the clip changes from the first scene to the second.
    pub transition_point_ms: u64,
    /// How long the clip takes to lift from nothing to full, in
    /// milliseconds from the start of the clip.
    pub media_fade_in_ms: u64,
    /// How long the clip takes to fall from full to nothing, in
    /// milliseconds counted back from the end of the clip.
    pub media_fade_out_ms: u64,
    /// The plan for the sound during the change.
    pub audio: AudioPlan,
}

impl StingerSettings {
    /// A stinger over a change of scene. The scene must change under the
    /// clip no later than the end of the clip.
    pub fn new(
        media: StingerClip,
        transition_point_ms: u64,
        media_fade_in_ms: u64,
        media_fade_out_ms: u64,
        audio: AudioPlan,
    ) -> R<StingerSettings> {
        if transition_point_ms > media.duration_ms() {
            return Err(format!(
                "the stinger changes the scene at {} ms, after its {} ms clip has ended",
                transition_point_ms,
                media.duration_ms()
            ));
        }
        Ok(StingerSettings {
            media,
            transition_point_ms,
            media_fade_in_ms,
            media_fade_out_ms,
            audio,
        })
    }

    /// The coverage of the clip at the given moment of the clip, on the
    /// zero-to-one scale. The clip is fully covered between the two
    /// envelopes, nothing at the start when it fades in, and nothing at the
    /// end when it fades out or once the clip has run out.
    pub fn coverage_at(&self, elapsed_ms: u64) -> f64 {
        let duration = self.media.duration_ms() as f64;
        let elapsed = elapsed_ms as f64;
        let fade_in = self.media_fade_in_ms as f64;
        let fade_out = self.media_fade_out_ms as f64;
        let mut coverage = 1.0;
        if fade_in > 0.0 && elapsed < fade_in {
            coverage = (elapsed / fade_in).clamp(0.0, 1.0);
        }
        if fade_out > 0.0 && elapsed > duration - fade_out {
            coverage = coverage.min(((duration - elapsed) / fade_out).clamp(0.0, 1.0));
        }
        coverage.clamp(0.0, 1.0)
    }
}

// ---------------------------------------------------------------------------
// The changes of scene
// ---------------------------------------------------------------------------

/// The map of light a luma matte wipe follows. The new scene is shown where
/// the matte is dark and the old scene is kept where the matte is bright.
#[derive(Clone, Debug, PartialEq)]
pub enum LumaMatte {
    /// A ramp of light that runs from the edge the travel starts at to the
    /// far edge, along the given direction.
    Ramp(Direction),
    /// A picture whose light decides what is shown. A picture of another
    /// size is sampled onto the canvas one step at a time.
    Pattern(Picture),
}

/// The kind of change of scene a program can hold.
#[derive(Clone, Debug, PartialEq)]
pub enum TransitionKind {
    /// The new scene is shown at once. A cut carries no time.
    Cut,
    /// The two scenes are mixed into each other, pixel by pixel.
    CrossFade,
    /// An edge crosses the canvas and the new scene comes in behind it.
    Swipe {
        /// The way the edge travels.
        direction: Direction,
        /// The width of the soft edge, in pixels. Zero is a hard edge.
        softness_px: u32,
    },
    /// The two scenes slide across each other: the old scene is pushed out
    /// at the far side of the travel and the new scene takes its place.
    Slide {
        /// The way the old scene travels out.
        direction: Direction,
    },
    /// The new scene slides in over the old scene, which stays where it is
    /// and is covered as the new scene comes in.
    SlideOver {
        /// The way the new scene travels in.
        direction: Direction,
    },
    /// A circle opens or closes over the picture: the new scene is shown
    /// inside the circle when the circle opens, and outside it when the
    /// circle closes.
    Iris {
        /// The circle opens rather than closes.
        open: bool,
        /// The width of the soft edge of the circle, in pixels. Zero is a
        /// hard edge.
        softness_px: u32,
    },
    /// A map of light decides which part of the new scene is shown.
    LumaWipe {
        /// The map of light.
        matte: LumaMatte,
        /// The width of the soft edge, in pixels of the matte's travel: the
        /// width or the height of the canvas along the ramp, and the longer
        /// side of the canvas for a picture matte. Zero is a hard edge.
        softness_px: u32,
    },
    /// The first scene fades into a color and the color fades into the
    /// second.
    FadeToColor {
        /// The color the picture dips into. The opacity of the color sets
        /// how far the picture dips; an opaque color dips all the way.
        color: Color,
    },
    /// A clip is played over the change of scene.
    Stinger {
        /// The stinger carried by the change.
        stinger: StingerSettings,
    },
}

impl TransitionKind {
    /// The name the program stores the kind under.
    pub fn name(&self) -> &'static str {
        match self {
            TransitionKind::Cut => "cut",
            TransitionKind::CrossFade => "cross_fade",
            TransitionKind::Swipe { .. } => "swipe",
            TransitionKind::Slide { .. } => "slide",
            TransitionKind::SlideOver { .. } => "slide_over",
            TransitionKind::Iris { .. } => "iris",
            TransitionKind::LumaWipe { .. } => "luma_wipe",
            TransitionKind::FadeToColor { .. } => "fade_to_color",
            TransitionKind::Stinger { .. } => "stinger",
        }
    }
}

/// A change of scene: its kind and how long it takes.
#[derive(Clone, Debug, PartialEq)]
pub struct Transition {
    /// The kind of change.
    pub kind: TransitionKind,
    /// How long the change takes, in milliseconds. A cut takes no time
    /// whatever this field holds, and a stinger lasts as long as its clip.
    pub duration_ms: u64,
}

impl Transition {
    /// A change of scene of the given kind and length.
    pub fn new(kind: TransitionKind, duration_ms: u64) -> Transition {
        Transition { kind, duration_ms }
    }

    /// How long the change takes, in milliseconds. A cut takes no time; a
    /// stinger lasts as long as its clip; every other kind lasts the time
    /// it was given.
    pub fn duration_of(&self) -> u64 {
        match &self.kind {
            TransitionKind::Cut => 0,
            TransitionKind::Stinger { stinger } => stinger.media.duration_ms(),
            _ => self.duration_ms,
        }
    }
}

/// A change of scene between two pictures, ready to be rendered at any
/// moment of the change. All of the arithmetic of the module happens inside
/// the change; the picture handed back is the only place the domain is
/// touched.
#[derive(Clone, Debug)]
pub struct SceneChange {
    from: Picture,
    to: Picture,
    transition: Transition,
}

impl SceneChange {
    /// A change between two pictures of the same size.
    pub fn new(from: Picture, to: Picture, transition: Transition) -> R<SceneChange> {
        if from.width() != to.width() || from.height() != to.height() {
            return Err(format!(
                "the first scene is {}x{} and the second is {}x{}",
                from.width(),
                from.height(),
                to.width(),
                to.height()
            ));
        }
        Ok(SceneChange {
            from,
            to,
            transition,
        })
    }

    /// How long the change takes, in milliseconds.
    pub fn duration_ms(&self) -> u64 {
        self.transition.duration_of()
    }

    /// The progress of the change at the given moment, on the zero-to-one
    /// scale. A moment before the start stands at zero and a moment after
    /// the end stands at one. A change that carries no time stands at one.
    pub fn progress(&self, elapsed_ms: u64) -> f64 {
        let duration = self.duration_ms();
        if duration == 0 {
            return 1.0;
        }
        (elapsed_ms as f64 / duration as f64).clamp(0.0, 1.0)
    }

    /// True when the change has run its course.
    pub fn is_complete(&self, elapsed_ms: u64) -> bool {
        self.progress(elapsed_ms) >= 1.0
    }

    /// The gains of the outgoing and the incoming sound at the given
    /// moment, each between zero and [`FULL_SCALE`]. Only the stinger
    /// carries a plan for the sound; every other change leaves both sides
    /// at full.
    pub fn audio_gains(&self, elapsed_ms: u64) -> (u16, u16) {
        match &self.transition.kind {
            TransitionKind::Stinger { stinger } => {
                stinger.audio.gains(elapsed_ms, self.duration_ms())
            }
            _ => (FULL_SCALE, FULL_SCALE),
        }
    }

    /// The picture of the change at the given moment.
    pub fn render(&self, elapsed_ms: u64) -> Picture {
        let t = self.progress(elapsed_ms);
        match &self.transition.kind {
            TransitionKind::Cut => self.to.clone(),
            TransitionKind::CrossFade => render_cross_fade(&self.from, &self.to, t),
            TransitionKind::Swipe {
                direction,
                softness_px,
            } => render_swipe(&self.from, &self.to, t, *direction, *softness_px),
            TransitionKind::Slide { direction } => {
                render_slide(&self.from, &self.to, t, *direction)
            }
            TransitionKind::SlideOver { direction } => {
                render_slide_over(&self.from, &self.to, t, *direction)
            }
            TransitionKind::Iris { open, softness_px } => {
                render_iris(&self.from, &self.to, t, *open, *softness_px)
            }
            TransitionKind::LumaWipe { matte, softness_px } => {
                render_luma_wipe(&self.from, &self.to, t, matte, *softness_px)
            }
            TransitionKind::FadeToColor { color } => {
                render_fade_to_color(&self.from, &self.to, t, *color)
            }
            TransitionKind::Stinger { stinger } => {
                render_stinger(&self.from, &self.to, stinger, elapsed_ms)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The rendering of the changes
// ---------------------------------------------------------------------------

/// One value of the internal domain, rounded to the nearest step and held
/// inside the domain.
fn quantize16(value: f64) -> u16 {
    value.round().clamp(0.0, FULL_SCALE as f64) as u16
}

/// One sample mixed between two samples, rounded to the nearest step. The
/// amount runs from zero, which keeps the first sample, to one, which takes
/// the second.
fn mix16(first: u16, second: u16, amount: f64) -> u16 {
    if amount <= 0.0 {
        first
    } else if amount >= 1.0 {
        second
    } else {
        quantize16(first as f64 * (1.0 - amount) + second as f64 * amount)
    }
}

/// The clip pixel over the scene pixel, by the source-over rule: the clip
/// carries its own alpha under the coverage of its envelope, and the scene
/// shows through by what is left.
fn composite_over(scene: [u16; 4], clip: [u16; 4], coverage: f64) -> [u16; 4] {
    let alpha = ((clip[3] as f64) * coverage / FULL_SCALE as f64).clamp(0.0, 1.0);
    let scene_alpha = scene[3] as f64 / FULL_SCALE as f64;
    let mut out = [0u16; 4];
    for channel in 0..3 {
        out[channel] = quantize16(clip[channel] as f64 * alpha + scene[channel] as f64 * (1.0 - alpha));
    }
    out[3] = quantize16((alpha + scene_alpha * (1.0 - alpha)) * FULL_SCALE as f64);
    out
}

/// The cross-fade: every pixel of the first scene is mixed into the matching
/// pixel of the second, by the same amount.
fn render_cross_fade(from: &Picture, to: &Picture, t: f64) -> Picture {
    let width = from.width();
    let height = from.height();
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        for x in 0..width {
            let at = ((y as usize) * (width as usize) + (x as usize)) * 4;
            for channel in 0..4 {
                out.push(mix16(
                    from.samples[at + channel],
                    to.samples[at + channel],
                    t,
                ));
            }
        }
    }
    Picture {
        width,
        height,
        samples: out,
    }
}

/// The swipe: an edge crosses the canvas and the new scene comes in behind
/// it. The edge travels the full span of the canvas plus the soft edge, so
/// the first moment keeps the whole first scene and the last moment keeps
/// the whole second, soft edge or hard.
fn render_swipe(
    from: &Picture,
    to: &Picture,
    t: f64,
    direction: Direction,
    softness_px: u32,
) -> Picture {
    let width = from.width();
    let height = from.height();
    let span = (if direction.is_horizontal() {
        width
    } else {
        height
    }) as f64;
    let softness = softness_px as f64;
    let edge = t * (span + softness);
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        for x in 0..width {
            let distance = direction.edge_distance(x, y, width, height) as f64;
            let amount = if softness <= 0.0 {
                if edge > distance {
                    1.0
                } else {
                    0.0
                }
            } else {
                ((edge - distance) / softness).clamp(0.0, 1.0)
            };
            let at = ((y as usize) * (width as usize) + (x as usize)) * 4;
            for channel in 0..4 {
                out.push(mix16(
                    from.samples[at + channel],
                    to.samples[at + channel],
                    amount,
                ));
            }
        }
    }
    Picture {
        width,
        height,
        samples: out,
    }
}

/// The slide: the old scene is pushed out at the far side of the travel and
/// the new scene takes its place from the side the travel starts at. The
/// two scenes always cover the whole canvas between them.
fn render_slide(from: &Picture, to: &Picture, t: f64, direction: Direction) -> Picture {
    let width = from.width() as i64;
    let height = from.height() as i64;
    let span = if direction.is_horizontal() { width } else { height };
    let offset = (t * span as f64).round() as i64;
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        for x in 0..width {
            let pixel = match direction {
                Direction::Right => {
                    if x >= offset {
                        from.pixel((x - offset) as u32, y as u32).unwrap_or([0; 4])
                    } else {
                        to.pixel((x - offset + span) as u32, y as u32).unwrap_or([0; 4])
                    }
                }
                Direction::Left => {
                    if x + offset < width {
                        from.pixel((x + offset) as u32, y as u32).unwrap_or([0; 4])
                    } else {
                        to.pixel((x + offset - span) as u32, y as u32).unwrap_or([0; 4])
                    }
                }
                Direction::Down => {
                    if y >= offset {
                        from.pixel(x as u32, (y - offset) as u32).unwrap_or([0; 4])
                    } else {
                        to.pixel(x as u32, (y - offset + span) as u32).unwrap_or([0; 4])
                    }
                }
                Direction::Up => {
                    if y + offset < height {
                        from.pixel(x as u32, (y + offset) as u32).unwrap_or([0; 4])
                    } else {
                        to.pixel(x as u32, (y + offset - span) as u32).unwrap_or([0; 4])
                    }
                }
            };
            out.extend_from_slice(&pixel);
        }
    }
    Picture {
        width: width as u32,
        height: height as u32,
        samples: out,
    }
}

/// The slide over: the new scene slides in over the old scene, which stays
/// where it is. The old scene is only covered, never moved, so the two
/// scenes always cover the whole canvas between them.
fn render_slide_over(from: &Picture, to: &Picture, t: f64, direction: Direction) -> Picture {
    let width = from.width() as i64;
    let height = from.height() as i64;
    let span = if direction.is_horizontal() { width } else { height };
    let offset = (t * span as f64).round() as i64;
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        for x in 0..width {
            let pixel = match direction {
                Direction::Right => {
                    if x < offset {
                        to.pixel((x - offset + span) as u32, y as u32).unwrap_or([0; 4])
                    } else {
                        from.pixel(x as u32, y as u32).unwrap_or([0; 4])
                    }
                }
                Direction::Left => {
                    if x + offset >= width {
                        to.pixel((x + offset - span) as u32, y as u32).unwrap_or([0; 4])
                    } else {
                        from.pixel(x as u32, y as u32).unwrap_or([0; 4])
                    }
                }
                Direction::Down => {
                    if y < offset {
                        to.pixel(x as u32, (y - offset + span) as u32).unwrap_or([0; 4])
                    } else {
                        from.pixel(x as u32, y as u32).unwrap_or([0; 4])
                    }
                }
                Direction::Up => {
                    if y + offset >= height {
                        to.pixel(x as u32, (y + offset - span) as u32).unwrap_or([0; 4])
                    } else {
                        from.pixel(x as u32, y as u32).unwrap_or([0; 4])
                    }
                }
            };
            out.extend_from_slice(&pixel);
        }
    }
    Picture {
        width: width as u32,
        height: height as u32,
        samples: out,
    }
}

/// The iris: a circle opens or closes over the picture. The circle grows
/// from the middle of the canvas when it opens and shrinks into it when it
/// closes. The new scene is shown inside the circle when it opens and
/// outside it when it closes, so the first moment keeps the whole first
/// scene and the last moment keeps the whole second, soft edge or hard.
fn render_iris(
    from: &Picture,
    to: &Picture,
    t: f64,
    open: bool,
    softness_px: u32,
) -> Picture {
    let width = from.width() as f64;
    let height = from.height() as f64;
    let softness = softness_px as f64;
    let centre_x = width / 2.0;
    let centre_y = height / 2.0;
    let farthest = (centre_x * centre_x + centre_y * centre_y).sqrt();
    let radius = if open { t * farthest } else { (1.0 - t) * farthest };
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..from.height() {
        for x in 0..from.width() {
            let delta_x = x as f64 + 0.5 - centre_x;
            let delta_y = y as f64 + 0.5 - centre_y;
            let distance = (delta_x * delta_x + delta_y * delta_y).sqrt();
            // The cover of the circle at this distance: one inside the
            // circle, none outside it, and a soft edge between the two.
            let cover = if softness <= 0.0 {
                if distance <= radius {
                    1.0
                } else {
                    0.0
                }
            } else {
                let step = ((radius + softness - distance) / (2.0 * softness)).clamp(0.0, 1.0);
                step * step * (3.0 - 2.0 * step)
            };
            let amount = if open { cover } else { 1.0 - cover };
            let at = ((y as usize) * (from.width() as usize) + (x as usize)) * 4;
            for channel in 0..4 {
                out.push(mix16(
                    from.samples[at + channel],
                    to.samples[at + channel],
                    amount,
                ));
            }
        }
    }
    Picture {
        width: from.width(),
        height: from.height(),
        samples: out,
    }
}

/// The luma matte wipe: the map of light decides which part of the new
/// scene is shown, and the new scene is shown where the matte is dark. The
/// threshold travels from below the dark end of the matte to above its
/// bright end, so the first moment keeps the whole first scene and the last
/// moment keeps the whole second, soft edge or hard.
fn render_luma_wipe(
    from: &Picture,
    to: &Picture,
    t: f64,
    matte: &LumaMatte,
    softness_px: u32,
) -> Picture {
    let width = from.width();
    let height = from.height();

    // The light of the matte on the canvas, when the matte is a picture,
    // and the span the soft edge is measured against.
    let pattern_plane = match matte {
        LumaMatte::Pattern(picture) => {
            let sampled = if picture.width() == width && picture.height() == height {
                picture.clone()
            } else {
                picture.resize_nearest(width, height)
            };
            let mut plane = Vec::with_capacity((width as usize) * (height as usize));
            for y in 0..height {
                for x in 0..width {
                    plane.push(luma_of(sampled.pixel(x, y).unwrap_or([0; 4])));
                }
            }
            Some(plane)
        }
        LumaMatte::Ramp(_) => None,
    };
    let travel_span = match matte {
        LumaMatte::Ramp(direction) => {
            if direction.is_horizontal() {
                width
            } else {
                height
            }
        }
        LumaMatte::Pattern(_) => width.max(height),
    } as f64;
    let softness = softness_px as f64;
    let soft = if travel_span > 0.0 {
        softness / travel_span
    } else {
        softness
    };

    // The threshold of the reveal, which travels from below the dark end
    // of the matte to above its bright end.
    let threshold = t * (1.0 + soft) - 0.5 * soft;

    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        for x in 0..width {
            let value = match &pattern_plane {
                Some(plane) => {
                    plane[(y as usize) * (width as usize) + (x as usize)] as f64
                        / FULL_SCALE as f64
                }
                None => {
                    let direction = match matte {
                        LumaMatte::Ramp(direction) => *direction,
                        LumaMatte::Pattern(_) => Direction::Right,
                    };
                    let span = if direction.is_horizontal() { width } else { height };
                    let distance = direction.edge_distance(x, y, width, height);
                    if span > 1 {
                        distance as f64 / (span - 1) as f64
                    } else {
                        0.0
                    }
                }
            };
            let amount = if soft <= 0.0 {
                // A hard edge has no band to blur: at the two boundary
                // moments the whole picture is one scene or the other, and
                // in between the new scene is shown where the matte is
                // darker than the threshold.
                if t <= 0.0 {
                    0.0
                } else if t >= 1.0 {
                    1.0
                } else if value < threshold {
                    1.0
                } else {
                    0.0
                }
            } else {
                ((threshold - value) / soft + 0.5).clamp(0.0, 1.0)
            };
            let at = ((y as usize) * (width as usize) + (x as usize)) * 4;
            for channel in 0..4 {
                out.push(mix16(
                    from.samples[at + channel],
                    to.samples[at + channel],
                    amount,
                ));
            }
        }
    }
    Picture {
        width,
        height,
        samples: out,
    }
}

/// The fade into a color: the first scene fades into the color and the
/// color fades into the second, meeting at the middle of the change, where
/// the dip into the color is full. The opacity of the color sets how far
/// the picture dips into it, on every sample the color carries.
fn render_fade_to_color(from: &Picture, to: &Picture, t: f64, color: Color) -> Picture {
    let peak = color.rgba[3] as f64 / FULL_SCALE as f64;
    let target = color.rgba;
    let width = from.width();
    let height = from.height();
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        for x in 0..width {
            let at = ((y as usize) * (width as usize) + (x as usize)) * 4;
            // The dip: nothing at either end of the change, full at the
            // middle of it.
            let dip = if t <= 0.5 { 2.0 * t } else { 2.0 * (1.0 - t) };
            let amount = dip * peak;
            for channel in 0..4 {
                // Each leg mixes its scene toward the color, so the dip is
                // zero at both ends of the change and full in the middle.
                let (first, second) = if t <= 0.5 {
                    (from.samples[at + channel], target[channel])
                } else {
                    (to.samples[at + channel], target[channel])
                };
                out.push(mix16(first, second, amount));
            }
        }
    }
    Picture {
        width,
        height,
        samples: out,
    }
}

/// The stinger: the clip is played over the change, and the scene under the
/// clip changes from the first scene to the second at the transition point.
/// The clip is composited by its own alpha under the coverage of its
/// envelope, so the first and the last moment of the change show the scene
/// alone whenever the envelope opens and closes inside the change.
fn render_stinger(
    from: &Picture,
    to: &Picture,
    stinger: &StingerSettings,
    elapsed_ms: u64,
) -> Picture {
    let mut canvas = if elapsed_ms >= stinger.transition_point_ms {
        to.clone()
    } else {
        from.clone()
    };
    let coverage = stinger.coverage_at(elapsed_ms);
    if coverage <= 0.0 {
        return canvas;
    }
    let clip = &stinger.media.frames()[stinger.media.frame_index_at(elapsed_ms)];
    let canvas_width = canvas.width() as i64;
    let canvas_height = canvas.height() as i64;
    let offset_x = (canvas_width - clip.width() as i64) / 2;
    let offset_y = (canvas_height - clip.height() as i64) / 2;
    for y in 0..clip.height() as i64 {
        let canvas_y = offset_y + y;
        if canvas_y < 0 || canvas_y >= canvas_height {
            continue;
        }
        for x in 0..clip.width() as i64 {
            let canvas_x = offset_x + x;
            if canvas_x < 0 || canvas_x >= canvas_width {
                continue;
            }
            let scene = canvas
                .pixel(canvas_x as u32, canvas_y as u32)
                .unwrap_or([0; 4]);
            let clip_pixel = clip.pixel(x as u32, y as u32).unwrap_or([0; 4]);
            let mixed = composite_over(scene, clip_pixel, coverage);
            let _ = canvas.put_pixel(canvas_x as u32, canvas_y as u32, mixed);
        }
    }
    canvas
}

// ---------------------------------------------------------------------------
// The presets
// ---------------------------------------------------------------------------

/// Named changes of scene kept by the program. The library holds as many
/// presets as the program defines and caps nothing: every preset carries
/// whatever length and whatever kind the program gives it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PresetLibrary {
    presets: BTreeMap<String, Transition>,
}

impl PresetLibrary {
    /// An empty library.
    pub fn new() -> PresetLibrary {
        PresetLibrary::default()
    }

    /// Defines a preset, replacing any preset already held under the name.
    pub fn define(&mut self, name: &str, transition: Transition) -> R<()> {
        if name.is_empty() {
            return Err("a preset is named".to_string());
        }
        self.presets.insert(name.to_owned(), transition);
        Ok(())
    }

    /// The preset held under the name, if the library holds one.
    pub fn get(&self, name: &str) -> Option<&Transition> {
        self.presets.get(name)
    }

    /// Takes the preset held under the name out of the library, if the
    /// library holds one.
    pub fn remove(&mut self, name: &str) -> Option<Transition> {
        self.presets.remove(name)
    }

    /// The names the library holds, in order.
    pub fn names(&self) -> Vec<&str> {
        self.presets.keys().map(|name| name.as_str()).collect()
    }

    /// How many presets the library holds.
    pub fn len(&self) -> usize {
        self.presets.len()
    }

    /// True when the library holds no preset.
    pub fn is_empty(&self) -> bool {
        self.presets.is_empty()
    }
}