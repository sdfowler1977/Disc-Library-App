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
            rgba: [
                lift8(rgba[0]),
                lift8(rgba[1]),
                lift8(rgba[2]),
                lift8(rgba[3]),
            ],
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
#[derive(Clone, Debug)]
pub struct Picture {
    width: u32,
    height: u32,
    samples: Samples,
}

// Video frames remain packed at source precision until sampled. A write
// materializes a wide plane so editing never quantizes a 16-bit value.
#[derive(Clone, Debug)]
enum Samples {
    Wide(Vec<u16>),
    Packed(Vec<u8>),
}

impl Eq for Picture {}
impl PartialEq for Picture {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && (0..self.width as usize * self.height as usize)
                .all(|i| self.read(i) == other.read(i))
    }
}

impl Picture {
    /// Borrow interleaved RGBA without lowering the compositing precision.
    pub fn samples(&self) -> std::borrow::Cow<'_, [u16]> {
        match &self.samples {
            Samples::Wide(data) => std::borrow::Cow::Borrowed(data),
            Samples::Packed(data) => {
                std::borrow::Cow::Owned(data.iter().copied().map(lift8).collect())
            }
        }
    }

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
            samples: Samples::Wide(samples),
        })
    }

    /// A picture lifted from eight-bit RGBA samples.
    pub fn from_rgba8(width: u32, height: u32, samples: &[u8]) -> R<Picture> {
        Self::from_packed(width, height, samples.to_vec())
    }

    /// Adopt an already decoded plane without duplicating the video buffer.
    pub fn from_packed(width: u32, height: u32, samples: Vec<u8>) -> R<Picture> {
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
            samples: Samples::Packed(samples),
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
            samples: Samples::Wide(samples),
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
            Some(self.read(y as usize * self.width as usize + x as usize))
        } else {
            None
        }
    }

    fn read(&self, i: usize) -> [u16; 4] {
        let at = i * 4;
        match &self.samples {
            Samples::Wide(data) => data[at..at + 4].try_into().unwrap(),
            Samples::Packed(data) => std::array::from_fn(|c| lift8(data[at + c])),
        }
    }

    /// Sets the four samples of one pixel.
    pub fn put_pixel(&mut self, x: u32, y: u32, rgba: [u16; 4]) -> R<()> {
        if x < self.width && y < self.height {
            let at = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
            if let Samples::Packed(bytes) = &self.samples {
                self.samples = Samples::Wide(bytes.iter().copied().map(lift8).collect());
            }
            if let Samples::Wide(samples) = &mut self.samples {
                samples[at..at + 4].copy_from_slice(&rgba);
            }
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
        match &self.samples {
            Samples::Packed(data) => data.clone(),
            Samples::Wide(data) => data.iter().copied().map(lower16).collect(),
        }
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
            samples: Samples::Wide(samples),
        }
    }
}

/// The light of a pixel on the zero-to-full scale, by the weights the
/// broadcast standard gives red, green and blue. The weights are a fact of
/// the domain, not a setting of the program.
fn luma_of(rgba: [u16; 4]) -> u16 {
    quantize16(0.2126 * rgba[0] as f64 + 0.7152 * rgba[1] as f64 + 0.0722 * rgba[2] as f64)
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
    /// Switch the scene buses at the cut without an amplitude ramp.
    Switch { point_ms: u64 },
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
        self.gains_at(elapsed_ms as f64, duration_ms)
    }

    /// Fractional milliseconds keep PCM envelopes sample-accurate between video frames.
    pub fn gains_at(self, elapsed_ms: f64, duration_ms: u64) -> (u16, u16) {
        match self {
            AudioPlan::Switch { point_ms } => {
                if elapsed_ms < point_ms as f64 {
                    (FULL_SCALE, 0)
                } else {
                    (0, FULL_SCALE)
                }
            }
            AudioPlan::CrossFade(shape) => {
                let p = if duration_ms == 0 {
                    1.0
                } else {
                    (elapsed_ms / duration_ms as f64).clamp(0.0, 1.0)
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
                let elapsed = elapsed_ms;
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
    rate: Option<(u32, u32)>,
    fit_canvas: bool,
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
        if first.width == 0 || first.height == 0 {
            return Err("A stinger needs a nonempty picture".into());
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
            rate: None,
            fit_canvas: false,
        })
    }

    /// A full-canvas video overlay. Keep its rational time base all the way to
    /// frame selection, including rates such as 30000/1001.
    pub fn video(frames: Vec<Picture>, rate: (u32, u32)) -> R<Self> {
        let (num, den) = rate;
        if num == 0 || den == 0 {
            return Err("A stinger needs a positive frame rate".into());
        }
        let mut clip = Self::new(frames, 1)?;
        let scale = u128::from(den) * 1000;
        clip.duration_ms =
            u64::try_from((clip.frames.len() as u128 * scale).div_ceil(u128::from(num)))
                .map_err(|_| "Stinger duration overflow")?;
        clip.frame_duration_ms = scale.div_ceil(u128::from(num)) as u64;
        clip.rate = Some(rate);
        clip.fit_canvas = true;
        Ok(clip)
    }

    /// Stretch the whole video to a manual duration without rounding individual frames.
    pub fn set_duration(&mut self, ms: u64) -> R<()> {
        if ms == 0 {
            return Err("A stinger clip needs a positive duration".into());
        }
        self.rate = None;
        self.duration_ms = ms;
        self.frame_duration_ms = ms.div_ceil(self.frames.len() as u64);
        Ok(())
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
        if let Some((num, den)) = self.rate {
            let index = u128::from(elapsed_ms) * u128::from(num) / (1000 * u128::from(den));
            return index.min((self.frames.len() - 1) as u128) as usize;
        }
        let index =
            u128::from(elapsed_ms) * self.frames.len() as u128 / u128::from(self.duration_ms);
        index.min((self.frames.len() - 1) as u128) as usize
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
        if elapsed_ms >= self.media.duration_ms() {
            return 0.0;
        }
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

    /// Exclusive scene sources crossfade unless the overlay specifies another plan.
    pub fn scene_audio(&self) -> AudioPlan {
        match &self.kind {
            TransitionKind::Stinger { stinger } => stinger.audio,
            _ => AudioPlan::CrossFade(AudioShape::Linear),
        }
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
        let (width, height) = (self.from.width, self.from.height);
        let mut samples = vec![0; width as usize * height as usize * 4];
        self.transition.paint(
            width,
            height,
            elapsed_ms,
            &mut samples,
            |next, i| {
                let source = if next { &self.to } else { &self.from };
                source.read(i)
            },
            |dst, rgba| dst.copy_from_slice(&rgba),
        );
        Picture {
            width,
            height,
            samples: Samples::Wide(samples),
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
    if alpha == 0.0 {
        return scene;
    }
    let remainder = scene_alpha * (1.0 - alpha);
    let out_alpha = alpha + remainder;
    let mut out = [0u16; 4];
    for channel in 0..3 {
        out[channel] = quantize16(
            (clip[channel] as f64 * alpha + scene[channel] as f64 * remainder) / out_alpha,
        );
    }
    out[3] = quantize16(out_alpha * FULL_SCALE as f64);
    out
}

impl Transition {
    /// Render directly into interleaved studio pixels. Only sampled pixels are
    /// lifted to 16 bits. No temporary full-size RGBA conversions or clip copies.
    pub fn render_bgra(
        &self,
        width: u32,
        height: u32,
        from: &[u8],
        to: &[u8],
        elapsed_ms: u64,
    ) -> R<Vec<u8>> {
        let size = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or("Transition canvas overflow")?;
        if size == 0 || from.len() != size || to.len() != size {
            return Err("Transition frames do not match the canvas".into());
        }
        let mut out = Vec::new();
        out.try_reserve_exact(size)
            .map_err(|e| format!("Transition canvas: {e}"))?;
        out.resize(size, 0);
        self.paint(
            width,
            height,
            elapsed_ms,
            &mut out,
            |next, i| {
                let buf = if next { to } else { from };
                let at = i * 4;
                [
                    lift8(buf[at + 2]),
                    lift8(buf[at + 1]),
                    lift8(buf[at]),
                    lift8(buf[at + 3]),
                ]
            },
            |dst, [r, g, b, a]| {
                dst.copy_from_slice(&[lower16(b), lower16(g), lower16(r), lower16(a)])
            },
        );
        Ok(out)
    }

    /// The same kernel serves 16-bit pictures and the live BGRA transport.
    fn paint<T: Send>(
        &self,
        width: u32,
        height: u32,
        elapsed_ms: u64,
        out: &mut [T],
        read: impl Fn(bool, usize) -> [u16; 4] + Sync,
        write: impl Fn(&mut [T], [u16; 4]) + Sync,
    ) {
        let duration = self.duration_of();
        let t = if duration == 0 {
            1.0
        } else {
            (elapsed_ms as f64 / duration as f64).min(1.0)
        };
        let span = |d: Direction| if d.is_horizontal() { width } else { height };
        let at = |x: u32, y: u32| y as usize * width as usize + x as usize;
        let mix =
            |a: [u16; 4], b: [u16; 4], amount| std::array::from_fn(|c| mix16(a[c], b[c], amount));
        let blend = |i, amount| {
            if amount <= 0.0 {
                read(false, i)
            } else if amount >= 1.0 {
                read(true, i)
            } else {
                mix(read(false, i), read(true, i), amount)
            }
        };
        let paint = |pixel: &(dyn Fn(usize, u32, u32) -> [u16; 4] + Sync), out: &mut [T]| {
            parallel_pixels(out, |i, dst| {
                let x = (i % width as usize) as u32;
                let y = (i / width as usize) as u32;
                write(dst, pixel(i, x, y));
            });
        };
        if elapsed_ms >= duration {
            return parallel_pixels(out, |i, dst| write(dst, read(true, i)));
        }
        match &self.kind {
            TransitionKind::Cut => unreachable!("cuts have zero duration"),
            TransitionKind::CrossFade => parallel_pixels(out, |i, dst| write(dst, blend(i, t))),
            TransitionKind::FadeToColor { color } => {
                let amount =
                    2.0 * t.min(1.0 - t) * f64::from(color.rgba[3]) / f64::from(FULL_SCALE);
                parallel_pixels(out, |i, dst| {
                    write(dst, mix(read(t > 0.5, i), color.rgba, amount))
                });
            }
            TransitionKind::Swipe {
                direction,
                softness_px,
            } => {
                let soft = f64::from(*softness_px);
                let edge = t * (f64::from(span(*direction)) + soft);
                paint(
                    &|i, x, y| {
                        let delta = edge - f64::from(direction.edge_distance(x, y, width, height));
                        if soft == 0.0 {
                            read(delta > 0.0, i)
                        } else {
                            blend(i, delta / soft)
                        }
                    },
                    out,
                );
            }
            TransitionKind::Slide { direction } => {
                let len = span(*direction);
                let offset = (t * f64::from(len)).round() as u32;
                paint(
                    &|_, x, y| {
                        let distance = direction.edge_distance(x, y, width, height);
                        let next = distance < offset;
                        let pos = if next {
                            len - offset + distance
                        } else {
                            distance - offset
                        };
                        let source = match direction {
                            Direction::Right => at(pos, y),
                            Direction::Left => at(width - 1 - pos, y),
                            Direction::Down => at(x, pos),
                            Direction::Up => at(x, height - 1 - pos),
                        };
                        read(next, source)
                    },
                    out,
                );
            }
            TransitionKind::LumaWipe { matte, softness_px } => {
                let len = match matte {
                    LumaMatte::Ramp(d) => span(*d),
                    LumaMatte::Pattern(_) => width.max(height),
                };
                let soft = f64::from(*softness_px) / f64::from(len.max(1));
                let edge = t * (1.0 + soft);
                paint(
                    &|i, x, y| {
                        let value = match matte {
                            LumaMatte::Ramp(d) => {
                                f64::from(d.edge_distance(x, y, width, height))
                                    / f64::from(len.saturating_sub(1).max(1))
                            }
                            LumaMatte::Pattern(pic) => {
                                f64::from(luma_of(sample(pic, x, y, width, height)))
                                    / f64::from(FULL_SCALE)
                            }
                        };
                        if soft == 0.0 {
                            read(value < t, i)
                        } else {
                            blend(i, (edge - value) / soft)
                        }
                    },
                    out,
                );
            }
            TransitionKind::Stinger { stinger } => {
                let next = elapsed_ms >= stinger.transition_point_ms;
                let coverage = stinger.coverage_at(elapsed_ms);
                let clip = &stinger.media.frames[stinger.media.frame_index_at(elapsed_ms)];
                let dx = (i64::from(width) - i64::from(clip.width)) / 2;
                let dy = (i64::from(height) - i64::from(clip.height)) / 2;
                paint(
                    &|i, x, y| {
                        let base = read(next, i);
                        let pixel = if stinger.media.fit_canvas {
                            sample(clip, x, y, width, height)
                        } else {
                            clip.pixel((i64::from(x) - dx) as u32, (i64::from(y) - dy) as u32)
                                .unwrap_or_default()
                        };
                        composite_over(base, pixel, coverage)
                    },
                    out,
                );
            }
        }
    }
}

fn sample(picture: &Picture, x: u32, y: u32, width: u32, height: u32) -> [u16; 4] {
    let scale = |v, src, dst| (u64::from(v) * u64::from(src) / u64::from(dst)) as u32;
    picture
        .pixel(
            scale(x, picture.width, width),
            scale(y, picture.height, height),
        )
        .unwrap_or_default()
}

/// Separate writers own disjoint contiguous bands, so assembly is deterministic.
/// Share the available worker slots across concurrent program and preview renders.
fn parallel_pixels<T: Send>(out: &mut [T], pixel: impl Fn(usize, &mut [T]) + Sync) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static BUSY: AtomicUsize = AtomicUsize::new(0);
    let count = out.len() / 4;
    if count == 0 {
        return;
    }
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let wanted = count.div_ceil(32768).max(2).min(count).min(cores) - 1;
    let used = BUSY
        .try_update(Relaxed, Relaxed, |n| {
            Some(n + wanted.min((cores - 1).saturating_sub(n)))
        })
        .unwrap();
    let extra = wanted.min((cores - 1).saturating_sub(used));
    struct Slots(usize);
    impl Drop for Slots {
        fn drop(&mut self) {
            BUSY.fetch_sub(self.0, Relaxed);
        }
    }
    let _slots = Slots(extra);
    let band = count.div_ceil(extra + 1);
    let run = |offset: usize, data: &mut [T]| {
        for (index, dst) in data.chunks_exact_mut(4).enumerate() {
            pixel(offset + index, dst);
        }
    };
    if extra == 0 {
        return run(0, out);
    }
    // Claim once per band, never per pixel. The caller also drains the queue,
    // including any work left over if the OS cannot start another thread.
    let bands = std::sync::Mutex::new(out.chunks_mut(band * 4).enumerate());
    let drain = || loop {
        let next = bands.lock().unwrap_or_else(|p| p.into_inner()).next();
        let Some((index, part)) = next else { break };
        run(index * band, part);
    };
    std::thread::scope(|scope| {
        for _ in 0..extra {
            if std::thread::Builder::new()
                .spawn_scoped(scope, &drain)
                .is_err()
            {
                break;
            }
        }
        drain();
    });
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
