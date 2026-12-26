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
//!    its configurable soft edge, the fade into a color, the morph dissolve
//!    under a zoom, and the stinger with its clip, the moment the scene
//!    changes under the clip, the envelope of the clip, the plan for the
//!    sound and the track matte the clip is revealed through.
//! 3. *The engine* — the change of scene itself: how long it lasts, the
//!    easing its progress follows, its progress at any moment, its picture
//!    at any moment and the gains of the two sounds at that moment.
//! 4. *Presets* — the library of named changes of scene, which holds as
//!    many presets as the program defines.
//!
//! # Boundaries
//!
//! Every change is exact at its ends: at the first moment the picture is
//! the first scene and at the last moment it is the second, for the
//! cross-fade, every wipe, the luma wipe soft or hard, the fade into a
//! color, the morph and the stinger whose envelope opens and closes inside
//! the change. The middle of every change blends the two scenes, and a cut
//! is the second scene at once. The easing of a change moves its pace, not
//! its ends: every easing stands at zero at the first moment and at one at
//! the last.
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

    /// The raw 16-bit RGBA samples in row-major order.
    pub fn samples(&self) -> &[u16] {
        &self.samples
    }

    /// Consume the picture and return its raw 16-bit RGBA samples.
    pub fn into_samples(self) -> Vec<u16> {
        self.samples
    }

    /// A picture lifted from 16-bit RGB samples with opaque alpha.
    pub fn from_rgb16(width: u32, height: u32, samples: &[u16]) -> R<Picture> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(3))
            .ok_or_else(|| "the picture is too large for its samples".to_string())?;
        if samples.len() != expected {
            return Err(format!(
                "a {}x{} RGB16 picture carries {} samples, but {} were given",
                width,
                height,
                expected,
                samples.len()
            ));
        }
        let mut rgba = Vec::with_capacity((expected / 3) * 4);
        for px in samples.chunks_exact(3) {
            rgba.extend_from_slice(&[px[0], px[1], px[2], FULL_SCALE]);
        }
        Ok(Picture {
            width,
            height,
            samples: rgba,
        })
    }

    /// Extract a cropped sub-picture from `(x, y)` with extent `width x height`.
    pub fn crop(&self, x: u32, y: u32, width: u32, height: u32) -> R<Picture> {
        if width == 0 || height == 0 {
            return Err("a cropped picture requires positive dimensions".to_string());
        }
        let end_x = x
            .checked_add(width)
            .ok_or_else(|| "crop x range overflows".to_string())?;
        let end_y = y
            .checked_add(height)
            .ok_or_else(|| "crop y range overflows".to_string())?;
        if end_x > self.width || end_y > self.height {
            return Err(format!(
                "crop {}x{} at ({x}, {y}) exceeds {}x{} picture",
                width, height, self.width, self.height
            ));
        }
        let mut samples = Vec::with_capacity((width as usize) * (height as usize) * 4);
        for row in y..end_y {
            let start = ((row as usize) * (self.width as usize) + (x as usize)) * 4;
            let len = (width as usize) * 4;
            samples.extend_from_slice(&self.samples[start..start + len]);
        }
        Ok(Picture {
            width,
            height,
            samples,
        })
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

    /// High-quality separable 16-bit Lanczos-3 spatial resampling onto a new size.
    /// Exact identity when dimensions match.
    pub fn resize_lanczos3(&self, width: u32, height: u32) -> Picture {
        if self.width == width && self.height == height {
            return self.clone();
        }
        if self.width == 0 || self.height == 0 || width == 0 || height == 0 {
            return Picture {
                width,
                height,
                samples: vec![0; (width as usize) * (height as usize) * 4],
            };
        }
        let sw = self.width as usize;
        let sh = self.height as usize;
        let dw = width as usize;
        let dh = height as usize;
        let scale_x = sw as f64 / dw as f64;
        let scale_y = sh as f64 / dh as f64;
        let support_x = 3.0 * scale_x.max(1.0);
        let support_y = 3.0 * scale_y.max(1.0);
        let inv_scale_x = 1.0 / scale_x.max(1.0);
        let inv_scale_y = 1.0 / scale_y.max(1.0);

        // Separable pass 1: horizontal resample (sw x sh -> dw x sh) in f64.
        let mut horiz = vec![0.0f64; dw * sh * 4];
        for dx in 0..dw {
            let center = (dx as f64 + 0.5) * scale_x - 0.5;
            let left = (center - support_x).floor() as isize;
            let right = (center + support_x).ceil() as isize;
            let mut weights = Vec::with_capacity((right - left + 1).max(1) as usize);
            let mut wsum = 0.0f64;
            for sx in left..=right {
                let w = lanczos3_kernel((center - sx as f64) * inv_scale_x);
                if w != 0.0 {
                    weights.push((sx.clamp(0, (sw - 1) as isize) as usize, w));
                    wsum += w;
                }
            }
            let norm = if wsum.abs() > 1e-12 { 1.0 / wsum } else { 1.0 };
            for sy in 0..sh {
                let mut acc = [0.0f64; 4];
                let row_off = sy * sw;
                for &(sx, w) in &weights {
                    let at = (row_off + sx) * 4;
                    for c in 0..4 {
                        acc[c] += self.samples[at + c] as f64 * w;
                    }
                }
                let dst = (sy * dw + dx) * 4;
                for c in 0..4 {
                    horiz[dst + c] = (acc[c] * norm).clamp(0.0, FULL_SCALE as f64);
                }
            }
        }

        // Separable pass 2: vertical resample (dw x sh -> dw x dh).
        let mut samples = vec![0u16; dw * dh * 4];
        for dy in 0..dh {
            let center = (dy as f64 + 0.5) * scale_y - 0.5;
            let top = (center - support_y).floor() as isize;
            let bottom = (center + support_y).ceil() as isize;
            let mut weights = Vec::with_capacity((bottom - top + 1).max(1) as usize);
            let mut wsum = 0.0f64;
            for sy in top..=bottom {
                let w = lanczos3_kernel((center - sy as f64) * inv_scale_y);
                if w != 0.0 {
                    weights.push((sy.clamp(0, (sh - 1) as isize) as usize, w));
                    wsum += w;
                }
            }
            let norm = if wsum.abs() > 1e-12 { 1.0 / wsum } else { 1.0 };
            for dx in 0..dw {
                let mut acc = [0.0f64; 4];
                for &(sy, w) in &weights {
                    let at = (sy * dw + dx) * 4;
                    for c in 0..4 {
                        acc[c] += horiz[at + c] * w;
                    }
                }
                let dst = (dy * dw + dx) * 4;
                for c in 0..4 {
                    samples[dst + c] = quantize16(acc[c] * norm);
                }
            }
        }
        Picture {
            width,
            height,
            samples,
        }
    }
}

/// Standard 3-lobe Lanczos reconstruction kernel.
fn lanczos3_kernel(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-12 {
        1.0
    } else if ax >= 3.0 {
        0.0
    } else {
        let px = std::f64::consts::PI * ax;
        let px3 = px / 3.0;
        (px.sin() / px) * (px3.sin() / px3)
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
    // Independent render workers share the decoded clip.
    frames: std::sync::Arc<[Picture]>,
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
            frames: frames.into(),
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
    /// The track matte the clip is revealed through, when the change
    /// carries one. The clip appears where the matte has been passed, and
    /// the front of the reveal travels with the coverage of the clip's own
    /// envelope, so a clip at rest on either side of the transition is
    /// either wholly covered or wholly hidden.
    pub matte: Option<TrackMatte>,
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
            matte: None,
        })
    }

    /// The stinger with a track matte the clip is revealed through. The
    /// softness of the matte is the width of the reveal front, in pixels of
    /// the matte's travel; zero is a hard front.
    pub fn with_track_matte(mut self, matte: TrackMatte) -> StingerSettings {
        self.matte = Some(matte);
        self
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

/// The channel an animated track matte reads to blend between scenes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TrackMatteMode {
    /// Matte luma drives the transition: black keeps the outgoing scene and
    /// white reveals the incoming scene (standard OBS track-matte luma mode).
    #[default]
    Luma,
    /// Matte alpha channel drives the transition: transparent keeps the
    /// outgoing scene and opaque reveals the incoming scene.
    Alpha,
}

impl TrackMatteMode {
    /// Stored name of the track-matte channel mode.
    pub fn name(self) -> &'static str {
        match self {
            TrackMatteMode::Luma => "luma",
            TrackMatteMode::Alpha => "alpha",
        }
    }

    /// Parse a stored track-matte channel mode name.
    pub fn parse(name: &str) -> Option<TrackMatteMode> {
        match name.trim().to_ascii_lowercase().as_str() {
            "luma" | "luminance" => Some(TrackMatteMode::Luma),
            "alpha" => Some(TrackMatteMode::Alpha),
            _ => None,
        }
    }

    /// Extract the normalized `[0.0, 1.0]` blend weight from a matte pixel.
    fn weight(self, pixel: [u16; 4], invert: bool) -> f64 {
        let raw = match self {
            TrackMatteMode::Luma => luma_of(pixel) as f64 / FULL_SCALE as f64,
            TrackMatteMode::Alpha => pixel[3] as f64 / FULL_SCALE as f64,
        }
        .clamp(0.0, 1.0);
        if invert { 1.0 - raw } else { raw }
    }
}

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
    /// An animated clip whose per-frame luma mask drives the scene reveal
    /// over the duration of the transition.
    Animated(StingerClip),
}

/// The track matte a stinger clip is revealed through, or an OBS-compatible
/// animated track-matte mask that drives the pixel-by-pixel transition
/// between the outgoing and incoming scenes under the stinger overlay.
#[derive(Clone, Debug, PartialEq)]
pub enum TrackMatte {
    /// A ramp of reveal that travels across the canvas along the given
    /// direction. The softness is the width of the reveal front, in pixels
    /// of the canvas along the travel; zero is a hard front.
    Ramp {
        /// The way the reveal travels.
        direction: Direction,
        /// The width of the soft front, in pixels of the canvas along the
        /// travel. Zero is a hard front.
        softness_px: u32,
    },
    /// A picture whose light decides the reveal: the clip is shown where
    /// the picture is dark. A picture of another size is sampled onto the
    /// canvas one step at a time. The softness is the width of the reveal
    /// front, in pixels of the longer side of the canvas; zero is a hard
    /// front.
    Pattern {
        /// The picture whose light decides the reveal.
        picture: Picture,
        /// The width of the soft front, in pixels of the longer side of
        /// the canvas. Zero is a hard front.
        softness_px: u32,
    },
    /// A separate animated mask stream driving the A -> B scene blend
    /// pixel-by-pixel at each frame while the stinger clip composites over it.
    Animated {
        /// Animated mask frames synchronized to the stinger timeline.
        clip: StingerClip,
        /// Whether luminance or alpha drives the scene transition.
        mode: TrackMatteMode,
        /// Invert the matte mask (`1 - matte`).
        invert: bool,
    },
    /// OBS same-file side-by-side track-matte stinger: the left half of each
    /// stinger frame carries the stinger video and the right half carries the
    /// animated track matte mask driving the A -> B scene blend.
    SameFileSideBySide {
        /// Whether luminance or alpha drives the scene transition.
        mode: TrackMatteMode,
        /// Invert the matte mask (`1 - matte`).
        invert: bool,
    },
    /// OBS same-file stacked track-matte stinger: the top half of each
    /// stinger frame carries the stinger video and the bottom half carries the
    /// animated track matte mask driving the A -> B scene blend.
    SameFileStacked {
        /// Whether luminance or alpha drives the scene transition.
        mode: TrackMatteMode,
        /// Invert the matte mask (`1 - matte`).
        invert: bool,
    },
}

impl TrackMatte {
    /// True when this track matte is an animated mask driving A -> B scene
    /// blending (separate clip, side-by-side, or stacked).
    pub fn is_animated_scene_matte(&self) -> bool {
        matches!(
            self,
            TrackMatte::Animated { .. }
                | TrackMatte::SameFileSideBySide { .. }
                | TrackMatte::SameFileStacked { .. }
        )
    }

    /// The map of a static matte over a canvas of the given size: the value at
    /// every pixel, from zero where the reveal starts to one where it
    /// ends, and the width of the soft front normalized against the span
    /// the soft front is measured against.
    fn value_plane(&self, width: u32, height: u32) -> Option<(Vec<f64>, f64)> {
        let pixels = (width as usize) * (height as usize);
        match self {
            TrackMatte::Ramp {
                direction,
                softness_px,
            } => {
                let span = if direction.is_horizontal() { width } else { height };
                let travel = if span > 0 { span as f64 } else { 1.0 };
                let soft = *softness_px as f64 / travel;
                let mut values = Vec::with_capacity(pixels);
                for y in 0..height {
                    for x in 0..width {
                        let distance = direction.edge_distance(x, y, width, height);
                        values.push(if span > 1 {
                            distance as f64 / (span - 1) as f64
                        } else {
                            0.0
                        });
                    }
                }
                Some((values, soft))
            }
            TrackMatte::Pattern {
                picture,
                softness_px,
            } => {
                let sampled = if picture.width() == width && picture.height() == height {
                    picture.clone()
                } else {
                    picture.resize_nearest(width, height)
                };
                let longer = width.max(height);
                let travel = if longer > 0 { longer as f64 } else { 1.0 };
                let soft = *softness_px as f64 / travel;
                let mut values = Vec::with_capacity(pixels);
                for y in 0..height {
                    for x in 0..width {
                        let pixel = sampled.pixel(x, y).unwrap_or([0; 4]);
                        values.push(luma_of(pixel) as f64 / FULL_SCALE as f64);
                    }
                }
                Some((values, soft))
            }
            TrackMatte::Animated { .. }
            | TrackMatte::SameFileSideBySide { .. }
            | TrackMatte::SameFileStacked { .. } => None,
        }
    }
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
    /// The two scenes dissolve into each other under a zoom: both scenes
    /// are sampled through a zoom that reaches its peak at the middle of
    /// the change and stands at one at both ends, so the morph is exact at
    /// its ends whatever the peak.
    Morph {
        /// The zoom the morph reaches at the middle of the change, on the
        /// one-to-many scale. One holds the scenes still; a larger number
        /// zooms in at the middle of the dissolve, and a number between
        /// zero and one zooms out.
        peak_zoom: f64,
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
            TransitionKind::Morph { .. } => "morph",
            TransitionKind::Stinger { .. } => "stinger",
        }
    }

    /// The kind a stored name names, if it names one. A name carries the
    /// defaults the program gives the parameters a name alone cannot
    /// carry: the swipe and the slide travel to the right with a hard
    /// edge, the luma wipe follows a ramp to the right with a hard edge,
    /// the fade into a color dips into black, the dips into black and
    /// white dip into black and white, and the morph dissolves under the
    /// zoom [`MORPH_DEFAULT_PEAK_ZOOM`] stands at. The stinger carries a
    /// clip and so is not named by a name alone.
    pub fn parse(name: &str) -> Option<TransitionKind> {
        Some(match name.trim().to_ascii_lowercase().as_str() {
            "cut" => TransitionKind::Cut,
            "cross_fade" | "crossfade" | "fade" | "dissolve" => TransitionKind::CrossFade,
            "swipe" | "wipe" => TransitionKind::Swipe {
                direction: Direction::Right,
                softness_px: 0,
            },
            "slide" => TransitionKind::Slide {
                direction: Direction::Right,
            },
            "luma_wipe" | "lumawipe" => TransitionKind::LumaWipe {
                matte: LumaMatte::Ramp(Direction::Right),
                softness_px: 0,
            },
            "fade_to_color" | "fade-to-color" | "fadetocolor" => TransitionKind::FadeToColor {
                color: Color::from_rgb8(0, 0, 0),
            },
            "dip_to_black" | "dip-to-black" | "dipblack" => TransitionKind::FadeToColor {
                color: Color::from_rgb8(0, 0, 0),
            },
            "dip_to_white" | "dip-to-white" | "dipwhite" => TransitionKind::FadeToColor {
                color: Color::from_rgb8(255, 255, 255),
            },
            "morph" | "cross_dissolve" | "crossdissolve" | "morph_dissolve" => {
                TransitionKind::Morph {
                    peak_zoom: MORPH_DEFAULT_PEAK_ZOOM,
                }
            }
            _ => return None,
        })
    }
}

/// The zoom the morph dissolve reaches at the middle of the change when
/// the program does not give it one: the scenes are sampled one quarter
/// larger at the middle of the dissolve.
pub const MORPH_DEFAULT_PEAK_ZOOM: f64 = 1.25;

/// The pace the progress of a change follows. Every easing stands at zero
/// at the first moment and at one at the last: the easing moves the pace
/// of the change between its ends, never the ends themselves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Easing {
    /// The progress moves at a constant rate.
    #[default]
    Linear,
    /// The progress starts slowly and accelerates into the end.
    EaseIn,
    /// The progress starts fast and decelerates into the end.
    EaseOut,
    /// The progress eases into and out of the change.
    EaseInOut,
}

impl Easing {
    /// The name the program stores the easing under.
    pub fn name(self) -> &'static str {
        match self {
            Easing::Linear => "linear",
            Easing::EaseIn => "ease_in",
            Easing::EaseOut => "ease_out",
            Easing::EaseInOut => "ease_in_out",
        }
    }

    /// The easing a stored name names, if it names one.
    pub fn parse(name: &str) -> Option<Easing> {
        Some(match name {
            "linear" => Easing::Linear,
            "ease_in" => Easing::EaseIn,
            "ease_out" => Easing::EaseOut,
            "ease_in_out" => Easing::EaseInOut,
            _ => return None,
        })
    }

    /// The progress the easing makes of the raw progress, which runs from
    /// zero to one. A moment before the start stands at zero and a moment
    /// after the end stands at one.
    pub fn apply(self, progress: f64) -> f64 {
        let t = progress.clamp(0.0, 1.0);
        match self {
            Easing::Linear => t,
            Easing::EaseIn => t * t,
            Easing::EaseOut => 1.0 - (1.0 - t) * (1.0 - t),
            Easing::EaseInOut => t * t * (3.0 - 2.0 * t),
        }
    }
}

/// A change of scene: its kind, how long it takes, and the pace its
/// progress follows.
#[derive(Clone, Debug, PartialEq)]
pub struct Transition {
    /// The kind of change.
    pub kind: TransitionKind,
    /// How long the change takes, in milliseconds. A cut takes no time
    /// whatever this field holds, and a stinger lasts as long as its clip.
    pub duration_ms: u64,
    /// The pace the progress of the change follows.
    pub easing: Easing,
}

impl Transition {
    /// A change of scene of the given kind and length, at a constant pace.
    pub fn new(kind: TransitionKind, duration_ms: u64) -> Transition {
        Transition {
            kind,
            duration_ms,
            easing: Easing::Linear,
        }
    }

    /// A change of scene of the given kind, length and easing.
    pub fn with_easing(kind: TransitionKind, duration_ms: u64, easing: Easing) -> Transition {
        Transition {
            kind,
            duration_ms,
            easing,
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
        if let TransitionKind::Morph { peak_zoom } = &transition.kind {
            if !peak_zoom.is_finite() || *peak_zoom <= 0.0 {
                return Err(format!(
                    "the morph dissolves under a zoom of {peak_zoom}, which is not a zoom"
                ));
            }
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
    /// scale, after the easing of the change. A moment before the start
    /// stands at zero and a moment after the end stands at one. A change
    /// that carries no time stands at one.
    pub fn progress(&self, elapsed_ms: u64) -> f64 {
        let duration = self.duration_ms();
        if duration == 0 {
            return 1.0;
        }
        self.transition
            .easing
            .apply((elapsed_ms as f64 / duration as f64).clamp(0.0, 1.0))
    }

    /// True when the change has run its course.
    pub fn is_complete(&self, elapsed_ms: u64) -> bool {
        self.progress(elapsed_ms) >= 1.0
    }

    /// The effective elapsed time after applying the transition's easing curve.
    /// Linear easing preserves exact raw elapsed time without rounding drift.
    pub fn eased_elapsed_ms(&self, elapsed_ms: u64) -> u64 {
        let duration = self.duration_ms();
        if duration == 0 {
            return 0;
        }
        if self.transition.easing == Easing::Linear {
            elapsed_ms.min(duration)
        } else {
            let eased = self.progress(elapsed_ms);
            (eased * duration as f64)
                .round()
                .clamp(0.0, duration as f64) as u64
        }
    }

    /// The gains of the outgoing and the incoming sound at the given
    /// moment, each between zero and [`FULL_SCALE`]. Only the stinger
    /// carries a plan for the sound; every other change leaves both sides
    /// at full.
    pub fn audio_gains(&self, elapsed_ms: u64) -> (u16, u16) {
        match &self.transition.kind {
            TransitionKind::Stinger { stinger } => {
                let effective_ms = self.eased_elapsed_ms(elapsed_ms);
                stinger.audio.gains(effective_ms, self.duration_ms())
            }
            _ => (FULL_SCALE, FULL_SCALE),
        }
    }

    /// Lower one transition moment into a sequence of `(base, overlay, weights)`
    /// blend stages (`out = base + (overlay - base) * weights`) so GPU and
    /// CPU-SIMD accelerators execute the exact same 16-bit compositing math as
    /// the scalar CPU reference. Returns `None` for pure-copy transitions (`Cut`, `Slide`).
    pub fn blend_stages(&self, elapsed_ms: u64) -> Option<BlendStages> {
        let t = self.progress(elapsed_ms);
        let width = self.from.width();
        let height = self.from.height();
        let pixels = (width as usize) * (height as usize);
        match &self.transition.kind {
            TransitionKind::Cut | TransitionKind::Slide { .. } => None,
            TransitionKind::CrossFade => Some(BlendStages::Single(BlendStage {
                base: self.from.clone(),
                overlay: self.to.clone(),
                weights: BlendWeights::Uniform(t as f32),
            })),
            TransitionKind::FadeToColor { color } => {
                let peak = color.rgba[3] as f64 / FULL_SCALE as f64;
                let dip = if t <= 0.5 { 2.0 * t } else { 2.0 * (1.0 - t) };
                let amount = (dip * peak).clamp(0.0, 1.0) as f32;
                let base = if t <= 0.5 {
                    self.from.clone()
                } else {
                    self.to.clone()
                };
                let overlay = Picture::solid(width, height, *color);
                Some(BlendStages::Single(BlendStage {
                    base,
                    overlay,
                    weights: BlendWeights::Uniform(amount),
                }))
            }
            TransitionKind::Swipe {
                direction,
                softness_px,
            } => {
                let span = (if direction.is_horizontal() {
                    width
                } else {
                    height
                }) as f64;
                let softness = *softness_px as f64;
                let edge = t * (span + softness);
                let mut weights = Vec::with_capacity(pixels);
                for y in 0..height {
                    for x in 0..width {
                        let distance = direction.edge_distance(x, y, width, height) as f64;
                        let amount = if softness <= 0.0 {
                            if edge > distance { 1.0 } else { 0.0 }
                        } else {
                            ((edge - distance) / softness).clamp(0.0, 1.0)
                        };
                        weights.push(amount as f32);
                    }
                }
                Some(BlendStages::Single(BlendStage {
                    base: self.from.clone(),
                    overlay: self.to.clone(),
                    weights: BlendWeights::PerPixel(weights),
                }))
            }
            TransitionKind::LumaWipe { matte, softness_px } => {
                let effective_ms = self.eased_elapsed_ms(elapsed_ms);
                let weights = luma_wipe_weights(width, height, t, matte, *softness_px, effective_ms);
                Some(BlendStages::Single(BlendStage {
                    base: self.from.clone(),
                    overlay: self.to.clone(),
                    weights: BlendWeights::PerPixel(weights),
                }))
            }
            TransitionKind::Morph { peak_zoom } => {
                let zoom = 1.0 + (*peak_zoom - 1.0) * (std::f64::consts::PI * t).sin();
                let zoomed_from = sample_zoomed_lanczos3(&self.from, zoom);
                let zoomed_to = sample_zoomed_lanczos3(&self.to, zoom);
                Some(BlendStages::Single(BlendStage {
                    base: zoomed_from,
                    overlay: zoomed_to,
                    weights: BlendWeights::Uniform(t as f32),
                }))
            }
            TransitionKind::Stinger { stinger } => {
                let effective_ms = self.eased_elapsed_ms(elapsed_ms);
                Some(build_stinger_blend_stages(
                    &self.from,
                    &self.to,
                    stinger,
                    effective_ms,
                ))
            }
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
            TransitionKind::LumaWipe { matte, softness_px } => {
                let effective_ms = self.eased_elapsed_ms(elapsed_ms);
                render_luma_wipe(&self.from, &self.to, t, matte, *softness_px, effective_ms)
            }
            TransitionKind::FadeToColor { color } => {
                render_fade_to_color(&self.from, &self.to, t, *color)
            }
            TransitionKind::Morph { peak_zoom } => {
                render_morph(&self.from, &self.to, t, *peak_zoom)
            }
            TransitionKind::Stinger { stinger } => {
                let effective_ms = self.eased_elapsed_ms(elapsed_ms);
                render_stinger(&self.from, &self.to, stinger, effective_ms)
            }
        }
    }
}

/// Blend weight granularity for accelerator-dispatched transition compositing.
#[derive(Clone, Debug)]
pub enum BlendWeights {
    /// One scalar blend factor applied to every pixel.
    Uniform(f32),
    /// One blend factor per pixel (length `width * height`), broadcast across RGBA.
    PerPixel(Vec<f32>),
}

/// One accelerator-executable 16-bit compositing stage:
/// `out = base + (overlay - base) * weights`.
#[derive(Clone, Debug)]
pub struct BlendStage {
    pub base: Picture,
    pub overlay: Picture,
    pub weights: BlendWeights,
}

/// One or two compositing stages produced by [`SceneChange::blend_stages`].
/// Animated track-matte stingers use two stages (first blend scenes A -> B by
/// the animated matte, then composite the stinger video over the result).
#[derive(Clone, Debug)]
pub enum BlendStages {
    Single(BlendStage),
    TwoStage {
        scene_blend: BlendStage,
        overlay: Picture,
        overlay_weights: BlendWeights,
    },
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

/// One pixel of a picture sampled at a fractional position using 16-bit
/// 2D separable Lanczos-3 reconstruction. Integer coordinates return the
/// exact source pixel with zero softening so transition endpoints are bit-exact.
fn sample_lanczos3(picture: &Picture, x: f64, y: f64) -> [u16; 4] {
    let w = picture.width();
    let h = picture.height();
    if w == 0 || h == 0 {
        return [0; 4];
    }
    let rx = x.round();
    let ry = y.round();
    if (x - rx).abs() < 1e-12 && (y - ry).abs() < 1e-12 {
        let sx = rx.clamp(0.0, (w - 1) as f64) as u32;
        let sy = ry.clamp(0.0, (h - 1) as f64) as u32;
        return picture.pixel(sx, sy).unwrap_or([0; 4]);
    }
    let ix = x.floor() as isize;
    let iy = y.floor() as isize;
    let max_x = (w - 1) as isize;
    let max_y = (h - 1) as isize;

    let mut wx = [0.0f64; 6];
    let mut sx_idx = [0usize; 6];
    let mut sum_x = 0.0f64;
    for k in 0..6 {
        let coord = ix - 2 + k as isize;
        let weight = lanczos3_kernel(x - coord as f64);
        wx[k] = weight;
        sx_idx[k] = coord.clamp(0, max_x) as usize;
        sum_x += weight;
    }
    let mut wy = [0.0f64; 6];
    let mut sy_idx = [0usize; 6];
    let mut sum_y = 0.0f64;
    for k in 0..6 {
        let coord = iy - 2 + k as isize;
        let weight = lanczos3_kernel(y - coord as f64);
        wy[k] = weight;
        sy_idx[k] = coord.clamp(0, max_y) as usize;
        sum_y += weight;
    }

    let norm = if (sum_x * sum_y).abs() > 1e-12 {
        1.0 / (sum_x * sum_y)
    } else {
        1.0
    };
    let stride = w as usize;
    let mut acc = [0.0f64; 4];
    for ky in 0..6 {
        let wy_k = wy[ky];
        if wy_k == 0.0 {
            continue;
        }
        let row = sy_idx[ky] * stride;
        let mut row_acc = [0.0f64; 4];
        for kx in 0..6 {
            let wx_k = wx[kx];
            if wx_k == 0.0 {
                continue;
            }
            let at = (row + sx_idx[kx]) * 4;
            for c in 0..4 {
                row_acc[c] += picture.samples[at + c] as f64 * wx_k;
            }
        }
        for c in 0..4 {
            acc[c] += row_acc[c] * wy_k;
        }
    }
    [
        quantize16(acc[0] * norm),
        quantize16(acc[1] * norm),
        quantize16(acc[2] * norm),
        quantize16(acc[3] * norm),
    ]
}

/// Resample a picture through a centered zoom factor using 16-bit Lanczos-3.
fn sample_zoomed_lanczos3(picture: &Picture, zoom: f64) -> Picture {
    if (zoom - 1.0).abs() < 1e-12 {
        return picture.clone();
    }
    let width = picture.width();
    let height = picture.height();
    let center_x = (width as f64 - 1.0) / 2.0;
    let center_y = (height as f64 - 1.0) / 2.0;
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        let source_y = center_y + (y as f64 - center_y) / zoom;
        for x in 0..width {
            let source_x = center_x + (x as f64 - center_x) / zoom;
            let px = sample_lanczos3(picture, source_x, source_y);
            out.extend_from_slice(&px);
        }
    }
    Picture {
        width,
        height,
        samples: out,
    }
}

/// The morph dissolve: both scenes are sampled through a zoom that reaches
/// its peak at the middle of the change and stands at one at both ends,
/// reconstructed with 16-bit Lanczos-3 filtering, and mixed into each other.
/// At the first moment the zoom stands at one and the mix keeps the first
/// scene whole; at the last moment it keeps the second, whatever the peak.
fn render_morph(from: &Picture, to: &Picture, t: f64, peak_zoom: f64) -> Picture {
    let width = from.width();
    let height = from.height();
    let zoom = 1.0 + (peak_zoom - 1.0) * (std::f64::consts::PI * t).sin();
    let center_x = (width as f64 - 1.0) / 2.0;
    let center_y = (height as f64 - 1.0) / 2.0;
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        let source_y = center_y + (y as f64 - center_y) / zoom;
        for x in 0..width {
            let source_x = center_x + (x as f64 - center_x) / zoom;
            let first = sample_lanczos3(from, source_x, source_y);
            let second = sample_lanczos3(to, source_x, source_y);
            for channel in 0..4 {
                out.push(mix16(first[channel], second[channel], t));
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

/// Compute per-pixel `[0.0, 1.0]` reveal weights for a luma matte wipe.
fn luma_wipe_weights(
    width: u32,
    height: u32,
    t: f64,
    matte: &LumaMatte,
    softness_px: u32,
    effective_ms: u64,
) -> Vec<f32> {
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
        LumaMatte::Animated(clip) => {
            let frame = &clip.frames()[clip.frame_index_at(effective_ms)];
            let sampled = if frame.width() == width && frame.height() == height {
                frame.clone()
            } else {
                frame.resize_lanczos3(width, height)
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
        LumaMatte::Pattern(_) | LumaMatte::Animated(_) => width.max(height),
    } as f64;
    let softness = softness_px as f64;
    let soft = if travel_span > 0.0 {
        softness / travel_span
    } else {
        softness
    };
    let threshold = t * (1.0 + soft) - 0.5 * soft;
    let mut weights = Vec::with_capacity((width as usize) * (height as usize));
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
                        LumaMatte::Pattern(_) | LumaMatte::Animated(_) => Direction::Right,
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
            weights.push(amount as f32);
        }
    }
    weights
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
    effective_ms: u64,
) -> Picture {
    let width = from.width();
    let height = from.height();
    let weights = luma_wipe_weights(width, height, t, matte, softness_px, effective_ms);
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for (pixel_idx, &amount) in weights.iter().enumerate() {
        let at = pixel_idx * 4;
        let amount = f64::from(amount);
        for channel in 0..4 {
            out.push(mix16(
                from.samples[at + channel],
                to.samples[at + channel],
                amount,
            ));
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

/// Extract the stinger video picture and optional per-pixel A -> B animated
/// track-matte mask weights for `elapsed_ms`.
fn stinger_frame_and_animated_matte(
    canvas_w: u32,
    canvas_h: u32,
    stinger: &StingerSettings,
    elapsed_ms: u64,
) -> (Picture, Option<Vec<f32>>) {
    let raw_clip = &stinger.media.frames()[stinger.media.frame_index_at(elapsed_ms)];
    match &stinger.matte {
        Some(TrackMatte::Animated { clip, mode, invert }) => {
            let matte_frame = &clip.frames()[clip.frame_index_at(elapsed_ms)];
            let resized = matte_frame.resize_lanczos3(canvas_w, canvas_h);
            let mut weights = Vec::with_capacity((canvas_w as usize) * (canvas_h as usize));
            for y in 0..canvas_h {
                for x in 0..canvas_w {
                    let px = resized.pixel(x, y).unwrap_or([0; 4]);
                    weights.push(mode.weight(px, *invert) as f32);
                }
            }
            (raw_clip.clone(), Some(weights))
        }
        Some(TrackMatte::SameFileSideBySide { mode, invert }) => {
            let half_w = (raw_clip.width() / 2).max(1);
            let stinger_half = raw_clip
                .crop(0, 0, half_w, raw_clip.height())
                .unwrap_or_else(|_| raw_clip.clone());
            let matte_x = half_w.min(raw_clip.width().saturating_sub(1));
            let matte_w = raw_clip.width().saturating_sub(matte_x).max(1);
            let matte_half = raw_clip
                .crop(matte_x, 0, matte_w, raw_clip.height())
                .unwrap_or_else(|_| raw_clip.clone());
            let resized_matte = matte_half.resize_lanczos3(canvas_w, canvas_h);
            let mut weights = Vec::with_capacity((canvas_w as usize) * (canvas_h as usize));
            for y in 0..canvas_h {
                for x in 0..canvas_w {
                    let px = resized_matte.pixel(x, y).unwrap_or([0; 4]);
                    weights.push(mode.weight(px, *invert) as f32);
                }
            }
            (stinger_half, Some(weights))
        }
        Some(TrackMatte::SameFileStacked { mode, invert }) => {
            let half_h = (raw_clip.height() / 2).max(1);
            let stinger_half = raw_clip
                .crop(0, 0, raw_clip.width(), half_h)
                .unwrap_or_else(|_| raw_clip.clone());
            let matte_y = half_h.min(raw_clip.height().saturating_sub(1));
            let matte_h = raw_clip.height().saturating_sub(matte_y).max(1);
            let matte_half = raw_clip
                .crop(0, matte_y, raw_clip.width(), matte_h)
                .unwrap_or_else(|_| raw_clip.clone());
            let resized_matte = matte_half.resize_lanczos3(canvas_w, canvas_h);
            let mut weights = Vec::with_capacity((canvas_w as usize) * (canvas_h as usize));
            for y in 0..canvas_h {
                for x in 0..canvas_w {
                    let px = resized_matte.pixel(x, y).unwrap_or([0; 4]);
                    weights.push(mode.weight(px, *invert) as f32);
                }
            }
            (stinger_half, Some(weights))
        }
        _ => (raw_clip.clone(), None),
    }
}

/// Position a stinger frame centered onto canvas dimensions and compute its
/// per-pixel composite alpha weights (`out = scene + (overlay - scene) * alpha`,
/// with overlay alpha set to `FULL_SCALE` so Porter-Duff source-over alpha holds).
fn build_stinger_overlay_and_weights(
    canvas_w: u32,
    canvas_h: u32,
    clip: &Picture,
    coverage: f64,
    static_matte: Option<&(Vec<f64>, f64)>,
) -> (Picture, Vec<f32>) {
    let pixels = (canvas_w as usize) * (canvas_h as usize);
    let mut overlay_samples = vec![0u16; pixels * 4];
    let mut weights = vec![0.0f32; pixels];
    if coverage <= 0.0 {
        return (
            Picture {
                width: canvas_w,
                height: canvas_h,
                samples: overlay_samples,
            },
            weights,
        );
    }
    let cw = canvas_w as i64;
    let ch = canvas_h as i64;
    let offset_x = (cw - clip.width() as i64) / 2;
    let offset_y = (ch - clip.height() as i64) / 2;
    for y in 0..clip.height() as i64 {
        let cy = offset_y + y;
        if cy < 0 || cy >= ch {
            continue;
        }
        for x in 0..clip.width() as i64 {
            let cx = offset_x + x;
            if cx < 0 || cx >= cw {
                continue;
            }
            let clip_px = clip.pixel(x as u32, y as u32).unwrap_or([0; 4]);
            let idx = (cy as usize) * (canvas_w as usize) + (cx as usize);
            let gate = match static_matte {
                None => 1.0,
                Some((values, soft)) => {
                    let value = values[idx];
                    let threshold = coverage * (1.0 + *soft) - 0.5 * *soft;
                    if *soft <= 0.0 {
                        if coverage >= 1.0 || value < threshold {
                            1.0
                        } else {
                            0.0
                        }
                    } else {
                        ((threshold - value) / *soft + 0.5).clamp(0.0, 1.0)
                    }
                }
            };
            let alpha = ((clip_px[3] as f64) * (coverage * gate) / FULL_SCALE as f64)
                .clamp(0.0, 1.0);
            let at = idx * 4;
            overlay_samples[at] = clip_px[0];
            overlay_samples[at + 1] = clip_px[1];
            overlay_samples[at + 2] = clip_px[2];
            overlay_samples[at + 3] = FULL_SCALE;
            weights[idx] = alpha as f32;
        }
    }
    (
        Picture {
            width: canvas_w,
            height: canvas_h,
            samples: overlay_samples,
        },
        weights,
    )
}

fn build_stinger_blend_stages(
    from: &Picture,
    to: &Picture,
    stinger: &StingerSettings,
    elapsed_ms: u64,
) -> BlendStages {
    let w = from.width();
    let h = from.height();
    let coverage = stinger.coverage_at(elapsed_ms);
    let (clip, animated_matte) = stinger_frame_and_animated_matte(w, h, stinger, elapsed_ms);
    if let Some(scene_weights) = animated_matte {
        let (overlay, overlay_weights) =
            build_stinger_overlay_and_weights(w, h, &clip, coverage, None);
        BlendStages::TwoStage {
            scene_blend: BlendStage {
                base: from.clone(),
                overlay: to.clone(),
                weights: BlendWeights::PerPixel(scene_weights),
            },
            overlay,
            overlay_weights: BlendWeights::PerPixel(overlay_weights),
        }
    } else {
        let base = if elapsed_ms >= stinger.transition_point_ms {
            to.clone()
        } else {
            from.clone()
        };
        let static_matte = stinger
            .matte
            .as_ref()
            .and_then(|matte| matte.value_plane(w, h));
        let (overlay, overlay_weights) =
            build_stinger_overlay_and_weights(w, h, &clip, coverage, static_matte.as_ref());
        BlendStages::Single(BlendStage {
            base,
            overlay,
            weights: BlendWeights::PerPixel(overlay_weights),
        })
    }
}

/// The stinger: the clip is played over the change, and the scene under the
/// clip changes from the first scene to the second either at the transition
/// point (classic stinger / static matte) or pixel-by-pixel via an OBS
/// animated track-matte mask (`Animated`, `SameFileSideBySide`, or
/// `SameFileStacked`). The clip is composited by its own alpha under the
/// coverage of its envelope.
fn render_stinger(
    from: &Picture,
    to: &Picture,
    stinger: &StingerSettings,
    elapsed_ms: u64,
) -> Picture {
    let w = from.width();
    let h = from.height();
    let (clip, animated_matte) = stinger_frame_and_animated_matte(w, h, stinger, elapsed_ms);
    let mut canvas = if let Some(matte_weights) = animated_matte {
        let mut samples = Vec::with_capacity((w as usize) * (h as usize) * 4);
        for (idx, &weight) in matte_weights.iter().enumerate() {
            let at = idx * 4;
            let amt = f64::from(weight);
            for channel in 0..4 {
                samples.push(mix16(
                    from.samples[at + channel],
                    to.samples[at + channel],
                    amt,
                ));
            }
        }
        Picture {
            width: w,
            height: h,
            samples,
        }
    } else if elapsed_ms >= stinger.transition_point_ms {
        to.clone()
    } else {
        from.clone()
    };
    let coverage = stinger.coverage_at(elapsed_ms);
    if coverage <= 0.0 {
        return canvas;
    }
    let matte_plane = stinger
        .matte
        .as_ref()
        .and_then(|matte| matte.value_plane(canvas.width(), canvas.height()));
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
            let gate = match &matte_plane {
                None => 1.0,
                Some((values, soft)) => {
                    let value = values[(canvas_y as usize) * (canvas.width() as usize)
                        + (canvas_x as usize)];
                    let threshold = coverage * (1.0 + *soft) - 0.5 * *soft;
                    if *soft <= 0.0 {
                        if coverage >= 1.0 {
                            1.0
                        } else if value < threshold {
                            1.0
                        } else {
                            0.0
                        }
                    } else {
                        ((threshold - value) / *soft + 0.5).clamp(0.0, 1.0)
                    }
                }
            };
            let mixed = composite_over(scene, clip_pixel, coverage * gate);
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
